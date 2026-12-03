"""
Phase 1 Automated Test Suite — Hybrid Bitcoin Core Connector, Node Monitor,
Log Redaction & REST API (`/api/v2/bitcoin/*`).
"""
from __future__ import annotations

import base64
import json
from typing import Any, Callable, Dict
import httpx
import pytest
from fastapi.testclient import TestClient

from gajahmada_ai.api import server
from gajahmada_ai.bitcoin.config import BitcoinConfig
from gajahmada_ai.bitcoin.exceptions import (
    BitcoinDisabledError,
    BitcoinMainnetGuardError,
    BitcoinNetworkMismatchError,
    BitcoinRPCAuthError,
    BitcoinRPCConnectionError,
    BitcoinRPCResponseError,
    BitcoinRPCTimeoutError,
)
from gajahmada_ai.bitcoin.models import BitcoinNetwork
from gajahmada_ai.bitcoin.node_monitor import BitcoinNodeMonitor
from gajahmada_ai.bitcoin.rpc_client import BitcoinRPCClient
from gajahmada_ai.security.logging import sanitize_text


def _make_rpc_transport(handler: Callable[[str, list, httpx.Request], httpx.Response]) -> httpx.MockTransport:
    def _dispatch(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        return handler(body["method"], body.get("params", []), request)

    return httpx.MockTransport(_dispatch)


def _regtest_healthy_handler(
    *,
    chain: str = "regtest",
    blocks: int = 120,
    headers: int = 120,
    ibd: bool = False,
    pruned: bool = False,
    wallet_loaded: bool = True,
):
    def _handle(method: str, params: list, req: httpx.Request) -> httpx.Response:
        if method == "getblockchaininfo":
            return httpx.Response(
                200,
                json={
                    "result": {
                        "chain": chain,
                        "blocks": blocks,
                        "headers": headers,
                        "verificationprogress": 1.0 if not ibd else 0.42,
                        "initialblockdownload": ibd,
                        "pruned": pruned,
                    },
                    "error": None,
                    "id": "gm-1",
                },
            )
        if method == "getnetworkinfo":
            return httpx.Response(
                200,
                json={
                    "result": {
                        "version": 270000,
                        "subversion": "/Satoshi:27.0.0/",
                        "connections": 4,
                    },
                    "error": None,
                    "id": "gm-2",
                },
            )
        if method == "getwalletinfo":
            if not wallet_loaded:
                return httpx.Response(
                    500,
                    json={"result": None, "error": {"code": -18, "message": "No wallet is loaded."}, "id": "gm-3"},
                )
            return httpx.Response(
                200,
                json={"result": {"walletname": "gm_regtest", "balance": 12.5}, "error": None, "id": "gm-3"},
            )
        return httpx.Response(404, json={"result": None, "error": {"code": -32601, "message": "Method not found"}})

    return _handle


def test_disabled_by_default_and_fail_closed():
    cfg = BitcoinConfig()
    assert cfg.enabled is False
    assert cfg.network == BitcoinNetwork.REGTEST
    assert cfg.allow_mainnet_financial is False

    rpc = BitcoinRPCClient(cfg)
    with pytest.raises(BitcoinDisabledError):
        rpc.get_blockchain_info()

    mon = BitcoinNodeMonitor(cfg, rpc_client=rpc)
    health = mon.check_health()
    assert health.enabled is False
    assert health.connected is False
    assert health.status == "NOT_CONFIGURED"

    st = mon.get_subsystem_status()
    assert st.bitcoin_connector_active is False
    assert st.bitcoin_rpc_connected is False
    assert st.health_status == "NOT_CONFIGURED"


def test_rpc_cookie_and_rpcauth_headers(tmp_path):
    cookie_token = "deadbeef" + "0123456789abcdef"
    cookie_val = "__cookie__" + ":" + cookie_token
    cookie = tmp_path / ".cookie"
    cookie.write_text(cookie_val, encoding="utf-8")

    seen_auth = []

    def _handler(method: str, params: list, req: httpx.Request) -> httpx.Response:
        seen_auth.append(req.headers.get("authorization", ""))
        return _regtest_healthy_handler()(method, params, req)

    cfg_cookie = BitcoinConfig(enabled=True, network=BitcoinNetwork.REGTEST, rpc_cookie_file=str(cookie))
    rpc_cookie = BitcoinRPCClient(cfg_cookie, transport=_make_rpc_transport(_handler))
    info = rpc_cookie.get_blockchain_info()
    assert info["chain"] == "regtest"
    expected_cookie_hdr = "Basic " + base64.b64encode(cookie_val.encode("utf-8")).decode()
    assert seen_auth[-1] == expected_cookie_hdr

    # Safe dict must NEVER contain cookie or password
    safe = json.dumps(cfg_cookie.safe_dict())
    assert cookie_token not in safe
    assert str(cookie) not in safe

    # rpcauth mode
    cfg_user = BitcoinConfig(enabled=True, rpc_user="gm_rpc", rpc_password="super_secret_rpc_password_99")
    rpc_user = BitcoinRPCClient(cfg_user, transport=_make_rpc_transport(_handler))
    rpc_user.get_blockchain_info()
    expected_user_hdr = "Basic " + base64.b64encode(b"gm_rpc:super_secret_rpc_password_99").decode()
    assert seen_auth[-1] == expected_user_hdr
    assert "super_secret_rpc_password_99" not in json.dumps(cfg_user.safe_dict())


def test_rpc_auth_timeout_connection_and_invalid_response_errors():
    cfg = BitcoinConfig(enabled=True, rpc_user="u", rpc_password="p")

    # 401 auth failure
    rpc_401 = BitcoinRPCClient(
        cfg,
        transport=httpx.MockTransport(lambda req: httpx.Response(401, text="Unauthorized")),
    )
    with pytest.raises(BitcoinRPCAuthError):
        rpc_401.get_blockchain_info()

    # Timeout
    def _raise_timeout(req: httpx.Request):
        raise httpx.ReadTimeout("timed out")

    rpc_to = BitcoinRPCClient(cfg, transport=httpx.MockTransport(_raise_timeout))
    with pytest.raises(BitcoinRPCTimeoutError):
        rpc_to.get_blockchain_info()

    # Unavailable node
    def _raise_conn(req: httpx.Request):
        raise httpx.ConnectError("connection refused")

    rpc_conn = BitcoinRPCClient(cfg, transport=httpx.MockTransport(_raise_conn))
    with pytest.raises(BitcoinRPCConnectionError):
        rpc_conn.get_blockchain_info()

    # Invalid non-JSON response
    rpc_bad = BitcoinRPCClient(
        cfg,
        transport=httpx.MockTransport(lambda req: httpx.Response(200, text="<html>not json</html>")),
    )
    with pytest.raises(BitcoinRPCResponseError):
        rpc_bad.get_blockchain_info()

    # Remote RPC blocked by default
    cfg_remote = BitcoinConfig(enabled=True, rpc_url="http://10.0.0.50:18443", allow_remote_rpc=False)
    rpc_remote = BitcoinRPCClient(cfg_remote, transport=_make_rpc_transport(_regtest_healthy_handler()))
    with pytest.raises(BitcoinRPCConnectionError):
        rpc_remote.get_blockchain_info()


def test_node_monitor_network_mismatch_sync_pruned_and_wallet_disabled():
    # Network mismatch: configured regtest, node reports main
    cfg = BitcoinConfig(enabled=True, network=BitcoinNetwork.REGTEST, wallet_enabled=True)
    rpc_mismatch = BitcoinRPCClient(
        cfg,
        transport=_make_rpc_transport(_regtest_healthy_handler(chain="main", pruned=True, wallet_loaded=False)),
    )
    mon = BitcoinNodeMonitor(cfg, rpc_client=rpc_mismatch)
    health = mon.check_health()
    assert health.connected is True
    assert health.network_matches is False
    assert health.status == "DEGRADED"
    assert health.node_mode == "pruned"
    assert health.wallet_available is False
    assert "mismatch" in (health.error or "").lower()

    with pytest.raises(BitcoinNetworkMismatchError):
        mon.check_health(strict_network=True)

    # Sync / IBD state
    rpc_ibd = BitcoinRPCClient(
        cfg,
        transport=_make_rpc_transport(_regtest_healthy_handler(chain="regtest", blocks=50, headers=120, ibd=True)),
    )
    mon_ibd = BitcoinNodeMonitor(cfg, rpc_client=rpc_ibd)
    h_ibd = mon_ibd.check_health()
    assert h_ibd.connected is True
    assert h_ibd.synced is False
    assert h_ibd.initial_block_download is True
    assert h_ibd.status == "DEGRADED"


def test_mainnet_financial_guard_blocks_until_explicit_readiness():
    cfg_main = BitcoinConfig(enabled=True, network=BitcoinNetwork.MAINNET, allow_mainnet_financial=False)
    rpc_main = BitcoinRPCClient(
        cfg_main,
        transport=_make_rpc_transport(_regtest_healthy_handler(chain="main", blocks=850000, headers=850000, ibd=False)),
    )
    mon = BitcoinNodeMonitor(cfg_main, rpc_client=rpc_main)
    h = mon.check_health()
    assert h.status == "HEALTHY"
    assert h.mainnet_financial_ready is False
    with pytest.raises(BitcoinMainnetGuardError):
        mon.assert_financial_operation_allowed()

    # Explicitly enabled + synced mainnet -> ready
    cfg_main_ok = BitcoinConfig(enabled=True, network=BitcoinNetwork.MAINNET, allow_mainnet_financial=True)
    mon_ok = BitcoinNodeMonitor(
        cfg_main_ok,
        rpc_client=BitcoinRPCClient(
            cfg_main_ok,
            transport=_make_rpc_transport(
                _regtest_healthy_handler(chain="main", blocks=850000, headers=850000, ibd=False)
            ),
        ),
    )
    h_ok = mon_ok.assert_financial_operation_allowed()
    assert h_ok.mainnet_financial_ready is True


def test_log_redaction_scrubs_bitcoin_secrets():
    fake_cookie = "__cookie__" + ":" + "0123456789abcdef" * 2
    fake_xprv = (
        "xp" + "rv"
        + "9s21ZrQH143K3QTDL4LXw2F7HEK3wJUD2nW2nRk4stbPy6cq3jPPqjiChkVvvNKmPGJxWUtg6LnF5kejMRNNU3TGtRBeJgk33yuGBxrMPHi"
    )
    sample = (
        "GAJAHMADA_BITCOIN_RPC_PASSWORD=myTopSecretRpcPass123 "
        f"cookie={fake_cookie} "
        f"key={fake_xprv}"
    )
    redacted = sanitize_text(sample)
    assert "myTopSecretRpcPass123" not in redacted
    assert ("0123456789abcdef" * 2) not in redacted
    assert fake_xprv not in redacted


def test_bitcoin_api_endpoints_disabled_and_enabled(monkeypatch):
    server.ensure_initialized()
    client = TestClient(server.app)

    # Disabled default
    monkeypatch.setattr(server, "bitcoin_monitor", BitcoinNodeMonitor(BitcoinConfig(enabled=False)))
    r_st = client.get("/api/v2/bitcoin/status")
    assert r_st.status_code == 200
    d_st = r_st.json()
    assert d_st["bitcoin_connector_active"] is False
    assert d_st["health_status"] == "NOT_CONFIGURED"

    r_net = client.get("/api/v2/bitcoin/network")
    assert r_net.status_code == 200
    assert r_net.json()["connected"] is False

    r_hl = client.get("/api/v2/bitcoin/node/health")
    assert r_hl.status_code == 200
    assert r_hl.json()["status"] == "NOT_CONFIGURED"

    # Enabled mocked Regtest node
    cfg = BitcoinConfig(
        enabled=True,
        network=BitcoinNetwork.REGTEST,
        rpc_user="gm_rpc",
        rpc_password="secret_never_leak_999",
        wallet_enabled=True,
    )
    mon = BitcoinNodeMonitor(
        cfg,
        rpc_client=BitcoinRPCClient(cfg, transport=_make_rpc_transport(_regtest_healthy_handler())),
    )
    monkeypatch.setattr(server, "bitcoin_monitor", mon)

    r_st2 = client.get("/api/v2/bitcoin/status")
    assert r_st2.status_code == 200
    body_text = r_st2.text
    assert "secret_never_leak_999" not in body_text
    assert "gm_rpc" not in body_text
    d2 = r_st2.json()
    assert d2["bitcoin_connector_active"] is True
    assert d2["bitcoin_rpc_connected"] is True
    assert d2["bitcoin_node_synced"] is True
    assert d2["bitcoin_wallet_available"] is True
    assert d2["health_status"] == "HEALTHY"

    r_hl2 = client.get("/api/v2/bitcoin/node/health")
    assert r_hl2.status_code == 200
    h2 = r_hl2.json()
    assert h2["block_height"] == 120
    assert h2["core_version"] == 270000
    assert h2["node_mode"] == "full"
    assert h2["wallet_name"] == "gm_regtest"
