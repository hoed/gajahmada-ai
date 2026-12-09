"""
Comprehensive tests for U-UAAE & AWI Runtime Control System:
1. RuntimeControlStore persistence, cross-instance consistency, CAS concurrency, fail-safe on DB error.
2. Admin API RBAC (unauthorized/inference keys blocked, admin authorized, audit log populated, no secret leakage).
3. AWI OFF blocks every entry point (/ai/chat, AWIOrchestrator + cache, AIModelEngine crawler, /api/v2/awi/*, /knowledge/crawl, scheduler).
4. U-UAAE OFF bypasses arbitration safely (ARBITRATION_BYPASSED, NOT_ARBITRATED, safety abstention still enforced).
5. Full 2x2 integration matrix across (U-UAAE ON/OFF) x (AWI ON/OFF).
6. Command Interface HTML/JS control panel presence.
"""
import os

from fastapi.testclient import TestClient

from gajahmada_ai.agents.scheduler import AutonomousTaskScheduler
from gajahmada_ai.awi.orchestrator import AWIOrchestrator
from gajahmada_ai.core.engine import AIModelEngine
from gajahmada_ai.developer.storage import DeveloperStorage
from gajahmada_ai.enrollment.storage import GUNEPersistentStore
from gajahmada_ai.runtime_controls.store import (
    AWI_KEY,
    UUAAE_KEY,
    RuntimeControlError,
    RuntimeControlStore,
)


def _make_store(db_path: str) -> RuntimeControlStore:
    gune = GUNEPersistentStore(db_path=db_path, require_durable=False)
    dev_st = DeveloperStorage(shared_store=gune)
    return RuntimeControlStore(dev_st)


def test_store_persistence_cross_instance_and_concurrent_cas(tmp_path):
    db_file = str(tmp_path / "rc_shared.db")
    store_a = _make_store(db_file)
    assert store_a.is_enabled(UUAAE_KEY) is True
    assert store_a.is_enabled(AWI_KEY) is True

    # Toggle OFF on instance A
    res = store_a.set_enabled(
        AWI_KEY,
        False,
        actor_id="admin:11223344",
        request_id="req-1",
        client_ip="127.0.0.1",
        reason="disable web crawl test",
        expected_version=1,
    )
    assert res["changed"] is True
    assert res["version"] == 2

    # Separate instance B reading the same DB immediately sees OFF (no stale cache)
    store_b = _make_store(db_file)
    st_b = store_b.get_state(AWI_KEY)
    assert st_b.enabled is False
    assert st_b.status == "DISABLED"
    assert st_b.version == 2
    # Alias lookup compatibility
    assert store_b.is_enabled("uuuae_enabled") is True

    # Stale expected_version triggers atomic 409 conflict
    try:
        store_b.set_enabled(
            AWI_KEY,
            True,
            actor_id="admin:11223344",
            request_id="req-2",
            expected_version=1,
        )
        assert False, "Expected VERSION_CONFLICT"
    except RuntimeControlError as exc:
        assert exc.status_code == 409
        assert exc.code == "VERSION_CONFLICT"


def test_store_fail_safe_when_database_unavailable(tmp_path):
    store = _make_store(str(tmp_path / "rc_fail.db"))

    class _BrokenStorage:
        backend_type = "broken"

        def read_conn(self):
            raise RuntimeError("db down")

        def transaction(self):
            raise RuntimeError("db down")

    store._storage = _BrokenStorage()
    st_u = store.get_state(UUAAE_KEY)
    st_a = store.get_state(AWI_KEY)
    # Fail-safe policy: U-UAAE stays enforced (True), AWI stops external calls (False), status=ERROR
    assert st_u.enabled is True
    assert st_u.status == "ERROR"
    assert st_a.enabled is False
    assert st_a.status == "ERROR"
    assert store.ping()["ok"] is False


def test_awi_off_blocks_all_entry_points_and_cache(tmp_path, monkeypatch):
    import gajahmada_ai.core.engine as engine_mod

    flag = {"awi": True}
    orch = AWIOrchestrator(enabled_gate=lambda: flag["awi"])
    # Pre-populate cache while ON
    orch.temp_store.put(
        "siapa presiden indonesia",
        {
            "accepted_sources": [{"title": "Cached", "canonical_url": "https://example.com", "domain": "example.com", "source_type": "News", "excerpt": "Cached text"}],
            "evidence_status": "SINGLE_SOURCE_CLAIM",
        },
    )

    flag["awi"] = False
    res_off = orch.answer_query("siapa presiden indonesia")
    assert res_off["intelligence_mode"] == "AWI_DISABLED"
    assert res_off["search_performed"] is False
    assert res_off["sources"] == []
    assert res_off["retrieval_metadata"]["awi_enabled"] is False

    # Engine direct crawler must also be blocked when AWI is OFF
    crawled_calls = []
    monkeypatch.setattr(engine_mod, "crawl_internet_knowledge", lambda q: crawled_calls.append(q) or {"title": "X", "extract": "Y"})
    eng = AIModelEngine(awi_enabled_gate=lambda: False)
    out = eng.generate("Siapa atlet bulu tangkis Planet Mars tahun ini?")
    assert crawled_calls == []
    assert "belum menemukan" in out.lower() or "belum ada data" in out.lower()

    # Scheduler tool must return [] when AWI is OFF
    class _DummySched:
        awi_orchestrator = orch

    assert AutonomousTaskScheduler._run_awi_web_search_tool(_DummySched(), {"query": "jakarta"}) == []


def test_admin_api_security_audit_and_full_matrix(monkeypatch):
    monkeypatch.setenv("GAJAHMADA_AWI_OFFLINE", "1")
    from gajahmada_ai.api import server

    server.ensure_initialized()
    client = TestClient(server.app)
    admin_key = server.get_runtime_context()["auth"].admin_api_key

    # 1. Unauthorized and non-admin credentials are rejected (never leak admin secret)
    r_noauth = client.get("/api/admin/runtime-controls")
    assert r_noauth.status_code in (401, 403)
    assert admin_key not in r_noauth.text

    r_bad_patch = client.patch("/api/admin/runtime-controls/awi", json={"enabled": False})
    assert r_bad_patch.status_code in (401, 403)
    assert admin_key not in r_bad_patch.text

    # Developer API inference key must NOT grant admin runtime control access
    r_inf_key = client.patch(
        "/api/admin/runtime-controls/uuaae",
        json={"enabled": False},
        headers={"X-API-Key": "gm_live_fake_inference_key_123456"},
    )
    assert r_inf_key.status_code in (401, 403)

    headers = {"X-API-Key": admin_key}

    # Ensure both start ON cleanly
    assert client.patch("/api/admin/runtime-controls/uuaae", json={"enabled": True, "reason": "matrix init"}, headers=headers).status_code == 200
    assert client.patch("/api/admin/runtime-controls/awi", json={"enabled": True, "reason": "matrix init"}, headers=headers).status_code == 200

    try:
        # 2. Health and Snapshot checks
        snap = client.get("/api/admin/runtime-controls", headers=headers)
        assert snap.status_code == 200
        s_json = snap.json()
        assert s_json["uuaae"]["status"] == "ENABLED"
        assert s_json["awi"]["status"] == "ENABLED"
        assert "request_id" in s_json
        assert admin_key not in snap.text

        h_res = client.get("/api/admin/runtime-controls/health", headers=headers)
        assert h_res.status_code == 200
        assert h_res.json()["components"]["uuaae"]["enabled"] is True

        # 3. 2x2 Matrix Integration Tests on /ai/chat
        # (1) U-UAAE=ON, AWI=ON
        r11 = client.post("/ai/chat", json={"prompt": "Apa ibu kota Jepang?"}).json()
        assert "Tokyo" in r11["response"]
        assert r11["arbitration"]["decision"] in ("ACCEPT", "REVISE")
        assert r11["runtime_controls"]["uuaae_enabled"] is True
        assert r11["runtime_controls"]["awi_enabled"] is True

        # (2) U-UAAE=ON, AWI=OFF
        assert client.patch("/api/admin/runtime-controls/awi", json={"enabled": False, "reason": "test awi off"}, headers=headers).status_code == 200
        assert client.get("/ai/models").json()["awi_enabled"] is False
        assert client.post("/api/v2/awi/search", json={"query": "jakarta"}).status_code == 503
        assert client.post("/knowledge/crawl", json={"query": "jakarta"}, headers=headers).status_code == 503
        r10 = client.post("/ai/chat", json={"prompt": "Siapa Soekarno?"}).json()
        assert "Presiden pertama" in r10["response"]
        assert r10["search_performed"] is False
        assert r10["external_search_used"] is False
        assert r10["runtime_controls"]["awi_enabled"] is False
        assert r10["runtime_controls"]["uuaae_enabled"] is True
        assert r10["arbitration"]["decision"] in ("ACCEPT", "REVISE")

        # (3) U-UAAE=OFF, AWI=ON (independent toggle + /uuuae alias)
        assert client.patch("/api/admin/runtime-controls/uuuae", json={"enabled": False, "reason": "test uuaae off"}, headers=headers).status_code == 200
        assert client.patch("/api/admin/runtime-controls/awi", json={"enabled": True, "reason": "test uuaae off awi on"}, headers=headers).status_code == 200
        assert client.get("/ai/models").json()["uuaae_enabled"] is False
        r01 = client.post("/ai/chat", json={"prompt": "Apa ibu kota Jepang?"}).json()
        assert "Tokyo" in r01["response"]
        assert r01["arbitration"]["decision"] == "ARBITRATION_BYPASSED"
        assert r01["arbitration"]["authorized"] is False
        assert r01["verification_status"] == "NOT_ARBITRATED"
        assert r01["evidence_status"] == "NOT_ARBITRATED"
        assert r01["runtime_controls"]["arbitration_bypassed"] is True

        # Direct /api/v2/arbitration/arbitrate also respects U-UAAE OFF
        r_dir = client.post(
            "/api/v2/arbitration/arbitrate",
            json={"query": "Apa ibu kota Jepang?", "candidates": [{"model_id": "m1", "answer_text": "Tokyo"}]},
        ).json()
        assert r_dir["decision"] == "ARBITRATION_BYPASSED"

        # (4) U-UAAE=OFF, AWI=OFF
        assert client.patch("/api/admin/runtime-controls/awi", json={"enabled": False, "reason": "both off"}, headers=headers).status_code == 200
        r00 = client.post("/ai/chat", json={"prompt": "Apa ibu kota Jepang?"}).json()
        assert "Tokyo" in r00["response"]
        assert r00["arbitration"]["decision"] == "ARBITRATION_BYPASSED"
        assert r00["search_performed"] is False
        assert r00["external_search_used"] is False
        assert r00["runtime_controls"] == {
            "uuaae_enabled": False,
            "uuuae_enabled": False,
            "awi_enabled": False,
            "arbitration_bypassed": True,
        }

        # Empty / unanswerable still abstains safely even with U-UAAE OFF
        r_ab = client.post("/ai/chat", json={"prompt": "Siapa pemenang Piala Dunia 2050?"}).json()
        assert r_ab["arbitration"]["abstained"] is True

        # Audit entries recorded without raw credentials
        aud = client.get("/api/admin/runtime-controls/audit", headers=headers)
        assert aud.status_code == 200
        entries = aud.json()["entries"]
        assert len(entries) >= 4
        assert admin_key not in aud.text
    finally:
        client.patch("/api/admin/runtime-controls/uuaae", json={"enabled": True, "reason": "restore default"}, headers=headers)
        client.patch("/api/admin/runtime-controls/awi", json={"enabled": True, "reason": "restore default"}, headers=headers)


def test_command_interface_contains_ai_processing_control_panel():
    html_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "interface", "html", "index.html")
    with open(html_path, "r", encoding="utf-8") as fh:
        html = fh.read()
    assert "AI PROCESSING CONTROL" in html
    assert "Unified Answer Arbitration Engine" in html
    assert "Automatic Web Intelligence" in html
    assert "btn-rc-uuaae-on" in html and "btn-rc-uuaae-off" in html
    assert "btn-rc-awi-on" in html and "btn-rc-awi-off" in html
    assert "modal-rc-confirm" in html
