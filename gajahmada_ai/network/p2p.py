import asyncio
from typing import Any, Dict, List, Optional, Set
import httpx

from gajahmada_ai.security.ssrf import validate_peer_url

_DEFAULT_TIMEOUT = httpx.Timeout(5.0)
_MAX_PEERS = 64
_MAX_SYNC_RESPONSE_BYTES = 65536
_MAX_DISCOVERED_PEERS_PER_SYNC = 32


class P2PNetwork:
    """
    Asynchronous P2P Network Manager with strict SSRF & redirect protection.
    Prevents registration or outbound calls to cloud metadata, restricted ports,
    or HTTP redirect targets.
    """

    def __init__(self, host: str, port: int, allow_local: bool = True):
        self.host = host
        self.port = int(port)
        self.allow_local = allow_local
        self.node_url = f"http://{host}:{self.port}"
        self._self_urls = {
            f"http://{host}:{self.port}",
            f"http://0.0.0.0:{self.port}",
            f"http://127.0.0.1:{self.port}",
            f"http://localhost:{self.port}",
        }
        self.peers: Set[str] = set()

    def add_peer(self, peer_url: str, allow_local: Optional[bool] = None) -> bool:
        use_local = self.allow_local if allow_local is None else allow_local
        ok, clean_or_reason = validate_peer_url(peer_url, allow_local=use_local)
        if not ok:
            return False
        if clean_or_reason in self._self_urls or len(self.peers) >= _MAX_PEERS:
            return False
        self.peers.add(clean_or_reason)
        return True

    def validate_and_add_peer(self, peer_url: str, allow_local: Optional[bool] = None) -> str:
        use_local = self.allow_local if allow_local is None else allow_local
        ok, clean_or_reason = validate_peer_url(peer_url, allow_local=use_local)
        if not ok:
            raise ValueError(clean_or_reason)
        if clean_or_reason in self._self_urls:
            raise ValueError("Cannot register self URL as external peer")
        if len(self.peers) >= _MAX_PEERS:
            raise ValueError("Maximum peer table capacity reached")
        self.peers.add(clean_or_reason)
        return clean_or_reason

    def remove_peer(self, peer_url: str):
        self.peers.discard(peer_url.strip().rstrip("/"))

    def _safe_outbound_peers(self) -> List[str]:
        """Re-validate peers right before outbound I/O to prevent DNS-rebinding TOCTOU."""
        safe: List[str] = []
        for peer in list(self.peers):
            ok, clean = validate_peer_url(
                peer,
                allow_local=self.allow_local,
                resolve_dns=not self.allow_local,
            )
            if ok:
                safe.append(clean)
        return safe

    async def broadcast(self, endpoint: str, data: Dict[str, Any], headers: Optional[Dict[str, str]] = None):
        """Broadcast signed payload to validated peers with redirects disabled."""
        if not endpoint.startswith("/"):
            raise ValueError("Broadcast endpoint path must start with '/'")
        safe_peers = self._safe_outbound_peers()
        if not safe_peers:
            return []
        async with httpx.AsyncClient(timeout=_DEFAULT_TIMEOUT, follow_redirects=False) as client:
            tasks = [
                client.post(f"{peer}{endpoint}", json=data, headers=headers)
                for peer in safe_peers
            ]
            return await asyncio.gather(*tasks, return_exceptions=True)

    async def sync_peers(self, bootstrap_peers: List[str], headers: Optional[Dict[str, str]] = None):
        """Discover additional peers from bootstrap nodes with redirects disabled and bounded payload."""
        for bp in bootstrap_peers[:_MAX_DISCOVERED_PEERS_PER_SYNC]:
            self.add_peer(bp)

        safe_peers = self._safe_outbound_peers()
        async with httpx.AsyncClient(timeout=_DEFAULT_TIMEOUT, follow_redirects=False) as client:
            for peer in safe_peers:
                try:
                    res = await client.get(f"{peer}/node/peers", headers=headers)
                    if res.status_code == 200 and len(res.content) <= _MAX_SYNC_RESPONSE_BYTES:
                        body = res.json()
                        raw_list = body.get("peers", []) if isinstance(body, dict) else []
                        if isinstance(raw_list, list):
                            for np_url in raw_list[:_MAX_DISCOVERED_PEERS_PER_SYNC]:
                                if isinstance(np_url, str):
                                    self.add_peer(np_url)
                except Exception:
                    pass
