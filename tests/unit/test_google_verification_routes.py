"""Verify public Google Search Console HTML verification routes (GET & HEAD)."""
from fastapi.testclient import TestClient

from gajahmada_ai.api.server import app


def test_google_site_verification_public_routes():
    client = TestClient(app)
    for fname in ("google911ef45bbcb1db67.html", "google911ef45bbcb1db67-1.html"):
        for path in (f"/{fname}", f"/ui/{fname}"):
            r_get = client.get(path)
            assert r_get.status_code == 200
            assert "text/html" in r_get.headers.get("content-type", "")
            assert r_get.text.strip() == f"google-site-verification: {fname}"

            r_head = client.head(path)
            assert r_head.status_code == 200
