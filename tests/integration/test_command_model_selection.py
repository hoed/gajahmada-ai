"""End-to-end tests for real Command Interface model selection (Home, Dashboard, /chat, and /ai/models)."""
from __future__ import annotations

import os
import pytest
from fastapi.testclient import TestClient

from gajahmada_ai.api import server


@pytest.fixture(scope="module")
def client():
    server.ensure_initialized()
    return TestClient(server.app)


def test_get_ai_models_lists_selectable_models(client):
    res = client.get("/ai/models")
    assert res.status_code == 200
    data = res.json()
    assert data["default_model"] == "auto"
    ids = {m["id"]: m for m in data["models"]}
    assert "auto" in ids and ids["auto"]["available"] is True
    assert "symbolic-rules" in ids and ids["symbolic-rules"]["available"] is True
    assert "bumblecore-gateway" in ids


def test_chat_with_symbolic_rules_disables_neural_step(client):
    res = client.post(
        "/ai/chat",
        json={"prompt": "Berapa 12 * 7?", "model": "symbolic-rules"},
    )
    assert res.status_code == 200
    data = res.json()
    assert "84" in data["response"]
    assert data["selected_model"] == "symbolic-rules"
    assert data["model_available"] is True
    assert data["model_warning"] is None
    assert data["capabilities_used"]["neural_used_in_this_call"] is False


def test_chat_with_local_gnnm_checkpoint_activates_and_routes(client):
    models_res = client.get("/ai/models").json()
    tiny = next((m for m in models_res["models"] if m["id"] == "gnnm-01-tiny"), None)
    if tiny is None or not tiny["available"]:
        pytest.skip("gnnm-01-tiny checkpoint or PyTorch not available in this environment")

    res = client.post(
        "/ai/chat",
        json={"prompt": "Halo GajahMada", "model": "gnnm-01-tiny"},
    )
    assert res.status_code == 200
    data = res.json()
    assert data["selected_model"] == "gnnm-01-tiny"
    assert data["model_available"] is True
    assert data["capabilities_used"]["selected_model"] == "gnnm-01-tiny"


def test_chat_with_unknown_model_falls_back_honestly(client):
    res = client.post(
        "/ai/chat",
        json={"prompt": "Siapa Mahapatih Gajah Mada?", "model": "nonexistent-model-xyz"},
    )
    assert res.status_code == 200
    data = res.json()
    assert "Gajah Mada" in data["response"]
    assert data["selected_model"] == "auto"
    assert data["model_available"] is False
    assert data["model_warning"]


def test_home_dashboard_and_chat_ui_expose_model_selector(client):
    for route in ("/", "/dashboard"):
        html = client.get(route).text
        assert 'id="command-model-select"' in html
        assert 'id="modal-command-model-select"' in html

    app_js = client.get("/app.js").text
    assert "/ai/models" in app_js
    assert "selectedModelId" in app_js

    plt_js = client.get("/ui/platform.js").text
    assert "/ai/models" in plt_js
    assert "plt-chat-model" in plt_js
