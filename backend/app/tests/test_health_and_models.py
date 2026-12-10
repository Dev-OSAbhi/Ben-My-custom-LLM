"""Tests for health, metrics, model registry persistence, and single-GPU LRU management."""

import pytest

from backend.app.model_manager.registry import ModelRegistry


@pytest.mark.asyncio
async def test_health_ready_live_and_metrics(client):
    r_root = await client.get("/")
    assert r_root.status_code == 200
    assert r_root.json()["name"] == "LLM Studio API"

    r_live = await client.get("/api/live")
    assert r_live.status_code == 200
    assert r_live.json()["alive"] is True

    r_ready = await client.get("/api/ready")
    assert r_ready.status_code == 200
    assert r_ready.json()["ready"] is True

    r_health = await client.get("/api/health")
    assert r_health.status_code == 200
    body = r_health.json()
    assert body["checks"]["database"]["status"] == "healthy"
    assert body["version"] == "1.0.0"

    r_metrics = await client.get("/api/metrics")
    assert r_metrics.status_code == 200
    assert "system" in r_metrics.json()
    assert "models" in r_metrics.json()


@pytest.mark.asyncio
async def test_model_list_detail_unknown_and_lru_eviction(client, test_env):
    r_list = await client.get("/api/models")
    assert r_list.status_code == 200
    data = r_list.json()
    assert data["total"] == 2
    ids = {m["model_id"] for m in data["models"]}
    assert ids == {"gpt-base", "gpt-instruct"}

    # Verify registry persisted to disk and reloads cleanly
    reloaded = ModelRegistry(test_env["registry_path"])
    assert len(reloaded.list_models()) == 2

    # Unknown model -> 404
    r_missing = await client.get("/api/models/nonexistent")
    assert r_missing.status_code == 404

    # Load gpt-base
    r_load_1 = await client.post("/api/models/gpt-base/load")
    assert r_load_1.status_code == 200
    assert (await client.get("/api/models/gpt-base/status")).json()["loaded"] is True

    # Load gpt-instruct: single-GPU LRU (max_loaded_models=1) must evict gpt-base
    r_load_2 = await client.post("/api/models/gpt-instruct/load")
    assert r_load_2.status_code == 200
    assert (await client.get("/api/models/gpt-instruct/status")).json()["loaded"] is True
    assert (await client.get("/api/models/gpt-base/status")).json()["loaded"] is False

    # Detail includes runtime fields
    r_detail = await client.get("/api/models/gpt-instruct")
    assert r_detail.status_code == 200
    assert r_detail.json()["loaded"] is True
    assert r_detail.json()["parameter_count"] > 0

    # Unload
    r_unload = await client.post("/api/models/gpt-instruct/unload")
    assert r_unload.status_code == 200
    assert (await client.get("/api/models/gpt-instruct/status")).json()["loaded"] is False
