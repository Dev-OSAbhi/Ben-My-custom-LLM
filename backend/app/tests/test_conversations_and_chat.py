"""Tests for conversation CRUD, chat routing, SSE streaming, and cancellation."""

import json

import pytest

from backend.app.services.chat_service import (
    register_generation,
    unregister_generation,
)


def _parse_sse_events(raw_text: str) -> list[dict]:
    normalized = raw_text.replace("\r\n", "\n")
    events = []
    for block in normalized.strip().split("\n\n"):
        if not block.strip():
            continue
        event_type = "message"
        data_lines = []
        for line in block.splitlines():
            if line.startswith("event:"):
                event_type = line[len("event:") :].strip()
            elif line.startswith("data:"):
                data_lines.append(line[len("data:") :].strip())
        if data_lines:
            events.append({"event": event_type, "data": json.loads("\n".join(data_lines))})
    return events


@pytest.mark.asyncio
async def test_conversation_crud_flow(client):
    r_create = await client.post(
        "/api/conversations",
        json={"title": "Binary Search Notes", "model_key": "gpt-instruct"},
    )
    assert r_create.status_code == 200
    conv = r_create.json()
    conv_id = conv["id"]
    assert conv["title"] == "Binary Search Notes"

    r_list = await client.get("/api/conversations")
    assert r_list.status_code == 200
    assert r_list.json()["total"] == 1

    r_patch = await client.patch(
        f"/api/conversations/{conv_id}",
        json={"title": "Updated Title"},
    )
    assert r_patch.status_code == 200
    assert r_patch.json()["title"] == "Updated Title"

    r_get = await client.get(f"/api/conversations/{conv_id}?include_messages=true")
    assert r_get.status_code == 200
    assert r_get.json()["messages"] == []

    r_del = await client.delete(f"/api/conversations/{conv_id}")
    assert r_del.status_code == 200

    r_after = await client.get(f"/api/conversations/{conv_id}")
    assert r_after.status_code == 404

    r_bad = await client.get("/api/conversations/not-a-uuid")
    assert r_bad.status_code == 400


@pytest.mark.asyncio
async def test_chat_routing_and_sse_streaming_persistence(client):
    # 1. Non-streaming chat routes to gpt-base and persists messages
    r_chat = await client.post(
        "/api/chat",
        json={
            "model": "gpt-base",
            "message": "Binary search is",
            "stream": False,
            "generation": {"max_new_tokens": 5, "temperature": 0.0, "top_k": 0, "top_p": 1.0},
        },
    )
    assert r_chat.status_code == 200
    chat_body = r_chat.json()
    conv_id = chat_body["conversation_id"]
    assert chat_body["model"] == "gpt-base"
    assert chat_body["prompt_tokens"] > 0

    # 2. SSE streaming on the same conversation with gpt-instruct
    r_stream = await client.post(
        "/api/chat/stream",
        json={
            "model": "gpt-instruct",
            "conversation_id": conv_id,
            "message": "Explain Python",
            "stream": True,
            "generation": {"max_new_tokens": 5, "temperature": 0.0, "top_k": 0, "top_p": 1.0},
        },
    )
    assert r_stream.status_code == 200
    events = _parse_sse_events(r_stream.text)
    event_names = [e["event"] for e in events]
    assert "token" in event_names
    assert event_names[-1] == "done"
    assert events[-1]["data"]["finish_reason"] in ("stop", "length")

    # 3. Verify all 4 messages persisted in conversation history
    r_conv = await client.get(f"/api/conversations/{conv_id}?include_messages=true")
    assert r_conv.status_code == 200
    msgs = r_conv.json()["messages"]
    assert len(msgs) == 4
    assert [m["role"] for m in msgs] == ["user", "assistant", "user", "assistant"]
    assert msgs[1]["model_key"] == "gpt-base"
    assert msgs[3]["model_key"] == "gpt-instruct"
    assert msgs[3]["status"] == "complete"


@pytest.mark.asyncio
async def test_chat_unknown_model_and_context_overflow(client):
    r_unknown = await client.post(
        "/api/chat",
        json={"model": "does-not-exist", "message": "Hello", "stream": False},
    )
    assert r_unknown.status_code == 404

    long_msg = "Binary search " * 100
    r_overflow = await client.post(
        "/api/chat",
        json={
            "model": "gpt-instruct",
            "message": long_msg,
            "stream": False,
            "generation": {"max_new_tokens": 32},
        },
    )
    assert r_overflow.status_code == 400


@pytest.mark.asyncio
async def test_cancellation_endpoints(client):
    gen_id = "test-gen-123"
    ev = register_generation(gen_id)
    assert not ev.is_set()

    r_cancel = await client.post(f"/api/generations/{gen_id}/cancel")
    assert r_cancel.status_code == 200
    assert r_cancel.json()["status"] == "cancelled"
    assert ev.is_set()
    unregister_generation(gen_id)

    # Also test /api/chat/cancel/{id} alias
    ev2 = register_generation("test-gen-456")
    r_cancel2 = await client.post("/api/chat/cancel/test-gen-456")
    assert r_cancel2.status_code == 200
    assert r_cancel2.json()["active"] is True
    assert ev2.is_set()
    unregister_generation("test-gen-456")
