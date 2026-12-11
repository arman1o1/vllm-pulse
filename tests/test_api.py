"""API, live-scrape, playground streaming, and compatibility tests for vLLM Pulse."""

from __future__ import annotations

import asyncio
import json
from collections.abc import MutableMapping
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from vllm_pulse.models import MonitorConfig
from vllm_pulse.server import create_app


def _make_client(**kwargs: object) -> TestClient:
    app = create_app(
        enable_poller=False,
        simulator_seed=42,
        playground_token_delay=0.0,
        playground_thinking_delay=0.0,
        **kwargs,  # type: ignore[arg-type]
    )
    return TestClient(app)


def test_health_and_static_index() -> None:
    with _make_client() as client:
        health = client.get("/api/health")
        assert health.status_code == 200
        body = health.json()
        assert body["status"] == "ok"
        assert body["mode"] == "simulated"
        assert body["scenario"] == "normal"

        index = client.get("/")
        assert index.status_code == 200
        assert "vLLM PULSE" in index.text


def test_config_get_and_valid_partial_update() -> None:
    with _make_client() as client:
        resp = client.get("/api/config")
        assert resp.status_code == 200
        assert resp.json()["mode"] == "simulated"

        update = client.post(
            "/api/config",
            json={
                "mode": "live",
                "vllm_url": "http://127.0.0.1:8000/",
                "scenario": "burst",
                "thresholds": {"max_queue_waiting": 20},
            },
        )
        assert update.status_code == 200
        data = update.json()
        assert data["mode"] == "live"
        assert data["vllm_url"] == "http://127.0.0.1:8000"
        assert data["scenario"] == "burst"
        assert data["thresholds"]["max_queue_waiting"] == 20
        assert data["thresholds"]["max_cache_usage"] == 90.0


def test_config_validation_rejects_invalid_inputs() -> None:
    with _make_client() as client:
        assert client.post("/api/config", json={"scenario": "invalid"}).status_code == 422
        assert client.post("/api/config", json={"mode": "unknown"}).status_code == 422
        assert client.post("/api/config", json={"vllm_url": "ftp://bad-host"}).status_code == 422
        assert (
            client.post("/api/config", json={"thresholds": {"max_queue_waiting": -5}}).status_code
            == 422
        )
        assert client.post("/api/config", json={"unexpected_key": 123}).status_code == 422


def test_live_scrape_success_and_non_200_alert() -> None:
    responses = [
        httpx.Response(
            200,
            text=(
                'vllm:num_requests_running{model="qwen"} 3\n'
                "vllm:num_requests_waiting 1\n"
                "vllm:kv_cache_usage_perc 0.55\n"
                "vllm:prompt_tokens_total 1200\n"
                "vllm:generation_tokens_total 600\n"
            ),
        ),
        httpx.Response(503, text="engine restarting"),
    ]

    def handler(_request: httpx.Request) -> httpx.Response:
        return responses.pop(0)

    async_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    app = create_app(
        initial_config=MonitorConfig(mode="live", vllm_url="http://mock-vllm:8000"),
        enable_poller=False,
        http_client=async_client,
    )

    try:
        asyncio.run(app.state.monitor.poll_once())
        with TestClient(app) as client:
            history = client.get("/api/metrics/history").json()
            assert len(history) == 1
            assert history[0]["vllm:num_requests_running"] == 3
            assert history[0]["vllm:gpu_cache_usage_factor"] == 0.55
            assert client.get("/api/metrics/alerts").json() == []

        asyncio.run(app.state.monitor.poll_once())
        with TestClient(app) as client:
            alerts = client.get("/api/metrics/alerts").json()
            assert len(alerts) == 1
            assert alerts[0]["title"] == "Server Connection Error"
    finally:
        asyncio.run(async_client.aclose())


def test_playground_simulated_stream_and_validation() -> None:
    with _make_client() as client:
        assert client.post("/api/playground", json={"prompt": "   "}).status_code == 422

        resp = client.post("/api/playground", json={"prompt": "Explain PagedAttention"})
        assert resp.status_code == 200
        chunks = [json.loads(line) for line in resp.text.splitlines() if line.strip()]
        assert chunks[-1] == {"done": True}
        text = "".join(c.get("text", "") for c in chunks if c.get("stage") == "generation")
        assert "Explain PagedAttention" in text
        assert "GPU KV Cache usage is at" in text


def test_playground_live_stream_and_upstream_error() -> None:
    sse_body = (
        'data: {"choices":[{"delta":{"content":"Hello"},"logprobs":null}]}\n\n'
        'data: {"choices":[{"delta":{"content":" world"},"logprobs":{"content":[]}}]}\n\n'
        "data: [DONE]\n\n"
    )
    call_count = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        assert request.url.path == "/v1/chat/completions"
        if call_count == 1:
            return httpx.Response(200, content=sse_body.encode("utf-8"))
        return httpx.Response(500, text="backend OOM")

    async_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    app = create_app(
        initial_config=MonitorConfig(mode="live", vllm_url="http://mock-vllm:8000"),
        enable_poller=False,
        http_client=async_client,
    )

    try:
        with TestClient(app) as client:
            ok = client.post("/api/playground", json={"prompt": "Hi", "model": "qwen"})
            assert ok.status_code == 200
            chunks = [json.loads(line) for line in ok.text.splitlines() if line.strip()]
            assert "".join(c.get("text", "") for c in chunks) == "Hello world"
            assert chunks[-1] == {"done": True}

            err = client.post("/api/playground", json={"prompt": "Hi"})
            assert err.status_code == 200
            err_chunks = [json.loads(line) for line in err.text.splitlines() if line.strip()]
            assert "error" in err_chunks[0]
            assert "500" in err_chunks[0]["error"]
    finally:
        asyncio.run(async_client.aclose())


def test_root_app_shim_exports(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    import app as root_app

    assert callable(root_app.parse_prometheus_metrics)
    assert callable(root_app.create_app)
    assert root_app.VLLMSimulator is not None


def test_metrics_sse_stream_emits_valid_event() -> None:
    # Drive ASGI directly so Python 3.10 (Starlette 1.7.x TestClient) does not buffer infinitely.
    async def _run() -> None:
        app = create_app(enable_poller=False, simulator_seed=42, poll_interval=0.05)
        try:
            await app.state.monitor.poll_once()
            disconnected = asyncio.Event()
            status_code: int | None = None
            headers: dict[str, str] = {}
            chunks: list[str] = []

            scope: dict[str, Any] = {
                "type": "http",
                "asgi": {"version": "3.0"},
                "http_version": "1.1",
                "method": "GET",
                "scheme": "http",
                "path": "/api/metrics/stream",
                "raw_path": b"/api/metrics/stream",
                "query_string": b"",
                "headers": [],
                "server": ("testserver", 80),
                "client": ("127.0.0.1", 12345),
            }

            async def receive() -> dict[str, Any]:
                await disconnected.wait()
                return {"type": "http.disconnect"}

            async def send(message: MutableMapping[str, Any]) -> None:
                nonlocal status_code, headers
                if message["type"] == "http.response.start":
                    status_code = int(message["status"])
                    headers = {
                        k.decode().lower(): v.decode() for k, v in message.get("headers", [])
                    }
                elif message["type"] == "http.response.body":
                    body = message.get("body", b"")
                    if body:
                        chunks.append(body.decode("utf-8"))
                        if "data: " in chunks[-1]:
                            disconnected.set()

            await asyncio.wait_for(app(scope, receive, send), timeout=5.0)
            assert status_code == 200
            assert "text/event-stream" in headers["content-type"]
            data_lines = [
                line[6:] for line in "".join(chunks).splitlines() if line.startswith("data: ")
            ]
            assert data_lines
            payload = json.loads(data_lines[0])
            assert "metrics" in payload
            assert "alerts" in payload
            assert payload["config"]["mode"] == "simulated"
        finally:
            await app.state.monitor.close()

    asyncio.run(_run())
