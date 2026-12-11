"""FastAPI application factory, async metrics poller, SSE stream, and playground routes."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import random
import time
from collections import deque
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles

from vllm_pulse.alerts import AlertManager
from vllm_pulse.models import (
    ConfigUpdate,
    HealthResponse,
    MonitorConfig,
    PlaygroundRequest,
)
from vllm_pulse.prometheus import (
    build_error_snapshot,
    build_live_snapshot,
    parse_prometheus_metrics,
)
from vllm_pulse.simulator import VLLMSimulator

logger = logging.getLogger(__name__)

MAX_HISTORY_LENGTH = 120
STATIC_DIR = Path(__file__).resolve().parent / "static"


class MonitorState:
    """Encapsulates runtime monitor state so each FastAPI app instance is isolated."""

    def __init__(
        self,
        *,
        initial_config: MonitorConfig | None = None,
        max_history: int = MAX_HISTORY_LENGTH,
        simulator_seed: int | None = None,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.config: MonitorConfig = (
            initial_config.model_copy(deep=True) if initial_config else MonitorConfig()
        )
        self.history: deque[dict[str, Any]] = deque(maxlen=max_history)
        self.simulator = VLLMSimulator(seed=simulator_seed)
        self.alerts = AlertManager()
        self._external_http_client = http_client is not None
        self.http_client: httpx.AsyncClient = http_client or httpx.AsyncClient(
            timeout=httpx.Timeout(5.0, connect=2.0)
        )
        self._playground_rng = random.Random(simulator_seed)

    async def poll_once(self) -> dict[str, Any]:
        """Collect one metrics snapshot (simulated or live) and update history + alerts."""
        config = self.config
        if config.mode == "live":
            snapshot = await self._scrape_live(config.vllm_url)
        else:
            snapshot = self.simulator.step(config.scenario)

        self.history.append(snapshot)
        self.alerts.evaluate(snapshot, config.thresholds)
        return snapshot

    async def _scrape_live(self, vllm_url: str) -> dict[str, Any]:
        now = time.time()
        try:
            response = await self.http_client.get(f"{vllm_url}/metrics", timeout=1.5)
            if response.status_code != 200:
                msg = f"Live scrape failed with HTTP {response.status_code}"
                logger.error(msg)
                return build_error_snapshot(now, msg)
            raw_metrics = parse_prometheus_metrics(response.text)
            prev = self.history[-1] if self.history else None
            return build_live_snapshot(raw_metrics, now, prev)
        except Exception as exc:
            logger.error("Live scrape connection error: %s", exc)
            return build_error_snapshot(now, f"Failed to connect to live server: {exc}")

    async def close(self) -> None:
        if not self._external_http_client:
            await self.http_client.aclose()


def create_app(
    *,
    initial_config: MonitorConfig | None = None,
    poll_interval: float = 1.0,
    enable_poller: bool = True,
    simulator_seed: int | None = None,
    http_client: httpx.AsyncClient | None = None,
    playground_token_delay: float = 0.04,
    playground_thinking_delay: float = 0.3,
) -> FastAPI:
    """Create a configured vLLM Pulse FastAPI application instance."""
    state = MonitorState(
        initial_config=initial_config,
        simulator_seed=simulator_seed,
        http_client=http_client,
    )

    async def _poller_loop() -> None:
        while True:
            try:
                await state.poll_once()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.error("Error in metrics poller: %s", exc)
            await asyncio.sleep(poll_interval)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        poller_task: asyncio.Task[None] | None = None
        if enable_poller:
            poller_task = asyncio.create_task(_poller_loop())
        try:
            yield
        finally:
            if poller_task is not None:
                poller_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await poller_task
            await state.close()

    application = FastAPI(
        title="vLLM Pulse",
        description="Real-time Prometheus monitoring dashboard and simulator for vLLM.",
        version="0.2.0",
        lifespan=lifespan,
    )
    application.state.monitor = state

    # Spec-compliant CORS (wildcard origin must not enable allow_credentials)
    application.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )

    @application.get("/api/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        return HealthResponse(
            mode=state.config.mode,
            scenario=state.config.scenario,
            history_points=len(state.history),
            active_alerts=len(state.alerts.list_alerts()),
        )

    @application.get("/api/config", response_model=MonitorConfig)
    async def get_config() -> MonitorConfig:
        return state.config

    @application.post("/api/config", response_model=MonitorConfig)
    async def update_config(payload: ConfigUpdate) -> MonitorConfig:
        updated = state.config.model_copy(deep=True)
        if payload.mode is not None:
            updated.mode = payload.mode
        if payload.vllm_url is not None:
            updated.vllm_url = payload.vllm_url
        if payload.scenario is not None:
            updated.scenario = payload.scenario
        if payload.thresholds is not None:
            threshold_updates = payload.thresholds.model_dump(exclude_none=True)
            updated.thresholds = updated.thresholds.model_copy(update=threshold_updates)
        state.config = updated
        return state.config

    @application.get("/api/metrics/history")
    async def get_metrics_history() -> list[dict[str, Any]]:
        return list(state.history)

    @application.get("/api/metrics/alerts")
    async def get_alerts() -> list[dict[str, Any]]:
        return state.alerts.list_alerts()

    @application.get("/api/metrics/stream")
    async def metrics_stream(request: Request) -> StreamingResponse:
        async def event_generator() -> AsyncIterator[str]:
            last_sent_timestamp = 0.0
            while True:
                if await request.is_disconnected():
                    break

                snapshot: dict[str, Any] | None = None
                if state.history:
                    latest = state.history[-1]
                    if float(latest["timestamp"]) > last_sent_timestamp:
                        snapshot = latest
                        last_sent_timestamp = float(latest["timestamp"])

                if snapshot is not None:
                    payload = {
                        "metrics": snapshot,
                        "alerts": state.alerts.list_alerts(),
                        "config": {
                            "mode": state.config.mode,
                            "scenario": state.config.scenario,
                        },
                    }
                    yield f"event: message\ndata: {json.dumps(payload)}\n\n"

                await asyncio.sleep(min(0.5, max(0.05, poll_interval / 2.0)))

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    @application.post("/api/playground")
    async def playground_stream(payload: PlaygroundRequest) -> StreamingResponse:
        mode = state.config.mode
        vllm_url = state.config.vllm_url

        if mode == "live":
            vllm_payload = {
                "model": payload.model,
                "messages": [{"role": "user", "content": payload.prompt}],
                "stream": True,
                "logprobs": True,
                "top_logprobs": 2,
            }

            async def live_stream_generator() -> AsyncIterator[str]:
                try:
                    async with state.http_client.stream(
                        "POST",
                        f"{vllm_url}/v1/chat/completions",
                        json=vllm_payload,
                        headers={"Content-Type": "application/json"},
                        timeout=15.0,
                    ) as res:
                        if res.status_code != 200:
                            body = (await res.aread()).decode("utf-8", errors="replace")
                            err_msg = f"Live engine responded with HTTP {res.status_code}: {body}"
                            yield json.dumps({"error": err_msg}) + "\n"
                            return
                        async for raw_line in res.aiter_lines():
                            line = raw_line.strip()
                            if not line.startswith("data: "):
                                continue
                            data = line[6:]
                            if data == "[DONE]":
                                break
                            try:
                                data_json = json.loads(data)
                                choice = data_json["choices"][0]
                                text = choice.get("delta", {}).get("content") or ""
                                logprobs = choice.get("logprobs")
                                if text or logprobs is not None:
                                    yield (
                                        json.dumps(
                                            {
                                                "text": text,
                                                "logprobs": logprobs,
                                                "done": False,
                                                "stage": "generation",
                                            }
                                        )
                                        + "\n"
                                    )
                            except (KeyError, IndexError, TypeError, json.JSONDecodeError):
                                continue
                    yield json.dumps({"done": True}) + "\n"
                except Exception as exc:
                    yield (
                        json.dumps({"error": f"Failed to communicate with live vLLM engine: {exc}"})
                        + "\n"
                    )

            return StreamingResponse(live_stream_generator(), media_type="application/x-ndjson")

        async def simulated_stream_generator() -> AsyncIterator[str]:
            has_thinking = len(payload.prompt) > 8 and state._playground_rng.random() < 0.6
            thinking_steps = [
                "<think>\nAnalyzing request context...",
                "\nEvaluating metrics alignment...",
                "\nRetrieving relevant key-value states...",
                "\nFormulating response based on active simulation...\n</think>\n\n",
            ]

            cache_pct = state.simulator.current_gpu_cache_usage_pct
            running_count = len(state.simulator.running_requests)
            response_text = (
                "This is a simulated response from the vLLM Pulse dashboard.\n\n"
                f'You submitted the prompt: "{payload.prompt}"\n\n'
                f"Currently, the simulator is running in the '{state.config.scenario.upper()}' "
                f"scenario. Under this workload, GPU KV Cache usage is at {cache_pct:.1f}%, and "
                f"there are {running_count} running requests.\n"
                "1. Inter-token Latency: ~18ms\n"
                "2. Time to First Token: ~85ms\n"
                "3. Serving Health: Optimal\n\n"
                "Switch scenarios or connect a live vLLM endpoint in the sidebar anytime."
            )

            if has_thinking:
                for step in thinking_steps:
                    yield (
                        json.dumps(
                            {
                                "text": step,
                                "logprobs": None,
                                "done": False,
                                "stage": "thinking",
                            }
                        )
                        + "\n"
                    )
                    if playground_thinking_delay > 0:
                        await asyncio.sleep(playground_thinking_delay)

            words = response_text.split(" ")
            for i, word in enumerate(words):
                mock_logprobs = None
                if state._playground_rng.random() < 0.3:
                    primary_lp = round(state._playground_rng.uniform(-0.01, -0.5), 4)
                    alt_lp = round(state._playground_rng.uniform(-1.5, -4.0), 4)
                    mock_logprobs = {
                        "content": [
                            {
                                "token": word,
                                "logprob": primary_lp,
                                "top_logprobs": [
                                    {"token": word, "logprob": primary_lp},
                                    {"token": "alternative", "logprob": alt_lp},
                                ],
                            }
                        ]
                    }

                spacer = " " if i < len(words) - 1 else ""
                yield (
                    json.dumps(
                        {
                            "text": word + spacer,
                            "logprobs": mock_logprobs,
                            "done": False,
                            "stage": "generation",
                        }
                    )
                    + "\n"
                )
                if playground_token_delay > 0:
                    await asyncio.sleep(playground_token_delay)

            yield json.dumps({"done": True}) + "\n"

        return StreamingResponse(simulated_stream_generator(), media_type="application/x-ndjson")

    if STATIC_DIR.is_dir():
        application.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="static")

    return application


app = create_app()
