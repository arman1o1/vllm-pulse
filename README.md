# vLLM Pulse

Real-time Prometheus monitoring dashboard, stateful workload simulator, and streaming prompt playground for [vLLM](https://github.com/vllm-project/vllm) serving engines.

## Highlights

- **Live & Simulated Modes**: Scrape a live vLLM `/metrics` endpoint (supporting both legacy `vllm:gpu_cache_usage_factor` / `vllm:num_prefix_cache_hits` and vLLM v0.6+/v1 `vllm:kv_cache_usage_perc` / `vllm:prefix_cache_hits_total` / `vllm:inter_token_latency_seconds_*` metrics) or run the built-in stateful simulator (`idle`, `normal`, `burst`, `overload`, `rag`) with zero GPU required.
- **Real-Time Telemetry & SLO Alerts**: Streams live snapshots over Server-Sent Events (`/api/metrics/stream`) and evaluates configurable thresholds for queue saturation, GPU KV-cache pressure, request preemption, inter-token latency (ITL), and upstream connectivity.
- **Interactive Prompt Playground**: Streams token generation and logprobs via `/api/playground` in both simulated and live (`/v1/chat/completions`) modes using non-blocking `httpx.AsyncClient` I/O.
- **Clean Architecture & CPU-Runnable Tests**: Modular `src/vllm_pulse/` package with Pydantic v2 validation, FastAPI `lifespan`-managed async polling, deterministic seeded simulation, and a full `pytest` + `ruff` + `mypy` suite.

## Architecture

```
src/vllm_pulse/
├── cli.py          # `vllm-pulse` CLI entrypoint
├── models.py       # Pydantic v2 config, threshold, alert, and playground schemas
├── prometheus.py   # Spec-compliant Prometheus exposition parser & vLLM v0/v1 normalizer
├── simulator.py    # Seedable, monotonic-clock vLLM workload simulator
├── alerts.py       # SLO threshold evaluation and active alert manager
├── server.py       # FastAPI `create_app()` factory, lifespan poller, SSE & playground routes
└── static/         # Dark-theme dashboard UI (ApexCharts + vanilla JS)
```

A thin root `app.py` shim is also provided so `python app.py` and `uvicorn app:app` continue working out of the box.

## Installation

Requires Python 3.10+.

```bash
pip install -e ".[dev]"
```

Or with [`uv`](https://docs.astral.sh/uv/):

```bash
uv venv
uv pip install -e ".[dev]"
```

## Quick Start

Start the dashboard in simulated mode:

```bash
vllm-pulse --host 127.0.0.1 --port 8001 --scenario normal
```

Connect directly to a live vLLM server:

```bash
vllm-pulse --mode live --vllm-url http://localhost:8000 --port 8001
```

Then open `http://127.0.0.1:8001` in your browser. You can also launch via `python app.py` or `uvicorn vllm_pulse.server:app --port 8001`.

### CLI Options

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--host` | `127.0.0.1` | Host interface to bind |
| `--port` | `8001` | Port to listen on |
| `--mode` | `simulated` | Initial mode (`simulated` or `live`) |
| `--vllm-url` | `http://localhost:8000` | Target vLLM base URL for live mode |
| `--scenario` | `normal` | Simulator scenario (`idle`, `normal`, `burst`, `overload`, `rag`) |
| `--poll-interval` | `1.0` | Metrics polling interval in seconds |
| `--log-level` | `INFO` | Logging verbosity (`DEBUG`, `INFO`, `WARNING`, `ERROR`) |

## API Endpoints

| Method | Path | Description |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Service health, active mode/scenario, history count, and alert count |
| `GET` | `/api/config` | Current monitor configuration and SLO thresholds |
| `POST` | `/api/config` | Partially update mode, `vllm_url`, scenario, or thresholds (Pydantic-validated) |
| `GET` | `/api/metrics/history` | Rolling buffer of recent metrics snapshots (up to 120 points) |
| `GET` | `/api/metrics/alerts` | Currently active SLO violation alerts |
| `GET` | `/api/metrics/stream` | Server-Sent Events (SSE) stream of metrics, alerts, and config |
| `POST` | `/api/playground` | NDJSON streaming prompt completions with optional logprobs |

## Development & Verification

All tests are deterministic and run on CPU with zero GPU or external network dependencies:

```bash
ruff check src tests app.py
ruff format --check src tests app.py
mypy src/vllm_pulse
pytest -v
```

## License

MIT — see [LICENSE](LICENSE).
