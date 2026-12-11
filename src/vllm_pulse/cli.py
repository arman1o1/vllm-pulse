"""Command-line interface for launching the vLLM Pulse monitoring dashboard."""

from __future__ import annotations

import argparse
import logging
import math
from collections.abc import Sequence

import uvicorn

from vllm_pulse import __version__
from vllm_pulse.models import MonitorConfig
from vllm_pulse.server import create_app


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="vllm-pulse",
        description="Real-time Prometheus monitoring dashboard and simulator for vLLM.",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Host interface to bind (default: 127.0.0.1).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8001,
        help="Port to listen on (default: 8001).",
    )
    parser.add_argument(
        "--mode",
        choices=["simulated", "live"],
        default="simulated",
        help="Initial monitoring mode (default: simulated).",
    )
    parser.add_argument(
        "--vllm-url",
        default="http://localhost:8000",
        help="Target vLLM server base URL for live mode (default: http://localhost:8000).",
    )
    parser.add_argument(
        "--scenario",
        choices=["idle", "normal", "burst", "overload", "rag"],
        default="normal",
        help="Initial simulator workload scenario (default: normal).",
    )
    parser.add_argument(
        "--poll-interval",
        type=float,
        default=1.0,
        help="Seconds between metrics polls (default: 1.0).",
    )
    parser.add_argument(
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default="INFO",
        help="Logging verbosity (default: INFO).",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if not math.isfinite(args.poll_interval) or args.poll_interval <= 0:
        parser.error("--poll-interval must be a finite number greater than 0")
    if not (1 <= args.port <= 65535):
        parser.error("--port must be between 1 and 65535")

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    try:
        config = MonitorConfig(
            mode=args.mode,
            vllm_url=args.vllm_url,
            scenario=args.scenario,
        )
    except ValueError as exc:
        parser.error(str(exc))

    application = create_app(initial_config=config, poll_interval=args.poll_interval)
    uvicorn.run(application, host=args.host, port=args.port, log_level=args.log_level.lower())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
