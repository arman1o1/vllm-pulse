"""Backward-compatible entry shim for `python app.py` and `uvicorn app:app`."""

from __future__ import annotations

import sys
from pathlib import Path

# Allow running `python app.py` directly from a source checkout without editable install.
_SRC_DIR = Path(__file__).resolve().parent / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from vllm_pulse.cli import main  # noqa: E402
from vllm_pulse.prometheus import parse_prometheus_metrics  # noqa: E402
from vllm_pulse.server import app, create_app  # noqa: E402
from vllm_pulse.simulator import VLLMSimulator  # noqa: E402

__all__ = ["VLLMSimulator", "app", "create_app", "parse_prometheus_metrics"]

if __name__ == "__main__":
    raise SystemExit(main())
