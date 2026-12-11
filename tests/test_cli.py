"""Unit tests for the vllm-pulse CLI entrypoint."""

from __future__ import annotations

from typing import Any

import pytest

from vllm_pulse import cli


def test_cli_parser_defaults() -> None:
    args = cli.build_parser().parse_args([])
    assert args.host == "127.0.0.1"
    assert args.port == 8001
    assert args.mode == "simulated"
    assert args.vllm_url == "http://localhost:8000"
    assert args.scenario == "normal"
    assert args.poll_interval == 1.0


def test_cli_rejects_invalid_port_and_poll_interval() -> None:
    with pytest.raises(SystemExit):
        cli.main(["--port", "0"])
    with pytest.raises(SystemExit):
        cli.main(["--poll-interval", "-1"])
    with pytest.raises(SystemExit):
        cli.main(["--poll-interval", "nan"])
    with pytest.raises(SystemExit):
        cli.main(["--poll-interval", "inf"])
    with pytest.raises(SystemExit):
        cli.main(["--vllm-url", "not-a-url"])


def test_cli_main_invokes_uvicorn_with_configured_app(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    def fake_run(app: Any, *, host: str, port: int, log_level: str) -> None:
        captured["app"] = app
        captured["host"] = host
        captured["port"] = port
        captured["log_level"] = log_level

    monkeypatch.setattr(cli.uvicorn, "run", fake_run)

    rc = cli.main(
        [
            "--host",
            "0.0.0.0",
            "--port",
            "9000",
            "--mode",
            "live",
            "--vllm-url",
            "http://vllm:8000/",
            "--scenario",
            "rag",
            "--poll-interval",
            "0.5",
            "--log-level",
            "WARNING",
        ]
    )

    assert rc == 0
    assert captured["host"] == "0.0.0.0"
    assert captured["port"] == 9000
    assert captured["log_level"] == "warning"
    monitor = captured["app"].state.monitor
    assert monitor.config.mode == "live"
    assert monitor.config.vllm_url == "http://vllm:8000"
    assert monitor.config.scenario == "rag"
