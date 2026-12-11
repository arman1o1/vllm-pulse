"""Unit tests for SLO threshold evaluation and AlertManager lifecycle."""

from __future__ import annotations

from vllm_pulse.alerts import AlertManager
from vllm_pulse.models import ThresholdsConfig


def _healthy_snapshot() -> dict[str, float | int]:
    return {
        "timestamp": 1000.0,
        "vllm:num_requests_waiting": 2,
        "vllm:gpu_cache_usage_factor": 0.45,
        "vllm:num_requests_swapped": 0,
        "avg_itl_ms": 25.0,
    }


def test_healthy_snapshot_produces_no_alerts() -> None:
    manager = AlertManager()
    alerts = manager.evaluate(_healthy_snapshot(), ThresholdsConfig())
    assert alerts == []


def test_connection_error_alert_and_recovery() -> None:
    manager = AlertManager()
    thresholds = ThresholdsConfig()

    alerts = manager.evaluate({"timestamp": 10.0, "error": "HTTP 503"}, thresholds)
    assert len(alerts) == 1
    assert alerts[0]["title"] == "Server Connection Error"
    assert alerts[0]["severity"] == "critical"

    recovered = manager.evaluate(_healthy_snapshot(), thresholds)
    assert recovered == []


def test_queue_cache_preemption_and_itl_alerts_and_escalation() -> None:
    manager = AlertManager()
    thresholds = ThresholdsConfig(
        max_queue_waiting=10,
        max_cache_usage=85.0,
        max_inter_token_latency=100.0,
    )

    # Warning levels
    snap_warn = {
        "timestamp": 20.0,
        "vllm:num_requests_waiting": 15,
        "vllm:gpu_cache_usage_factor": 0.90,
        "vllm:num_requests_swapped": 0,
        "avg_itl_ms": 120.0,
    }
    alerts = {a["title"]: a for a in manager.evaluate(snap_warn, thresholds)}
    assert alerts["Queue Saturation"]["severity"] == "warning"
    assert alerts["KV Cache Pressure"]["severity"] == "warning"
    assert alerts["High Inter-Token Latency"]["severity"] == "warning"
    assert "Active Request Preemption" not in alerts

    # Critical escalation + preemption (deduplicated, not doubled)
    snap_crit = {
        "timestamp": 21.0,
        "vllm:num_requests_waiting": 25,
        "vllm:gpu_cache_usage_factor": 0.97,
        "vllm:num_requests_swapped": 3,
        "avg_itl_ms": 140.0,
    }
    alerts_crit = {a["title"]: a for a in manager.evaluate(snap_crit, thresholds)}
    assert len(alerts_crit) == 4
    assert alerts_crit["Queue Saturation"]["severity"] == "critical"
    assert alerts_crit["KV Cache Pressure"]["severity"] == "critical"
    assert alerts_crit["Active Request Preemption"]["severity"] == "critical"

    # Recovery clears all alerts
    assert manager.evaluate(_healthy_snapshot(), thresholds) == []
