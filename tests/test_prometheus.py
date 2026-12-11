"""Unit tests for Prometheus exposition parsing and vLLM snapshot normalization."""

from __future__ import annotations

import pytest

from vllm_pulse.prometheus import (
    build_error_snapshot,
    build_live_snapshot,
    parse_prometheus_metrics,
)


def test_parse_prometheus_basic_and_labels() -> None:
    payload = """
    # HELP vllm:num_requests_running Number of running requests.
    # TYPE vllm:num_requests_running gauge
    vllm:num_requests_running 5
    vllm:num_requests_waiting 12.0
    vllm:gpu_cache_usage_factor{model_name="Qwen 2.5 7B",engine="0"} 0.8251
    vllm:prompt_tokens_total{model_name="Qwen 2.5 7B"} 4.5e+03
    """
    metrics = parse_prometheus_metrics(payload)

    assert metrics["vllm:num_requests_running"] == 5.0
    assert metrics["vllm:num_requests_waiting"] == 12.0
    assert metrics["vllm:gpu_cache_usage_factor"] == pytest.approx(0.8251)
    assert metrics["vllm:prompt_tokens_total"] == pytest.approx(4500.0)


def test_parse_prometheus_optional_timestamps_and_non_finite() -> None:
    payload = """
    vllm:num_requests_running{model="llama"} 7 1710000000000
    vllm:num_requests_waiting 3 1710000000000
    vllm:nan_metric NaN
    vllm:inf_metric +Inf
    vllm:neg_inf_metric -Inf
    malformed line without number
    """
    metrics = parse_prometheus_metrics(payload)

    assert metrics["vllm:num_requests_running"] == 7.0
    assert metrics["vllm:num_requests_waiting"] == 3.0
    assert "vllm:nan_metric" not in metrics
    assert "vllm:inf_metric" not in metrics
    assert "vllm:neg_inf_metric" not in metrics


def test_parse_prometheus_aggregates_multiple_series() -> None:
    payload = """
    vllm:num_requests_running{worker="0"} 4
    vllm:num_requests_running{worker="1"} 6
    """
    metrics = parse_prometheus_metrics(payload)
    assert metrics["vllm:num_requests_running"] == 10.0


def test_build_live_snapshot_modern_vllm_v1_metrics_and_rates() -> None:
    prev = {
        "timestamp": 100.0,
        "vllm:prompt_tokens_total": 1000.0,
        "vllm:generation_tokens_total": 500.0,
    }
    raw = {
        "vllm:num_requests_running": 4.0,
        "vllm:num_requests_waiting": 2.0,
        "vllm:num_requests_swapped": 1.0,
        "vllm:kv_cache_usage_perc": 0.625,
        "vllm:cpu_cache_usage_perc": 0.1,
        "vllm:prompt_tokens_total": 1500.0,
        "vllm:generation_tokens_total": 750.0,
        "vllm:prefix_cache_hits_total": 80.0,
        "vllm:prefix_cache_queries_total": 100.0,
        "vllm:time_to_first_token_seconds_sum": 1.2,
        "vllm:time_to_first_token_seconds_count": 10.0,
        "vllm:inter_token_latency_seconds_sum": 0.5,
        "vllm:inter_token_latency_seconds_count": 20.0,
    }

    snap = build_live_snapshot(raw, current_time=102.0, prev_snapshot=prev)

    assert snap["vllm:num_requests_running"] == 4
    assert snap["vllm:num_requests_waiting"] == 2
    assert snap["vllm:num_requests_swapped"] == 1
    assert snap["vllm:gpu_cache_usage_factor"] == pytest.approx(0.625)
    assert snap["vllm:cpu_cache_usage_factor"] == pytest.approx(0.1)
    assert snap["throughput_prompt_tokens_per_s"] == pytest.approx(250.0)
    assert snap["throughput_generation_tokens_per_s"] == pytest.approx(125.0)
    assert snap["prefix_cache_hit_rate_pct"] == pytest.approx(80.0)
    assert snap["vllm:num_prefix_cache_misses"] == pytest.approx(20.0)
    assert snap["avg_ttft_ms"] == pytest.approx(120.0)
    assert snap["avg_itl_ms"] == pytest.approx(25.0)


def test_build_live_snapshot_handles_counter_reset_and_percentage_scale() -> None:
    prev = {
        "timestamp": 100.0,
        "vllm:prompt_tokens_total": 5000.0,
        "vllm:generation_tokens_total": 3000.0,
    }
    raw = {
        "vllm:kv_cache_usage_perc": 75.0,  # percentage form normalized to 0.75
        "vllm:prompt_tokens_total": 200.0,  # counter reset below prev
        "vllm:generation_tokens_total": 100.0,
    }
    snap = build_live_snapshot(raw, current_time=101.0, prev_snapshot=prev)

    assert snap["vllm:gpu_cache_usage_factor"] == pytest.approx(0.75)
    assert snap["throughput_prompt_tokens_per_s"] == 0.0
    assert snap["throughput_generation_tokens_per_s"] == 0.0


def test_build_error_snapshot() -> None:
    snap = build_error_snapshot(123.4, "connection refused")
    assert snap["error"] == "connection refused"
    assert snap["vllm:num_requests_running"] == 0
    assert snap["timestamp"] == 123.4


def test_parse_prometheus_averages_multi_worker_cache_usage() -> None:
    payload = """
    vllm:kv_cache_usage_perc{worker="0"} 0.50
    vllm:kv_cache_usage_perc{worker="1"} 0.70
    """
    metrics = parse_prometheus_metrics(payload)
    assert metrics["vllm:kv_cache_usage_perc"] == pytest.approx(0.60)
