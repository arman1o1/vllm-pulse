"""Prometheus text exposition parser and vLLM metrics snapshot derivation."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from typing import Any

# Matches standard Prometheus exposition lines:
#   metric_name{label="value with spaces"} 123.45 1710000000000
_PROMETHEUS_LINE_RE = re.compile(
    r"^(?P<name>[a-zA-Z_:][a-zA-Z0-9_:]*)"
    r"(?P<labels>\{(?:[^\"\\}]|\"(?:\\.|[^\"\\])*\")*\})?"
    r"\s+(?P<value>[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?|[+-]?[Ii]nf|[Nn]a[Nn])"
    r"(?:\s+\d+)?$"
)


def parse_prometheus_metrics(text: str) -> dict[str, float]:
    """Parse Prometheus text exposition format into a mapping of metric name -> float value.

    Handles quoted label values with spaces, optional trailing timestamps, scientific
    notation, and aggregates multiple label series for the same metric name while
    skipping non-finite (NaN / Inf) values.
    """
    totals: dict[str, float] = {}
    counts: dict[str, int] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        match = _PROMETHEUS_LINE_RE.match(line)
        if not match:
            continue
        try:
            value = float(match.group("value"))
        except ValueError:
            continue
        if not math.isfinite(value):
            continue
        name = match.group("name")
        totals[name] = totals.get(name, 0.0) + value
        counts[name] = counts.get(name, 0) + 1

    metrics: dict[str, float] = {}
    for name, total in totals.items():
        if counts[name] > 1 and name.endswith(("_usage_factor", "_usage_perc")):
            metrics[name] = total / counts[name]
        else:
            metrics[name] = total
    return metrics


def _first_present(metrics: Mapping[str, float], *keys: str, default: float = 0.0) -> float:
    for key in keys:
        if key in metrics:
            return metrics[key]
    return default


def _normalize_usage_factor(value: float) -> float:
    """Normalize KV cache usage into a 0.0..1.0 factor."""
    if value > 1.0:
        value = value / 100.0
    return max(0.0, min(1.0, value))


def build_live_snapshot(
    raw_metrics: Mapping[str, float],
    current_time: float,
    prev_snapshot: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Convert parsed vLLM Prometheus metrics into a normalized dashboard snapshot.

    Supports both legacy vLLM metric names (e.g. ``vllm:gpu_cache_usage_factor``,
    ``vllm:num_prefix_cache_hits``) and newer vLLM v0.6+/v1 names (e.g.
    ``vllm:kv_cache_usage_perc``, ``vllm:prefix_cache_hits_total``,
    ``vllm:inter_token_latency_seconds_sum``).
    """
    running = int(max(0.0, _first_present(raw_metrics, "vllm:num_requests_running")))
    waiting = int(max(0.0, _first_present(raw_metrics, "vllm:num_requests_waiting")))
    swapped = int(max(0.0, _first_present(raw_metrics, "vllm:num_requests_swapped")))

    gpu_factor = _normalize_usage_factor(
        _first_present(
            raw_metrics,
            "vllm:kv_cache_usage_perc",
            "vllm:gpu_cache_usage_perc",
            "vllm:gpu_cache_usage_factor",
            "gpu_cache_usage_factor",
        )
    )
    cpu_factor = _normalize_usage_factor(
        _first_present(
            raw_metrics,
            "vllm:cpu_cache_usage_perc",
            "vllm:cpu_cache_usage_factor",
        )
    )

    prompt_total = max(0.0, _first_present(raw_metrics, "vllm:prompt_tokens_total"))
    gen_total = max(0.0, _first_present(raw_metrics, "vllm:generation_tokens_total"))

    # Prefix cache hits/misses (supports both legacy hits/misses and v1 hits/queries)
    if "vllm:num_prefix_cache_hits" in raw_metrics or "vllm:num_prefix_cache_misses" in raw_metrics:
        prefix_hits = max(0.0, raw_metrics.get("vllm:num_prefix_cache_hits", 0.0))
        prefix_misses = max(0.0, raw_metrics.get("vllm:num_prefix_cache_misses", 0.0))
    else:
        prefix_hits = max(
            0.0,
            _first_present(
                raw_metrics,
                "vllm:prefix_cache_hits_total",
                "vllm:gpu_prefix_cache_hits_total",
            ),
        )
        prefix_queries = max(
            0.0,
            _first_present(
                raw_metrics,
                "vllm:prefix_cache_queries_total",
                "vllm:gpu_prefix_cache_queries_total",
            ),
        )
        prefix_misses = max(0.0, prefix_queries - prefix_hits)

    # Throughput derivatives relative to previous snapshot
    prompt_throughput = 0.0
    gen_throughput = 0.0
    if prev_snapshot is not None and "error" not in prev_snapshot:
        dt = current_time - float(prev_snapshot.get("timestamp", current_time))
        if dt > 0:
            prev_prompt = float(prev_snapshot.get("vllm:prompt_tokens_total", prompt_total))
            prev_gen = float(prev_snapshot.get("vllm:generation_tokens_total", gen_total))
            prompt_throughput = max(0.0, (prompt_total - prev_prompt) / dt)
            gen_throughput = max(0.0, (gen_total - prev_gen) / dt)

    total_prefix = prefix_hits + prefix_misses
    prefix_hit_rate_pct = (prefix_hits / total_prefix) * 100.0 if total_prefix > 0 else 0.0

    ttft_sum = _first_present(raw_metrics, "vllm:time_to_first_token_seconds_sum")
    ttft_count = _first_present(raw_metrics, "vllm:time_to_first_token_seconds_count")
    avg_ttft_ms = (ttft_sum / ttft_count) * 1000.0 if ttft_count > 0 else 0.0

    itl_sum = _first_present(
        raw_metrics,
        "vllm:time_per_output_token_seconds_sum",
        "vllm:inter_token_latency_seconds_sum",
    )
    itl_count = _first_present(
        raw_metrics,
        "vllm:time_per_output_token_seconds_count",
        "vllm:inter_token_latency_seconds_count",
    )
    avg_itl_ms = (itl_sum / itl_count) * 1000.0 if itl_count > 0 else 0.0

    return {
        "timestamp": current_time,
        "vllm:num_requests_running": running,
        "vllm:num_requests_waiting": waiting,
        "vllm:num_requests_swapped": swapped,
        "vllm:gpu_cache_usage_factor": round(gpu_factor, 4),
        "vllm:cpu_cache_usage_factor": round(cpu_factor, 4),
        "vllm:prompt_tokens_total": prompt_total,
        "vllm:generation_tokens_total": gen_total,
        "vllm:num_prefix_cache_hits": prefix_hits,
        "vllm:num_prefix_cache_misses": prefix_misses,
        "throughput_prompt_tokens_per_s": round(prompt_throughput, 2),
        "throughput_generation_tokens_per_s": round(gen_throughput, 2),
        "prefix_cache_hit_rate_pct": round(prefix_hit_rate_pct, 2),
        "avg_ttft_ms": round(avg_ttft_ms, 2),
        "avg_itl_ms": round(avg_itl_ms, 2),
    }


def build_error_snapshot(current_time: float, message: str) -> dict[str, Any]:
    """Build a standardized offline/error metrics snapshot."""
    return {
        "timestamp": current_time,
        "error": message,
        "vllm:num_requests_running": 0,
        "vllm:num_requests_waiting": 0,
        "vllm:num_requests_swapped": 0,
        "vllm:gpu_cache_usage_factor": 0.0,
        "vllm:cpu_cache_usage_factor": 0.0,
        "vllm:prompt_tokens_total": 0.0,
        "vllm:generation_tokens_total": 0.0,
        "vllm:num_prefix_cache_hits": 0.0,
        "vllm:num_prefix_cache_misses": 0.0,
        "throughput_prompt_tokens_per_s": 0.0,
        "throughput_generation_tokens_per_s": 0.0,
        "prefix_cache_hit_rate_pct": 0.0,
        "avg_ttft_ms": 0.0,
        "avg_itl_ms": 0.0,
    }
