"""SLO threshold evaluation and active alert state management."""

from __future__ import annotations

import logging
import time
from collections.abc import Mapping
from threading import Lock
from typing import Any

from vllm_pulse.models import AlertItem, AlertSeverity, ThresholdsConfig

logger = logging.getLogger(__name__)


class AlertManager:
    """Tracks active SLO violation alerts with deduplication and clean clearing."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._alerts: dict[str, AlertItem] = {}

    def add_alert(
        self,
        title: str,
        message: str,
        severity: AlertSeverity,
        *,
        timestamp: float | None = None,
    ) -> None:
        now = time.time() if timestamp is None else timestamp
        with self._lock:
            is_new = title not in self._alerts
            self._alerts[title] = AlertItem(
                title=title,
                message=message,
                severity=severity,
                timestamp=now,
            )
            if is_new:
                logger.info("ALERT TRIGGERED [%s]: %s - %s", severity.upper(), title, message)

    def remove_alert(self, title: str) -> None:
        with self._lock:
            if title in self._alerts:
                del self._alerts[title]
                logger.info("ALERT CLEARED: %s", title)

    def list_alerts(self) -> list[dict[str, Any]]:
        with self._lock:
            return [item.model_dump() for item in self._alerts.values()]

    def evaluate(
        self,
        snapshot: Mapping[str, Any],
        thresholds: ThresholdsConfig,
    ) -> list[dict[str, Any]]:
        """Evaluate a metrics snapshot against SLO thresholds and return active alerts."""
        ts = float(snapshot.get("timestamp", time.time()))
        if "error" in snapshot:
            self.add_alert(
                "Server Connection Error",
                str(snapshot.get("error") or "Unable to scrape vLLM Prometheus metrics endpoint."),
                "critical",
                timestamp=ts,
            )
            return self.list_alerts()

        self.remove_alert("Server Connection Error")

        # 1. Waiting queue saturation
        waiting = int(snapshot.get("vllm:num_requests_waiting", 0))
        max_waiting = thresholds.max_queue_waiting
        if waiting > max_waiting:
            severity: AlertSeverity = (
                "warning" if max_waiting > 0 and waiting < max_waiting * 2 else "critical"
            )
            self.add_alert(
                "Queue Saturation",
                f"Waiting queue size ({waiting}) exceeds threshold ({max_waiting}). "
                "Engine is bottlenecked.",
                severity,
                timestamp=ts,
            )
        else:
            self.remove_alert("Queue Saturation")

        # 2. GPU KV-cache pressure
        cache_usage = float(snapshot.get("vllm:gpu_cache_usage_factor", 0.0)) * 100.0
        max_cache = thresholds.max_cache_usage
        if cache_usage > max_cache:
            cache_severity: AlertSeverity = "warning" if cache_usage < 95.0 else "critical"
            self.add_alert(
                "KV Cache Pressure",
                f"GPU KV cache usage ({cache_usage:.1f}%) exceeds threshold ({max_cache}%). "
                "High risk of request preemption.",
                cache_severity,
                timestamp=ts,
            )
        else:
            self.remove_alert("KV Cache Pressure")

        # 3. Active request preemption (swapped to CPU)
        swapped = int(snapshot.get("vllm:num_requests_swapped", 0))
        if swapped > 0:
            self.add_alert(
                "Active Request Preemption",
                f"There are {swapped} preempted requests swapped out to CPU. "
                "Under-provisioned GPU memory.",
                "critical",
                timestamp=ts,
            )
        else:
            self.remove_alert("Active Request Preemption")

        # 4. Inter-token latency (ITL) SLO
        itl = float(snapshot.get("avg_itl_ms", 0.0))
        max_itl = thresholds.max_inter_token_latency
        if itl > max_itl:
            self.add_alert(
                "High Inter-Token Latency",
                f"Average inter-token latency ({itl:.1f}ms) is higher than SLO threshold "
                f"({max_itl}ms).",
                "warning",
                timestamp=ts,
            )
        else:
            self.remove_alert("High Inter-Token Latency")

        return self.list_alerts()
