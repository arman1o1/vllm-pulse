"""Stateful vLLM workload simulator for GPU-less testing and dashboard demos."""

from __future__ import annotations

import logging
import random
import time
from collections import deque
from threading import Lock
from typing import Any

logger = logging.getLogger(__name__)


class VLLMSimulator:
    """Simulates vLLM request queues, KV-cache block pressure, preemptions, and latencies."""

    def __init__(
        self,
        *,
        seed: int | None = None,
        max_gpu_blocks: int = 512,
        max_batch_size: int = 16,
        block_size: int = 16,
    ) -> None:
        self.lock = Lock()
        self._rng = random.Random(seed)
        self.step_count = 0
        self.running_requests: list[dict[str, Any]] = []
        self.waiting_requests: list[dict[str, Any]] = []
        self.swapped_requests: list[dict[str, Any]] = []

        # Cumulative counters
        self.prompt_tokens_total = 1000
        self.generation_tokens_total = 2000
        self.num_prefix_cache_hits = 150
        self.num_prefix_cache_misses = 350

        # Engine parameters
        self.max_gpu_blocks = max(1, max_gpu_blocks)
        self.max_batch_size = max(1, max_batch_size)
        self.block_size = max(1, block_size)

        # Monotonic clock tracking for safe throughput derivatives
        self._last_step_monotonic = time.monotonic()
        self.last_prompt_tokens = self.prompt_tokens_total
        self.last_gen_tokens = self.generation_tokens_total
        self._last_gpu_cache_usage_factor = 0.0

        # Rolling latency windows (seconds)
        self.recent_ttfts: deque[float] = deque([0.12, 0.15, 0.08, 0.22, 0.01], maxlen=20)
        self.recent_itls: deque[float] = deque([0.015, 0.018, 0.016, 0.022, 0.014], maxlen=50)

        # Scenario state
        self.burst_cooldown = 0

    @property
    def current_gpu_cache_usage_pct(self) -> float:
        """Return the latest GPU KV-cache utilization percentage (0.0..100.0)."""
        with self.lock:
            return round(self._last_gpu_cache_usage_factor * 100.0, 1)

    def _compute_gpu_cache_factor(self) -> float:
        total_blocks_needed = 0
        for req in self.running_requests:
            req_tokens = (0 if req["is_prefix_hit"] else req["prompt_len"]) + req[
                "tokens_generated"
            ]
            total_blocks_needed += (req_tokens + self.block_size - 1) // self.block_size
        used_gpu_blocks = min(self.max_gpu_blocks, total_blocks_needed)
        return used_gpu_blocks / self.max_gpu_blocks

    def add_new_requests(self, scenario: str) -> None:
        """Generate simulated incoming requests according to the active workload scenario."""
        arrival_prob = 0.3
        avg_prompt_len = 500
        avg_output_len = 200
        prefix_hit_rate = 0.3

        if scenario == "idle":
            arrival_prob = 0.05
            prefix_hit_rate = 0.5
        elif scenario == "normal":
            arrival_prob = 0.4
            prefix_hit_rate = 0.3
        elif scenario == "burst":
            if self.burst_cooldown > 0:
                arrival_prob = 0.9
                self.burst_cooldown -= 1
            elif self._rng.random() < 0.05:
                self.burst_cooldown = 10
                arrival_prob = 0.9
            else:
                arrival_prob = 0.2
            prefix_hit_rate = 0.15
        elif scenario == "overload":
            arrival_prob = 0.95
            avg_prompt_len = 800
            avg_output_len = 400
            prefix_hit_rate = 0.05
        elif scenario == "rag":
            arrival_prob = 0.6
            avg_prompt_len = 1500
            avg_output_len = 150
            prefix_hit_rate = 0.85

        num_arrivals = 0
        if self._rng.random() < arrival_prob:
            num_arrivals = 1
            if scenario in {"burst", "overload"} and self._rng.random() < 0.6:
                num_arrivals = self._rng.randint(2, 5)

        now = time.time()
        for _ in range(num_arrivals):
            is_hit = self._rng.random() < prefix_hit_rate
            prompt_len = max(
                50,
                int(self._rng.normalvariate(avg_prompt_len, avg_prompt_len * 0.2)),
            )
            output_len = max(
                10,
                int(self._rng.normalvariate(avg_output_len, avg_output_len * 0.3)),
            )

            self.waiting_requests.append(
                {
                    "id": f"req-{self.step_count}-{self._rng.randint(1000, 9999)}",
                    "prompt_len": prompt_len,
                    "output_len": output_len,
                    "tokens_generated": 0,
                    "is_prefix_hit": is_hit,
                    "arrival_time": now,
                    "started_time": None,
                }
            )

    def step(self, scenario: str, *, dt: float | None = None) -> dict[str, Any]:
        """Advance the simulation by one step and return a vLLM-compatible metrics snapshot."""
        with self.lock:
            self.step_count += 1
            current_time = time.time()
            now_mono = time.monotonic()
            if dt is None:
                elapsed = max(now_mono - self._last_step_monotonic, 1e-3)
            else:
                elapsed = max(float(dt), 1e-3)
            self._last_step_monotonic = now_mono

            # 1. Handle new arrivals
            self.add_new_requests(scenario)

            # 2. Compute KV-cache usage
            gpu_cache_usage_factor = self._compute_gpu_cache_factor()

            # 3. Preempt oldest running requests if KV cache exceeds 95%
            preempted_this_step = False
            while gpu_cache_usage_factor > 0.95 and self.running_requests:
                preempted = self.running_requests.pop(0)
                self.swapped_requests.append(preempted)
                preempted_this_step = True
                gpu_cache_usage_factor = self._compute_gpu_cache_factor()
                logger.warning(
                    "Preempted request %s due to KV cache saturation",
                    preempted["id"],
                )

            # 4. Promote swapped requests only when no preemption occurred this step
            while (
                not preempted_this_step
                and self.swapped_requests
                and gpu_cache_usage_factor < 0.75
                and len(self.running_requests) < self.max_batch_size
            ):
                swapped_req = self.swapped_requests.pop(0)
                self.running_requests.append(swapped_req)
                gpu_cache_usage_factor = self._compute_gpu_cache_factor()

            # Schedule waiting requests
            while (
                self.waiting_requests
                and gpu_cache_usage_factor < 0.85
                and len(self.running_requests) < self.max_batch_size
            ):
                new_req = self.waiting_requests.pop(0)
                new_req["started_time"] = current_time

                if new_req["is_prefix_hit"]:
                    self.num_prefix_cache_hits += 1
                    ttft = self._rng.uniform(0.005, 0.020)
                else:
                    self.num_prefix_cache_misses += 1
                    ttft = 0.05 + (new_req["prompt_len"] * 0.0001) + self._rng.uniform(-0.01, 0.02)
                    self.prompt_tokens_total += new_req["prompt_len"]

                self.recent_ttfts.append(max(0.001, ttft))
                self.running_requests.append(new_req)
                gpu_cache_usage_factor = self._compute_gpu_cache_factor()

            # 5. Advance decode step for running requests
            base_tokens_per_step = 25
            if scenario == "overload":
                base_tokens_per_step = 15
            elif scenario == "rag":
                base_tokens_per_step = 28

            still_running: list[dict[str, Any]] = []
            for req in self.running_requests:
                tokens_to_gen = min(
                    base_tokens_per_step, req["output_len"] - req["tokens_generated"]
                )
                req["tokens_generated"] += tokens_to_gen
                self.generation_tokens_total += tokens_to_gen

                if tokens_to_gen > 0:
                    itl = (1.0 / tokens_to_gen) + self._rng.uniform(-0.003, 0.005)
                    self.recent_itls.append(max(0.005, itl))

                if req["tokens_generated"] < req["output_len"]:
                    still_running.append(req)
            self.running_requests = still_running

            # Cap queues to bound simulator memory
            if len(self.waiting_requests) > 100:
                self.waiting_requests = self.waiting_requests[-100:]
            if len(self.swapped_requests) > 50:
                self.swapped_requests = self.swapped_requests[-50:]

            # 6. Build derived metrics payload
            prompt_throughput = (self.prompt_tokens_total - self.last_prompt_tokens) / elapsed
            generation_throughput = (self.generation_tokens_total - self.last_gen_tokens) / elapsed
            self.last_prompt_tokens = self.prompt_tokens_total
            self.last_gen_tokens = self.generation_tokens_total
            self._last_gpu_cache_usage_factor = gpu_cache_usage_factor

            avg_ttft = sum(self.recent_ttfts) / len(self.recent_ttfts) if self.recent_ttfts else 0.0
            avg_itl = sum(self.recent_itls) / len(self.recent_itls) if self.recent_itls else 0.0

            total_prefix = self.num_prefix_cache_hits + self.num_prefix_cache_misses
            prefix_hit_rate = self.num_prefix_cache_hits / total_prefix if total_prefix > 0 else 0.0

            return {
                "timestamp": current_time,
                "vllm:num_requests_running": len(self.running_requests),
                "vllm:num_requests_waiting": len(self.waiting_requests),
                "vllm:num_requests_swapped": len(self.swapped_requests),
                "vllm:gpu_cache_usage_factor": round(gpu_cache_usage_factor, 4),
                "vllm:cpu_cache_usage_factor": 0.0,
                "vllm:prompt_tokens_total": self.prompt_tokens_total,
                "vllm:generation_tokens_total": self.generation_tokens_total,
                "vllm:num_prefix_cache_hits": self.num_prefix_cache_hits,
                "vllm:num_prefix_cache_misses": self.num_prefix_cache_misses,
                "throughput_prompt_tokens_per_s": round(max(0.0, prompt_throughput), 2),
                "throughput_generation_tokens_per_s": round(max(0.0, generation_throughput), 2),
                "prefix_cache_hit_rate_pct": round(prefix_hit_rate * 100.0, 2),
                "avg_ttft_ms": round(avg_ttft * 1000.0, 2),
                "avg_itl_ms": round(avg_itl * 1000.0, 2),
            }
