"""Deterministic unit tests for the stateful VLLMSimulator."""

from __future__ import annotations

from vllm_pulse.simulator import VLLMSimulator


def test_simulator_is_deterministic_with_seed() -> None:
    sim_a = VLLMSimulator(seed=42)
    sim_b = VLLMSimulator(seed=42)

    for _ in range(15):
        snap_a = sim_a.step("normal", dt=1.0)
        snap_b = sim_b.step("normal", dt=1.0)
        snap_a.pop("timestamp")
        snap_b.pop("timestamp")
        assert snap_a == snap_b


def test_simulator_zero_dt_never_raises() -> None:
    sim = VLLMSimulator(seed=7)
    snap = sim.step("overload", dt=0.0)
    assert snap["throughput_prompt_tokens_per_s"] >= 0.0
    assert snap["throughput_generation_tokens_per_s"] >= 0.0


def test_simulator_idle_scenario_stays_quiet() -> None:
    sim = VLLMSimulator(seed=123)
    for _ in range(10):
        sim.step("idle", dt=1.0)

    assert len(sim.running_requests) <= 3
    assert len(sim.waiting_requests) == 0


def test_simulator_overload_accumulates_queue_and_respects_batch_cap() -> None:
    sim = VLLMSimulator(seed=99)
    for _ in range(15):
        sim.step("overload", dt=1.0)

    assert len(sim.waiting_requests) > 0
    assert len(sim.running_requests) <= sim.max_batch_size


def test_simulator_rag_scenario_increases_prefix_hit_rate() -> None:
    sim = VLLMSimulator(seed=11)
    initial_hits = sim.num_prefix_cache_hits
    for _ in range(25):
        snap = sim.step("rag", dt=1.0)

    assert sim.num_prefix_cache_hits > initial_hits
    assert snap["prefix_cache_hit_rate_pct"] > 30.0


def test_simulator_preempts_under_tight_kv_cache() -> None:
    sim = VLLMSimulator(seed=5, max_gpu_blocks=20, max_batch_size=8, block_size=16)
    preempted_seen = False
    for _ in range(20):
        snap = sim.step("overload", dt=1.0)
        if snap["vllm:num_requests_swapped"] > 0:
            preempted_seen = True
            break

    assert preempted_seen
    assert 0.0 <= sim.current_gpu_cache_usage_pct <= 100.0
