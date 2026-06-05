import pytest
from fastapi.testclient import TestClient
from app import app, parse_prometheus_metrics, VLLMSimulator

# --- 1. Test Prometheus Parser ---

def test_parse_prometheus_metrics():
    mock_prometheus_output = """
    # HELP vllm:num_requests_running Number of running requests.
    # TYPE vllm:num_requests_running gauge
    vllm:num_requests_running 5
    # HELP vllm:num_requests_waiting Number of waiting requests.
    # TYPE vllm:num_requests_waiting gauge
    vllm:num_requests_waiting 12.0
    # HELP vllm:gpu_cache_usage_factor GPU KV cache usage factor.
    # TYPE vllm:gpu_cache_usage_factor gauge
    vllm:gpu_cache_usage_factor{model="qwen"} 0.8251
    # HELP vllm:prompt_tokens_total Cumulative prompt tokens.
    # TYPE vllm:prompt_tokens_total counter
    vllm:prompt_tokens_total 4589
    """
    
    metrics = parse_prometheus_metrics(mock_prometheus_output)
    
    assert metrics.get("vllm:num_requests_running") == 5.0
    assert metrics.get("vllm:num_requests_waiting") == 12.0
    assert metrics.get("vllm:gpu_cache_usage_factor") == 0.8251
    assert metrics.get("vllm:prompt_tokens_total") == 4589.0


# --- 2. Test VLLMSimulator Logic ---

def test_simulator_idle_scenario():
    sim = VLLMSimulator()
    # Step the simulator 10 times in "idle" scenario
    # It should have low cache usage and very few running requests
    for _ in range(10):
        sim.step("idle")
        
    assert len(sim.running_requests) <= 3
    assert len(sim.waiting_requests) == 0


def test_simulator_overload_scenario():
    sim = VLLMSimulator()
    # Step 10 times in "overload" scenario
    # It should accumulate waiting requests and hit high cache usage
    for _ in range(10):
        sim.step("overload")
        
    # Waiting queue should have accumulated requests
    assert len(sim.waiting_requests) > 0
    # Running requests should be capped at max batch size (16)
    assert len(sim.running_requests) <= sim.max_batch_size


# --- 3. Test API Endpoints using FastAPI TestClient ---

@pytest.fixture
def client():
    return TestClient(app)

def test_api_get_config(client):
    response = client.get("/api/config")
    assert response.status_code == 200
    data = response.json()
    assert "mode" in data
    assert "vllm_url" in data
    assert "scenario" in data

def test_api_post_config_valid(client):
    payload = {
        "mode": "simulated",
        "scenario": "burst",
        "thresholds": {
            "max_queue_waiting": 15
        }
    }
    response = client.post("/api/config", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["mode"] == "simulated"
    assert data["scenario"] == "burst"
    assert data["thresholds"]["max_queue_waiting"] == 15

def test_api_post_config_invalid(client):
    payload = {"scenario": "invalid_scenario_name"}
    response = client.post("/api/config", json=payload)
    assert response.status_code == 400

def test_api_get_metrics_history(client):
    response = client.get("/api/metrics/history")
    assert response.status_code == 200
    data = response.json()
    assert isinstance(data, list)

def test_api_get_alerts(client):
    response = client.get("/api/metrics/alerts")
    assert response.status_code == 200
    data = response.json()
    assert isinstance(data, list)
