import asyncio
import json
import logging
import random
import time
from threading import Thread, Lock
from typing import Dict, Any, List

import uvicorn
import requests
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from sse_starlette.sse import EventSourceResponse

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

app = FastAPI(title="vLLM Serve Monitor")

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global configuration state
config_lock = Lock()
app_config = {
    "mode": "simulated",             # "simulated" or "live"
    "vllm_url": "http://localhost:8000",
    "scenario": "normal",            # "idle", "normal", "burst", "overload", "rag"
    "thresholds": {
        "max_queue_waiting": 10,
        "max_cache_usage": 90.0,
        "max_inter_token_latency": 150.0  # in ms
    }
}

# Metrics history and active alerts
metrics_history: List[Dict[str, Any]] = []
history_lock = Lock()
MAX_HISTORY_LENGTH = 120

# Active alerts list
active_alerts: List[Dict[str, Any]] = []
alerts_lock = Lock()

# Simulator internal state
class VLLMSimulator:
    def __init__(self):
        self.lock = Lock()
        self.step_count = 0
        self.running_requests: List[Dict[str, Any]] = []
        self.waiting_requests: List[Dict[str, Any]] = []
        self.swapped_requests: List[Dict[str, Any]] = []
        
        # Cumulative counters
        self.prompt_tokens_total = 1000
        self.generation_tokens_total = 2000
        self.num_prefix_cache_hits = 150
        self.num_prefix_cache_misses = 350
        
        # Engine parameters
        self.max_gpu_blocks = 512
        self.max_batch_size = 16
        self.block_size = 16 # tokens per block
        
        # Tracking for throughput calculation
        self.last_step_time = time.time()
        self.last_prompt_tokens = self.prompt_tokens_total
        self.last_gen_tokens = self.generation_tokens_total
        
        # Histograms metrics for TTFT and ITL
        self.recent_ttfts: List[float] = [0.12, 0.15, 0.08, 0.22, 0.01]
        self.recent_itls: List[float] = [0.015, 0.018, 0.016, 0.022, 0.014]

        # Scenario variables
        self.burst_cooldown = 0

    def add_new_requests(self, scenario: str):
        # Determine arrival configuration based on scenario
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
            # If in burst, high arrival rate
            if self.burst_cooldown > 0:
                arrival_prob = 0.9
                self.burst_cooldown -= 1
            else:
                # 5% chance to trigger a new burst of 10 steps
                if random.random() < 0.05:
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
            avg_prompt_len = 1500 # Long RAG context
            avg_output_len = 150
            prefix_hit_rate = 0.85 # High prefix reuse

        # Roll for new request arrivals
        # Multiple requests can arrive in a single step if rate is high
        num_arrivals = 0
        if random.random() < arrival_prob:
            num_arrivals = 1
            if scenario in ["burst", "overload"] and random.random() < 0.6:
                num_arrivals = random.randint(2, 5)

        for _ in range(num_arrivals):
            is_hit = random.random() < prefix_hit_rate
            prompt_len = int(random.normalvariate(avg_prompt_len, avg_prompt_len * 0.2))
            prompt_len = max(50, prompt_len)
            
            output_len = int(random.normalvariate(avg_output_len, avg_output_len * 0.3))
            output_len = max(10, output_len)

            req = {
                "id": f"req-{self.step_count}-{random.randint(1000, 9999)}",
                "prompt_len": prompt_len,
                "output_len": output_len,
                "tokens_generated": 0,
                "is_prefix_hit": is_hit,
                "arrival_time": time.time(),
                "started_time": None
            }
            self.waiting_requests.append(req)

    def step(self, scenario: str):
        with self.lock:
            self.step_count += 1
            current_time = time.time()
            dt = current_time - self.last_step_time
            self.last_step_time = current_time

            # 1. Handle arrivals
            self.add_new_requests(scenario)

            # 2. Determine KV Cache usage
            # vLLM manages KV cache in blocks.
            # Base usage + running request blocks + swapped request blocks.
            # A request needs block allocation for prompt + generated tokens.
            total_blocks_needed = 0
            for r in self.running_requests:
                # KV cache blocks needed: ceil((prompt_len + generated) / block_size)
                req_tokens = (0 if r["is_prefix_hit"] else r["prompt_len"]) + r["tokens_generated"]
                blocks = (req_tokens + self.block_size - 1) // self.block_size
                total_blocks_needed += blocks

            # GPU Cache factor calculation
            used_gpu_blocks = min(self.max_gpu_blocks, total_blocks_needed)
            gpu_cache_usage_factor = used_gpu_blocks / self.max_gpu_blocks

            # 3. Handle preemptions (Swapping) if KV Cache is overloaded
            # If cache pressure is high (>95%), swap running requests out to CPU (swapped list)
            while gpu_cache_usage_factor > 0.95 and self.running_requests:
                preempted = self.running_requests.pop(0) # Preempt oldest
                self.swapped_requests.append(preempted)
                # Recalculate block usage
                total_blocks_needed = sum((((0 if r["is_prefix_hit"] else r["prompt_len"]) + r["tokens_generated"] + self.block_size - 1) // self.block_size) for r in self.running_requests)
                used_gpu_blocks = min(self.max_gpu_blocks, total_blocks_needed)
                gpu_cache_usage_factor = used_gpu_blocks / self.max_gpu_blocks
                logger.warning(f"Preempted request {preempted['id']} due to KV cache saturation")

            # 4. Schedule new and swapped requests
            # Promote swapped back first if cache pressure allows
            while self.swapped_requests and gpu_cache_usage_factor < 0.75 and len(self.running_requests) < self.max_batch_size:
                swapped_req = self.swapped_requests.pop(0)
                self.running_requests.append(swapped_req)
                # Recalculate
                total_blocks_needed = sum((((0 if r["is_prefix_hit"] else r["prompt_len"]) + r["tokens_generated"] + self.block_size - 1) // self.block_size) for r in self.running_requests)
                used_gpu_blocks = min(self.max_gpu_blocks, total_blocks_needed)
                gpu_cache_usage_factor = used_gpu_blocks / self.max_gpu_blocks

            # Schedule waiting requests
            while self.waiting_requests and gpu_cache_usage_factor < 0.85 and len(self.running_requests) < self.max_batch_size:
                new_req = self.waiting_requests.pop(0)
                new_req["started_time"] = time.time()
                
                # TTFT latency calculation
                if new_req["is_prefix_hit"]:
                    self.num_prefix_cache_hits += 1
                    ttft = random.uniform(0.005, 0.020) # 5-20ms
                else:
                    self.num_prefix_cache_misses += 1
                    # TTFT grows with prompt length: e.g. 50ms base + 0.1ms per token
                    ttft = 0.05 + (new_req["prompt_len"] * 0.0001) + random.uniform(-0.01, 0.02)
                    self.prompt_tokens_total += new_req["prompt_len"]
                
                self.recent_ttfts.append(ttft)
                if len(self.recent_ttfts) > 20:
                    self.recent_ttfts.pop(0)
                
                self.running_requests.append(new_req)
                
                # Recalculate
                total_blocks_needed = sum((((0 if r["is_prefix_hit"] else r["prompt_len"]) + r["tokens_generated"] + self.block_size - 1) // self.block_size) for r in self.running_requests)
                used_gpu_blocks = min(self.max_gpu_blocks, total_blocks_needed)
                gpu_cache_usage_factor = used_gpu_blocks / self.max_gpu_blocks

            # 5. Process execution steps for running requests
            completed_requests = []
            new_generation_tokens = 0
            
            # Simulate generation: each request generates e.g. 20 tokens per second (step)
            # In overload/burst, the Inter-Token Latency (ITL) rises slightly
            base_tokens_per_step = 25
            if scenario == "overload":
                base_tokens_per_step = 15 # Throttling under load
            elif scenario == "rag":
                base_tokens_per_step = 28 # Slightly faster decode for smaller prompts

            for r in self.running_requests:
                tokens_to_gen = min(base_tokens_per_step, r["output_len"] - r["tokens_generated"])
                r["tokens_generated"] += tokens_to_gen
                new_generation_tokens += tokens_to_gen
                self.generation_tokens_total += tokens_to_gen
                
                # Calculate simulated Inter-Token Latency (ITL) for these generated tokens
                # Base is 1s / tokens_to_gen. Let's add some jitter
                if tokens_to_gen > 0:
                    itl = (1.0 / tokens_to_gen) + random.uniform(-0.003, 0.005)
                    self.recent_itls.append(max(0.005, itl))
                    if len(self.recent_itls) > 50:
                        self.recent_itls.pop(0)

                if r["tokens_generated"] >= r["output_len"]:
                    completed_requests.append(r)

            # Remove completed
            for r in completed_requests:
                self.running_requests.remove(r)

            # Cap queues to prevent infinite memory growth in simulator
            if len(self.waiting_requests) > 100:
                self.waiting_requests = self.waiting_requests[-100:]
            if len(self.swapped_requests) > 50:
                self.swapped_requests = self.swapped_requests[-50:]

            # 6. Build the scraped-like metrics payload
            # Prompt and generation tokens/sec
            prompt_throughput = (self.prompt_tokens_total - self.last_prompt_tokens) / dt
            generation_throughput = (self.generation_tokens_total - self.last_gen_tokens) / dt
            
            # Save for next delta
            self.last_prompt_tokens = self.prompt_tokens_total
            self.last_gen_tokens = self.generation_tokens_total

            avg_ttft = sum(self.recent_ttfts) / len(self.recent_ttfts) if self.recent_ttfts else 0.0
            avg_itl = sum(self.recent_itls) / len(self.recent_itls) if self.recent_itls else 0.0

            # Compute hit rate (cumulative vs windowed)
            total_hits = self.num_prefix_cache_hits
            total_misses = self.num_prefix_cache_misses
            prefix_hit_rate = (total_hits / (total_hits + total_misses)) if (total_hits + total_misses) > 0 else 0.0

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
                # Derived helper metrics passed to frontend
                "throughput_prompt_tokens_per_s": round(max(0.0, prompt_throughput), 2),
                "throughput_generation_tokens_per_s": round(max(0.0, generation_throughput), 2),
                "prefix_cache_hit_rate_pct": round(prefix_hit_rate * 100, 2),
                "avg_ttft_ms": round(avg_ttft * 1000, 2),
                "avg_itl_ms": round(avg_itl * 1000, 2)
            }

simulator = VLLMSimulator()

# Background thread to poll metrics (either scrape live URL or step simulator)
def metrics_poller_thread():
    global metrics_history, active_alerts
    while True:
        try:
            with config_lock:
                mode = app_config["mode"]
                vllm_url = app_config["vllm_url"]
                scenario = app_config["scenario"]
                thresholds = app_config["thresholds"]

            snapshot = {}
            if mode == "live":
                # Scrape live Prometheus metrics
                try:
                    response = requests.get(f"{vllm_url}/metrics", timeout=0.8)
                    if response.status_code == 200:
                        raw_metrics = parse_prometheus_metrics(response.text)
                        
                        # Process and derive rates by comparing with last history entry
                        current_time = time.time()
                        
                        # Fetch primary gauges
                        running = raw_metrics.get("vllm:num_requests_running", 0.0)
                        waiting = raw_metrics.get("vllm:num_requests_waiting", 0.0)
                        swapped = raw_metrics.get("vllm:num_requests_swapped", 0.0)
                        
                        gpu_factor = raw_metrics.get("vllm:gpu_cache_usage_factor", 0.0)
                        if gpu_factor == 0.0:
                            gpu_factor = raw_metrics.get("gpu_cache_usage_factor", 0.0) # Fallback key format
                            
                        cpu_factor = raw_metrics.get("vllm:cpu_cache_usage_factor", 0.0)
                        
                        prompt_tot = raw_metrics.get("vllm:prompt_tokens_total", 0.0)
                        gen_tot = raw_metrics.get("vllm:generation_tokens_total", 0.0)
                        
                        prefix_hits = raw_metrics.get("vllm:num_prefix_cache_hits", 0.0)
                        prefix_misses = raw_metrics.get("vllm:num_prefix_cache_misses", 0.0)
                        
                        # Calculate throughput derivatives
                        prompt_throughput = 0.0
                        generation_throughput = 0.0
                        
                        with history_lock:
                            if metrics_history:
                                prev = metrics_history[-1]
                                dt = current_time - prev["timestamp"]
                                if dt > 0:
                                    prompt_throughput = max(0.0, (prompt_tot - prev.get("vllm:prompt_tokens_total", prompt_tot)) / dt)
                                    generation_throughput = max(0.0, (gen_tot - prev.get("vllm:generation_tokens_total", gen_tot)) / dt)

                        # Prefix cache hit rate
                        prefix_hit_rate_pct = 0.0
                        if prefix_hits + prefix_misses > 0:
                            prefix_hit_rate_pct = (prefix_hits / (prefix_hits + prefix_misses)) * 100
                        
                        # Average latencies (approximation from vLLM histograms if possible, otherwise default to 0)
                        # vLLM provides e.g. vllm:time_to_first_token_seconds_sum / vllm:time_to_first_token_seconds_count
                        ttft_sum = raw_metrics.get("vllm:time_to_first_token_seconds_sum", 0.0)
                        ttft_count = raw_metrics.get("vllm:time_to_first_token_seconds_count", 0.0)
                        avg_ttft_ms = (ttft_sum / ttft_count) * 1000 if ttft_count > 0 else 0.0

                        itl_sum = raw_metrics.get("vllm:time_per_output_token_seconds_sum", 0.0)
                        itl_count = raw_metrics.get("vllm:time_per_output_token_seconds_count", 0.0)
                        avg_itl_ms = (itl_sum / itl_count) * 1000 if itl_count > 0 else 0.0

                        snapshot = {
                            "timestamp": current_time,
                            "vllm:num_requests_running": int(running),
                            "vllm:num_requests_waiting": int(waiting),
                            "vllm:num_requests_swapped": int(swapped),
                            "vllm:gpu_cache_usage_factor": round(gpu_factor, 4),
                            "vllm:cpu_cache_usage_factor": round(cpu_factor, 4),
                            "vllm:prompt_tokens_total": prompt_tot,
                            "vllm:generation_tokens_total": gen_tot,
                            "vllm:num_prefix_cache_hits": prefix_hits,
                            "vllm:num_prefix_cache_misses": prefix_misses,
                            "throughput_prompt_tokens_per_s": round(prompt_throughput, 2),
                            "throughput_generation_tokens_per_s": round(generation_throughput, 2),
                            "prefix_cache_hit_rate_pct": round(prefix_hit_rate_pct, 2),
                            "avg_ttft_ms": round(avg_ttft_ms, 2),
                            "avg_itl_ms": round(avg_itl_ms, 2)
                        }
                    else:
                        logger.error(f"Live scrape failed with status code {response.status_code}")
                except Exception as e:
                    logger.error(f"Live scrape connection error: {str(e)}")
                    # Append offline snapshot
                    snapshot = {
                        "timestamp": time.time(),
                        "error": "Failed to connect to live server",
                        "vllm:num_requests_running": 0,
                        "vllm:num_requests_waiting": 0,
                        "vllm:num_requests_swapped": 0,
                        "vllm:gpu_cache_usage_factor": 0.0,
                        "vllm:cpu_cache_usage_factor": 0.0,
                        "throughput_prompt_tokens_per_s": 0.0,
                        "throughput_generation_tokens_per_s": 0.0,
                        "prefix_cache_hit_rate_pct": 0.0,
                        "avg_ttft_ms": 0.0,
                        "avg_itl_ms": 0.0
                    }
            else:
                # Mode is simulated, step simulator
                snapshot = simulator.step(scenario)

            if snapshot:
                # Append to history
                with history_lock:
                    metrics_history.append(snapshot)
                    if len(metrics_history) > MAX_HISTORY_LENGTH:
                        metrics_history.pop(0)

                # Evaluate Alerts
                evaluate_alerts(snapshot, thresholds)

        except Exception as e:
            logger.error(f"Error in metrics poller: {str(e)}")
            
        time.sleep(1.0)

def parse_prometheus_metrics(text: str) -> Dict[str, float]:
    metrics = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        parts = line.split()
        if len(parts) >= 2:
            name_part = parts[0]
            val_part = parts[-1]
            if '{' in name_part:
                name = name_part.split('{')[0]
            else:
                name = name_part
            try:
                metrics[name] = float(val_part)
            except ValueError:
                pass
    return metrics

def evaluate_alerts(snapshot: Dict[str, Any], thresholds: Dict[str, Any]):
    global active_alerts
    if "error" in snapshot:
        add_alert("Server Connection Error", "Unable to scrape vLLM Prometheus metrics endpoint.", "critical")
        return
    else:
        # Clear server connection errors
        remove_alert("Server Connection Error")

    # Check Waiting Queue Size
    waiting = snapshot.get("vllm:num_requests_waiting", 0)
    max_waiting = thresholds.get("max_queue_waiting", 10)
    if waiting > max_waiting:
        add_alert(
            "Queue Saturation", 
            f"Waiting queue size ({waiting}) exceeds threshold ({max_waiting}). Engine is bottlenecked.", 
            "warning" if waiting < max_waiting * 2 else "critical"
        )
    else:
        remove_alert("Queue Saturation")

    # Check KV Cache pressure
    cache_usage = snapshot.get("vllm:gpu_cache_usage_factor", 0.0) * 100
    max_cache = thresholds.get("max_cache_usage", 90.0)
    if cache_usage > max_cache:
        add_alert(
            "KV Cache Pressure", 
            f"GPU KV cache usage ({cache_usage:.1f}%) exceeds threshold ({max_cache}%). High risk of request preemption.", 
            "warning" if cache_usage < 95.0 else "critical"
        )
    else:
        remove_alert("KV Cache Pressure")

    # Check Swapped Requests (Preemptions)
    swapped = snapshot.get("vllm:num_requests_swapped", 0)
    if swapped > 0:
        add_alert(
            "Active Request Preemption", 
            f"There are {swapped} preempted requests swapped out to CPU. Under-provisioned GPU memory.", 
            "critical"
        )
    else:
        remove_alert("Active Request Preemption")

    # Check Inter-Token Latency (ITL)
    itl = snapshot.get("avg_itl_ms", 0.0)
    max_itl = thresholds.get("max_inter_token_latency", 150.0)
    if itl > max_itl:
        add_alert(
            "High Inter-Token Latency", 
            f"Average inter-token latency ({itl:.1f}ms) is higher than SLO threshold ({max_itl}ms).", 
            "warning"
        )
    else:
        remove_alert("High Inter-Token Latency")

def add_alert(title: str, message: str, severity: str):
    with alerts_lock:
        # Avoid duplicate alerts with same title
        for alert in active_alerts:
            if alert["title"] == title:
                alert["message"] = message
                alert["severity"] = severity
                alert["timestamp"] = time.time()
                return
        active_alerts.append({
            "title": title,
            "message": message,
            "severity": severity,
            "timestamp": time.time()
        })
        logger.info(f"ALERT TRIGGERED [{severity.upper()}]: {title} - {message}")

def remove_alert(title: str):
    with alerts_lock:
        for alert in list(active_alerts):
            if alert["title"] == title:
                active_alerts.remove(alert)
                logger.info(f"ALERT CLEARED: {title}")

# Start the background polling thread immediately
poller = Thread(target=metrics_poller_thread, daemon=True)
poller.start()


# --- API Routes ---

@app.get("/api/config")
def get_config():
    with config_lock:
        return app_config

@app.post("/api/config")
def update_config(new_config: Dict[str, Any]):
    global app_config
    with config_lock:
        if "mode" in new_config:
            if new_config["mode"] not in ["simulated", "live"]:
                raise HTTPException(status_code=400, detail="Invalid mode")
            app_config["mode"] = new_config["mode"]
        if "vllm_url" in new_config:
            app_config["vllm_url"] = new_config["vllm_url"].rstrip('/')
        if "scenario" in new_config:
            if new_config["scenario"] not in ["idle", "normal", "burst", "overload", "rag"]:
                raise HTTPException(status_code=400, detail="Invalid scenario")
            app_config["scenario"] = new_config["scenario"]
        if "thresholds" in new_config:
            app_config["thresholds"].update(new_config["thresholds"])
        
        return app_config

@app.get("/api/metrics/history")
def get_metrics_history():
    with history_lock:
        return metrics_history

@app.get("/api/metrics/alerts")
def get_alerts():
    with alerts_lock:
        return active_alerts

# SSE stream for real-time metrics
@app.get("/api/metrics/stream")
async def metrics_stream(request: Request):
    async def event_generator():
        last_sent_timestamp = 0.0
        while True:
            # Check client connection state
            if await request.is_disconnected():
                break

            snapshot = None
            with history_lock:
                if metrics_history:
                    # Send only if new metric is available
                    latest = metrics_history[-1]
                    if latest["timestamp"] > last_sent_timestamp:
                        snapshot = latest
                        last_sent_timestamp = latest["timestamp"]

            if snapshot:
                with alerts_lock:
                    alerts_payload = list(active_alerts)
                with config_lock:
                    current_mode = app_config["mode"]
                    current_scenario = app_config["scenario"]
                
                payload = {
                    "metrics": snapshot,
                    "alerts": alerts_payload,
                    "config": {
                        "mode": current_mode,
                        "scenario": current_scenario
                    }
                }
                yield {
                    "event": "message",
                    "data": json.dumps(payload)
                }

            await asyncio.sleep(0.5)

    return EventSourceResponse(event_generator())

# Prompt Playground: streaming client completions
@app.post("/api/playground")
async def playground_stream(payload: Dict[str, Any]):
    prompt = payload.get("prompt", "")
    if not prompt:
        raise HTTPException(status_code=400, detail="Prompt is required")

    with config_lock:
        mode = app_config["mode"]
        vllm_url = app_config["vllm_url"]

    if mode == "live":
        # Proxy stream request to live vLLM OpenAI completions route
        headers = {"Content-Type": "application/json"}
        vllm_payload = {
            "model": payload.get("model", "qwen"), # vllm resolves automatically
            "messages": [{"role": "user", "content": prompt}],
            "stream": True,
            "logprobs": True,
            "top_logprobs": 2
        }
        
        try:
            # We fetch directly using streaming request
            def live_stream_generator():
                res = requests.post(f"{vllm_url}/v1/chat/completions", json=vllm_payload, headers=headers, stream=True, timeout=5.0)
                if res.status_code != 200:
                    yield json.dumps({"error": f"Live engine responded with error: {res.text}"}) + "\n"
                    return
                for chunk in res.iter_lines():
                    if chunk:
                        chunk_str = chunk.decode("utf-8").strip()
                        if chunk_str.startswith("data: "):
                            data = chunk_str[6:]
                            if data == "[DONE]":
                                break
                            try:
                                data_json = json.loads(data)
                                text = data_json["choices"][0]["delta"].get("content", "")
                                logprobs = data_json["choices"][0].get("logprobs", None)
                                
                                # Send standardized chunk
                                yield json.dumps({
                                    "text": text,
                                    "logprobs": logprobs,
                                    "done": False
                                }) + "\n"
                            except Exception:
                                pass
                yield json.dumps({"done": True}) + "\n"

            return StreamingResponse(live_stream_generator(), media_type="text/event-stream")
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Failed to communicate with live vLLM engine: {str(e)}")
            
    else:
        # Simulated mode: stream a structured response back with delays to look authentic
        async def simulated_stream_generator():
            # Mock reasoning steps followed by answer
            has_thinking = len(prompt) > 8 and random.random() < 0.6
            thinking_steps = [
                "<think>\nAnalyzing request context...",
                "\nEvaluating metrics alignment...",
                "\nRetrieving relevant key-value states...",
                "\nFormulating response based on active simulation...\n</think>\n\n"
            ]
            
            response_text = (
                f"This is a simulated response from the vLLM Serve Monitor dashboard.\n\n"
                f"You submitted the prompt: \"{prompt}\"\n\n"
                f"Currently, the simulator is running in the '{app_config['scenario'].upper()}' scenario. "
                f"Under this workload, the KV Cache usage is at {simulator.step_count % 100}%, and "
                f"we have {len(simulator.running_requests)} running requests. "
                f"Let's output some mock parameters to test parsing stability:\n"
                f"1. Inter-token Latency: ~18ms\n"
                f"2. Time to First Token: ~85ms\n"
                f"3. Serving Health: Optimal\n\n"
                f"Let me know if you would like to trigger a load spike or toggle to a live server deployment!"
            )
            
            # 1. Stream thinking phase
            if has_thinking:
                for step in thinking_steps:
                    yield json.dumps({
                        "text": step,
                        "logprobs": None,
                        "done": False,
                        "stage": "thinking"
                    }) + "\n"
                    await asyncio.sleep(0.3)

            # 2. Stream answer phase
            words = response_text.split(" ")
            for i, word in enumerate(words):
                # Simulated logprobs
                mock_logprobs = None
                if random.random() < 0.3:
                    mock_logprobs = {
                        "content": [
                            {
                                "token": word,
                                "logprob": round(random.uniform(-0.01, -0.5), 4),
                                "top_logprobs": [
                                    {"token": word, "logprob": round(random.uniform(-0.01, -0.5), 4)},
                                    {"token": "alternative", "logprob": round(random.uniform(-1.5, -4.0), 4)}
                                ]
                            }
                        ]
                    }
                
                # Append spacing back except for the last word
                spacer = " " if i < len(words) - 1 else ""
                yield json.dumps({
                    "text": word + spacer,
                    "logprobs": mock_logprobs,
                    "done": False,
                    "stage": "generation"
                }) + "\n"
                # Add delay matching ITL
                await asyncio.sleep(0.04)
                
            yield json.dumps({"done": True}) + "\n"

        return StreamingResponse(simulated_stream_generator(), media_type="text/event-stream")


# Mount static files to serve dashboard frontend
app.mount("/", StaticFiles(directory="static", html=True), name="static")

if __name__ == "__main__":
    logger.info("Starting vLLM Serve Monitor on http://localhost:8001")
    uvicorn.run(app, host="0.0.0.0", port=8001)
