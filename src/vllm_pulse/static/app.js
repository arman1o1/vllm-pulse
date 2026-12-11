// Global state variables
let connectionMode = 'simulated';
let activeScenario = 'normal';
let alertThresholds = {
    max_queue_waiting: 10,
    max_cache_usage: 90,
    max_inter_token_latency: 150
};

// Data history containers (stores last 30 snapshots for rolling charts)
const MAX_HISTORY_POINTS = 30;
let timeLabels = [];
let runningHistory = [];
let waitingHistory = [];
let swappedHistory = [];
let gpuCacheHistory = [];
let cpuCacheHistory = [];
let prefillThroughputHistory = [];
let decodeThroughputHistory = [];

// ApexCharts Instances
let chartConcurrency = null;
let chartCachePressure = null;
let chartThroughput = null;

// SSE Source
let eventSource = null;

// Playground Variables
let isStreaming = false;
let accumulatedText = "";
let latestLogprobs = [];

// Initialize Dashboard on DOM Load
document.addEventListener("DOMContentLoaded", () => {
    initCharts();
    fetchConfig();
    fetchHistoryAndPopulate();
    startSSEMetrics();
    updateThresholdsDisplay();
});

// Initialize ApexCharts
function initCharts() {
    const commonChartOptions = {
        chart: {
            height: '100%',
            toolbar: { show: false },
            zoom: { enabled: false },
            foreColor: '#64748b',
            fontFamily: 'Inter, sans-serif'
        },
        grid: {
            borderColor: 'rgba(255, 255, 255, 0.04)',
            strokeDashArray: 3,
            xaxis: { lines: { show: false } },
            yaxis: { lines: { show: true } }
        },
        stroke: {
            curve: 'smooth',
            width: 2
        },
        tooltip: {
            theme: 'dark',
            x: { show: false }
        },
        xaxis: {
            labels: { show: false }
        }
    };

    // Concurrency Chart (Running, Waiting, Swapped)
    chartConcurrency = new ApexCharts(document.querySelector("#chart-concurrency"), {
        ...commonChartOptions,
        chart: {
            ...commonChartOptions.chart,
            type: 'line'
        },
        series: [
            { name: 'Running Requests', data: [] },
            { name: 'Waiting requests', data: [] },
            { name: 'Swapped requests', data: [] }
        ],
        colors: ['#6366f1', '#f59e0b', '#ef4444'],
        yaxis: {
            title: { text: 'Requests' },
            min: 0,
            forceNiceScale: true
        }
    });
    chartConcurrency.render();

    // Cache Pressure Chart (GPU % Cache Usage)
    chartCachePressure = new ApexCharts(document.querySelector("#chart-cache-pressure"), {
        ...commonChartOptions,
        chart: {
            ...commonChartOptions.chart,
            type: 'area'
        },
        series: [
            { name: 'GPU Cache Usage', data: [] }
        ],
        colors: ['#a855f7'],
        fill: {
            type: 'gradient',
            gradient: {
                shadeIntensity: 1,
                opacityFrom: 0.4,
                opacityTo: 0.05,
                stops: [0, 90, 100]
            }
        },
        yaxis: {
            title: { text: 'Usage (%)' },
            min: 0,
            max: 100
        }
    });
    chartCachePressure.render();

    // Throughput Chart (Prefill vs Decode tokens/s)
    chartThroughput = new ApexCharts(document.querySelector("#chart-throughput"), {
        ...commonChartOptions,
        chart: {
            ...commonChartOptions.chart,
            type: 'area'
        },
        series: [
            { name: 'Prompt Throughput (Prefill)', data: [] },
            { name: 'Generation Throughput (Decode)', data: [] }
        ],
        colors: ['#3b82f6', '#10b981'],
        fill: {
            type: 'gradient',
            gradient: {
                shadeIntensity: 1,
                opacityFrom: 0.3,
                opacityTo: 0.02
            }
        },
        yaxis: {
            title: { text: 'Tokens / Sec' },
            min: 0,
            forceNiceScale: true
        }
    });
    chartThroughput.render();
}

// Fetch global backend configuration
async function fetchConfig() {
    try {
        const response = await fetch('/api/config');
        const config = await response.json();
        
        connectionMode = config.mode;
        activeScenario = config.scenario;
        alertThresholds = config.thresholds;
        const urlInput = document.querySelector("#input-vllm-url");
        if (urlInput && config.vllm_url) {
            urlInput.value = config.vllm_url;
        }

        // Update UI state
        updateSidebarControlsUI();
    } catch (err) {
        console.error("Failed to load config: ", err);
    }
}

// Fetch historical metric points to pre-fill charts on load
async function fetchHistoryAndPopulate() {
    try {
        const response = await fetch('/api/metrics/history');
        const history = await response.json();
        if (!history || history.length === 0) return;

        // Keep last 30 points
        const recent = history.slice(-MAX_HISTORY_POINTS);
        
        timeLabels = recent.map(p => formatTime(p.timestamp));
        runningHistory = recent.map(p => p["vllm:num_requests_running"]);
        waitingHistory = recent.map(p => p["vllm:num_requests_waiting"]);
        swappedHistory = recent.map(p => p["vllm:num_requests_swapped"]);
        gpuCacheHistory = recent.map(p => p["vllm:gpu_cache_usage_factor"] * 100);
        prefillThroughputHistory = recent.map(p => p["throughput_prompt_tokens_per_s"]);
        decodeThroughputHistory = recent.map(p => p["throughput_generation_tokens_per_s"]);

        updateCharts();
    } catch (err) {
        console.error("Failed to fetch metric history: ", err);
    }
}

// Subscribe to SSE Metrics Endpoint
function startSSEMetrics() {
    if (eventSource) {
        eventSource.close();
    }

    eventSource = new EventSource('/api/metrics/stream');

    eventSource.onmessage = (event) => {
        const data = JSON.parse(event.data);
        const metrics = data.metrics;
        const alerts = data.alerts;
        const currentConfig = data.config;

        // Synced scenarios / connection types from backend
        connectionMode = currentConfig.mode;
        activeScenario = currentConfig.scenario;
        updateSidebarControlsUI();

        // Process snapshot values
        processMetricsSnapshot(metrics);
        renderAlerts(alerts);
        updateKPIStyles(metrics, alerts);
    };

    eventSource.onerror = (err) => {
        console.error("SSE stream error, reconnecting: ", err);
        updateStatusFooterOffline();
    };
}

// Process metrics and push to histories
function processMetricsSnapshot(m) {
    const timestampStr = formatTime(m.timestamp);
    
    // Add item and cap length
    timeLabels.push(timestampStr);
    runningHistory.push(m["vllm:num_requests_running"]);
    waitingHistory.push(m["vllm:num_requests_waiting"]);
    swappedHistory.push(m["vllm:num_requests_swapped"]);
    gpuCacheHistory.push(m["vllm:gpu_cache_usage_factor"] * 100);
    prefillThroughputHistory.push(m["throughput_prompt_tokens_per_s"]);
    decodeThroughputHistory.push(m["throughput_generation_tokens_per_s"]);

    if (timeLabels.length > MAX_HISTORY_POINTS) {
        timeLabels.shift();
        runningHistory.shift();
        waitingHistory.shift();
        swappedHistory.shift();
        gpuCacheHistory.shift();
        prefillThroughputHistory.shift();
        decodeThroughputHistory.shift();
    }

    // Update charts
    updateCharts();

    // Update numerical KPIs
    document.querySelector("#kpi-val-running").innerText = m["vllm:num_requests_running"];
    document.querySelector("#kpi-val-waiting").innerText = m["vllm:num_requests_waiting"];
    
    const cachePct = m["vllm:gpu_cache_usage_factor"] * 100;
    document.querySelector("#kpi-val-cache").innerText = `${cachePct.toFixed(1)}%`;
    document.querySelector("#kpi-bar-cache").style.width = `${cachePct}%`;

    const totalThroughput = m["throughput_generation_tokens_per_s"];
    document.querySelector("#kpi-val-throughput").innerText = totalThroughput.toFixed(1);

    // Update Radial Gauge for Prefix Cache Hit Rate
    const hitRate = m["prefix_cache_hit_rate_pct"];
    document.querySelector("#hit-rate-val").innerText = `${hitRate.toFixed(0)}%`;
    const radialElement = document.querySelector("#hit-rate-radial");
    radialElement.style.borderTopColor = hitRate > 70 ? 'var(--color-success)' : hitRate > 30 ? 'var(--accent-purple)' : 'var(--accent-indigo)';

    // Update latencies text
    document.querySelector("#val-avg-ttft").innerText = `${m["avg_ttft_ms"].toFixed(0)} ms`;
    document.querySelector("#val-avg-itl").innerText = `${m["avg_itl_ms"].toFixed(1)} ms`;

    // Connection indicator text
    const statusText = connectionMode === 'simulated' 
        ? `Simulating (${activeScenario.toUpperCase()})` 
        : `Connected (LIVE)`;
    
    document.querySelector("#status-connection-text").innerText = statusText;
    
    const dot = document.querySelector("#status-connection-dot");
    dot.className = "status-dot green pulse";
    
    if (m.error) {
        dot.className = "status-dot red pulse";
        document.querySelector("#status-connection-text").innerText = "Offline (ERROR)";
    }
}

// Redraw chart components
function updateCharts() {
    if (chartConcurrency) {
        chartConcurrency.updateSeries([
            { name: 'Running Requests', data: runningHistory },
            { name: 'Waiting Requests', data: waitingHistory },
            { name: 'Swapped Requests', data: swappedHistory }
        ]);
    }
    
    if (chartCachePressure) {
        chartCachePressure.updateSeries([
            { name: 'GPU Cache Usage', data: gpuCacheHistory }
        ]);
    }

    if (chartThroughput) {
        chartThroughput.updateSeries([
            { name: 'Prompt Throughput (Prefill)', data: prefillThroughputHistory },
            { name: 'Generation Throughput (Decode)', data: decodeThroughputHistory }
        ]);
    }
}

// Render active alerts list
function renderAlerts(alerts) {
    const container = document.querySelector("#alerts-log");
    const countBadge = document.querySelector("#active-alert-count");
    
    countBadge.innerText = `${alerts.length} Active`;
    countBadge.className = alerts.length === 0 ? 'alert-badge-count healthy' : 'alert-badge-count';

    if (alerts.length === 0) {
        container.innerHTML = `
            <div class="empty-alerts">
                <i class="fa-solid fa-circle-check"></i>
                <p>No active SLO violations. Server is operating within parameters.</p>
            </div>
        `;
        return;
    }

    let html = "";
    alerts.forEach(alert => {
        const timeStr = new Date(alert.timestamp * 1000).toLocaleTimeString();
        const severityClass = alert.severity === 'critical' ? 'critical' : 'warning';
        const icon = alert.severity === 'critical' ? 'fa-triangle-exclamation' : 'fa-triangle-exclamation';
        
        html += `
            <div class="alert-item ${severityClass}">
                <i class="fa-solid ${icon} alert-item-icon"></i>
                <div class="alert-item-content">
                    <h4>${escapeHtml(alert.title)}</h4>
                    <p>${escapeHtml(alert.message)}</p>
                    <span class="alert-item-time"><i class="fa-regular fa-clock"></i> ${timeStr}</span>
                </div>
            </div>
        `;
    });
    
    container.innerHTML = html;
}

// Style metrics KPI cards dynamically under alert conditions
function updateKPIStyles(metrics, alerts) {
    const runningCard = document.querySelector("#kpi-running");
    const waitingCard = document.querySelector("#kpi-waiting");
    const cacheCard = document.querySelector("#kpi-cache");
    const throughputCard = document.querySelector("#kpi-throughput");

    // Clear alert classes first
    [runningCard, waitingCard, cacheCard, throughputCard].forEach(c => c.classList.remove('alert-triggered'));

    alerts.forEach(alert => {
        if (alert.title === "Queue Saturation" || alert.title === "Active Request Preemption") {
            waitingCard.classList.add('alert-triggered');
        }
        if (alert.title === "KV Cache Pressure") {
            cacheCard.classList.add('alert-triggered');
        }
        if (alert.title === "Server Connection Error") {
            [runningCard, waitingCard, cacheCard, throughputCard].forEach(c => c.classList.add('alert-triggered'));
        }
    });
}

// Fallback status indicator if offline
function updateStatusFooterOffline() {
    document.querySelector("#status-connection-text").innerText = "Offline (RECONNECTING)";
    document.querySelector("#status-connection-dot").className = "status-dot red pulse";
}

// Side controls utility updates
function updateSidebarControlsUI() {
    const btnSim = document.querySelector("#btn-mode-sim");
    const btnLive = document.querySelector("#btn-mode-live");
    const livePanel = document.querySelector("#live-config-panel");
    const simPanel = document.querySelector("#sim-config-panel");

    if (connectionMode === 'simulated') {
        btnSim.classList.add('active');
        btnLive.classList.remove('active');
        livePanel.className = "hidden-panel";
        simPanel.className = "control-group";
        document.querySelector("#select-scenario").value = activeScenario;
    } else {
        btnLive.classList.add('active');
        btnSim.classList.remove('active');
        livePanel.className = "hidden-panel visible";
        simPanel.className = "control-group hidden-panel";
    }

    // Set values for thresholds input in sliders
    document.querySelector("#threshold-queue").value = alertThresholds.max_queue_waiting;
    document.querySelector("#threshold-cache").value = alertThresholds.max_cache_usage;
    document.querySelector("#threshold-itl").value = alertThresholds.max_inter_token_latency;
    updateThresholdsDisplay();
}

// Handle Connection Mode changes
async function setConnectionMode(mode) {
    connectionMode = mode;
    try {
        const response = await fetch('/api/config', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ mode: mode })
        });
        const config = await response.json();
        connectionMode = config.mode;
        activeScenario = config.scenario;
        updateSidebarControlsUI();
        startSSEMetrics();
    } catch (err) {
        console.error("Failed to set connection mode: ", err);
    }
}

// Save Live metrics URL
async function saveLiveConfig() {
    const url = document.querySelector("#input-vllm-url").value;
    try {
        const response = await fetch('/api/config', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ vllm_url: url })
        });
        if (!response.ok) {
            console.error("Invalid vLLM URL:", await response.text());
            return;
        }
        showTemporaryButtonSuccess("#btn-save-url");
        startSSEMetrics();
    } catch (err) {
        console.error("Failed to save live URL: ", err);
    }
}

// Handle Simulator Scenario Switch
async function changeScenario() {
    const scenario = document.querySelector("#select-scenario").value;
    try {
        const response = await fetch('/api/config', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ scenario: scenario })
        });
        const config = await response.json();
        activeScenario = config.scenario;
        
        // Reset histories to prevent chart confusion between vastly different loads
        timeLabels = [];
        runningHistory = [];
        waitingHistory = [];
        swappedHistory = [];
        gpuCacheHistory = [];
        prefillThroughputHistory = [];
        decodeThroughputHistory = [];
        updateCharts();
    } catch (err) {
        console.error("Failed to change scenario: ", err);
    }
}

// Update Threshold displays
function updateThresholdsDisplay() {
    const qVal = document.querySelector("#threshold-queue").value;
    const cVal = document.querySelector("#threshold-cache").value;
    const iVal = document.querySelector("#threshold-itl").value;

    document.querySelector("#val-threshold-queue").innerText = qVal;
    document.querySelector("#val-threshold-cache").innerText = `${cVal}%`;
    document.querySelector("#val-threshold-itl").innerText = `${iVal}ms`;
}

// Submit thresholds to backend
async function saveThresholds() {
    const qVal = parseInt(document.querySelector("#threshold-queue").value);
    const cVal = parseFloat(document.querySelector("#threshold-cache").value);
    const iVal = parseFloat(document.querySelector("#threshold-itl").value);

    try {
        const response = await fetch('/api/config', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                thresholds: {
                    max_queue_waiting: qVal,
                    max_cache_usage: cVal,
                    max_inter_token_latency: iVal
                }
            })
        });
        const config = await response.json();
        alertThresholds = config.thresholds;
        
        // Visual indicator that it saved
        const btn = document.querySelector(".save-thresholds-btn");
        btn.innerHTML = `<i class="fa-solid fa-circle-check"></i> Applied!`;
        setTimeout(() => {
            btn.innerHTML = `<i class="fa-solid fa-floppy-disk"></i> Apply Thresholds`;
        }, 1500);
    } catch (err) {
        console.error("Failed to save thresholds: ", err);
    }
}

// Helper to show visual success on save buttons
function showTemporaryButtonSuccess(btnSelector) {
    const btn = document.querySelector(btnSelector);
    const originalHTML = btn.innerHTML;
    btn.innerHTML = `<i class="fa-solid fa-circle-check"></i>`;
    btn.style.backgroundColor = "var(--color-success)";
    setTimeout(() => {
        btn.innerHTML = originalHTML;
        btn.style.backgroundColor = "";
    }, 1200);
}

// --- Prompt Playground Streaming ---

function handlePlaygroundKey(e) {
    if (e.key === 'Enter') {
        sendPrompt();
    }
}

async function sendPrompt() {
    const inputEl = document.querySelector("#playground-input");
    const outputEl = document.querySelector("#playground-output");
    const statusLbl = document.querySelector("#playground-status-lbl");
    const ttftEl = document.querySelector("#pg-ttft");
    const speedEl = document.querySelector("#pg-speed");
    const countEl = document.querySelector("#pg-count");
    const inspectorEl = document.querySelector("#logprob-inspector");
    const prompt = inputEl.value.trim();

    if (!prompt || isStreaming) return;

    // UI reset
    isStreaming = true;
    inputEl.value = "";
    outputEl.innerHTML = "";
    accumulatedText = "";
    let thinkingText = "";
    latestLogprobs = [];
    statusLbl.innerText = "Streaming...";
    statusLbl.className = "playground-status streaming";
    
    ttftEl.innerText = "Calculating...";
    speedEl.innerText = "-";
    countEl.innerText = "0";
    inspectorEl.classList.add("hidden");

    let startTime = performance.now();
    let ttftTime = null;
    let tokenCount = 0;

    try {
        const response = await fetch('/api/playground', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ prompt: prompt })
        });

        if (!response.body) {
            throw new Error("No readable body stream");
        }

        if (!response.ok) {
            throw new Error(`Request failed (${response.status})`);
        }

        const reader = response.body.getReader();
        const decoder = new TextDecoder("utf-8");
        let streamBuffer = "";

        while (true) {
            const { done, value } = await reader.read();
            if (done) {
                streamBuffer += decoder.decode();
            } else {
                streamBuffer += decoder.decode(value, { stream: true });
            }

            const lines = streamBuffer.split("\n");
            streamBuffer = done ? "" : (lines.pop() || "");

            for (const line of lines) {
                if (!line.trim()) continue;
                
                try {
                    const chunkData = JSON.parse(line);
                    
                    if (chunkData.error) {
                        throw new Error(chunkData.error);
                    }
                    if (chunkData.done) {
                        break;
                    }

                    // Calculate TTFT on first token received
                    if (ttftTime === null) {
                        ttftTime = performance.now() - startTime;
                        ttftEl.innerText = `${ttftTime.toFixed(0)} ms`;
                    }

                    tokenCount++;
                    
                    // Render streaming text
                    const newText = chunkData.text;
                    const stage = chunkData.stage; // 'thinking' or 'generation'

                    if (stage === "thinking") {
                        thinkingText += newText.replace(/<\/?think>/g, '');
                    } else {
                        accumulatedText += newText;
                    }

                    // Render combined output
                    let finalHTML = "";
                    if (thinkingText) {
                        finalHTML += `<span class="thinking">${formatOutputText(thinkingText)}</span>`;
                    }
                    if (accumulatedText) {
                        if (thinkingText) finalHTML += "<br>";
                        finalHTML += formatOutputText(accumulatedText);
                    }
                    outputEl.innerHTML = finalHTML;

                    // Save logprobs
                    if (chunkData.logprobs) {
                        latestLogprobs.push(chunkData.logprobs);
                    }

                    // Scroll console to bottom
                    const consoleContainer = document.querySelector(".console-output-container");
                    consoleContainer.scrollTop = consoleContainer.scrollHeight;

                    // Update token metrics
                    countEl.innerText = tokenCount;
                    const totalTimeS = (performance.now() - startTime) / 1000;
                    const speed = tokenCount / totalTimeS;
                    speedEl.innerText = `${speed.toFixed(1)} tok/s`;

                } catch (e) {
                    if (e instanceof SyntaxError) {
                        continue;
                    }
                    throw e;
                }
            }
            if (done) break;
        }
        
        // Streaming finished
        statusLbl.innerText = "Completed";
        statusLbl.className = "playground-status";
        isStreaming = false;

        // Render logprobs if available
        if (latestLogprobs.length > 0) {
            renderLogprobsTooltip();
            inspectorEl.classList.remove("hidden");
        }

    } catch (err) {
        outputEl.innerHTML = `<span style="color:var(--color-danger)">Playground error: ${escapeHtml(err.message)}</span>`;
        statusLbl.innerText = "Error";
        statusLbl.className = "playground-status";
        isStreaming = false;
    }
}

// Escape HTML entities before inserting dynamic text into the DOM
function escapeHtml(text) {
    return String(text ?? "")
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;")
        .replace(/'/g, "&#39;");
}

// Convert markdown-ish newlines to <br> for simple HTML display in playground
function formatOutputText(text) {
    return text
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/\n/g, "<br>");
}

// Parse logprobs into visual list
function renderLogprobsTooltip() {
    const contentEl = document.querySelector("#logprob-tooltip-content");
    let html = "Token Logprobs:\n";
    
    // Pick a subset of interesting tokens (last 5 or random)
    const samples = latestLogprobs.slice(-5);
    samples.forEach(lp => {
        if (lp.content && lp.content.length > 0) {
            const tokenMeta = lp.content[0];
            const token = tokenMeta.token;
            const logprob = tokenMeta.logprob;
            const prob = Math.exp(logprob) * 100;
            html += `\n"${token}": ${prob.toFixed(1)}% (log: ${logprob.toFixed(2)})`;
            
            if (tokenMeta.top_logprobs && tokenMeta.top_logprobs.length > 1) {
                const alt = tokenMeta.top_logprobs[1];
                html += `\n  └ alt: "${alt.token}" (${(Math.exp(alt.logprob)*100).toFixed(0)}%)`;
            }
        }
    });
    
    contentEl.innerText = html;
}

function toggleLogprobsTooltip() {
    const contentEl = document.querySelector("#logprob-tooltip-content");
    contentEl.classList.toggle("hidden");
}

// Utility formatting helpers
function formatTime(epochFloat) {
    const d = new Date(epochFloat * 1000);
    return d.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit', hour12: false });
}
