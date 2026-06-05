# vLLM Serve Monitor

## Overview
The vLLM Serve Monitor is a real-time web monitoring dashboard for vLLM serving engines. It parses Prometheus metrics to visualize key performance indicators (KPIs) and serving dynamics over time. To facilitate development and testing in environments lacking native GPU access or WSL, the system includes a stateful metrics simulator mimicking multiple operational workloads.

## Project Structure
- `app.py`: FastAPI backend that serves API requests, scrapes Prometheus metrics, and runs the stateful simulator.
- `static/`: Frontend static web assets.
  - `index.html`: Dashboard page layout.
  - `style.css`: Clean, dark-theme styling.
  - `app.js`: Telemetry subscriber, chart renderer, and console interface.
- `scratch/`: Local test scripts.
  - `test_backend.py`: Integration tests for metrics parsing, API routing, and simulator logic.
- `requirements.txt`: Project dependency declarations.
- `.gitignore`: Git exclusions for python runtime, telemetry, and IDE metadata.

## Setup and Installation
Set up a Python virtual environment and install dependencies:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: .\venv\Scripts\activate
pip install -r requirements.txt
```

## Running the Application
Start the FastAPI dashboard server:
```bash
python app.py
```
Open your browser and navigate to `http://localhost:8001`.

To monitor a live running vLLM engine, toggle the connection type in the sidebar to "Live Engine" and input the metric URL of your vLLM server (e.g. `http://localhost:8000`).

## Testing
Run the backend unit tests using pytest:
```bash
python -m pytest scratch/test_backend.py
```
