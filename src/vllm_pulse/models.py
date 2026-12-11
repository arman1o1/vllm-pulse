"""Pydantic v2 data models for vLLM Pulse configuration, alerts, and API payloads."""

from __future__ import annotations

from typing import Literal
from urllib.parse import urlparse

from pydantic import BaseModel, ConfigDict, Field, field_validator

ConnectionMode = Literal["simulated", "live"]
SimulationScenario = Literal["idle", "normal", "burst", "overload", "rag"]
AlertSeverity = Literal["warning", "critical"]


def _validate_http_url(value: str) -> str:
    cleaned = value.strip().rstrip("/")
    parsed = urlparse(cleaned)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError("vllm_url must be a valid http:// or https:// URL")
    return cleaned


class ThresholdsConfig(BaseModel):
    """SLO alert thresholds."""

    model_config = ConfigDict(extra="forbid")

    max_queue_waiting: int = Field(default=10, ge=0, le=100_000)
    max_cache_usage: float = Field(default=90.0, ge=0.0, le=100.0)
    max_inter_token_latency: float = Field(default=150.0, ge=0.0, le=60_000.0)


class ThresholdsUpdate(BaseModel):
    """Partial update payload for alert thresholds."""

    model_config = ConfigDict(extra="forbid")

    max_queue_waiting: int | None = Field(default=None, ge=0, le=100_000)
    max_cache_usage: float | None = Field(default=None, ge=0.0, le=100.0)
    max_inter_token_latency: float | None = Field(default=None, ge=0.0, le=60_000.0)


class MonitorConfig(BaseModel):
    """Runtime monitor configuration."""

    model_config = ConfigDict(extra="forbid")

    mode: ConnectionMode = "simulated"
    vllm_url: str = "http://localhost:8000"
    scenario: SimulationScenario = "normal"
    thresholds: ThresholdsConfig = Field(default_factory=ThresholdsConfig)

    @field_validator("vllm_url")
    @classmethod
    def validate_vllm_url(cls, value: str) -> str:
        return _validate_http_url(value)


class ConfigUpdate(BaseModel):
    """Partial update payload for POST /api/config."""

    model_config = ConfigDict(extra="forbid")

    mode: ConnectionMode | None = None
    vllm_url: str | None = None
    scenario: SimulationScenario | None = None
    thresholds: ThresholdsUpdate | None = None

    @field_validator("vllm_url")
    @classmethod
    def validate_vllm_url(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _validate_http_url(value)


class AlertItem(BaseModel):
    """Active SLO alert item."""

    title: str
    message: str
    severity: AlertSeverity
    timestamp: float


class PlaygroundRequest(BaseModel):
    """Prompt payload for POST /api/playground."""

    prompt: str = Field(..., min_length=1, max_length=32_000)
    model: str = Field(default="qwen", min_length=1, max_length=256)

    @field_validator("prompt")
    @classmethod
    def validate_non_empty_prompt(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Prompt must not be empty or whitespace-only")
        return value


class HealthResponse(BaseModel):
    """Response schema for GET /api/health."""

    status: Literal["ok"] = "ok"
    mode: ConnectionMode
    scenario: SimulationScenario
    history_points: int
    active_alerts: int
