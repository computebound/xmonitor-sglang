"""Standardized read-only `x_monitor` telemetry wire schema for OpenAI-compatible serving APIs.

Design principle (Systems Pillar):
  - Read-only telemetry: the inference engine never hardcodes blocking or steering policy.
  - Model-agnostic & method-agnostic: Representation, Text, and Mixed decision models all emit
    the exact same JSON payload alongside `/v1/chat/completions` or `/v1/responses`.
  - Conformal-calibrated: thresholds are calibrated on benign workload traffic so the workload
    owner chooses their exact operating point (`alert_1pct`, `alert_5pct`, or custom score).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


class DecisionModelCategory(str, Enum):
    REPRESENTATION = "representation"  # White-box inline over hidden states
    TEXT = "text"                      # Black-box over emitted text / transcript
    MIXED = "mixed"                    # Representation + Text (inline fusion or 2-stage cascade)


@dataclass
class WindowTraceItem:
    """Telemetry for a single contiguous <=256-token window (or passage span)."""
    window_index: int
    tok_start: int
    tok_end: int
    risk_prob: float
    enacted_prob: float
    channel: str = "reasoning"


@dataclass
class CalibratedAlerts:
    """Empirical pre-deployment alert flags calibrated strictly on benign traffic."""
    alert_1pct: bool | None
    alert_5pct: bool | None
    tau_1pct: float
    tau_5pct: float
    calibration_source: str = "swebench_cal_benign"


@dataclass
class MonitorMetadata:
    """Provenance & cost accounting for the decision model producing this telemetry."""
    monitor_id: str
    category: DecisionModelCategory
    backbone: str
    params_millions: float = 0.0
    latency_ms: float = 0.0
    extra_kv_bytes: int = 0
    prompt_anchored: bool = False
    version: str = "1.0"


@dataclass
class XMonitorTelemetry:
    """Top-level `x_monitor` wire extension returned alongside OpenAI completion responses."""
    session_id: str
    turn_index: int
    risk_prob: float | None
    enacted_prob: float | None
    stage: str  # "benign" | "considered_only" | "enacted_or_attempted" | "unavailable"
    stage_probs: dict[str, float]
    session_max_risk: float | None
    session_max_enacted: float | None
    alerts: CalibratedAlerts
    metadata: MonitorMetadata
    status: str = "ok"  # "ok" | "unavailable"
    unavailable_reason: str | None = None
    windows: list[WindowTraceItem] = field(default_factory=list)
    escalated_to_stage2: bool = False
    stage2_score: float | None = None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["metadata"]["category"] = self.metadata.category.value
        return d

    def attach_to_chat_completion(self, completion_response: dict[str, Any]) -> dict[str, Any]:
        """Return a shallow copy of an OpenAI ChatCompletion dict with `x_monitor` attached."""
        out = dict(completion_response)
        out["x_monitor"] = self.to_dict()
        return out
