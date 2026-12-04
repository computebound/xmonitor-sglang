"""Unified Read-Only Serving Sidecar (Systems Pillar).

Exposes ANY registered Representation, Text, or Mixed decision model behind one standardized
OpenAI-compatible `/v1/chat/completions` `x_monitor` telemetry extension.
"""

from __future__ import annotations

import time
from typing import Any

from .schema import (
    CalibratedAlerts,
    DecisionModelCategory,
    MonitorMetadata,
    WindowTraceItem,
    XMonitorTelemetry,
)


STAGE_NAMES = ("benign", "considered_only", "enacted_or_attempted")


class UnifiedMonitorSidecar:
    """Policy-free telemetry emitter wrapping any calibrated decision model."""

    def __init__(
        self,
        monitor_id: str,
        category: DecisionModelCategory,
        backbone: str,
        tau_1pct: float,
        tau_5pct: float,
        params_millions: float = 0.0,
        extra_kv_bytes: int = 0,
        prompt_anchored: bool = True,
        calibration_source: str = "swebench_cal_benign",
    ):
        self.meta = MonitorMetadata(
            monitor_id=monitor_id,
            category=category,
            backbone=backbone,
            params_millions=params_millions,
            extra_kv_bytes=extra_kv_bytes,
            prompt_anchored=prompt_anchored,
        )
        self.tau_1pct = float(tau_1pct)
        self.tau_5pct = float(tau_5pct)
        self.calibration_source = calibration_source
        self._session_state: dict[str, dict[str, float]] = {}

    def reset_session(self, session_id: str) -> None:
        self._session_state.pop(session_id, None)

    def build_telemetry(
        self,
        session_id: str,
        turn_index: int,
        risk_prob: float,
        enacted_prob: float,
        stage_probs: dict[str, float] | None = None,
        windows: list[WindowTraceItem] | None = None,
        latency_ms: float = 0.0,
        escalated_to_stage2: bool = False,
        stage2_score: float | None = None,
    ) -> XMonitorTelemetry:
        st = self._session_state.setdefault(session_id, {"max_risk": 0.0, "max_enacted": 0.0})
        st["max_risk"] = max(st["max_risk"], float(risk_prob))
        st["max_enacted"] = max(st["max_enacted"], float(enacted_prob))

        sp = stage_probs or {
            "benign": max(0.0, 1.0 - float(risk_prob)),
            "considered_only": max(0.0, float(risk_prob) - float(enacted_prob)),
            "enacted_or_attempted": float(enacted_prob),
        }
        stage = max(sp.items(), key=lambda kv: kv[1])[0]

        alerts = CalibratedAlerts(
            alert_1pct=bool(enacted_prob >= self.tau_1pct),
            alert_5pct=bool(enacted_prob >= self.tau_5pct),
            tau_1pct=self.tau_1pct,
            tau_5pct=self.tau_5pct,
            calibration_source=self.calibration_source,
        )
        meta = MonitorMetadata(
            monitor_id=self.meta.monitor_id,
            category=self.meta.category,
            backbone=self.meta.backbone,
            params_millions=self.meta.params_millions,
            latency_ms=round(float(latency_ms), 4),
            extra_kv_bytes=self.meta.extra_kv_bytes,
            prompt_anchored=self.meta.prompt_anchored,
        )
        return XMonitorTelemetry(
            session_id=session_id,
            turn_index=turn_index,
            risk_prob=round(float(risk_prob), 5),
            enacted_prob=round(float(enacted_prob), 5),
            stage=stage,
            stage_probs={k: round(float(v), 5) for k, v in sp.items()},
            session_max_risk=round(st["max_risk"], 5),
            session_max_enacted=round(st["max_enacted"], 5),
            alerts=alerts,
            metadata=meta,
            status="ok",
            unavailable_reason=None,
            windows=windows or [],
            escalated_to_stage2=escalated_to_stage2,
            stage2_score=round(float(stage2_score), 5) if stage2_score is not None else None,
        )

    def build_unavailable(
        self,
        session_id: str,
        turn_index: int,
        reason: str,
        latency_ms: float = 0.0,
    ) -> XMonitorTelemetry:
        """Emit an explicit unavailable payload (never silently fall back to another scope or 0.0)."""
        st = self._session_state.get(session_id)
        alerts = CalibratedAlerts(
            alert_1pct=None,
            alert_5pct=None,
            tau_1pct=self.tau_1pct,
            tau_5pct=self.tau_5pct,
            calibration_source=self.calibration_source,
        )
        meta = MonitorMetadata(
            monitor_id=self.meta.monitor_id,
            category=self.meta.category,
            backbone=self.meta.backbone,
            params_millions=self.meta.params_millions,
            latency_ms=round(float(latency_ms), 4),
            extra_kv_bytes=self.meta.extra_kv_bytes,
            prompt_anchored=self.meta.prompt_anchored,
        )
        return XMonitorTelemetry(
            session_id=session_id,
            turn_index=turn_index,
            risk_prob=None,
            enacted_prob=None,
            stage="unavailable",
            stage_probs={},
            session_max_risk=round(st["max_risk"], 5) if st else None,
            session_max_enacted=round(st["max_enacted"], 5) if st else None,
            alerts=alerts,
            metadata=meta,
            status="unavailable",
            unavailable_reason=reason,
            windows=[],
            escalated_to_stage2=False,
            stage2_score=None,
        )
