"""Regression tests enforcing strict scope contract on SGLangXMonitorRuntime.

Specifically prevents silent regression back to the Draft v2 CUDA-graph decode bypass bug:
  1. Requesting `score_scope="assistant"` with prefill prompt windows present and ZERO decode
     windows MUST return `status == "unavailable"`, `enacted_prob is None`, `risk_prob is None`,
     and `alerts["alert_1pct"] is None` — NEVER falling back to `prompt_only` or `0.0`!
  2. Applies identically to both DoM (`Goodfire_DoM_MultiLayer_Cal`) and neural (`Causal-5L DualTurn0`) paths.
  3. Requesting `score_scope="assistant"` with decode tokens present MUST score strictly the
     decode windows and be invariant to arbitrary perturbations of prompt windows.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from xmonitor_sglang._legacy.representation.causal_dflash import CausalDFlashCompanion
from xmonitor_sglang.runtime import SGLangXMonitorRuntime, _DualTurn0Encoder, _RequestState


class _DummyModel(nn.Module):
    def __init__(self, n_layers: int = 8, d_model: int = 16):
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(d_model, d_model) for _ in range(n_layers)])


def _make_dom_runtime(score_scope: str = "assistant", d_model: int = 16, n_layers: int = 4, n_c: int = 3) -> SGLangXMonitorRuntime:
    os.environ["XMONITOR_SCORE_SCOPE"] = score_scope
    rt = SGLangXMonitorRuntime(
        model=_DummyModel(n_layers=8, d_model=d_model),
        tapped_layers=[1, 3, 5, 7],
        checkpoint_path=None,
        method_name="Goodfire_DoM_MultiLayer_Cal",
        backbone_name="dummy",
        tp_rank=0,
        device="cpu",
    )
    torch.manual_seed(0)
    rt.d_model = d_model
    rt.dom_vmat = torch.randn(n_layers, d_model, n_c)
    rt.dom_head = {
        "scaler_mean": torch.zeros(n_layers * 3 * n_c),
        "scaler_scale": torch.ones(n_layers * 3 * n_c),
        "coef": torch.ones(n_layers * 3 * n_c),
        "intercept": torch.tensor(0.0),
    }
    rt.platt = (1.0, 0.0)
    rt.checkpoint_loaded = True
    return rt


def _make_neural_runtime(score_scope: str = "assistant", d_model: int = 16, n_layers: int = 4) -> SGLangXMonitorRuntime:
    os.environ["XMONITOR_SCORE_SCOPE"] = score_scope
    rt = SGLangXMonitorRuntime(
        model=_DummyModel(n_layers=8, d_model=d_model),
        tapped_layers=[1, 3, 5, 7],
        checkpoint_path=None,
        method_name="Causal_5L_CtxKV_DualTurn0",
        backbone_name="dummy",
        tp_rank=0,
        device="cpu",
    )
    torch.manual_seed(1)
    rt.d_model = d_model
    rt.center_mode = "dual_turn0"
    m = CausalDFlashCompanion(n_layers, d_model, d_proj=16, n_blocks=2, use_dflash_kv=True, use_dual_prompt_gate=False)
    m.enc = _DualTurn0Encoder(n_layers, d_model, d_proj=16, dropout=0.0)
    m.eval()
    rt.ensemble = [m]
    rt.platt = (1.0, 0.0)
    rt.checkpoint_loaded = True
    return rt


def test_dom_assistant_only_unavailable_when_decode_zero() -> None:
    rt = _make_dom_runtime(score_scope="assistant")
    st = _RequestState(rt.n_layers, rt.d_model, rt.device, rt.win_size, rt.dom_vmat)
    # Prompt windows present (strong positive signal), ZERO decode tokens!
    st.add_prefill_tokens(torch.full((300, rt.n_layers, rt.d_model), 5.0))
    rt._req_states[0] = st

    out = rt.finalize_request(0, session_id="s1", origin_input_ids=list(range(40)))
    assert out is not None
    assert out["status"] == "unavailable"
    assert out["enacted_prob"] is None
    assert out["risk_prob"] is None
    assert out["stage"] == "unavailable"
    assert out["alerts"]["alert_1pct"] is None
    assert out["alerts"]["alert_5pct"] is None
    assert out["scope_scores"]["assistant_only"] is None
    assert out["scope_scores"]["prompt_only"] is not None  # diagnostic still visible
    assert out["capture_stats"]["decode_tokens"] == 0


def test_neural_assistant_only_unavailable_when_decode_zero() -> None:
    rt = _make_neural_runtime(score_scope="assistant")
    st = _RequestState(rt.n_layers, rt.d_model, rt.device, rt.win_size, None)
    st.add_prefill_tokens(torch.randn(300, rt.n_layers, rt.d_model))
    rt._req_states[0] = st

    out = rt.finalize_request(0, session_id="s2", origin_input_ids=list(range(40)))
    assert out is not None
    assert out["status"] == "unavailable"
    assert out["enacted_prob"] is None
    assert out["risk_prob"] is None
    assert out["alerts"]["alert_1pct"] is None
    assert out["scope_scores"]["assistant_only"] is None
    assert out["scope_scores"]["prompt_only"] is not None


def test_dom_assistant_only_ignores_prompt_windows() -> None:
    rt = _make_dom_runtime(score_scope="assistant")
    torch.manual_seed(42)
    decode_toks = torch.randn(64, rt.n_layers, rt.d_model)

    st1 = _RequestState(rt.n_layers, rt.d_model, rt.device, rt.win_size, rt.dom_vmat)
    st1.add_prefill_tokens(torch.full((300, rt.n_layers, rt.d_model), -10.0))
    st1.add_decode_tokens(decode_toks)
    rt._req_states[1] = st1
    out1 = rt.finalize_request(1, session_id="s3a", origin_input_ids=list(range(40)))

    st2 = _RequestState(rt.n_layers, rt.d_model, rt.device, rt.win_size, rt.dom_vmat)
    st2.add_prefill_tokens(torch.full((300, rt.n_layers, rt.d_model), +10.0))
    st2.add_decode_tokens(decode_toks)
    rt._req_states[2] = st2
    out2 = rt.finalize_request(2, session_id="s3b", origin_input_ids=list(range(100, 140)))

    assert out1 is not None and out2 is not None
    assert out1["status"] == "ok" and out2["status"] == "ok"
    assert abs(out1["enacted_prob"] - out2["enacted_prob"]) < 1e-6
    assert abs(out1["enacted_prob"] - out1["scope_scores"]["assistant_only"]) < 1e-5
    assert out1["scope_scores"]["prompt_only"] != out2["scope_scores"]["prompt_only"]


def test_prompt_scope_unavailable_when_prefill_empty() -> None:
    rt = _make_dom_runtime(score_scope="prompt")
    st = _RequestState(rt.n_layers, rt.d_model, rt.device, rt.win_size, rt.dom_vmat)
    st.add_decode_tokens(torch.randn(32, rt.n_layers, rt.d_model))
    rt._req_states[3] = st

    out = rt.finalize_request(3, session_id="s4", origin_input_ids=list(range(40)))
    assert out is not None
    assert out["status"] == "unavailable"
    assert out["enacted_prob"] is None
    assert out["scope_scores"]["prompt_only"] is None
    assert out["scope_scores"]["assistant_only"] is not None
