"""Parity tests for `xmonitor-sglang`: fused capture, Aperture/CAST steering, TP>1, logit_feats, auto-steer."""

from __future__ import annotations

from types import SimpleNamespace
import numpy as np
import pytest
import torch
import torch.nn as nn

from xmonitor.kernels import AutoSteerRule
from xmonitor.monitor import StreamingMonitor, save_custom_monitor
from xmonitor_sglang import plugin as sglang_plugin
from xmonitor_sglang.runtime import SGLangXMonitorRuntime


class _DummySGLangLayer(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.proj = nn.Linear(d_model, d_model, bias=False)
        nn.init.eye_(self.proj.weight)

    def forward(self, hidden_states: torch.Tensor, residual: torch.Tensor | None = None):
        if residual is None:
            residual = torch.zeros_like(hidden_states)
        return self.proj(hidden_states), residual


class _DummySGLangModel(nn.Module):
    def __init__(self, n_layers: int = 4, d_model: int = 8):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=d_model)
        self.model = SimpleNamespace(layers=nn.ModuleList([_DummySGLangLayer(d_model) for _ in range(n_layers)]))

    def forward(self, x: torch.Tensor):
        h = x
        r = torch.zeros_like(x)
        for layer in self.model.layers:
            h, r = layer(h, r)
        return h + r


class _SteerableLogitMonitor(StreamingMonitor):
    accepts_logit_feats = True

    def __init__(self, tapped_layers: list[int], d_model: int, steer_vec: np.ndarray):
        self.tapped_layers = list(tapped_layers)
        self.d_model = d_model
        self.name = "syc"
        self.steer_vectors = {tapped_layers[0]: steer_vec.astype(np.float32)}
        self._scores: dict[int, float] = {}
        self._seen_logit_feats: dict[int, list[torch.Tensor]] = {}
        self._decode_counts: dict[int, int] = {}

    def on_prefill_step(self, slot_ids, seq_lens, h_stacked, **kwargs):
        pass

    def on_decode_step(self, slot_ids, h_stacked, *, logit_feats=None):
        for i, sid in enumerate(slot_ids):
            s = int(sid)
            self._decode_counts[s] = self._decode_counts.get(s, 0) + 1
            self._scores[s] = float(h_stacked[i, 0, 0].item())
            if logit_feats is not None:
                self._seen_logit_feats.setdefault(s, []).append(logit_feats[i].detach().clone())

    def build_payload(self, slot_id, *, session_id="", event_type="final", release=True, **kwargs):
        s = int(slot_id)
        score = self._scores.pop(s, 0.0) if release else self._scores.get(s, 0.0)
        lfs = self._seen_logit_feats.pop(s, []) if release else self._seen_logit_feats.get(s, [])
        prob = 1.0 if score > 0.5 else 0.1
        return {
            "session_id": session_id,
            "event_type": event_type,
            "status": "ok",
            "probes": {"syc_probe": {"prob": prob, "alert": prob > 0.8, "warn": prob > 0.3}},
            "alerts": [],
            "warnings": [],
            "abort_triggered": False,
            "risk_prob": prob,
            "n_logit_feats": len(lfs),
        }

    def release_slot(self, slot_id):
        s = int(slot_id)
        self._scores.pop(s, None)
        self._seen_logit_feats.pop(s, None)
        self._decode_counts.pop(s, None)

    @classmethod
    def from_checkpoint(cls, ckpt, *, device="cpu"):
        sd = ckpt.get("state_dict") or {}
        return cls(
            tapped_layers=list(ckpt["tapped_layers"]),
            d_model=int(ckpt["d_model"]),
            steer_vec=np.asarray(sd["steer_vec"], dtype=np.float32),
        )


def _make_fb(is_extend: bool, slots: list[int], n_tokens_padded: int, ext_lens: list[int] | None = None):
    return SimpleNamespace(
        forward_mode=SimpleNamespace(is_extend=lambda: is_extend),
        req_pool_indices=torch.tensor(slots, dtype=torch.int64),
        input_ids=torch.zeros(n_tokens_padded, dtype=torch.int64),
        extend_seq_lens_cpu=ext_lens,
        extend_prefix_lens_cpu=[0] * len(slots) if is_extend else None,
    )


def test_sglang_tp_gt_1_steering_cast_logit_feats_and_bypass(tmp_path):
    d = 8
    steer_vec = np.zeros(d, dtype=np.float32)
    steer_vec[2] = 4.0
    ckpt = tmp_path / "sg_mon.pt"
    save_custom_monitor(
        ckpt,
        monitor_class=f"{__file__}:_SteerableLogitMonitor",
        tapped_layers=[1],
        d_model=d,
        state_dict={"steer_vec": steer_vec},
    )

    m0 = _DummySGLangModel(n_layers=3, d_model=d)
    m1 = _DummySGLangModel(n_layers=3, d_model=d)
    sa = SimpleNamespace(
        xmonitor_layers="1",
        xmonitor_checkpoint=str(ckpt),
        xmonitor_method="auto",
        model_path="toy",
        xmonitor_stream_interval=0,
        xmonitor_abort_probe=None,
        xmonitor_auto_steer="syc_probe:syc:-0.5:0.5",
        cuda_graph_max_bs=512,
    )

    rt0 = SGLangXMonitorRuntime.from_server_args(m0, sa, tp_rank=0, device="cpu")
    rt1 = SGLangXMonitorRuntime.from_server_args(m1, sa, tp_rank=1, device="cpu")
    try:
        assert rt0.active is True and rt0.has_steering_vectors and rt0.needs_logit_feats
        assert rt1.active is False and rt1.has_steering_vectors and rt1._fused_capture is None
        assert rt0.max_cg_tokens >= 2048

        # Register 2 reqs: slot 0 has fixed steering, slot 1 has x_monitor=False
        req0 = SimpleNamespace(req_pool_idx=0, rid="r0", origin_input_ids=[1, 2], x_steer={"syc": 1.5}, x_monitor=True)
        req1 = SimpleNamespace(req_pool_idx=1, rid="r1", origin_input_ids=[3, 4], x_steer=None, x_monitor=False)
        rt0.register_batch_reqs([req0, req1])
        rt1.register_batch_reqs([req0, req1])

        # Decode batch with padded CUDA-graph width 4 (slots 0, 1 real; lanes 2, 3 padded)
        fb = _make_fb(is_extend=False, slots=[0, 1], n_tokens_padded=4)
        for rt, model in ((rt0, m0), (rt1, m1)):
            rt.on_forward_start(fb)
            x = torch.zeros(4, d)
            x[0, 0] = 0.9  # triggers syc_probe prob=1.0 on slot 0 -> engages closed-loop auto-steer!
            out = model(x)
            # Both TP ranks apply identical steering to slot 0 (1.5 * 4.0 = 6.0); slot 1 & padded lanes untouched!
            assert out[0, 2].item() == pytest.approx(6.0)
            assert torch.allclose(out[1:, 2], torch.zeros(3))
            if rt is rt0:
                logits = torch.randn(2, 16)
                rt.record_sampled_logit_feats([0, 1], logits, torch.tensor([2, 3]))
            rt.on_forward_end(fb)

        # Next step: slot 0 has explicit x_steer=1.5 + closed-loop auto_steer=-0.5 => net 1.0 * 4.0 = 4.0!
        rt0.on_forward_start(fb)
        out_next = m0(torch.zeros(4, d))
        assert out_next[0, 2].item() == pytest.approx(4.0)
        rt0.on_forward_end(fb)

        # Finalize slot 0: received logit_feats & scores; slot 1 was bypassed cleanly
        p0 = rt0.finalize_request(0, session_id="r0")
        assert p0 is not None and p0["n_logit_feats"] == 1
        assert rt0.multi_bank.decode_count(1) == 0
    finally:
        rt0.uninstall()
        rt1.uninstall()


def test_sglang_torch_compile_no_dce_and_radix_isolation():
    d = 8
    model = _DummySGLangModel(n_layers=3, d_model=d)
    rt = SGLangXMonitorRuntime(
        model=model,
        tapped_layers=[0, 2],
        checkpoint_path=None,
        method_name="auto",
        backbone_name="toy",
        tp_rank=0,
        device="cpu",
        max_cg_tokens=32,
    )
    try:
        compiled = torch.compile(model, backend="aot_eager")
        x = torch.randn(3, d)
        out = compiled(x)
        torch.testing.assert_close(rt._cg_buf[:3, 0, :], x)
        torch.testing.assert_close(rt._cg_buf[:3, 1, :], out)
    finally:
        rt.uninstall()

    # RadixCache isolation on steered adapted_request
    adapted = SimpleNamespace(sampling_params={}, no_cache=False, disable_radix_cache=False)
    req = SimpleNamespace(x_monitor=True, x_steer={"syc": {"alpha": -1.5, "threshold": 0.2}})
    sglang_plugin._inject_xmonitor_opts_into_adapted_request(adapted, req)
    assert adapted.no_cache is True
    assert adapted.disable_radix_cache is True
    assert "__x_steer__" in adapted.sampling_params["custom_params"]
    assert adapted.sampling_params["custom_params"]["__x_steer_salt__"].startswith("xsteer:")
