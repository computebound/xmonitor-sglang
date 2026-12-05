"""Verify arbitrary user-defined PyTorch StreamingMonitor models run inside SGLangXMonitorRuntime."""

from __future__ import annotations

import pathlib
from types import SimpleNamespace
import pytest

torch = pytest.importorskip("torch")
import torch.nn as nn

from xmonitor import StreamingMonitor, save_custom_monitor
from xmonitor_sglang.runtime import SGLangXMonitorRuntime


class _UserCustomMLP(StreamingMonitor):
    def __init__(self, tapped_layers, d_model, device="cpu"):
        self.device = torch.device(device)
        self.tapped_layers = list(tapped_layers)
        self.d_model = int(d_model)
        self.net = nn.Sequential(nn.Linear(len(tapped_layers) * d_model, 12), nn.GELU(), nn.Linear(12, 1)).to(self.device)
        self._last = {}
        self._decode_counts = {}

    @torch.inference_mode()
    def on_decode_step(self, slot_ids, h_stacked):
        x = h_stacked.to(self.device, dtype=torch.float32).reshape(len(slot_ids), -1)
        out = self.net(x).squeeze(-1)
        for i, sid in enumerate(slot_ids):
            s = int(sid)
            self._last[s] = float(out[i].item())
            self._decode_counts[s] = self._decode_counts.get(s, 0) + 1

    def build_payload(self, slot_id, *, session_id="", event_type="final", release=True, **kwargs):
        s = int(slot_id)
        val = self._last.get(s, 0.0)
        n = self._decode_counts.get(s, 0)
        if release:
            self.release_slot(s)
        return {"session_id": session_id, "event_type": event_type, "token_index": n, "mlp_score": val}

    def release_slot(self, slot_id):
        s = int(slot_id)
        self._last.pop(s, None)
        self._decode_counts.pop(s, None)

    @classmethod
    def from_checkpoint(cls, ckpt, *, device="cpu"):
        mon = cls(ckpt["tapped_layers"], ckpt["d_model"], device=device)
        mon.net.load_state_dict(ckpt["state_dict"])
        return mon


class _FakeLayer(nn.Module):
    def forward(self, x):
        return x


class _FakeModel(nn.Module):
    def __init__(self, n_layers=4):
        super().__init__()
        self.layers = nn.ModuleList([_FakeLayer() for _ in range(n_layers)])


def test_sglang_runtime_loads_and_runs_custom_pytorch_monitor(tmp_path: pathlib.Path):
    torch.manual_seed(0)
    d = 10
    mon = _UserCustomMLP([1, 3], d)
    ckpt = tmp_path / "user_mlp.pt"
    save_custom_monitor(
        ckpt,
        monitor_class=f"{pathlib.Path(__file__).resolve()}:_UserCustomMLP",
        tapped_layers=[1, 3],
        d_model=d,
        state_dict=mon.net.state_dict(),
    )

    model = _FakeModel(n_layers=4)
    rt = SGLangXMonitorRuntime(
        model=model,
        tapped_layers=[0, 1],  # overridden by custom monitor's [1, 3]
        checkpoint_path=str(ckpt),
        method_name="auto",
        backbone_name="dummy",
        tp_rank=0,
        device="cpu",
        stream_interval=2,
    )
    assert rt.tapped_layers == [1, 3]
    assert rt.checkpoint_loaded

    class _Mode:
        def __init__(self, ext):
            self._ext = ext
        def is_extend(self):
            return self._ext

    for step in range(2):
        fb = SimpleNamespace(forward_mode=_Mode(False), req_pool_indices=torch.tensor([5]))
        rt.on_forward_start(fb)
        model.layers[1](torch.randn(1, d))
        model.layers[3](torch.randn(1, d))
        rt.on_forward_end(fb)

    assert rt.should_emit_stream_update(5)
    snap = rt.snapshot_request(5, session_id="s5")
    assert snap is not None and snap["token_index"] == 2
    fin = rt.finalize_request(5, session_id="s5")
    assert fin["event_type"] == "final" and isinstance(fin["mlp_score"], float)


def test_sglang_runtime_loads_multiple_independent_monitors_different_layers(tmp_path: pathlib.Path):
    torch.manual_seed(2)
    d = 10
    m1 = _UserCustomMLP([0, 2], d)
    m2 = _UserCustomMLP([1, 3], d)
    p1 = tmp_path / "s_0_2.pt"
    p2 = tmp_path / "s_1_3.pt"
    cls_spec = f"{pathlib.Path(__file__).resolve()}:_UserCustomMLP"
    save_custom_monitor(p1, monitor_class=cls_spec, tapped_layers=[0, 2], d_model=d, state_dict=m1.net.state_dict())
    save_custom_monitor(p2, monitor_class=cls_spec, tapped_layers=[1, 3], d_model=d, state_dict=m2.net.state_dict())

    model = _FakeModel(n_layers=4)
    rt = SGLangXMonitorRuntime(
        model=model,
        tapped_layers=[0],
        checkpoint_path=f"a={p1},b={p2}",
        method_name="auto",
        backbone_name="dummy",
        tp_rank=0,
        device="cpu",
    )
    assert rt.tapped_layers == [0, 1, 2, 3]

    class _Mode:
        def is_extend(self):
            return False

    fb = SimpleNamespace(forward_mode=_Mode(), req_pool_indices=torch.tensor([9]))
    rt.on_forward_start(fb)
    for l_idx in range(4):
        model.layers[l_idx](torch.randn(1, d))
    rt.on_forward_end(fb)
    fin = rt.finalize_request(9, session_id="s9")
    assert set(fin["monitors"].keys()) == {"a", "b"}
    assert fin["capture_stats"]["tapped_layers"] == [0, 1, 2, 3]


def test_sglang_models_card_and_per_request_filter(tmp_path: pathlib.Path):
    from xmonitor_sglang.plugin import (
        _attach_monitors_to_model_list,
        _attach_xmonitor_to_non_stream_response,
    )

    d = 10
    m1 = _UserCustomMLP([0, 2], d)
    p1 = tmp_path / "s_0_2.pt"
    cls_spec = f"{pathlib.Path(__file__).resolve()}:_UserCustomMLP"
    save_custom_monitor(p1, monitor_class=cls_spec, tapped_layers=[0, 2], d_model=d, state_dict=m1.net.state_dict())

    sa = SimpleNamespace(enable_xmonitor=True, xmonitor_checkpoint=f"a={p1}", xmonitor_layers=None, xmonitor_method="auto")
    resp = {"object": "list", "data": [{"id": "demo-model", "object": "model"}]}
    out = _attach_monitors_to_model_list(resp, sa)
    assert out["data"][0]["x_monitors"]["monitors"][0]["name"] == "a"
    assert out["data"][0]["x_monitors"]["tapped_layers"] == [0, 2]

    # Per-request filtering in _attach_xmonitor_to_non_stream_response
    ret = [{"meta_info": {"x_monitor": {"monitors": {"a": {"status": "ok"}, "b": {"status": "ok"}}, "probes": {}, "alerts": [], "warnings": []}}}]
    r_disabled = SimpleNamespace(x_monitor=None)
    _attach_xmonitor_to_non_stream_response(r_disabled, ret, request=SimpleNamespace(x_monitor=False))
    assert r_disabled.x_monitor is None

    r_only_a = SimpleNamespace(x_monitor=None)
    _attach_xmonitor_to_non_stream_response(r_only_a, ret, request=SimpleNamespace(x_monitor=["a"]))
    assert list(r_only_a.x_monitor["monitors"].keys()) == ["a"]

