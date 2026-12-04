"""Verify SGLangXMonitorRuntime slot reuse after cancellation and mixed warm/cold prefix states."""
from types import SimpleNamespace
import pytest

torch = pytest.importorskip("torch")
from xmonitor.streaming_bank import FusedLinearProbeBank, MultiProbeBank, ProbeSpec
from xmonitor_sglang.runtime import SGLangXMonitorRuntime


def test_runtime_slot_reuse_after_cancellation_and_interleaved_requests():
    torch.manual_seed(314)
    L, d = 2, 16

    class _DummyLayer(torch.nn.Module):
        def forward(self, x):
            return x

    class _DummyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList([_DummyLayer() for _ in range(4)])

    model = _DummyModel()
    specs = [
        ProbeSpec(name="pa_mean", pooling="mean", prompt_anchored=True, scope="assistant"),
        ProbeSpec(name="pa_ema", pooling="ema_max", prompt_anchored=True, scope="assistant"),
    ]
    lin = FusedLinearProbeBank(specs, torch.randn(L, d, 2) * 0.3, torch.zeros(2))
    bank = MultiProbeBank(tapped_layers=[1, 3], linear_bank=lin, device="cpu")

    rt = SGLangXMonitorRuntime(
        model=model,
        tapped_layers=[1, 3],
        checkpoint_path=None,
        method_name="test",
        backbone_name="dummy",
        tp_rank=0,
        device="cpu",
    )
    rt.multi_bank = bank

    class _Mode:
        def __init__(self, ext: bool):
            self._ext = ext
        def is_extend(self) -> bool:
            return self._ext

    def _run_step(reqs, h_layers, is_extend: bool, seq_lens=None, prefix_lens=None):
        rt.register_batch_reqs(reqs)
        fb = SimpleNamespace(
            forward_mode=_Mode(is_extend),
            req_pool_indices=torch.tensor([r.req_pool_idx for r in reqs], dtype=torch.long),
            extend_seq_lens_cpu=seq_lens,
            extend_prefix_lens_cpu=prefix_lens,
        )
        rt.on_forward_start(fb)
        model.layers[1](h_layers[:, 0, :])
        model.layers[3](h_layers[:, 1, :])
        rt.on_forward_end(fb)

    ids_a = list(range(100, 400))
    req_a = SimpleNamespace(rid="rid-cancelled", req_pool_idx=7, origin_input_ids=ids_a)
    h_a_p = torch.randn(300, L, d) + 5.0
    h_a_d = torch.randn(3, L, d) + 5.0
    _run_step([req_a], h_a_p, is_extend=True, seq_lens=[300], prefix_lens=[0])
    for t in range(3):
        _run_step([req_a], h_a_d[t : t + 1], is_extend=False)

    ids_b = list(range(2000, 2300))
    req_b = SimpleNamespace(rid="rid-fresh", req_pool_idx=7, origin_input_ids=ids_b)
    h_b_p = torch.randn(300, L, d) - 2.0
    h_b_d = torch.randn(5, L, d) - 1.0
    _run_step([req_b], h_b_p, is_extend=True, seq_lens=[300], prefix_lens=[0])
    for t in range(5):
        _run_step([req_b], h_b_d[t : t + 1], is_extend=False)
    res_b_reused = rt.finalize_request(7, session_id="rid-fresh", origin_input_ids=ids_b)

    req_b2 = SimpleNamespace(rid="rid-fresh-warm", req_pool_idx=9, origin_input_ids=ids_b)
    _run_step([req_b2], h_b_p[-1:], is_extend=True, seq_lens=[1], prefix_lens=[299])
    for t in range(5):
        _run_step([req_b2], h_b_d[t : t + 1], is_extend=False)
    res_b_warm = rt.finalize_request(9, session_id="rid-fresh-warm", origin_input_ids=ids_b)

    assert res_b_reused["capture_stats"]["decode_tokens"] == 5
    assert res_b_warm["capture_stats"]["prompt_anchor_status"] == "cache_hit"
    assert abs(res_b_reused["probes"]["pa_mean"]["raw"] - res_b_warm["probes"]["pa_mean"]["raw"]) <= 1e-4
    assert abs(res_b_reused["probes"]["pa_ema"]["raw"] - res_b_warm["probes"]["pa_ema"]["raw"]) <= 1e-4
