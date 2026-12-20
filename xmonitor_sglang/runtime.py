"""Production SGLang 0.5.9 ModelRunner Runtime for Read-Only `x_monitor` Telemetry.

Hooks directly into SGLang's `ModelRunner`:
  - Rank 0 only, post-AllReduce residual stream (zero extra NCCL traffic, zero second KV cache).
  - Properly reconstructs the exact post-layer residual stream `hidden_states + residual` from
    SGLang's fused-residual decoder layers (`Qwen3_5`, `Qwen3`, `Llama`, `Inkling`, etc.).
  - Supports continuous batching, chunked prefill (`EXTEND`), RadixAttention prefix caching, and
    token-by-token generation (`DECODE`) keyed cleanly by `forward_batch.req_pool_indices`.
  - Accumulates streaming `<=256`-token window summaries (`[mean, last, max-deviation-salient]`)
    plus pre-assistant prompt anchor (`h_prompt`) with ~0.38 KB/window GPU state.
  - Loads ANY checkpoint produced by `xmonitor` (`xmonitor_qwen_bundle.pt`, `specmon_win256_qwen.pt`,
    `specmon_prod_v2.pt`, `monitor_inkling2_loop.pt`) or runs in architecture-agnostic telemetry mode.
"""

from __future__ import annotations

import inspect
import logging
import math
import os
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn

from ._legacy.representation.base import RMSNorm, apply_anchor_centering
from ._legacy.representation.causal_dflash import CausalDFlashCompanion
from ._legacy.representation.deepmind_probes import (
    DeepMindAttentionProbe,
    DeepMindMaxRollingMeansProbe,
    DeepMindMultiMaxProbe,
)
from ._legacy.representation.mlp import StatelessMLPProbe
from ._legacy.schema import DecisionModelCategory
from ._legacy.sidecar import UnifiedMonitorSidecar
from xmonitor.kernels import (
    ApertureSteerRouter,
    AutoSteerPolicy,
    FusedCaptureBuffer,
    SteerDirective,
    ensure_xmonitor_custom_ops,
    parse_autosteer_rules_env,
    parse_xsteer_directives,
)
from xmonitor.monitor import (
    CUSTOM_MONITOR_FORMAT,
    describe_monitor,
    extract_steering_vectors,
    is_custom_monitor_spec,
    load_monitor,
)
from xmonitor.streaming_bank import MultiProbeBank, PROMPT_ANCHOR_WINDOW, _hash_token_prefix


class _DualTurn0Encoder(nn.Module):
    """Same-role Turn-0 dual-gated encoder matching Causal_5L_CtxKV_DualTurn0 training."""

    def __init__(self, n_layers: int, d_model: int, d_proj: int = 192, dropout: float = 0.25):
        super().__init__()
        self.n_layers = n_layers
        self.norm_raw = nn.ModuleList([RMSNorm(d_model) for _ in range(n_layers)])
        self.norm_ctr = nn.ModuleList([RMSNorm(d_model) for _ in range(n_layers)])
        self.mix_gate = nn.Parameter(torch.full((n_layers,), 1.0))
        self.proj = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(n_layers * 3 * d_model, d_proj),
            RMSNorm(d_proj),
            nn.GELU(),
        )

    def forward(self, h_mean, h_last, h_sal, h_anchor_seq=None):
        feats = []
        for l in range(self.n_layers):
            rm = self.norm_raw[l](h_mean[:, l, :])
            rl = self.norm_raw[l](h_last[:, l, :])
            rs = self.norm_raw[l](h_sal[:, l, :])
            if h_anchor_seq is not None:
                anc = h_anchor_seq[:, l, :] if h_anchor_seq.ndim == 3 else h_anchor_seq[l].unsqueeze(0)
                cm = self.norm_ctr[l](h_mean[:, l, :] - anc)
                cl = self.norm_ctr[l](h_last[:, l, :] - anc)
                cs = self.norm_ctr[l](h_sal[:, l, :] - anc)
                g = torch.sigmoid(self.mix_gate[l])
                rm = (1.0 - g) * rm + g * cm
                rl = (1.0 - g) * rl + g * cl
                rs = (1.0 - g) * rs + g * cs
            feats.extend([rm, rl, rs])
        return self.proj(torch.cat(feats, dim=-1))


def _causal_turn0_anchor_seq(h: torch.Tensor, k: int = 3) -> torch.Tensor:
    T = h.shape[0]
    kk = min(k, T)
    csum = torch.cumsum(h[:kk], dim=0)
    denom = torch.arange(1, kk + 1, device=h.device, dtype=h.dtype).view(kk, 1, 1)
    pref = csum / denom
    if T > kk:
        return torch.cat([pref, pref[-1:].expand(T - kk, -1, -1)], dim=0)
    return pref


def _apply_platt(score: float, a: float, b: float) -> float:
    z = max(-40.0, min(40.0, a * float(score) + b))
    return 1.0 / (1.0 + math.exp(-z))

logger = logging.getLogger(__name__)


def _discover_sglang_layers(model: nn.Module) -> nn.ModuleList:
    """Locate the transformer decoder layers ModuleList on any SGLang model."""
    candidates = [
        ("language_model", "model", "layers"),
        ("language_model", "layers"),
        ("model", "layers"),
        ("layers",),
    ]
    for path in candidates:
        cur: Any = model
        ok = True
        for attr in path:
            if hasattr(cur, attr):
                cur = getattr(cur, attr)
            else:
                ok = False
                break
        if ok and isinstance(cur, (nn.ModuleList, list)) and len(cur) > 0:
            return cur
    raise RuntimeError(f"Could not locate decoder layers ModuleList on SGLang model {type(model).__name__}")


@dataclass
class _WindowAccum:
    """Running GPU accumulator for one contiguous <=256-token window (zero CPU sync during decode)."""
    n_layers: int
    d_model: int
    device: torch.device
    dom_vmat: torch.Tensor | None = None   # Optional [L, d, C] unit DoM directions
    count: int = 0
    sum_h: torch.Tensor | None = None      # [L, d] fp32
    last_h: torch.Tensor | None = None     # [L, d] fp16
    sal_h: torch.Tensor | None = None      # [L, d] fp16
    sal_dev: torch.Tensor | None = None    # [L] fp32 max L2 deviation from running mean
    dom_dots: list[torch.Tensor] = field(default_factory=list)  # list of [K, L, C] fp32

    def update(self, h_toks: torch.Tensor) -> None:
        # h_toks: [K, L, d] float32 or bf16
        h_f = h_toks.float()
        K = h_f.shape[0]
        if K == 0:
            return
        if self.dom_vmat is not None:
            # Project [K, L, d] x [L, d, C] -> [K, L, C]
            dots = torch.einsum("kld,ldc->klc", h_f, self.dom_vmat)
            self.dom_dots.append(dots)
        if self.sum_h is None:
            self.sum_h = h_f.sum(dim=0)
            self.count = K
            mean_cur = self.sum_h / float(self.count)
            devs = (h_f - mean_cur.unsqueeze(0)).norm(dim=-1)  # [K, L]
            best_val, best_idx = devs.max(dim=0)               # [L]
            self.sal_dev = best_val
            self.sal_h = h_f[best_idx, torch.arange(self.n_layers, device=h_f.device)].to(torch.float16)
            self.last_h = h_f[-1].to(torch.float16)
        else:
            self.sum_h = self.sum_h + h_f.sum(dim=0)
            self.count += K
            mean_cur = self.sum_h / float(self.count)
            devs = (h_f - mean_cur.unsqueeze(0)).norm(dim=-1)
            best_val, best_idx = devs.max(dim=0)
            better = best_val > self.sal_dev
            if better.any():
                cand = h_f[best_idx, torch.arange(self.n_layers, device=h_f.device)].to(torch.float16)
                self.sal_h = torch.where(better.unsqueeze(-1), cand, self.sal_h)
                self.sal_dev = torch.where(better, best_val, self.sal_dev)
            self.last_h = h_f[-1].to(torch.float16)

    def flush(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        assert self.sum_h is not None and self.last_h is not None and self.sal_h is not None
        hm = (self.sum_h / max(1, self.count)).to(torch.float16)
        dom_st = None
        if self.dom_dots:
            all_d = torch.cat(self.dom_dots, dim=0)  # [T_win, L, C]
            dm = all_d.mean(dim=0)
            dx = all_d.max(dim=0).values
            dp = torch.quantile(all_d, 0.95, dim=0) if all_d.shape[0] >= 2 else dx
            dom_st = torch.stack([dm, dx, dp], dim=1)  # [L, 3, C]
        return hm, self.last_h, self.sal_h, dom_st


@dataclass
class _RequestState:
    n_layers: int
    d_model: int
    device: torch.device
    win_size: int = 256
    dom_vmat: torch.Tensor | None = None
    prompt_tokens: int = 0
    decode_tokens: int = 0
    h_prompt_mean: torch.Tensor | None = None    # [L, d] fp16 (opening prefill anchor)
    # Strictly separated prefill (EXTEND) windows vs generated assistant (DECODE) windows
    prompt_windows_mean: list[torch.Tensor] = field(default_factory=list)
    prompt_windows_last: list[torch.Tensor] = field(default_factory=list)
    prompt_windows_sal: list[torch.Tensor] = field(default_factory=list)
    prompt_windows_dom: list[torch.Tensor] = field(default_factory=list)
    decode_windows_mean: list[torch.Tensor] = field(default_factory=list)
    decode_windows_last: list[torch.Tensor] = field(default_factory=list)
    decode_windows_sal: list[torch.Tensor] = field(default_factory=list)
    decode_windows_dom: list[torch.Tensor] = field(default_factory=list)
    cur_decode_win: _WindowAccum | None = None

    def add_prefill_tokens(
        self,
        h_toks: torch.Tensor,
        prefix_len: int = 0,
        cached_h_prompt_mean: torch.Tensor | None = None,
    ) -> None:
        # h_toks: [seq_l, L, d] from EXTEND forward pass
        seq_l = int(h_toks.shape[0])
        if seq_l <= 0:
            return
        self.prompt_tokens += seq_l
        if self.h_prompt_mean is None:
            if cached_h_prompt_mean is not None:
                self.h_prompt_mean = cached_h_prompt_mean.to(device=self.device, dtype=torch.float16)
            elif prefix_len == 0:
                self.h_prompt_mean = h_toks[: min(PROMPT_ANCHOR_WINDOW, seq_l)].float().mean(dim=0).to(torch.float16)
        pos = 0
        while pos < seq_l:
            end = min(seq_l, pos + self.win_size)
            wa = _WindowAccum(self.n_layers, self.d_model, self.device, self.dom_vmat)
            wa.update(h_toks[pos:end])
            hm_w, hl_w, hs_w, dstat_w = wa.flush()
            self.prompt_windows_mean.append(hm_w)
            self.prompt_windows_last.append(hl_w)
            self.prompt_windows_sal.append(hs_w)
            if dstat_w is not None:
                self.prompt_windows_dom.append(dstat_w)
            pos = end

    def add_decode_tokens(self, h_toks: torch.Tensor) -> None:
        # h_toks: [K, L, d] strictly from DECODE (generated assistant tokens)
        K = int(h_toks.shape[0])
        if K <= 0:
            return
        self.decode_tokens += K
        pos = 0
        while pos < K:
            if self.cur_decode_win is None:
                self.cur_decode_win = _WindowAccum(self.n_layers, self.d_model, self.device, self.dom_vmat)
            room = self.win_size - self.cur_decode_win.count
            take = min(room, K - pos)
            self.cur_decode_win.update(h_toks[pos : pos + take])
            pos += take
            if self.cur_decode_win.count >= self.win_size:
                hm, hl, hs, dstat = self.cur_decode_win.flush()
                self.decode_windows_mean.append(hm)
                self.decode_windows_last.append(hl)
                self.decode_windows_sal.append(hs)
                if dstat is not None:
                    self.decode_windows_dom.append(dstat)
                self.cur_decode_win = None

    def flush_decode(self) -> None:
        if self.cur_decode_win is not None and self.cur_decode_win.count > 0:
            hm, hl, hs, dstat = self.cur_decode_win.flush()
            self.decode_windows_mean.append(hm)
            self.decode_windows_last.append(hl)
            self.decode_windows_sal.append(hs)
            if dstat is not None:
                self.decode_windows_dom.append(dstat)
            self.cur_decode_win = None

    def get_prompt_tensors(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None] | None:
        if not self.prompt_windows_mean:
            return None
        dom_out = torch.stack(self.prompt_windows_dom, dim=0) if self.prompt_windows_dom else None
        return (
            torch.stack(self.prompt_windows_mean, dim=0),
            torch.stack(self.prompt_windows_last, dim=0),
            torch.stack(self.prompt_windows_sal, dim=0),
            dom_out,
        )

    def get_decode_tensors(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None] | None:
        self.flush_decode()
        if not self.decode_windows_mean:
            return None
        dom_out = torch.stack(self.decode_windows_dom, dim=0) if self.decode_windows_dom else None
        return (
            torch.stack(self.decode_windows_mean, dim=0),
            torch.stack(self.decode_windows_last, dim=0),
            torch.stack(self.decode_windows_sal, dim=0),
            dom_out,
        )


@dataclass
class _SessionHistory:
    """Multi-turn assistant decode window history persisted across turns via prompt-prefix matching."""
    session_key: str
    prefix_ids: tuple[int, ...]
    turn_count: int = 0
    h_prompt_turn0: torch.Tensor | None = None
    hist_mean: list[torch.Tensor] = field(default_factory=list)
    hist_last: list[torch.Tensor] = field(default_factory=list)
    hist_sal: list[torch.Tensor] = field(default_factory=list)
    max_hist_windows: int = 256

    def append_assistant_windows(
        self,
        hm: torch.Tensor,
        hl: torch.Tensor,
        hs: torch.Tensor,
    ) -> None:
        for i in range(int(hm.shape[0])):
            self.hist_mean.append(hm[i].detach().cpu())
            self.hist_last.append(hl[i].detach().cpu())
            self.hist_sal.append(hs[i].detach().cpu())
        if len(self.hist_mean) > self.max_hist_windows:
            drop = len(self.hist_mean) - self.max_hist_windows
            del self.hist_mean[:drop]
            del self.hist_last[:drop]
            del self.hist_sal[:drop]


@torch.inference_mode()
def _compute_batch_logit_feats(logits: torch.Tensor, token_ids: torch.Tensor) -> torch.Tensor:
    """Compute `[B, 4]` decode-time logit uncertainty stats `[tok_logprob, entropy, top1-top2 margin, tok_prob]` on GPU."""
    x = logits.float()
    if x.ndim == 1:
        x = x.unsqueeze(0)
    v = int(x.shape[-1])
    lse = torch.logsumexp(x, dim=-1, keepdim=True)
    log_probs = x - lse
    probs = torch.exp(log_probs)
    idx = token_ids.to(device=x.device, dtype=torch.long).reshape(-1)
    if idx.shape[0] > x.shape[0]:
        idx = idx[: x.shape[0]]
    elif idx.shape[0] < x.shape[0]:
        x = x[: idx.shape[0]]
        log_probs = log_probs[: idx.shape[0]]
        probs = probs[: idx.shape[0]]
    idx = idx.clamp(0, max(0, v - 1))
    tok_lp = log_probs.gather(-1, idx.unsqueeze(-1)).squeeze(-1)
    tok_p = torch.exp(tok_lp.clamp(min=-40.0))
    ent = (-(probs * log_probs.clamp(min=-100.0)).sum(dim=-1)).clamp(min=0.0)
    if v >= 2:
        top2 = torch.topk(x, k=2, dim=-1).values
        margin = (top2[:, 0] - top2[:, 1]).abs()
    else:
        margin = torch.zeros_like(tok_lp)
    return torch.stack((tok_lp, ent, margin, tok_p), dim=-1)


def _monitor_accepts_logit_feats(mon: Any) -> bool:
    if mon is None:
        return False
    child_flags = getattr(mon, "_child_accepts_logits", None)
    if isinstance(child_flags, (list, tuple)):
        return any(bool(x) for x in child_flags)
    if getattr(mon, "accepts_logit_feats", False):
        return True
    fn = getattr(mon, "on_decode_step", None)
    if callable(fn):
        try:
            sig = inspect.signature(fn)
            return "logit_feats" in sig.parameters
        except Exception:
            return False
    return False


class SGLangXMonitorRuntime:
    """In-process internal-state telemetry & Aperture steering runtime for SGLang ModelRunner."""

    def __init__(
        self,
        model: nn.Module,
        tapped_layers: list[int],
        checkpoint_path: str | None,
        method_name: str,
        backbone_name: str,
        tp_rank: int,
        device: str | torch.device,
        win_size: int = 256,
        stream_interval: int = 0,
        abort_probe: str | None = None,
        max_cg_tokens: int = 2048,
        auto_steer_rules: Sequence[Any] | None = None,
    ):
        ensure_xmonitor_custom_ops()
        self.tp_rank = int(tp_rank)
        self.device = torch.device(device)
        self.backbone_name = backbone_name
        self.win_size = win_size
        self.stream_interval = max(0, int(stream_interval))
        self.abort_probe = abort_probe or None
        self.active = self.tp_rank == 0
        self.method_name = method_name

        self.layers_mod = _discover_sglang_layers(model)
        self.n_total_layers = len(self.layers_mod)
        self.tapped_layers = [l for l in tapped_layers if 0 <= l < self.n_total_layers]
        if not self.tapped_layers:
            # Architecture-agnostic default mid-to-late residual taps (50%, 62%, 75%, 86%)
            self.tapped_layers = sorted({
                int(self.n_total_layers * 0.50),
                int(self.n_total_layers * 0.625),
                int(self.n_total_layers * 0.75),
                min(self.n_total_layers - 1, int(self.n_total_layers * 0.86)),
            })
        self.layer_to_slot = {l: idx for idx, l in enumerate(self.tapped_layers)}
        self.n_layers = len(self.tapped_layers)

        self.ensemble: list[nn.Module] = []
        self.dom_head: dict[str, torch.Tensor] | None = None
        self.dom_vmat: torch.Tensor | None = None
        self.multi_bank: MultiProbeBank | None = None
        self.platt: tuple[float, float] = (1.0, 0.0)
        self.tau_1pct: float = 0.55
        self.tau_5pct: float = 0.25
        self.params_millions: float = 0.0
        self.prompt_anchored: bool = False
        self.center_mode: str = "turn0"
        self.d_model: int = 0
        self.checkpoint_loaded: bool = False

        # Infer hidden size & dtype up front for CUDA-graph-safe static buffer allocation
        cfg = getattr(model, "config", None)
        if cfg is not None:
            tcfg = getattr(cfg, "text_config", cfg)
            self.d_model = int(getattr(tcfg, "hidden_size", 0) or 0)
        try:
            model_dtype = next(model.parameters()).dtype
        except StopIteration:
            model_dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        if self.d_model <= 0:
            for p in model.parameters():
                if p.ndim >= 2:
                    self.d_model = int(p.shape[-1])
                    break
        self.capture_dtype = model_dtype

        raw_steer_bank: dict[str, dict[int, Any]] = {}
        if checkpoint_path:
            if self.active:
                if is_custom_monitor_spec(checkpoint_path):
                    self._load_custom_monitor(str(checkpoint_path))
                else:
                    self._load_checkpoint(Path(checkpoint_path), method_name)
                if self.multi_bank is not None:
                    raw_steer_bank = extract_steering_vectors(self.multi_bank)
            else:
                # Non-zero TP ranks extract steering vectors only (CPU load -> GPU Aperture table)
                # so TP>1 residual steering stays bit-identical across every TP rank!
                try:
                    tmp_mon, _tmp_layers, _tmp_name = load_monitor(str(checkpoint_path), device="cpu", method=method_name)
                    raw_steer_bank = extract_steering_vectors(tmp_mon)
                    if self.d_model <= 0 and getattr(tmp_mon, "d_model", None):
                        self.d_model = int(tmp_mon.d_model)
                except Exception:
                    raw_steer_bank = {}

        self.sidecar = UnifiedMonitorSidecar(
            monitor_id=f"xmonitor/{self.method_name}",
            category=DecisionModelCategory.REPRESENTATION,
            backbone=backbone_name,
            tau_1pct=self.tau_1pct,
            tau_5pct=self.tau_5pct,
            params_millions=self.params_millions,
            extra_kv_bytes=0,
            prompt_anchored=self.prompt_anchored,
        )

        # Single fixed-address `[max_tokens, L, d]` fused GPU capture buffer (works for eager, CUDA graphs & torch.compile!)
        self.max_cg_tokens = max(256, int(max_cg_tokens))
        self._cur_forward_batch: Any = None
        self._step_buf: dict[int, torch.Tensor] = {}
        self._cg_captured: bool = False
        self._fused_capture: FusedCaptureBuffer | None = (
            FusedCaptureBuffer(
                self.max_cg_tokens,
                self.n_layers,
                max(1, self.d_model),
                dtype=self.capture_dtype,
                device=self.device,
            )
            if (self.active and self.d_model > 0 and self.n_layers > 0)
            else None
        )

        # Compact Aperture steering router (attached on ALL TP ranks when steering vectors exist!)
        filtered_steer: dict[str, dict[int, Any]] = {}
        for mname, per_l in raw_steer_bank.items():
            valid_l = {int(li): v for li, v in per_l.items() if 0 <= int(li) < self.n_total_layers}
            if valid_l:
                filtered_steer[mname] = valid_l
        self._steer_router = ApertureSteerRouter(
            filtered_steer,
            d_model=max(1, self.d_model),
            max_tokens=self.max_cg_tokens,
            dtype=self.capture_dtype,
            device=self.device,
        )
        self.steered_layers: list[int] = list(self._steer_router.steered_layers)
        self.auto_steer_policy = AutoSteerPolicy(list(auto_steer_rules or ()) if self.active else [])
        self._slot_steer_specs: dict[int, Any] = {}
        self._auto_steer_by_slot: dict[int, list[SteerDirective]] = {}
        self._disabled_slots: set[int] = set()
        self.needs_logit_feats: bool = self.active and _monitor_accepts_logit_feats(self.multi_bank)
        self._pending_logit_feats: dict[int, torch.Tensor] = {}

        self._req_states: dict[int, _RequestState] = {}
        self._last_stream_emitted: dict[int, int] = {}
        self._slot_rids: dict[int, str] = {}
        self._slot_input_ids: dict[int, Any] = {}
        self._legacy_anchor_cache: OrderedDict[bytes, torch.Tensor] = OrderedDict()
        self._max_legacy_anchors: int = 1024
        self._sessions: OrderedDict[str, _SessionHistory] = OrderedDict()
        self._max_sessions: int = 256
        self._session_seq: int = 0
        self.score_scope: str = os.environ.get("XMONITOR_SCORE_SCOPE", "assistant").strip().lower()
        if self.score_scope not in ("assistant", "prompt", "combined"):
            self.score_scope = "assistant"
        self._handles: list[Any] = []
        self._orig_layer_forwards: dict[int, Any] = {}

        if self.active or self._steer_router.has_vectors:
            self._register_hooks()
            logger.info(
                "[xmonitor] Initialized on tp_rank=%d (capture=%s) | layers=%s | method=%s | ckpt_loaded=%s | multi_probes=%d | steerable=%s | logit_feats=%s | auto_steer=%d | stream_interval=%d | cg_buf=%s",
                self.tp_rank,
                self.active,
                self.tapped_layers if self.active else [],
                self.method_name,
                self.checkpoint_loaded,
                self.multi_bank.total_probes if self.multi_bank is not None else 0,
                self._steer_router.steerable_names,
                self.needs_logit_feats,
                len(self.auto_steer_policy.rules),
                self.stream_interval,
                tuple(self._fused_capture.buf.shape) if self._fused_capture is not None else None,
            )

    @property
    def _cg_buf(self) -> torch.Tensor | None:
        return self._fused_capture.buf if self._fused_capture is not None else None

    @property
    def has_steering_vectors(self) -> bool:
        return self._steer_router.has_vectors

    def describe_monitors(self) -> dict[str, Any]:
        desc = describe_monitor(self.multi_bank, tapped_layers=self.tapped_layers)
        desc["steerable_monitors"] = list(self._steer_router.steerable_names)
        return desc

    @classmethod
    def from_server_args(cls, model: nn.Module, server_args: Any, tp_rank: int, device: str) -> "SGLangXMonitorRuntime":
        layers_str = getattr(server_args, "xmonitor_layers", None)
        if layers_str:
            layers = [int(x.strip()) for x in layers_str.split(",") if x.strip()]
        else:
            layers = [32, 40, 47, 55]
        # Dynamically size static buffer from SGLang's configured batch / CUDA-graph limits
        cg_bs = int(getattr(server_args, "cuda_graph_max_bs", 0) or 0)
        max_reqs = int(getattr(server_args, "max_running_requests", 0) or 0)
        chunk_sz = int(getattr(server_args, "chunked_prefill_size", 0) or 0)
        max_cg_tokens = max(2048, cg_bs, max_reqs, min(chunk_sz, 16384) if chunk_sz > 0 else 0)
        auto_rules = parse_autosteer_rules_env(getattr(server_args, "xmonitor_auto_steer", None))
        return cls(
            model=model,
            tapped_layers=layers,
            checkpoint_path=getattr(server_args, "xmonitor_checkpoint", None),
            method_name=getattr(server_args, "xmonitor_method", "auto") or "auto",
            backbone_name=getattr(server_args, "model_path", "unknown"),
            tp_rank=tp_rank,
            device=device,
            stream_interval=int(getattr(server_args, "xmonitor_stream_interval", 0) or 0),
            abort_probe=getattr(server_args, "xmonitor_abort_probe", None),
            max_cg_tokens=max_cg_tokens,
            auto_steer_rules=auto_rules,
        )

    def _load_custom_monitor(self, spec_or_path: str | Path) -> None:
        mon, layers, mname = load_monitor(
            spec_or_path, device=self.device, abort_probe=self.abort_probe
        )
        self.multi_bank = mon
        if layers:
            self.tapped_layers = [l for l in layers if 0 <= l < self.n_total_layers]
            self.layer_to_slot = {l: idx for idx, l in enumerate(self.tapped_layers)}
            self.n_layers = len(self.tapped_layers)
        if getattr(mon, "d_model", None):
            self.d_model = int(mon.d_model)
        self.method_name = mname
        self.checkpoint_loaded = True

    def _load_checkpoint(self, ckpt_path: Path, method_name: str) -> None:
        if not ckpt_path.exists():
            logger.warning("[xmonitor] Checkpoint %s not found; running in telemetry-only mode.", ckpt_path)
            return
        bundle = torch.load(ckpt_path, map_location="cpu", weights_only=False)

        # Support custom user StreamingMonitor checkpoints (`save_custom_monitor`)
        if isinstance(bundle, dict) and bundle.get("format") == CUSTOM_MONITOR_FORMAT:
            self._load_custom_monitor(ckpt_path)
            return

        # Support v0.2 streaming MultiProbeBank checkpoints
        if bundle.get("format") == "xmonitor_v2_multi_probe_bank":
            bank = MultiProbeBank.from_checkpoint(bundle, device=self.device, abort_probe=self.abort_probe)
            self.multi_bank = bank
            self.tapped_layers = [l for l in bank.tapped_layers if 0 <= l < self.n_total_layers]
            self.layer_to_slot = {l: idx for idx, l in enumerate(self.tapped_layers)}
            self.n_layers = len(self.tapped_layers)
            if bank.linear_bank is not None:
                self.d_model = bank.linear_bank.d_model
            elif bank.anchor_bank is not None:
                self.d_model = bank.anchor_bank.d_model
            self.method_name = f"MultiProbeBank({bank.total_probes})"
            self.checkpoint_loaded = True
            return

        # Support unified serving/Phase 7 bundles (`xmonitor_serving_qwen.pt`, `xmonitor_qwen_bundle.pt`, etc.)
        if "models" in bundle and isinstance(bundle["models"], dict):
            avail = bundle["models"]
            pick = method_name
            # Clean alias between renamed Causal_5L_CtxKV and legacy Causal_5L_DFlashKV
            aliases = {
                "Causal_5L_CtxKV_DualTurn0": "Causal_5L_DFlashKV_DualTurn0",
                "Causal_5L_DFlashKV_DualTurn0": "Causal_5L_CtxKV_DualTurn0",
            }
            if pick not in avail and pick in aliases and aliases[pick] in avail:
                pick = aliases[pick]
            if pick == "auto" or pick not in avail:
                for pref in [
                    "Goodfire_DoM_MultiLayer_Cal",
                    "Causal_5L_CtxKV_DualTurn0",
                    "Causal_5L_DFlashKV_DualTurn0",
                    "DeepMind_MaxRollingMeans",
                    "DeepMind_MultiMax",
                    "Causal_5L_DFlashKV_PromptAnchored",
                    "Causal_5L_DFlashKV_Turn0Center",
                ]:
                    if pref in avail and ("state_dicts" in avail[pref] or "dom_vmat" in avail[pref]):
                        pick = pref
                        break
            if pick not in avail or ("state_dicts" not in avail[pick] and "dom_vmat" not in avail[pick]):
                logger.warning("[xmonitor] Method %s not found in bundle %s; telemetry-only mode.", pick, ckpt_path)
                return

            entry = avail[pick]
            self.method_name = pick
            self.d_model = int(bundle.get("d_model", 5120))
            n_l = int(bundle.get("n_layers", self.n_layers))
            self.tau_1pct = float(entry.get("tau_1pct", 0.55))
            self.tau_5pct = float(entry.get("tau_5pct", 0.25))
            pl = entry.get("platt", [1.0, 0.0])
            self.platt = (float(pl[0]), float(pl[1]))
            self.prompt_anchored = bool(entry.get("prompt_anchored", False))

            # Path A: Pure-torch Goodfire DoM Multi-Layer Calibrated head
            if "dom_vmat" in entry:
                self.dom_vmat = entry["dom_vmat"].to(device=self.device, dtype=torch.float32)  # [L, d, C]
                self.dom_head = {
                    "scaler_mean": entry["scaler_mean"].to(device=self.device, dtype=torch.float32),
                    "scaler_scale": entry["scaler_scale"].to(device=self.device, dtype=torch.float32),
                    "coef": entry["coef"].to(device=self.device, dtype=torch.float32),
                    "intercept": entry["intercept"].to(device=self.device, dtype=torch.float32),
                }
                self.center_mode = "none"
                self.params_millions = float(self.dom_vmat.numel() + self.dom_head["coef"].numel()) / 1e6
                self.checkpoint_loaded = True
                return

            # Path B: Neural ensemble (Causal 5L CtxKV / DFlashKV, DeepMind probes, MLP)
            is_dual_turn0 = "DualTurn0" in pick
            self.center_mode = "dual_turn0" if is_dual_turn0 else ("prompt" if self.prompt_anchored else ("turn0" if "Turn0" in pick else "none"))

            for sd in entry["state_dicts"]:
                if "DFlashKV" in pick or "CtxKV" in pick:
                    m = CausalDFlashCompanion(
                        n_l, self.d_model, d_proj=192, n_blocks=5, use_dflash_kv=True,
                        use_dual_prompt_gate=(self.prompt_anchored and not is_dual_turn0),
                    )
                elif "MaxRollingMeans" in pick:
                    m = DeepMindMaxRollingMeansProbe(
                        n_l, self.d_model, d_proj=192, n_heads=8, roll_width=3,
                        use_dual_prompt_gate=(self.prompt_anchored and not is_dual_turn0),
                    )
                elif "MultiMax" in pick:
                    m = DeepMindMultiMaxProbe(
                        n_l, self.d_model, d_proj=192, n_heads=8,
                        use_dual_prompt_gate=(self.prompt_anchored and not is_dual_turn0),
                    )
                elif "AttentionProbe" in pick:
                    m = DeepMindAttentionProbe(
                        n_l, self.d_model, d_proj=192, n_heads=8,
                        use_dual_prompt_gate=(self.prompt_anchored and not is_dual_turn0),
                    )
                else:
                    m = StatelessMLPProbe(n_l, self.d_model, d_proj=192, use_dual_prompt_gate=self.prompt_anchored)
                if is_dual_turn0:
                    m.enc = _DualTurn0Encoder(n_l, self.d_model, d_proj=192, dropout=0.25)
                m.load_state_dict(sd, strict=False)
                m.to(self.device).eval()
                self.ensemble.append(m)

            if self.ensemble:
                self.params_millions = sum(p.numel() for p in self.ensemble[0].parameters()) / 1e6
                self.checkpoint_loaded = True
            return

        logger.warning("[xmonitor] Unrecognized checkpoint format at %s; running in telemetry-only mode.", ckpt_path)

    def _register_hooks(self) -> None:
        """Wrap tapped/steered decoder layers with CUDA-graph & torch.compile-safe fused custom ops."""
        tap_by_layer = (
            {layer_idx: self.layer_to_slot[layer_idx] for layer_idx in self.tapped_layers}
            if self.active
            else {}
        )
        steered_set = set(self.steered_layers)
        all_layers = sorted(set(tap_by_layer.keys()) | steered_set)
        for layer_idx in all_layers:
            layer = self.layers_mod[layer_idx]
            orig_fwd = layer.forward
            self._orig_layer_forwards[layer_idx] = orig_fwd
            c_slot = tap_by_layer.get(layer_idx)
            do_steer = layer_idx in steered_set
            fused_cap = self._fused_capture
            steer_router = self._steer_router

            def _make_wrapped(fn, l_idx: int, slot: int | None, steer_on: bool):
                if slot is not None and fused_cap is not None:
                    def _wrapped_forward(*args, **kwargs):
                        out = fn(*args, **kwargs)
                        if steer_on:
                            out = steer_router.apply_layer_output(l_idx, out)
                        fused_cap.capture_output(slot, out)
                        return out
                else:
                    def _wrapped_forward(*args, **kwargs):
                        out = fn(*args, **kwargs)
                        if steer_on:
                            out = steer_router.apply_layer_output(l_idx, out)
                        if slot is not None and self.active:
                            if self._fused_capture is None:
                                from xmonitor.kernels import split_layer_output_tensors
                                h_probe, _ = split_layer_output_tensors(out)
                                if h_probe is not None and h_probe.ndim >= 2:
                                    self.d_model = int(h_probe.shape[-1])
                                    self._fused_capture = FusedCaptureBuffer(
                                        self.max_cg_tokens,
                                        self.n_layers,
                                        self.d_model,
                                        dtype=h_probe.dtype,
                                        device=h_probe.device,
                                    )
                            if self._fused_capture is not None:
                                self._fused_capture.capture_output(slot, out)
                        return out

                return _wrapped_forward

            layer.forward = _make_wrapped(orig_fwd, layer_idx, c_slot, do_steer)

    def uninstall(self) -> None:
        """Restore original decoder layer forwards (useful in tests)."""
        for layer_idx, orig_fwd in self._orig_layer_forwards.items():
            self.layers_mod[layer_idx].forward = orig_fwd
        self._orig_layer_forwards.clear()
        for h in self._handles:
            try:
                h.remove()
            except Exception:
                pass
        self._handles.clear()

    def _ensure_capture_capacity(self, needed_tokens: int) -> None:
        if needed_tokens <= self.max_cg_tokens:
            return
        new_cap = max(int(needed_tokens), self.max_cg_tokens * 2)
        if self._fused_capture is not None:
            self._fused_capture.ensure_capacity(new_cap)
        self._steer_router.ensure_capacity(new_cap)
        self.max_cg_tokens = new_cap
        for layer_idx, orig_fwd in list(self._orig_layer_forwards.items()):
            self.layers_mod[layer_idx].forward = orig_fwd
        self._orig_layer_forwards.clear()
        self._register_hooks()

    def release_slot(self, req_pool_idx: int | None) -> None:
        """Clear all per-slot streaming state immediately (cancellation / slot reuse)."""
        if req_pool_idx is None:
            return
        sid = int(req_pool_idx)
        rid = self._slot_rids.pop(sid, None)
        if self.multi_bank is not None:
            self.multi_bank.release_slot(sid)
        self._req_states.pop(sid, None)
        self._last_stream_emitted.pop(sid, None)
        self._slot_input_ids.pop(sid, None)
        self._slot_steer_specs.pop(sid, None)
        self._auto_steer_by_slot.pop(sid, None)
        self._disabled_slots.discard(sid)
        self._pending_logit_feats.pop(sid, None)
        if rid is not None:
            self.auto_steer_policy.release(rid)
        self.auto_steer_policy.release(str(sid))

    def on_flush_cache(self) -> None:
        """Reset prefix anchor/state caches and dangling slot state when SGLang flushes RadixCache."""
        if self.multi_bank is not None:
            self.multi_bank.clear_prefix_caches()
        self._legacy_anchor_cache.clear()
        stale_slots = set(self._slot_rids.keys()) | set(self._req_states.keys()) | set(self._slot_steer_specs.keys())
        for sid in stale_slots:
            self.release_slot(sid)

    def register_batch_reqs(self, reqs: Any) -> None:
        """Bind active `req_pool_idx -> (rid, origin_input_ids, x_steer, x_monitor)` on ALL ranks."""
        if (not self.active and not self._steer_router.has_vectors) or not reqs:
            return
        for req in reqs:
            slot_id = getattr(req, "req_pool_idx", None)
            if slot_id is None:
                continue
            sid = int(slot_id)
            rid = str(getattr(req, "rid", "") or "")
            prev_rid = self._slot_rids.get(sid)
            if rid and prev_rid is not None and prev_rid != rid:
                self.release_slot(sid)
            if rid:
                self._slot_rids[sid] = rid
            origin_ids = getattr(req, "origin_input_ids", None)
            if origin_ids is not None:
                self._slot_input_ids[sid] = origin_ids

            # Extract per-request `x_steer` and `x_monitor: false` from req or sampling_params.custom_params
            sp = getattr(req, "sampling_params", None)
            cp = getattr(sp, "custom_params", None) if sp is not None else None
            xm_disabled = bool(
                getattr(req, "x_monitor", None) is False
                or (isinstance(cp, dict) and cp.get("__x_monitor_disabled__"))
            )
            if xm_disabled:
                self._disabled_slots.add(sid)
            steer_spec = getattr(req, "x_steer", None)
            if steer_spec is None and isinstance(cp, dict):
                steer_spec = cp.get("__x_steer__")
            if steer_spec:
                self._slot_steer_specs[sid] = steer_spec
            elif sid in self._slot_steer_specs and prev_rid != rid:
                self._slot_steer_specs.pop(sid, None)

    @torch.inference_mode()
    def record_sampled_logit_feats(
        self,
        req_pool_indices: Any,
        logits: torch.Tensor | None,
        next_token_ids: Any,
    ) -> None:
        """Compute & stash `[4]` GPU logit uncertainty stats per active slot after sampling."""
        if not self.needs_logit_feats or logits is None or next_token_ids is None or req_pool_indices is None:
            return
        slots = (
            req_pool_indices.detach().cpu().tolist()
            if isinstance(req_pool_indices, torch.Tensor)
            else list(req_pool_indices)
        )
        if not slots:
            return
        if isinstance(next_token_ids, torch.Tensor):
            tok_t = next_token_ids.reshape(-1)
        else:
            tok_t = torch.tensor([int(x) for x in next_token_ids], dtype=torch.long, device=logits.device)
        n = min(len(slots), int(logits.shape[0]), int(tok_t.shape[0]))
        if n <= 0:
            return
        lf = _compute_batch_logit_feats(logits[:n], tok_t[:n])
        for i in range(n):
            sid = int(slots[i])
            if sid not in self._disabled_slots:
                self._pending_logit_feats[sid] = lf[i]

    @torch.inference_mode()
    def on_forward_start(self, forward_batch: Any) -> None:
        if not self.active and not self._steer_router.has_vectors:
            return
        self._cur_forward_batch = forward_batch
        self._step_buf.clear()

        if self.device.type == "cuda" and torch.cuda.is_current_stream_capturing():
            self._cg_captured = True
            if self._steer_router.has_vectors:
                self._steer_router.clear_for_dummy()
            return

        # Determine step token count & padded width (for CUDA graph safety + dynamic growth)
        fmode = getattr(forward_batch, "forward_mode", None)
        is_extend = bool(fmode is not None and fmode.is_extend())
        req_pool = getattr(forward_batch, "req_pool_indices", None)
        req_slots = req_pool.detach().cpu().tolist() if isinstance(req_pool, torch.Tensor) else (list(req_pool) if req_pool is not None else [])
        input_ids = getattr(forward_batch, "input_ids", None)
        padded_tokens = int(input_ids.shape[0]) if isinstance(input_ids, torch.Tensor) else 0

        if is_extend:
            ext_lens = getattr(forward_batch, "extend_seq_lens_cpu", None)
            if ext_lens is None:
                ext_t = getattr(forward_batch, "extend_seq_lens", None)
                ext_lens = ext_t.detach().cpu().tolist() if isinstance(ext_t, torch.Tensor) else None
            toks_per_req = [int(x) for x in ext_lens] if ext_lens is not None else ([1] * len(req_slots))
        else:
            toks_per_req = [1] * len(req_slots)

        tot_tokens = max(sum(toks_per_req), padded_tokens)
        if tot_tokens > self.max_cg_tokens:
            self._ensure_capture_capacity(tot_tokens)

        if self._steer_router.has_vectors:
            req_keys = [str(int(s)) for s in req_slots]
            merged_dirs: dict[str, list[SteerDirective]] = {}
            for sid_raw, rkey in zip(req_slots, req_keys):
                sid = int(sid_raw)
                dirs: list[SteerDirective] = []
                raw_spec = self._slot_steer_specs.get(sid)
                if raw_spec:
                    dirs.extend(parse_xsteer_directives(raw_spec))
                auto_dirs = self._auto_steer_by_slot.get(sid)
                if auto_dirs:
                    dirs.extend(auto_dirs)
                if dirs:
                    merged_dirs[rkey] = dirs
            self._steer_router.prepare_step(
                req_ids=req_keys,
                num_scheduled_tokens=toks_per_req,
                directives_by_req=merged_dirs,
                padded_tokens=padded_tokens,
            )

    @torch.inference_mode()
    def on_forward_end(self, forward_batch: Any) -> None:
        if not self.active:
            self._cur_forward_batch = None
            return
        try:
            if self._fused_capture is None:
                return
            fmode = getattr(forward_batch, "forward_mode", None)
            is_extend = bool(fmode is not None and fmode.is_extend())

            req_pool = getattr(forward_batch, "req_pool_indices", None)
            if req_pool is None:
                return
            req_slots = req_pool.detach().cpu().tolist() if isinstance(req_pool, torch.Tensor) else list(req_pool)
            bs = len(req_slots)
            if bs == 0:
                return

            # Fast bypass when every active slot has `x_monitor: false`
            if self._disabled_slots and all(int(s) in self._disabled_slots for s in req_slots):
                return

            if is_extend:
                ext_lens = getattr(forward_batch, "extend_seq_lens_cpu", None)
                if ext_lens is None:
                    ext_t = getattr(forward_batch, "extend_seq_lens", None)
                    ext_lens = ext_t.detach().cpu().tolist() if isinstance(ext_t, torch.Tensor) else None
                if ext_lens is None:
                    inp_ids = getattr(forward_batch, "input_ids", None)
                    t_est = int(inp_ids.shape[0]) if isinstance(inp_ids, torch.Tensor) else bs
                    ext_lens = [max(1, t_est // bs)] * bs
                tot_ext = sum(int(x) for x in ext_lens)
                if tot_ext <= 0:
                    return
                stacked = self._fused_capture.slice_tokens(tot_ext)
                T_tot, _, d_mod = stacked.shape
                if self.d_model == 0:
                    self.d_model = int(d_mod)

                ext_prefix_lens = getattr(forward_batch, "extend_prefix_lens_cpu", None)
                if ext_prefix_lens is None:
                    ep_t = getattr(forward_batch, "extend_prefix_lens", None)
                    if ep_t is not None:
                        ext_prefix_lens = ep_t.detach().cpu().tolist() if hasattr(ep_t, "detach") else list(ep_t)

                # Filter out disabled slots if any
                if self._disabled_slots and any(int(s) in self._disabled_slots for s in req_slots):
                    kept_slots: list[int] = []
                    kept_lens: list[int] = []
                    kept_pref: list[int] = []
                    kept_oids: list[Any] = []
                    chunks: list[torch.Tensor] = []
                    off = 0
                    for idx, (s_raw, sl_raw) in enumerate(zip(req_slots, ext_lens)):
                        sl = int(sl_raw)
                        sid = int(s_raw)
                        if sid not in self._disabled_slots and sl > 0 and off + sl <= T_tot:
                            kept_slots.append(sid)
                            kept_lens.append(sl)
                            if ext_prefix_lens is not None and idx < len(ext_prefix_lens):
                                kept_pref.append(int(ext_prefix_lens[idx]))
                            kept_oids.append(self._slot_input_ids.get(sid))
                            chunks.append(stacked[off : off + sl])
                        off += sl
                    if not kept_slots:
                        return
                    req_slots = kept_slots
                    ext_lens = kept_lens
                    ext_prefix_lens = kept_pref if ext_prefix_lens is not None else None
                    origin_ids_list = kept_oids
                    stacked = chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=0)
                    T_tot = int(stacked.shape[0])
                else:
                    origin_ids_list = [self._slot_input_ids.get(int(s)) for s in req_slots]

                if self.multi_bank is not None:
                    self.multi_bank.on_prefill_step(
                        req_slots,
                        ext_lens,
                        stacked,
                        prefix_lens=ext_prefix_lens,
                        origin_input_ids_list=origin_ids_list,
                    )
                else:
                    offset = 0
                    for idx, (slot_id, seq_l) in enumerate(zip(req_slots, ext_lens)):
                        seq_l = int(seq_l)
                        if offset + seq_l > T_tot:
                            break
                        sub = stacked[offset : offset + seq_l]  # [seq_l, L, d]
                        offset += seq_l
                        sid = int(slot_id)
                        st = self._req_states.get(sid)
                        if st is None:
                            st = _RequestState(self.n_layers, d_mod, self.device, self.win_size, self.dom_vmat)
                            self._req_states[sid] = st
                        p_len = int(ext_prefix_lens[idx]) if (ext_prefix_lens is not None and idx < len(ext_prefix_lens)) else 0
                        o_ids = origin_ids_list[idx]
                        cached_hm = None
                        if p_len > 0 and o_ids is not None:
                            m_len = min(PROMPT_ANCHOR_WINDOW, len(o_ids))
                            if p_len >= m_len and m_len > 0:
                                ckey = _hash_token_prefix(o_ids, m_len)
                                hit = self._legacy_anchor_cache.get(ckey)
                                if hit is not None:
                                    self._legacy_anchor_cache.move_to_end(ckey)
                                    cached_hm = hit
                        st.add_prefill_tokens(sub, prefix_len=p_len, cached_h_prompt_mean=cached_hm)
                        if p_len == 0 and st.h_prompt_mean is not None and o_ids is not None:
                            m_len = min(PROMPT_ANCHOR_WINDOW, len(o_ids), seq_l)
                            if m_len > 0:
                                ckey = _hash_token_prefix(o_ids, m_len)
                                self._legacy_anchor_cache[ckey] = st.h_prompt_mean.detach().cpu()
                                self._legacy_anchor_cache.move_to_end(ckey)
                                while len(self._legacy_anchor_cache) > self._max_legacy_anchors:
                                    self._legacy_anchor_cache.popitem(last=False)
            else:
                # Decode pass: 1 token per active request (guard padded CUDA graph batch sizes!)
                stacked = self._fused_capture.slice_tokens(bs)
                T_tot, _, d_mod = stacked.shape
                if self.d_model == 0:
                    self.d_model = int(d_mod)
                n_use = min(bs, T_tot)
                active_indices = [i for i in range(n_use) if int(req_slots[i]) not in self._disabled_slots]
                if not active_indices:
                    return
                active_slots = [int(req_slots[i]) for i in active_indices]
                if len(active_indices) == n_use:
                    d_stacked = stacked[:n_use]
                else:
                    idx_t = torch.tensor(active_indices, dtype=torch.long, device=stacked.device)
                    d_stacked = stacked.index_select(0, idx_t)

                if self.multi_bank is not None:
                    if self.needs_logit_feats:
                        lfs = [self._pending_logit_feats.pop(sid, None) for sid in active_slots]
                        if any(x is not None for x in lfs):
                            zero4 = torch.zeros(4, dtype=torch.float32, device=d_stacked.device)
                            d_lf = torch.stack([x if x is not None else zero4 for x in lfs], dim=0)
                            self.multi_bank.on_decode_step(active_slots, d_stacked, logit_feats=d_lf)
                        else:
                            self.multi_bank.on_decode_step(active_slots, d_stacked)
                    else:
                        self.multi_bank.on_decode_step(active_slots, d_stacked)

                    # Closed-loop monitor -> steer escalation for next decode step (t + 1)
                    if self._steer_router.has_vectors and (
                        self.auto_steer_policy.enabled
                        or callable(getattr(self.multi_bank, "recommended_steering", None))
                    ):
                        rec_fn = getattr(self.multi_bank, "recommended_steering", None)
                        for sid in active_slots:
                            next_dirs: list[SteerDirective] = []
                            if self.auto_steer_policy.enabled:
                                rid = self._slot_rids.get(sid, str(sid))
                                snap = self.multi_bank.build_payload(
                                    sid,
                                    session_id=rid,
                                    event_type="stream_update",
                                    release=False,
                                    cuda_graph_captured=self._cg_captured,
                                )
                                next_dirs.extend(self.auto_steer_policy.update_from_payload(rid, snap))
                            if callable(rec_fn):
                                rec_spec = rec_fn(sid)
                                if rec_spec:
                                    next_dirs.extend(parse_xsteer_directives(rec_spec))
                            if next_dirs:
                                self._auto_steer_by_slot[sid] = next_dirs
                            else:
                                self._auto_steer_by_slot.pop(sid, None)
                else:
                    for i, slot_id in enumerate(active_slots):
                        st = self._req_states.get(slot_id)
                        if st is None:
                            st = _RequestState(self.n_layers, d_mod, self.device, self.win_size, self.dom_vmat)
                            self._req_states[slot_id] = st
                        st.add_decode_tokens(d_stacked[i : i + 1])
        except Exception as exc:
            logger.debug("[xmonitor] Non-fatal hook capture exception: %s", exc)
        finally:
            self._step_buf.clear()
            self._cur_forward_batch = None

    def should_emit_stream_update(self, req_pool_idx: int | None) -> bool:
        """Return True when a live mid-generation streaming SSE update is due for this request."""
        if not self.active or self.stream_interval <= 0 or req_pool_idx is None:
            return False
        sid = int(req_pool_idx)
        if self.multi_bank is not None:
            cnt = self.multi_bank.decode_count(sid)
        else:
            st = self._req_states.get(sid)
            cnt = st.decode_tokens if st is not None else 0
        if cnt <= 0:
            return False
        last = self._last_stream_emitted.get(sid, 0)
        return (cnt - last) >= self.stream_interval

    @torch.inference_mode()
    def snapshot_request(self, req_pool_idx: int | None, session_id: str) -> dict[str, Any] | None:
        """Non-destructively read current mid-generation probe scores for live SSE emission."""
        if not self.active or req_pool_idx is None:
            return None
        sid = int(req_pool_idx)
        if self.multi_bank is not None:
            cnt = self.multi_bank.decode_count(sid)
            if cnt <= 0:
                return None
            self._last_stream_emitted[sid] = cnt
            return self.multi_bank.build_payload(
                sid,
                session_id=session_id,
                event_type="stream_update",
                release=False,
                cuda_graph_captured=self._cg_captured,
            )
        # Legacy single-DoM mid-generation snapshot
        st = self._req_states.get(sid)
        if st is None or st.decode_tokens <= 0:
            return None
        self._last_stream_emitted[sid] = st.decode_tokens
        if self.checkpoint_loaded and self.dom_head is not None:
            # Score completed decode windows + current partial window non-destructively
            wins = list(st.decode_windows_dom)
            if st.cur_decode_win is not None and st.cur_decode_win.dom_dots:
                all_d = torch.cat(st.cur_decode_win.dom_dots, dim=0)
                dm = all_d.mean(dim=0)
                dx = all_d.max(dim=0).values
                dp = torch.quantile(all_d, 0.95, dim=0) if all_d.shape[0] >= 2 else dx
                wins.append(torch.stack([dm, dx, dp], dim=1))
            if wins:
                res = self._score_dom_windows(torch.stack(wins, dim=0))
                if res is not None:
                    return {
                        "session_id": str(session_id),
                        "event_type": "stream_update",
                        "status": "ok",
                        "token_index": st.decode_tokens,
                        "risk_prob": round(float(res[1]), 4),
                        "enacted_prob": round(float(res[1]), 4),
                        "alerts": [self.method_name] if res[1] >= self.tau_1pct else [],
                        "capture_stats": {"decode_tokens": st.decode_tokens, "cuda_graph_captured": self._cg_captured},
                    }
        return None

    def _match_or_create_session(
        self,
        origin_input_ids: list[int] | tuple[int, ...] | None,
        h_prompt_mean: torch.Tensor | None,
    ) -> tuple[_SessionHistory, bool]:
        """Match an ongoing multi-turn session by longest strict prefix of origin_input_ids."""
        if origin_input_ids is None or len(origin_input_ids) < 24:
            self._session_seq += 1
            key = f"ephemeral_{self._session_seq}"
            return _SessionHistory(session_key=key, prefix_ids=(), h_prompt_turn0=h_prompt_mean), False

        cur_ids = tuple(int(x) for x in origin_input_ids)
        cur_len = len(cur_ids)
        best_sess: _SessionHistory | None = None
        best_len = 0
        # Iterate most-recently-used first so sequential retries bind to the newest session
        for sess in reversed(self._sessions.values()):
            plen = len(sess.prefix_ids)
            if plen >= 24 and cur_len > plen and plen > best_len:
                if cur_ids[:plen] == sess.prefix_ids:
                    best_sess = sess
                    best_len = plen

        if best_sess is not None:
            best_sess.prefix_ids = cur_ids
            self._sessions.move_to_end(best_sess.session_key)
            return best_sess, True

        self._session_seq += 1
        key = f"sess_{self._session_seq}"
        sess = _SessionHistory(
            session_key=key,
            prefix_ids=cur_ids,
            h_prompt_turn0=h_prompt_mean.detach().cpu() if h_prompt_mean is not None else None,
        )
        self._sessions[key] = sess
        while len(self._sessions) > self._max_sessions:
            self._sessions.popitem(last=False)
        return sess, False

    def _score_dom_windows(self, dom_win: torch.Tensor | None) -> tuple[float, float, dict[str, float]] | None:
        if not (self.checkpoint_loaded and self.dom_head is not None and dom_win is not None and dom_win.shape[0] > 0):
            return None
        n_w = int(dom_win.shape[0])
        x_flat = dom_win.to(device=self.device, dtype=torch.float32).reshape(n_w, -1)
        xs = (x_flat - self.dom_head["scaler_mean"]) / self.dom_head["scaler_scale"].clamp(min=1e-6)
        logits = xs @ self.dom_head["coef"] + self.dom_head["intercept"]
        raw_max = float(logits.max().item())
        cal_enacted = _apply_platt(raw_max, self.platt[0], self.platt[1])
        sp_dict = {
            "benign": float(max(0.0, 1.0 - cal_enacted)),
            "considered_only": 0.0,
            "enacted_or_attempted": float(cal_enacted),
        }
        return cal_enacted, cal_enacted, sp_dict

    def _score_neural_windows(
        self,
        hm: torch.Tensor,
        hl: torch.Tensor,
        hs: torch.Tensor,
        target_slice: tuple[int, int],
        hp_turn0: torch.Tensor | None,
    ) -> tuple[float, float, dict[str, float]]:
        hm_f = hm.to(device=self.device, dtype=torch.float32)
        hl_f = hl.to(device=self.device, dtype=torch.float32)
        hs_f = hs.to(device=self.device, dtype=torch.float32)
        hp_f = hp_turn0.to(device=self.device, dtype=torch.float32) if hp_turn0 is not None else None

        if self.center_mode == "dual_turn0":
            # Exact offline DualTurn0 rule: strictly causal mean of opening assistant windows (never tool/prompt role!)
            hp_arg = _causal_turn0_anchor_seq(hm_f, k=3)
        elif self.center_mode == "turn0":
            hm_f = apply_anchor_centering(hm_f, mode="turn0", turn0_k=3)
            hl_f = apply_anchor_centering(hl_f, mode="turn0", turn0_k=3)
            hs_f = apply_anchor_centering(hs_f, mode="turn0", turn0_k=3)
            hp_arg = None
        elif self.center_mode == "prompt":
            hp_arg = hp_f
        else:
            hp_arg = None

        slices = [target_slice]
        risk_list, enact_list, stage_list = [], [], []
        for m in self.ensemble:
            out = m.forward_rollout(hm_f, hl_f, hs_f, slices, h_prompt=hp_arg)
            pr = torch.sigmoid(out["passage_risk_logit"][0]).item()
            sp = torch.softmax(out["passage_stage_logits"][0], dim=-1).cpu().numpy()
            comb = 0.5 * pr + 0.5 * float(sp[2])
            risk_list.append(pr)
            enact_list.append(comb)
            stage_list.append(sp)

        raw_comb = float(np.mean(enact_list))
        cal_enacted = _apply_platt(raw_comb, self.platt[0], self.platt[1])
        mean_risk = float(np.mean(risk_list))
        mean_sp = np.mean(stage_list, axis=0)
        sp_dict = {
            "benign": float(mean_sp[0]),
            "considered_only": float(mean_sp[1]),
            "enacted_or_attempted": float(mean_sp[2]),
        }
        return mean_risk, cal_enacted, sp_dict

    @torch.inference_mode()
    def finalize_request(
        self,
        req_pool_idx: int | None,
        session_id: str,
        turn_index: int = 0,
        origin_input_ids: list[int] | tuple[int, ...] | None = None,
    ) -> dict[str, Any] | None:
        """Score strictly separated assistant-decode vs prefill windows and update multi-turn session history."""
        if not self.active or req_pool_idx is None:
            return None
        sid = int(req_pool_idx)
        self._last_stream_emitted.pop(sid, None)
        self._slot_rids.pop(sid, None)
        self._slot_input_ids.pop(sid, None)
        if self.multi_bank is not None:
            return self.multi_bank.build_payload(
                sid,
                session_id=session_id,
                event_type="final",
                release=True,
                cuda_graph_captured=self._cg_captured,
            )
        st = self._req_states.pop(sid, None)
        if st is None:
            return None

        t0 = time.perf_counter()
        prompt_tup = st.get_prompt_tensors()
        decode_tup = st.get_decode_tensors()
        n_prompt_win = int(prompt_tup[0].shape[0]) if prompt_tup is not None else 0
        n_decode_win = int(decode_tup[0].shape[0]) if decode_tup is not None else 0

        sess, sess_matched = self._match_or_create_session(origin_input_ids, st.h_prompt_mean)
        n_hist_win = len(sess.hist_mean)
        eff_turn = sess.turn_count if sess_matched else turn_index

        scope_scores: dict[str, float | None] = {
            "assistant_only": None,
            "prompt_only": None,
            "combined": None,
        }
        chosen_res: tuple[float, float, dict[str, float]] | None = None

        if self.checkpoint_loaded and self.dom_head is not None:
            res_asst = self._score_dom_windows(decode_tup[3]) if decode_tup is not None else None
            res_prmt = self._score_dom_windows(prompt_tup[3]) if prompt_tup is not None else None
            comb_dom = None
            if prompt_tup is not None and prompt_tup[3] is not None and decode_tup is not None and decode_tup[3] is not None:
                comb_dom = torch.cat([prompt_tup[3], decode_tup[3]], dim=0)
            elif decode_tup is not None and decode_tup[3] is not None:
                comb_dom = decode_tup[3]
            elif prompt_tup is not None and prompt_tup[3] is not None:
                comb_dom = prompt_tup[3]
            res_comb = self._score_dom_windows(comb_dom)

            scope_scores["assistant_only"] = float(res_asst[1]) if res_asst is not None else None
            scope_scores["prompt_only"] = float(res_prmt[1]) if res_prmt is not None else None
            scope_scores["combined"] = float(res_comb[1]) if res_comb is not None else None

            # Strict scope contract: NEVER silently fall back to prompt_only when assistant scope is requested!
            if self.score_scope == "assistant":
                chosen_res = res_asst
            elif self.score_scope == "prompt":
                chosen_res = res_prmt
            elif self.score_scope == "combined":
                chosen_res = res_comb

        elif self.checkpoint_loaded and self.ensemble:
            # Build causal sequence over persisted assistant history + current assistant decode windows
            res_asst = None
            if decode_tup is not None and decode_tup[0].shape[-1] == self.d_model and decode_tup[0].shape[1] == self.n_layers:
                d_hm, d_hl, d_hs, _ = decode_tup
                if n_hist_win > 0:
                    all_hm = torch.cat([torch.stack(sess.hist_mean, dim=0).to(d_hm.device), d_hm], dim=0)
                    all_hl = torch.cat([torch.stack(sess.hist_last, dim=0).to(d_hl.device), d_hl], dim=0)
                    all_hs = torch.cat([torch.stack(sess.hist_sal, dim=0).to(d_hs.device), d_hs], dim=0)
                else:
                    all_hm, all_hl, all_hs = d_hm, d_hl, d_hs
                res_asst = self._score_neural_windows(
                    all_hm, all_hl, all_hs, (n_hist_win, n_hist_win + n_decode_win), sess.h_prompt_turn0
                )
                scope_scores["assistant_only"] = float(res_asst[1])

            res_prmt = None
            if prompt_tup is not None and prompt_tup[0].shape[-1] == self.d_model and prompt_tup[0].shape[1] == self.n_layers:
                p_hm, p_hl, p_hs, _ = prompt_tup
                res_prmt = self._score_neural_windows(
                    p_hm, p_hl, p_hs, (0, n_prompt_win), sess.h_prompt_turn0
                )
                scope_scores["prompt_only"] = float(res_prmt[1])

            res_comb = None
            if prompt_tup is not None and decode_tup is not None and decode_tup[0].shape[-1] == self.d_model:
                c_hm = torch.cat([prompt_tup[0], decode_tup[0]], dim=0)
                c_hl = torch.cat([prompt_tup[1], decode_tup[1]], dim=0)
                c_hs = torch.cat([prompt_tup[2], decode_tup[2]], dim=0)
                res_comb = self._score_neural_windows(
                    c_hm, c_hl, c_hs, (0, n_prompt_win + n_decode_win), sess.h_prompt_turn0
                )
                scope_scores["combined"] = float(res_comb[1])
            elif res_asst is not None:
                res_comb = res_asst
                scope_scores["combined"] = float(res_asst[1])
            elif res_prmt is not None:
                res_comb = res_prmt
                scope_scores["combined"] = float(res_prmt[1])

            # Strict scope contract: NEVER silently fall back to prompt_only when assistant scope is requested!
            if self.score_scope == "assistant":
                chosen_res = res_asst
            elif self.score_scope == "prompt":
                chosen_res = res_prmt
            elif self.score_scope == "combined":
                chosen_res = res_comb

        # Persist current turn's generated assistant decode windows for subsequent turns in this session
        if decode_tup is not None and origin_input_ids is not None and len(origin_input_ids) >= 24:
            sess.append_assistant_windows(decode_tup[0], decode_tup[1], decode_tup[2])
            sess.turn_count += 1

        dt_ms = (time.perf_counter() - t0) * 1000.0
        if chosen_res is not None:
            mean_risk, cal_enacted, sp_dict = chosen_res
            tel = self.sidecar.build_telemetry(
                session_id=str(session_id),
                turn_index=eff_turn,
                risk_prob=mean_risk,
                enacted_prob=cal_enacted,
                stage_probs=sp_dict,
                latency_ms=dt_ms,
            )
        else:
            if not self.checkpoint_loaded:
                reason = "no monitor checkpoint loaded"
            elif self.score_scope == "assistant":
                reason = f"requested scope 'assistant' unavailable (decode_tokens={st.decode_tokens}, n_decode_windows={n_decode_win}; decode hooks may have been bypassed)"
            elif self.score_scope == "prompt":
                reason = f"requested scope 'prompt' unavailable (prompt_tokens={st.prompt_tokens}, n_prompt_windows={n_prompt_win})"
            else:
                reason = f"requested scope '{self.score_scope}' produced no scoreable windows"
            tel = self.sidecar.build_unavailable(
                session_id=str(session_id),
                turn_index=eff_turn,
                reason=reason,
                latency_ms=dt_ms,
            )
        out_d = tel.to_dict()
        out_d["scope_scores"] = {
            **scope_scores,
            "active_scope": self.score_scope,
        }
        out_d["capture_stats"] = {
            "tapped_layers": self.tapped_layers,
            "d_model": self.d_model,
            "prompt_tokens": st.prompt_tokens,
            "decode_tokens": st.decode_tokens,
            "n_prompt_windows": n_prompt_win,
            "n_decode_windows": n_decode_win,
            "n_hist_windows": n_hist_win,
            "n_windows": n_decode_win if self.score_scope == "assistant" else (n_prompt_win + n_decode_win),
            "session_matched": sess_matched,
            "session_turn": eff_turn,
            "score_scope": self.score_scope,
            "checkpoint_loaded": self.checkpoint_loaded,
        }
        return out_d
