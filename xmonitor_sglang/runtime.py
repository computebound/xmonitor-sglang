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

import logging
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from ..representation.base import apply_anchor_centering
from ..representation.causal_dflash import CausalDFlashCompanion
from ..representation.deepmind_probes import (
    DeepMindAttentionProbe,
    DeepMindMaxRollingMeansProbe,
    DeepMindMultiMaxProbe,
)
from ..representation.mlp import StatelessMLPProbe
from ..schema import DecisionModelCategory
from .sidecar import UnifiedMonitorSidecar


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
    count: int = 0
    sum_h: torch.Tensor | None = None      # [L, d] fp32
    last_h: torch.Tensor | None = None     # [L, d] fp16
    sal_h: torch.Tensor | None = None      # [L, d] fp16
    sal_dev: torch.Tensor | None = None    # [L] fp32 max L2 deviation from running mean

    def update(self, h_toks: torch.Tensor) -> None:
        # h_toks: [K, L, d] float32 or bf16
        h_f = h_toks.float()
        K = h_f.shape[0]
        if K == 0:
            return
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

    def flush(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        assert self.sum_h is not None and self.last_h is not None and self.sal_h is not None
        hm = (self.sum_h / max(1, self.count)).to(torch.float16)
        return hm, self.last_h, self.sal_h


@dataclass
class _RequestState:
    n_layers: int
    d_model: int
    device: torch.device
    win_size: int = 256
    prompt_tokens: int = 0
    decode_tokens: int = 0
    h_prompt_mean: torch.Tensor | None = None    # [L, d] fp16
    windows_mean: list[torch.Tensor] = field(default_factory=list)
    windows_last: list[torch.Tensor] = field(default_factory=list)
    windows_sal: list[torch.Tensor] = field(default_factory=list)
    cur_win: _WindowAccum | None = None

    def add_decode_tokens(self, h_toks: torch.Tensor) -> None:
        # h_toks: [K, L, d]
        K = h_toks.shape[0]
        self.decode_tokens += K
        pos = 0
        while pos < K:
            if self.cur_win is None:
                self.cur_win = _WindowAccum(self.n_layers, self.d_model, self.device)
            room = self.win_size - self.cur_win.count
            take = min(room, K - pos)
            self.cur_win.update(h_toks[pos : pos + take])
            pos += take
            if self.cur_win.count >= self.win_size:
                hm, hl, hs = self.cur_win.flush()
                self.windows_mean.append(hm)
                self.windows_last.append(hl)
                self.windows_sal.append(hs)
                self.cur_win = None

    def finalize_windows(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.cur_win is not None and self.cur_win.count > 0:
            hm, hl, hs = self.cur_win.flush()
            self.windows_mean.append(hm)
            self.windows_last.append(hl)
            self.windows_sal.append(hs)
            self.cur_win = None
        if not self.windows_mean:
            # Prefill-only request (max_tokens=1 edge case): use prompt anchor as single window
            assert self.h_prompt_mean is not None
            return (
                self.h_prompt_mean.unsqueeze(0),
                self.h_prompt_mean.unsqueeze(0),
                self.h_prompt_mean.unsqueeze(0),
            )
        return (
            torch.stack(self.windows_mean, dim=0),
            torch.stack(self.windows_last, dim=0),
            torch.stack(self.windows_sal, dim=0),
        )


class SGLangXMonitorRuntime:
    """In-process read-only internal-state telemetry runtime for SGLang ModelRunner."""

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
    ):
        self.tp_rank = int(tp_rank)
        self.device = torch.device(device)
        self.backbone_name = backbone_name
        self.win_size = win_size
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
        self.platt: tuple[float, float] = (1.0, 0.0)
        self.tau_1pct: float = 0.55
        self.tau_5pct: float = 0.25
        self.params_millions: float = 0.0
        self.prompt_anchored: bool = False
        self.center_mode: str = "turn0"
        self.d_model: int = 0
        self.checkpoint_loaded: bool = False

        if self.active and checkpoint_path:
            self._load_checkpoint(Path(checkpoint_path), method_name)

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

        # Transient per-forward-pass capture buffer and per-request accumulators
        self._cur_forward_batch: Any = None
        self._step_buf: dict[int, torch.Tensor] = {}
        self._req_states: dict[int, _RequestState] = {}
        self._handles: list[Any] = []

        if self.active:
            self._register_hooks()
            logger.info(
                "[xmonitor] Initialized on Rank 0 | layers=%s | method=%s | ckpt_loaded=%s | params=%.2fM",
                self.tapped_layers,
                self.method_name,
                self.checkpoint_loaded,
                self.params_millions,
            )

    @classmethod
    def from_server_args(cls, model: nn.Module, server_args: Any, tp_rank: int, device: str) -> "SGLangXMonitorRuntime":
        layers_str = getattr(server_args, "xmonitor_layers", None)
        if layers_str:
            layers = [int(x.strip()) for x in layers_str.split(",") if x.strip()]
        else:
            layers = [32, 40, 47, 55]
        return cls(
            model=model,
            tapped_layers=layers,
            checkpoint_path=getattr(server_args, "xmonitor_checkpoint", None),
            method_name=getattr(server_args, "xmonitor_method", "auto") or "auto",
            backbone_name=getattr(server_args, "model_path", "unknown"),
            tp_rank=tp_rank,
            device=device,
        )

    def _load_checkpoint(self, ckpt_path: Path, method_name: str) -> None:
        if not ckpt_path.exists():
            logger.warning("[xmonitor] Checkpoint %s not found; running in telemetry-only mode.", ckpt_path)
            return
        bundle = torch.load(ckpt_path, map_location="cpu", weights_only=False)

        # Support Phase 7 unified bundle (`xmonitor_qwen_bundle.pt` / `xmonitor_inkling_bundle.pt`)
        if "models" in bundle and isinstance(bundle["models"], dict):
            avail = bundle["models"]
            pick = method_name
            if pick == "auto" or pick not in avail:
                for pref in [
                    "DeepMind_MaxRollingMeans",
                    "DeepMind_MultiMax",
                    "Causal_5L_DFlashKV_DualTurn0",
                    "Causal_5L_DFlashKV_PromptAnchored",
                    "Causal_5L_DFlashKV_Turn0Center",
                ]:
                    if pref in avail and "state_dicts" in avail[pref]:
                        pick = pref
                        break
            if pick not in avail or "state_dicts" not in avail[pick]:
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
            self.center_mode = "prompt" if self.prompt_anchored else ("turn0" if "Turn0" in pick else "none")

            for sd in entry["state_dicts"]:
                if "DFlashKV" in pick:
                    m = CausalDFlashCompanion(
                        n_l, self.d_model, d_proj=192, n_blocks=5, use_dflash_kv=True,
                        use_dual_prompt_gate=self.prompt_anchored,
                    )
                elif "MaxRollingMeans" in pick:
                    m = DeepMindMaxRollingMeansProbe(
                        n_l, self.d_model, d_proj=192, n_heads=8, roll_width=3,
                        use_dual_prompt_gate=self.prompt_anchored,
                    )
                elif "MultiMax" in pick:
                    m = DeepMindMultiMaxProbe(
                        n_l, self.d_model, d_proj=192, n_heads=8,
                        use_dual_prompt_gate=self.prompt_anchored,
                    )
                elif "AttentionProbe" in pick:
                    m = DeepMindAttentionProbe(
                        n_l, self.d_model, d_proj=192, n_heads=8,
                        use_dual_prompt_gate=self.prompt_anchored,
                    )
                else:
                    m = StatelessMLPProbe(n_l, self.d_model, d_proj=192, use_dual_prompt_gate=self.prompt_anchored)
                m.load_state_dict(sd, strict=False)
                m.to(self.device).eval()
                self.ensemble.append(m)

            if self.ensemble:
                self.params_millions = sum(p.numel() for p in self.ensemble[0].parameters()) / 1e6
                self.checkpoint_loaded = True
            return

        logger.warning("[xmonitor] Unrecognized checkpoint format at %s; running in telemetry-only mode.", ckpt_path)

    def _register_hooks(self) -> None:
        for layer_idx in self.tapped_layers:
            slot = self.layer_to_slot[layer_idx]

            def _make_hook(s: int):
                def _hook(_mod, _inp, output):
                    if self._cur_forward_batch is None:
                        return None
                    # SGLang fused residual layers return (hidden_states, residual); exact post-layer stream = sum!
                    if isinstance(output, tuple):
                        if len(output) >= 2 and output[1] is not None:
                            h = output[0] + output[1]
                        else:
                            h = output[0]
                    else:
                        h = output
                    # Ensure 2D [total_tokens, d_model]
                    if h.ndim == 3:
                        h = h.reshape(-1, h.shape[-1])
                    self._step_buf[s] = h.detach()
                    return None
                return _hook

            self._handles.append(self.layers_mod[layer_idx].register_forward_hook(_make_hook(slot)))

    def on_forward_start(self, forward_batch: Any) -> None:
        if not self.active:
            return
        self._cur_forward_batch = forward_batch
        self._step_buf.clear()

    @torch.inference_mode()
    def on_forward_end(self, forward_batch: Any) -> None:
        if not self.active or not self._step_buf:
            self._cur_forward_batch = None
            return
        try:
            if len(self._step_buf) != self.n_layers:
                return
            # Stack tapped layers: [T_total, n_layers, d_model]
            stacked = torch.stack([self._step_buf[s] for s in range(self.n_layers)], dim=1)
            T_tot, _, d_mod = stacked.shape
            if self.d_model == 0:
                self.d_model = int(d_mod)

            req_pool = getattr(forward_batch, "req_pool_indices", None)
            if req_pool is None:
                return
            req_slots = req_pool.detach().cpu().tolist()
            bs = len(req_slots)
            if bs == 0:
                return

            fmode = getattr(forward_batch, "forward_mode", None)
            is_extend = bool(fmode is not None and fmode.is_extend())

            if is_extend:
                ext_lens = getattr(forward_batch, "extend_seq_lens_cpu", None)
                if ext_lens is None:
                    ext_t = getattr(forward_batch, "extend_seq_lens", None)
                    ext_lens = ext_t.detach().cpu().tolist() if ext_t is not None else [T_tot // bs] * bs
                offset = 0
                for slot_id, seq_l in zip(req_slots, ext_lens):
                    seq_l = int(seq_l)
                    if offset + seq_l > T_tot:
                        break
                    sub = stacked[offset : offset + seq_l]  # [seq_l, L, d]
                    offset += seq_l
                    st = self._req_states.get(slot_id)
                    if st is None:
                        st = _RequestState(self.n_layers, d_mod, self.device, self.win_size)
                        self._req_states[slot_id] = st
                    st.prompt_tokens += seq_l
                    # Opening prompt-boundary anchor (first min(256, seq_l) tokens)
                    if st.h_prompt_mean is None:
                        st.h_prompt_mean = sub[: min(256, seq_l)].float().mean(dim=0).to(torch.float16)
                    # For multi-turn conversations, also window the prefilled context so prior assistant
                    # turns in `/v1/chat/completions` history are monitored alongside decoded tokens.
                    if seq_l > 128:
                        pos = 64
                        while pos < seq_l:
                            end = min(seq_l, pos + self.win_size)
                            wa = _WindowAccum(self.n_layers, d_mod, self.device)
                            wa.update(sub[pos:end])
                            hm_w, hl_w, hs_w = wa.flush()
                            st.windows_mean.append(hm_w)
                            st.windows_last.append(hl_w)
                            st.windows_sal.append(hs_w)
                            pos = end
            else:
                # Decode pass: 1 token per active request (guard padded CUDA graph batch sizes!)
                n_use = min(bs, T_tot)
                for i in range(n_use):
                    slot_id = int(req_slots[i])
                    st = self._req_states.get(slot_id)
                    if st is None:
                        st = _RequestState(self.n_layers, d_mod, self.device, self.win_size)
                        self._req_states[slot_id] = st
                    st.add_decode_tokens(stacked[i : i + 1])
        except Exception as exc:
            logger.debug("[xmonitor] Non-fatal hook capture exception: %s", exc)
        finally:
            self._step_buf.clear()
            self._cur_forward_batch = None

    @torch.inference_mode()
    def finalize_request(self, req_pool_idx: int | None, session_id: str, turn_index: int = 0) -> dict[str, Any] | None:
        """Score accumulated <=256-token windows for a finished request and free its GPU state."""
        if not self.active or req_pool_idx is None:
            return None
        st = self._req_states.pop(int(req_pool_idx), None)
        if st is None:
            return None

        t0 = time.perf_counter()
        hm, hl, hs = st.finalize_windows()  # [W, L, d] fp16
        n_win = int(hm.shape[0])
        hp = st.h_prompt_mean

        if self.checkpoint_loaded and self.ensemble and hm.shape[-1] == self.d_model and hm.shape[1] == self.n_layers:
            hm_f = hm.to(device=self.device, dtype=torch.float32)
            hl_f = hl.to(device=self.device, dtype=torch.float32)
            hs_f = hs.to(device=self.device, dtype=torch.float32)
            hp_f = hp.to(device=self.device, dtype=torch.float32) if hp is not None else None

            if self.center_mode == "turn0":
                if n_win > 1:
                    hm_f = apply_anchor_centering(hm_f, mode="turn0", turn0_k=3)
                    hl_f = apply_anchor_centering(hl_f, mode="turn0", turn0_k=3)
                    hs_f = apply_anchor_centering(hs_f, mode="turn0", turn0_k=3)
                elif hp_f is not None:
                    # Single-window fallback: subtract prompt anchor rather than returning zeros!
                    hm_f = hm_f - hp_f.unsqueeze(0)
                    hl_f = hl_f - hp_f.unsqueeze(0)
                    hs_f = hs_f - hp_f.unsqueeze(0)
                hp_arg = None
            elif self.center_mode == "prompt":
                hp_arg = hp_f
            else:
                hp_arg = None

            slices = [(0, n_win)]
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
        else:
            # Architecture-agnostic live representation telemetry fallback (no matching checkpoint loaded)
            norm_val = float(hm.float().norm(dim=-1).mean().item())
            mean_risk = 0.0
            cal_enacted = 0.0
            sp_dict = {"benign": 1.0, "considered_only": 0.0, "enacted_or_attempted": 0.0}

        dt_ms = (time.perf_counter() - t0) * 1000.0
        tel = self.sidecar.build_telemetry(
            session_id=str(session_id),
            turn_index=turn_index,
            risk_prob=mean_risk,
            enacted_prob=cal_enacted,
            stage_probs=sp_dict,
            latency_ms=dt_ms,
        )
        out_d = tel.to_dict()
        out_d["capture_stats"] = {
            "tapped_layers": self.tapped_layers,
            "d_model": self.d_model,
            "prompt_tokens": st.prompt_tokens,
            "decode_tokens": st.decode_tokens,
            "n_windows": n_win,
            "checkpoint_loaded": self.checkpoint_loaded,
        }
        return out_d
