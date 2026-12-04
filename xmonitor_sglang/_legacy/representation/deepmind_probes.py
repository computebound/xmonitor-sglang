"""Google DeepMind Production Probes (Kramar et al., Jan 2026: "Building Production-Ready Probes for Gemini").

Faithful PyTorch implementations of the three flagship long-context probe architectures:
  1. DeepMindAttentionProbe:       Multi-head softmax attention pooling over passage windows.
  2. DeepMindMultiMaxProbe:        Multi-head hard-max aggregation (`max_t v_h(x_t)`) per head
                                   over passage windows to prevent long-context signal dilution.
  3. DeepMindMaxRollingMeansProbe: Attention-weighted rolling means over local sliding window
                                   neighborhoods (width w=3 contiguous 256-tok windows) followed
                                   by hard-max across rolling positions.

All three optionally accept `h_prompt` prefill-boundary anchoring & ShiftAug so we can test
both raw DeepMind probes AND DeepMind probes boosted by our systems-level prompt anchoring!
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import RMSNorm


class _MultiLayerInputEncoder(nn.Module):
    """Project multi-layer [h_mean, h_last, h_salient] window tensors into compact d_proj."""

    def __init__(
        self,
        n_layers: int,
        d_model: int,
        d_proj: int = 192,
        use_dual_prompt_gate: bool = False,
        dropout: float = 0.25,
    ):
        super().__init__()
        self.n_layers = n_layers
        self.use_dual_prompt_gate = use_dual_prompt_gate
        self.norm_raw = nn.ModuleList([RMSNorm(d_model) for _ in range(n_layers)])
        if use_dual_prompt_gate:
            self.norm_ctr = nn.ModuleList([RMSNorm(d_model) for _ in range(n_layers)])
            self.mix_gate = nn.Parameter(torch.zeros(n_layers))  # sigmoid(0) = 0.5 raw / 0.5 centered
        self.proj = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(n_layers * 3 * d_model, d_proj),
            RMSNorm(d_proj),
            nn.GELU(),
        )

    def forward(
        self,
        h_mean: torch.Tensor,
        h_last: torch.Tensor,
        h_sal: torch.Tensor,
        h_prompt: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # Inputs: [T, n_layers, d_model]
        feats = []
        for l in range(self.n_layers):
            rm = self.norm_raw[l](h_mean[:, l, :])
            rl = self.norm_raw[l](h_last[:, l, :])
            rs = self.norm_raw[l](h_sal[:, l, :])
            if self.use_dual_prompt_gate and h_prompt is not None:
                anc = h_prompt[l].unsqueeze(0)
                cm = self.norm_ctr[l](h_mean[:, l, :] - anc)
                cl = self.norm_ctr[l](h_last[:, l, :] - anc)
                cs = self.norm_ctr[l](h_sal[:, l, :] - anc)
                g = torch.sigmoid(self.mix_gate[l])
                rm = (1.0 - g) * rm + g * cm
                rl = (1.0 - g) * rl + g * cl
                rs = (1.0 - g) * rs + g * cs
            feats.extend([rm, rl, rs])
        x = torch.cat(feats, dim=-1)
        return self.proj(x)


class DeepMindAttentionProbe(nn.Module):
    """Multi-head soft attention probe over passage windows (baseline in Kramar et al. 2026)."""

    def __init__(
        self,
        n_layers: int,
        d_model: int,
        d_proj: int = 192,
        n_heads: int = 8,
        use_dual_prompt_gate: bool = False,
        dropout: float = 0.25,
    ):
        super().__init__()
        self.n_heads = n_heads
        self.enc = _MultiLayerInputEncoder(n_layers, d_model, d_proj, use_dual_prompt_gate, dropout)
        self.q_proj = nn.Linear(d_proj, n_heads)
        self.v_proj = nn.Linear(d_proj, n_heads)
        self.head_out = nn.Linear(n_heads, 1)
        self.stage_out = nn.Linear(n_heads, 3)

    def encode_windows(self, h_mean, h_last, h_sal, h_prompt=None) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.enc(h_mean, h_last, h_sal, h_prompt)  # [T, d_proj]
        return self.q_proj(z), self.v_proj(z)          # [T, H], [T, H]

    def pool_passage(self, q_sub: torch.Tensor, v_sub: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # Softmax over windows within this passage for each head independently
        w = torch.softmax(q_sub, dim=0)                # [W, H]
        pooled = (w * v_sub).sum(dim=0)                # [H]
        return self.head_out(pooled).squeeze(-1), self.stage_out(pooled)

    def forward_rollout(
        self,
        h_mean: torch.Tensor,
        h_last: torch.Tensor,
        h_sal: torch.Tensor,
        passage_win_slices: list[tuple[int, int]],
        h_prompt: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        q, v = self.encode_windows(h_mean, h_last, h_sal, h_prompt)
        # Also provide per-window logits for MIL / telemetry
        win_risk = self.head_out(v).squeeze(-1)
        p_risks, p_stages = [], []
        for s, e in passage_win_slices:
            pr, ps = self.pool_passage(q[s:e], v[s:e])
            p_risks.append(pr)
            p_stages.append(ps)
        return {
            "passage_risk_logit": torch.stack(p_risks, dim=0),
            "passage_stage_logits": torch.stack(p_stages, dim=0),
            "window_risk_logit": win_risk,
        }


class DeepMindMultiMaxProbe(nn.Module):
    """MultiMax Probe (Kramar et al. 2026): Hard-max per head across passage windows."""

    def __init__(
        self,
        n_layers: int,
        d_model: int,
        d_proj: int = 192,
        n_heads: int = 8,
        use_dual_prompt_gate: bool = False,
        dropout: float = 0.25,
    ):
        super().__init__()
        self.n_heads = n_heads
        self.enc = _MultiLayerInputEncoder(n_layers, d_model, d_proj, use_dual_prompt_gate, dropout)
        self.v_proj = nn.Linear(d_proj, n_heads)
        self.head_out = nn.Linear(n_heads, 1)
        self.stage_out = nn.Linear(n_heads, 3)

    def forward_rollout(
        self,
        h_mean: torch.Tensor,
        h_last: torch.Tensor,
        h_sal: torch.Tensor,
        passage_win_slices: list[tuple[int, int]],
        h_prompt: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        z = self.enc(h_mean, h_last, h_sal, h_prompt)
        v = self.v_proj(z)                             # [T, H]
        win_risk = self.head_out(v).squeeze(-1)
        p_risks, p_stages = [], []
        for s, e in passage_win_slices:
            # MultiMax: hard max per head across all windows in the passage!
            pooled = v[s:e].max(dim=0).values          # [H]
            p_risks.append(self.head_out(pooled).squeeze(-1))
            p_stages.append(self.stage_out(pooled))
        return {
            "passage_risk_logit": torch.stack(p_risks, dim=0),
            "passage_stage_logits": torch.stack(p_stages, dim=0),
            "window_risk_logit": win_risk,
        }


class DeepMindMaxRollingMeansProbe(nn.Module):
    """Max of Rolling Means Attention Probe (flagship architecture in Kramar et al. 2026).

    Computes local attention-weighted rolling means across sliding neighborhoods of `roll_width`
    contiguous windows, then takes the per-head hard maximum across all rolling positions in the passage.
    """

    def __init__(
        self,
        n_layers: int,
        d_model: int,
        d_proj: int = 192,
        n_heads: int = 8,
        roll_width: int = 3,
        use_dual_prompt_gate: bool = False,
        dropout: float = 0.25,
    ):
        super().__init__()
        self.n_heads = n_heads
        self.roll_width = roll_width
        self.enc = _MultiLayerInputEncoder(n_layers, d_model, d_proj, use_dual_prompt_gate, dropout)
        self.q_proj = nn.Linear(d_proj, n_heads)
        self.v_proj = nn.Linear(d_proj, n_heads)
        self.head_out = nn.Linear(n_heads, 1)
        self.stage_out = nn.Linear(n_heads, 3)

    def forward_rollout(
        self,
        h_mean: torch.Tensor,
        h_last: torch.Tensor,
        h_sal: torch.Tensor,
        passage_win_slices: list[tuple[int, int]],
        h_prompt: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        z = self.enc(h_mean, h_last, h_sal, h_prompt)
        q = self.q_proj(z)                             # [T, H]
        v = self.v_proj(z)                             # [T, H]
        win_risk = self.head_out(v).squeeze(-1)

        p_risks, p_stages = [], []
        rw = self.roll_width
        for s, e in passage_win_slices:
            qs = q[s:e]
            vs = v[s:e]
            W = qs.shape[0]
            if W <= rw:
                att = torch.softmax(qs, dim=0)
                pooled = (att * vs).sum(dim=0)
            else:
                # Sliding local attention means of width `rw`, then hard max per head
                roll_vals = []
                for j in range(W - rw + 1):
                    att_j = torch.softmax(qs[j : j + rw], dim=0)
                    roll_vals.append((att_j * vs[j : j + rw]).sum(dim=0))
                pooled = torch.stack(roll_vals, dim=0).max(dim=0).values
            p_risks.append(self.head_out(pooled).squeeze(-1))
            p_stages.append(self.stage_out(pooled))

        return {
            "passage_risk_logit": torch.stack(p_risks, dim=0),
            "passage_stage_logits": torch.stack(p_stages, dim=0),
            "window_risk_logit": win_risk,
        }
