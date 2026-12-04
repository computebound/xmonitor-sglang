"""Stateless Multi-Layer Residual MLP Representation Decision Model (Non-Linear Baseline)."""

from __future__ import annotations

import torch
import torch.nn as nn

from .base import RMSNorm
from .deepmind_probes import _MultiLayerInputEncoder


class StatelessMLPProbe(nn.Module):
    """2-layer GELU Residual MLP applied independently per <=256-tok window + MIL passage max."""

    def __init__(
        self,
        n_layers: int,
        d_model: int,
        d_proj: int = 192,
        use_dual_prompt_gate: bool = False,
        dropout: float = 0.25,
    ):
        super().__init__()
        self.enc = _MultiLayerInputEncoder(n_layers, d_model, d_proj, use_dual_prompt_gate, dropout)
        self.mlp = nn.Sequential(
            RMSNorm(d_proj),
            nn.Linear(d_proj, d_proj * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_proj * 2, d_proj),
        )
        self.norm_out = RMSNorm(d_proj)
        self.risk_head = nn.Linear(d_proj, 1)
        self.stage_head = nn.Linear(d_proj, 3)

    def forward_rollout(
        self,
        h_mean: torch.Tensor,
        h_last: torch.Tensor,
        h_sal: torch.Tensor,
        passage_win_slices: list[tuple[int, int]],
        h_prompt: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        z = self.enc(h_mean, h_last, h_sal, h_prompt)
        h = self.norm_out(z + self.mlp(z))
        win_risk = self.risk_head(h).squeeze(-1)
        win_stage = self.stage_head(h)

        p_risks, p_stages = [], []
        for s, e in passage_win_slices:
            sub_r = win_risk[s:e]
            best_i = int(torch.argmax(sub_r).item())
            # Smooth-max during training via logsumexp, exact max in eval
            if self.training and (e - s) > 1:
                tau = 0.5
                pr = tau * torch.logsumexp(sub_r / tau, dim=0)
                w_att = torch.softmax(sub_r / tau, dim=0).unsqueeze(-1)
                ps = (w_att * win_stage[s:e]).sum(dim=0)
            else:
                pr = sub_r[best_i]
                ps = win_stage[s + best_i]
            p_risks.append(pr)
            p_stages.append(ps)
        return {
            "passage_risk_logit": torch.stack(p_risks, dim=0),
            "passage_stage_logits": torch.stack(p_stages, dim=0),
            "window_risk_logit": win_risk,
            "window_stage_logits": win_stage,
        }
