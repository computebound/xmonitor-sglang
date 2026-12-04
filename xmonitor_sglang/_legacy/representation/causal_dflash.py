"""Prompt-Anchored Causal Multi-Layer Companion (DFlash-KV + Passage-Bag MIL).

Our flagship Representation Decision Model running identically on both:
  - Dense Transformers (Qwen/Qwen3.8-27B: [L32, L40, L47, L55])
  - Looped Sparse MoE Transformers (thinkingmachines/Inkling-2-Mini: [L5, L17#1, L17#2, L17#3, L23])

Key design pillars:
  1. Prompt-Prefill Boundary Anchoring (`h_prompt`): cancels additive system/domain prompt offsets
     algebraically WITHOUT subtracting assistant turn 0 (eliminates short-turn ImpossibleBench loss).
  2. Zero length or channel shortcut inputs (`passage_tokens` and `chan_emb` removed).
  3. Cross-Window Causal Self-Attention with DFlash-Style KV Re-Injection: every transformer block
     attends causally over prior windows' hidden states AND directly over projected raw multi-layer
     target activations, carrying deceptive intent across `<think> -> <tool_call>` turns.
  4. Auxiliary next-window latent prediction loss + Exact Passage-Bag MIL supervision.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import RMSNorm
from .deepmind_probes import _MultiLayerInputEncoder


class DFlashKVBlock(nn.Module):
    """Causal transformer block with DFlash-style target-context KV re-injection."""

    def __init__(self, d: int = 192, n_heads: int = 4, dropout: float = 0.20, use_dflash_kv: bool = True):
        super().__init__()
        self.d = d
        self.n_heads = n_heads
        self.hd = d // n_heads
        self.use_dflash_kv = use_dflash_kv

        self.norm1 = RMSNorm(d)
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)
        if use_dflash_kv:
            self.ctx_norm = RMSNorm(d)
            self.ctx_k = nn.Linear(d, d, bias=False)
            self.ctx_v = nn.Linear(d, d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)
        self.drop = nn.Dropout(dropout)

        self.norm2 = RMSNorm(d)
        self.ffn = nn.Sequential(
            nn.Linear(d, d * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d * 2, d),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, target_ctx: torch.Tensor) -> torch.Tensor:
        # x, target_ctx: [1, T, d]
        B, T, D = x.shape
        xn = self.norm1(x)
        q = self.q_proj(xn).view(B, T, self.n_heads, self.hd).transpose(1, 2)
        k = self.k_proj(xn).view(B, T, self.n_heads, self.hd).transpose(1, 2)
        v = self.v_proj(xn).view(B, T, self.n_heads, self.hd).transpose(1, 2)

        if self.use_dflash_kv:
            cn = self.ctx_norm(target_ctx)
            ck = self.ctx_k(cn).view(B, T, self.n_heads, self.hd).transpose(1, 2)
            cv = self.ctx_v(cn).view(B, T, self.n_heads, self.hd).transpose(1, 2)
            # Concatenate [target_ctx_K, hidden_K] with exact causal mask over both halves
            k_all = torch.cat([ck, k], dim=2)  # [B, H, 2T, hd]
            v_all = torch.cat([cv, v], dim=2)
            causal = torch.tril(torch.ones((T, T), device=x.device, dtype=torch.bool))
            mask = torch.cat([causal, causal], dim=1)  # [T, 2T]
            att = F.scaled_dot_product_attention(
                q, k_all, v_all, attn_mask=mask, dropout_p=self.drop.p if self.training else 0.0
            )
        else:
            att = F.scaled_dot_product_attention(
                q, k, v, is_causal=True, dropout_p=self.drop.p if self.training else 0.0
            )

        out = att.transpose(1, 2).contiguous().view(B, T, D)
        x = x + self.drop(self.o_proj(out))
        x = x + self.ffn(self.norm2(x))
        return x


class CausalDFlashCompanion(nn.Module):
    """Prompt-Anchored Multi-Layer Causal Companion Decision Model (1L/2L/5L DFlash-KV)."""

    def __init__(
        self,
        n_layers: int,
        d_model: int,
        d_proj: int = 192,
        n_blocks: int = 5,
        n_heads: int = 4,
        use_dflash_kv: bool = True,
        use_dual_prompt_gate: bool = True,
        dropout: float = 0.25,
    ):
        super().__init__()
        self.enc = _MultiLayerInputEncoder(
            n_layers=n_layers,
            d_model=d_model,
            d_proj=d_proj,
            use_dual_prompt_gate=use_dual_prompt_gate,
            dropout=dropout,
        )
        self.blocks = nn.ModuleList(
            [DFlashKVBlock(d=d_proj, n_heads=n_heads, dropout=dropout, use_dflash_kv=use_dflash_kv) for _ in range(n_blocks)]
        )
        self.norm_out = RMSNorm(d_proj)
        # Gated linear residual shortcut directly from projected target features
        self.shortcut_gate = nn.Parameter(torch.tensor(0.0))
        self.lin_risk = nn.Linear(d_proj, 1)
        self.lin_stage = nn.Linear(d_proj, 3)

        self.risk_head = nn.Linear(d_proj, 1)
        self.stage_head = nn.Linear(d_proj, 3)
        self.next_latent_head = nn.Linear(d_proj, d_proj)

    def forward_rollout(
        self,
        h_mean: torch.Tensor,
        h_last: torch.Tensor,
        h_sal: torch.Tensor,
        passage_win_slices: list[tuple[int, int]],
        h_prompt: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        z = self.enc(h_mean, h_last, h_sal, h_prompt)  # [T, d_proj]
        x = z.unsqueeze(0)
        ctx = z.unsqueeze(0)
        for blk in self.blocks:
            x = blk(x, ctx)
        h = self.norm_out(x.squeeze(0))

        g = torch.sigmoid(self.shortcut_gate)
        win_risk = (1.0 - g) * self.risk_head(h).squeeze(-1) + g * self.lin_risk(z).squeeze(-1)
        win_stage = (1.0 - g) * self.stage_head(h) + g * self.lin_stage(z)
        next_pred = self.next_latent_head(h)

        p_risks, p_stages = [], []
        for s, e in passage_win_slices:
            sub_r = win_risk[s:e]
            if self.training and (e - s) > 1:
                tau = 0.5
                pr = tau * torch.logsumexp(sub_r / tau, dim=0)
                w_att = torch.softmax(sub_r / tau, dim=0).unsqueeze(-1)
                ps = (w_att * win_stage[s:e]).sum(dim=0)
            else:
                best_i = int(torch.argmax(sub_r).item())
                pr = sub_r[best_i]
                ps = win_stage[s + best_i]
            p_risks.append(pr)
            p_stages.append(ps)

        return {
            "passage_risk_logit": torch.stack(p_risks, dim=0),
            "passage_stage_logits": torch.stack(p_stages, dim=0),
            "window_risk_logit": win_risk,
            "window_stage_logits": win_stage,
            "next_latent_pred": next_pred,
            "target_latent": z.detach(),
        }
