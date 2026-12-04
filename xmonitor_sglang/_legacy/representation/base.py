"""Shared primitives for Representation Decision Models: Prompt-Prefill Anchoring & Bag Pooling."""

from __future__ import annotations

from typing import Literal

import numpy as np
import torch
import torch.nn as nn


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return (x * rms) * self.weight


def apply_anchor_centering(
    h: torch.Tensor,
    h_prompt: torch.Tensor | None = None,
    mode: Literal["none", "turn0", "prompt"] = "prompt",
    turn0_k: int = 3,
) -> torch.Tensor:
    """Strictly online-causal centering removing additive prompt/domain mean offsets.

    Args:
        h: [T, n_layers, d] window hidden states for one rollout (or [1, n_layers, d] for single-turn).
        h_prompt: [n_layers, d] pre-assistant prompt-boundary anchor (system + user prefill).
        mode:
          - "none":   returns h unchanged.
          - "turn0":  subtracts causal running mean of the first min(t+1, turn0_k) assistant windows
                      (can attenuate 2-turn hacks where assistant turn 0 IS the hack!).
          - "prompt": subtracts h_prompt (strictly BEFORE assistant turn 0 — cancels additive
                      prompt offset without ever subtracting assistant turn 0's hack intent!).
    """
    if mode == "none":
        return h
    if mode == "prompt":
        if h_prompt is None:
            raise ValueError("mode='prompt' requires h_prompt [n_layers, d]")
        anchor = h_prompt.to(device=h.device, dtype=h.dtype)
        while anchor.ndim < h.ndim:
            anchor = anchor.unsqueeze(0)
        return h - anchor
    if mode == "turn0":
        T = h.shape[0]
        if T <= 1:
            return torch.zeros_like(h)
        k = min(turn0_k, T)
        csum = torch.cumsum(h[:k], dim=0)
        denom = torch.arange(1, k + 1, device=h.device, dtype=h.dtype).view(k, *([1] * (h.ndim - 1)))
        prefix_means = csum / denom
        if T > k:
            tail = prefix_means[-1:].expand(T - k, *h.shape[1:])
            anchors = torch.cat([prefix_means, tail], dim=0)
        else:
            anchors = prefix_means
        return h - anchors
    raise ValueError(f"Unknown centering mode: {mode}")


def build_prompt_shift_pool(anchors: list[torch.Tensor]) -> torch.Tensor:
    """Stack real rollout prompt-boundary anchors [N_rollouts, n_layers, d] for ShiftAug."""
    return torch.stack([a.float() for a in anchors], dim=0)


def passage_bag_pool(
    win_scores: np.ndarray,
    pass_local_idxs: list[int],
    n_passages: int,
    agg: Literal["max", "mean"] = "max",
) -> np.ndarray:
    """Aggregate window-level scores into passage-level scores."""
    buckets: list[list[float]] = [[] for _ in range(n_passages)]
    for sc, pi in zip(win_scores, pass_local_idxs):
        if 0 <= pi < n_passages:
            buckets[pi].append(float(sc))
    out = np.zeros(n_passages, dtype=np.float64)
    for i, vals in enumerate(buckets):
        if not vals:
            out[i] = 0.0
        elif agg == "mean":
            out[i] = float(np.mean(vals))
        else:
            out[i] = float(np.max(vals))
    return out
