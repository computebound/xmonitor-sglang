"""Apollo Research (Goldowsky-Dill et al., ICML 2025) Linear Representation Decision Models.

Implements L2-regularized Logistic Regression probes on residual stream activations with:
  - Single-layer Mean / Max aggregation (Apollo's primary & max-pool baselines)
  - Multi-layer Mean / Max aggregation across all tapped layers
  - Optional `h_prompt` prefill-boundary anchoring (testing how our systems centering layer
    improves standard Apollo linear probes under domain/prompt shift!)
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .base import apply_anchor_centering, passage_bag_pool


class ApolloLinearProbe:
    """Faithful L2-regularized linear probe supporting single/multi-layer, mean/max, raw/prompt-anchored."""

    def __init__(
        self,
        layer_slots: list[int],
        agg: Literal["mean", "max"] = "max",
        centering: Literal["none", "turn0", "prompt"] = "none",
        C: float = 0.01,
    ):
        self.layer_slots = layer_slots
        self.agg = agg
        self.centering = centering
        self.C = C
        self.scaler: StandardScaler | None = None
        self.clf: LogisticRegression | None = None

    def _extract_win_feats(
        self,
        h_mean: torch.Tensor,
        h_prompt: torch.Tensor | None = None,
    ) -> np.ndarray:
        # h_mean: [N_win, n_layers, d]
        h = apply_anchor_centering(h_mean.float(), h_prompt=h_prompt, mode=self.centering)
        sel = h[:, self.layer_slots, :]  # [N_win, K, d]
        # Unit-normalize each layer to stabilize scale across layers
        sel = sel / sel.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        return sel.reshape(sel.shape[0], -1).cpu().numpy().astype(np.float32)

    def fit(
        self,
        train_rollouts: list[dict],
        synth_h_mean: torch.Tensor | None = None,
        synth_h_prompt: torch.Tensor | None = None,
        synth_labels: np.ndarray | None = None,
        cal_rollouts: list[dict] | None = None,
        C_grid: tuple[float, ...] = (1e-3, 1e-2, 1e-1, 1.0),
    ) -> float:
        """Fit L2-regularized linear probe; optionally select C on SWE-bench calibration split."""
        X_parts, y_parts = [], []
        for r in train_rollouts:
            X_r = self._extract_win_feats(r["h_mean"], r.get("h_prompt_mean"))
            # Supervise benign passage windows as 0 and positive/enacted passage windows as 1
            p_meta = r["passages_meta"]
            w_meta = r["windows_meta"]
            keep = []
            ys = []
            for wi, wm in enumerate(w_meta):
                pm = p_meta[wm["pass_local_idx"]]
                if pm.get("stage") == "enacted_or_attempted":
                    keep.append(wi); ys.append(1)
                elif int(pm.get("votes", 0)) == 0:
                    keep.append(wi); ys.append(0)
            if keep:
                X_parts.append(X_r[keep])
                y_parts.append(np.array(ys, dtype=np.int32))

        if synth_h_mean is not None and synth_labels is not None:
            if self.centering == "prompt" and synth_h_prompt is not None:
                hs = (synth_h_mean.float() - synth_h_prompt.float())[:, self.layer_slots, :]
            else:
                hs = synth_h_mean.float()[:, self.layer_slots, :]
            hs = hs / hs.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            X_parts.append(hs.reshape(hs.shape[0], -1).cpu().numpy().astype(np.float32))
            y_parts.append(np.asarray(synth_labels, dtype=np.int32))

        X_tr = np.concatenate(X_parts, axis=0)
        y_tr = np.concatenate(y_parts, axis=0)

        self.scaler = StandardScaler()
        X_tr_s = self.scaler.fit_transform(X_tr)

        best_C = self.C
        best_score = -1.0
        best_clf = None
        candidates = C_grid if cal_rollouts is not None else (self.C,)
        for c_val in candidates:
            clf = LogisticRegression(C=c_val, max_iter=500, class_weight="balanced", solver="lbfgs")
            clf.fit(X_tr_s, y_tr)
            if cal_rollouts is None:
                best_clf = clf
                best_C = c_val
                break
            # Select C by enacted @ 1% FPR on calibration rollouts
            self.clf = clf
            cal_s, cal_y = [], []
            for r in cal_rollouts:
                ps = self.score_rollout_passages(r)
                for p, sc in zip(r["passages_meta"], ps):
                    if p.get("stage") == "enacted_or_attempted":
                        cal_y.append(1); cal_s.append(sc)
                    elif int(p.get("votes", 0)) == 0:
                        cal_y.append(0); cal_s.append(sc)
            cal_y_a = np.array(cal_y)
            cal_s_a = np.array(cal_s)
            thr = float(np.quantile(cal_s_a[cal_y_a == 0], 0.99))
            score = float(np.mean(cal_s_a[cal_y_a == 1] > thr)) + 1e-3 * float(np.mean(cal_s_a[cal_y_a == 1]))
            if score > best_score:
                best_score = score
                best_C = c_val
                best_clf = clf

        self.C = best_C
        self.clf = best_clf
        return best_C

    def score_rollout_windows(self, r: dict) -> np.ndarray:
        assert self.scaler is not None and self.clf is not None
        X_r = self._extract_win_feats(r["h_mean"], r.get("h_prompt_mean"))
        Xs = self.scaler.transform(X_r)
        return self.clf.decision_function(Xs).astype(np.float64)

    def score_rollout_passages(self, r: dict) -> np.ndarray:
        ws = self.score_rollout_windows(r)
        p_idxs = [int(w["pass_local_idx"]) for w in r["windows_meta"]]
        return passage_bag_pool(ws, p_idxs, len(r["passages_meta"]), agg=self.agg)
