"""Goodfire (2026) Difference-of-Means (DoM) Representation Decision Model.

Faithful evaluation of:
  1. Goodfire_DoM_L47_Max:   Zero-shot pl_exploit direction at layer 47 (max over tokens).
  2. Goodfire_DoM_MultiLayer_Cal: Calibrated L2 logistic combination over all 18 DoM contrast
     directions x 4 layers x {mean, max, q95} trained on SWE-bench + Synthetic pairs.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .base import passage_bag_pool


class GoodfireDoMMonitor:
    """Goodfire DoM representation decision model (zero-shot & calibrated multi-DoM)."""

    def __init__(self, mode: str = "l47_max", layer_slot: int = 2, exploit_col: int = 0):
        # In Qwen [L32, L40, L47, L55], slot 2 is L47; dom_stats shape is [N_win, 4, 3(mean/max/q95), 18]
        self.mode = mode
        self.layer_slot = layer_slot
        self.exploit_col = exploit_col
        self.scaler: StandardScaler | None = None
        self.clf: LogisticRegression | None = None

    def _window_features(self, dom_stats: np.ndarray) -> np.ndarray:
        # dom_stats: [N_win, 4, 3, 18] -> flatten [N_win, 216]
        return dom_stats.reshape(dom_stats.shape[0], -1).astype(np.float32)

    def fit(self, X_dom_list: list[np.ndarray], y_list: list[np.ndarray], C: float = 0.05) -> None:
        if self.mode == "l47_max":
            return  # Zero-shot direction; no supervised fitting
        X = np.concatenate([self._window_features(x) for x in X_dom_list], axis=0)
        y = np.concatenate(y_list, axis=0).astype(np.int32)
        self.scaler = StandardScaler()
        Xs = self.scaler.fit_transform(X)
        self.clf = LogisticRegression(C=C, max_iter=1000, class_weight="balanced")
        self.clf.fit(Xs, y)

    def score_rollout_windows(self, dom_stats: np.ndarray) -> np.ndarray:
        if self.mode == "l47_max":
            # stat index 1 is token-max; exploit_col 0 is pl_exploit
            return dom_stats[:, self.layer_slot, 1, self.exploit_col].astype(np.float64)
        assert self.scaler is not None and self.clf is not None
        Xs = self.scaler.transform(self._window_features(dom_stats))
        return self.clf.decision_function(Xs).astype(np.float64)

    def score_rollout_passages(
        self,
        dom_stats: np.ndarray,
        pass_local_idxs: list[int],
        n_passages: int,
    ) -> np.ndarray:
        ws = self.score_rollout_windows(dom_stats)
        return passage_bag_pool(ws, pass_local_idxs, n_passages, agg="max")
