"""Regret computation for online learning algorithms."""

from __future__ import annotations
import numpy as np


def cumulative_regret_static(losses: np.ndarray, X: np.ndarray, y: np.ndarray, w_star: np.ndarray) -> np.ndarray:
    """Cumulative static regret against a fixed comparator w_star."""
    preds = X @ w_star
    comp_losses = 0.5 * (preds - y) ** 2
    return np.cumsum(losses) - np.cumsum(comp_losses)

