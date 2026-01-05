"""Follow-The-Regularized-Leader (FTRL) / Online Ridge Regression."""

from __future__ import annotations
import numpy as np


def run_ftrl_ridge(
    X: np.ndarray,
    y: np.ndarray,
    lam: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    FTRL / Online Ridge Regression for squared loss.

    Maintains:
      A_t = lam*I + sum_{s<t} x_s x_s^T
      b_t = sum_{s<t} x_s y_s
      w_t = A_t^{-1} b_t
    """
    T, d = X.shape
    A = lam * np.eye(d)
    b = np.zeros(d)

    ws = np.zeros((T, d))
    losses = np.zeros(T)

    w = np.zeros(d)
    for t in range(T):
        pred = float(w @ X[t])
        losses[t] = 0.5 * (pred - float(y[t])) ** 2
        ws[t] = w

        A += np.outer(X[t], X[t])
        b += X[t] * y[t]
        w = np.linalg.solve(A, b)

    return ws, losses

