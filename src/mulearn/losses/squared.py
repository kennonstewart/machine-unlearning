"""Squared loss function for online learning."""

from __future__ import annotations
import numpy as np


def squared_loss_and_grad(w: np.ndarray, x: np.ndarray, y: float) -> tuple[float, np.ndarray]:
    """
    Compute squared loss and gradient.

    l_t(w) = 0.5 * (w^T x - y)^2
    grad  = (w^T x - y) * x

    Args:
        w: Parameter vector
        x: Feature vector
        y: Target value

    Returns:
        Tuple of (loss, gradient)
    """
    pred = float(w @ x)
    err = pred - float(y)
    loss = 0.5 * err * err
    grad = err * x
    return loss, grad

