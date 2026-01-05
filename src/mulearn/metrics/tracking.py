"""Tracking error computation for drift scenarios."""

from __future__ import annotations
import numpy as np


def tracking_error(ws: np.ndarray, w_stars: np.ndarray) -> np.ndarray:
    """||w_t - w*_t|| for drift diagnostics."""
    return np.linalg.norm(ws - w_stars, axis=1)

