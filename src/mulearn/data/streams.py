"""Data stream generation for online learning experiments."""

from __future__ import annotations
import numpy as np


def stream_linear(
    T: int,
    d: int = 2,
    noise: float = 0.1,
    drift: bool = False,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate a stream (x_t, y_t) for online linear regression.

    If drift=False: y_t = x_t^T w* + noise
    If drift=True : y_t = x_t^T w*_t + noise, with w*_t drifting over time
    """
    rng = np.random.default_rng(seed)

    X = rng.normal(size=(T, d))
    # Normalize features (helps stability + makes step-size interpretation cleaner)
    X /= np.maximum(1e-12, np.linalg.norm(X, axis=1, keepdims=True))

    if not drift:
        w_star = rng.normal(size=d)
        w_stars = np.repeat(w_star[None, :], T, axis=0)
    else:
        base = rng.normal(size=d)
        direction = rng.normal(size=d)
        direction /= np.maximum(1e-12, np.linalg.norm(direction))
        w_stars = np.array([
            base + 0.5 * np.sin(2 * np.pi * t / T) * direction
            for t in range(T)
        ])

    y = np.sum(X * w_stars, axis=1) + noise * rng.normal(size=T)
    return X, y, w_stars

