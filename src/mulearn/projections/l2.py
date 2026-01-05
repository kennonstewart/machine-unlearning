"""L2 ball projection operators."""

from __future__ import annotations
import numpy as np


def proj_l2_ball(w: np.ndarray, R: float) -> np.ndarray:
    """Euclidean projection onto ||w||_2 <= R."""
    n = np.linalg.norm(w)
    if n <= R:
        return w
    return (R / n) * w


def mahalanobis_proj_l2_ball(v: np.ndarray, A: np.ndarray, R: float,
                             tol: float = 1e-8, max_iter: int = 60) -> np.ndarray:
    """
    Projection in A-norm onto L2 ball:
        argmin_{||w||<=R} (w - v)^T A (w - v)

    Closed form requires solving (A + λI)w = Av for λ>=0 s.t. ||w||=R when v is outside.
    We find λ via binary search.

    This is the correct projection used in standard ONS with an L2 constraint set.

    Args:
        v: Vector to project
        A: Positive definite matrix defining the Mahalanobis norm
        R: Radius of L2 ball
        tol: Tolerance for binary search
        max_iter: Maximum iterations for binary search

    Returns:
        Projected vector
    """
    v = v.astype(float)
    if np.linalg.norm(v) <= R:
        return v

    d = v.shape[0]
    I = np.eye(d)
    Av = A @ v

    def w_of(lam: float) -> np.ndarray:
        return np.linalg.solve(A + lam * I, Av)

    def norm_of(lam: float) -> float:
        return float(np.linalg.norm(w_of(lam)))

    # Find an upper bound where norm <= R
    lam_lo, lam_hi = 0.0, 1.0
    while norm_of(lam_hi) > R:
        lam_hi *= 2.0
        if lam_hi > 1e12:
            break

    # Binary search on λ
    for _ in range(max_iter):
        lam_mid = 0.5 * (lam_lo + lam_hi)
        nmid = norm_of(lam_mid)
        if abs(nmid - R) <= tol:
            lam_lo = lam_mid
            break
        if nmid > R:
            lam_lo = lam_mid
        else:
            lam_hi = lam_mid

    return w_of(lam_lo)

