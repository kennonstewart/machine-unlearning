"""Ridge regression comparators for regret analysis."""

from __future__ import annotations
import numpy as np


def hindsight_ridge_solution(X: np.ndarray, y: np.ndarray, lam: float = 1e-6) -> np.ndarray:
    """Static comparator for squared loss (ridge-stabilized)."""
    d = X.shape[1]
    A = X.T @ X + lam * np.eye(d)
    b = X.T @ y
    return np.linalg.solve(A, b)


def hindsight_ridge_solution_with_deletions(
    X: np.ndarray,
    y: np.ndarray,
    deletion_set: set[int],
    lam: float = 1e-6,
) -> np.ndarray:
    """
    Static comparator for squared loss excluding deleted points.
    
    Computes w*_{-U} = argmin_w sum_{t notin U} l_t(w)
    where U is the deletion_set.
    """
    T, d = X.shape
    # Create mask for non-deleted points
    keep_mask = np.array([t not in deletion_set for t in range(T)])
    
    X_keep = X[keep_mask]
    y_keep = y[keep_mask]
    
    if len(X_keep) == 0:
        # If all points are deleted, return zero vector
        return np.zeros(d)
    
    A = X_keep.T @ X_keep + lam * np.eye(d)
    b = X_keep.T @ y_keep
    return np.linalg.solve(A, b)

