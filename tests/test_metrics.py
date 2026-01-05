"""Tests for evaluation metrics."""

from __future__ import annotations
import numpy as np
import pytest
from mulearn import (
    cumulative_regret_static,
    tracking_error,
    hindsight_ridge_solution,
    hindsight_ridge_solution_with_deletions,
)
from mulearn import run_ogd, stream_linear
from tests.fixtures import generate_deletion_set


def test_cumulative_regret_static():
    """Test cumulative regret computation."""
    X, y, _ = stream_linear(T=100, d=2, seed=42)
    ws, losses = run_ogd(X, y, eta0=0.5, R=5.0)
    
    w_star = hindsight_ridge_solution(X, y, lam=1e-6)
    regret = cumulative_regret_static(losses, X, y, w_star)
    
    assert len(regret) == 100
    assert np.all(np.isfinite(regret))
    # Regret should be non-decreasing (cumulative)
    assert np.all(np.diff(regret) >= -1e-10)  # Allow small numerical errors


def test_tracking_error():
    """Test tracking error computation."""
    X, y, w_stars = stream_linear(T=100, d=2, drift=True, seed=42)
    ws, _ = run_ogd(X, y, eta0=0.5, R=5.0)
    
    error = tracking_error(ws, w_stars)
    
    assert len(error) == 100
    assert np.all(error >= 0)
    assert np.all(np.isfinite(error))


def test_hindsight_ridge_solution():
    """Test hindsight ridge solution."""
    X, y, _ = stream_linear(T=100, d=2, seed=42)
    w_star = hindsight_ridge_solution(X, y, lam=1e-6)
    
    assert w_star.shape == (2,)
    assert np.all(np.isfinite(w_star))


def test_hindsight_ridge_solution_with_deletions():
    """Test hindsight ridge solution with deletions."""
    X, y, _ = stream_linear(T=100, d=2, seed=42)
    deletion_set = generate_deletion_set(tau=60, deletion_size=5)
    
    w_star_del = hindsight_ridge_solution_with_deletions(X, y, deletion_set, lam=1e-6)
    
    assert w_star_del.shape == (2,)
    assert np.all(np.isfinite(w_star_del))

