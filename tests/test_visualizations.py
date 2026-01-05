"""Tests for visualization functions."""

from __future__ import annotations
import numpy as np
import pytest
from mulearn import (
    stream_linear,
    run_ons,
    hindsight_ridge_solution_with_deletions,
    cumulative_regret_static,
    create_unlearning_dashboard,
    visualize_learning_unlearning_trajectory,
    visualize_3d_trajectory,
    visualize_curvature_evolution,
)
from tests.fixtures import generate_deletion_set


def test_create_unlearning_dashboard():
    """Test unlearning dashboard creation."""
    X, y, _ = stream_linear(T=100, d=2, seed=42)
    deletion_set = generate_deletion_set(tau=60, deletion_size=5)
    
    ws_no_unlearn, L_no_unlearn = run_ons(X, y, delta=1.0, eta=1.0, R=5.0)
    ws_unlearn, L_unlearn = run_ons(
        X, y, delta=1.0, eta=1.0, R=5.0,
        tau=60, deletion_set=deletion_set
    )
    
    w_star_del = hindsight_ridge_solution_with_deletions(X, y, deletion_set, lam=1e-6)
    R_no_unlearn = cumulative_regret_static(L_no_unlearn, X, y, w_star_del)
    R_unlearn = cumulative_regret_static(L_unlearn, X, y, w_star_del)
    
    fig = create_unlearning_dashboard(
        ws_no_unlearn, ws_unlearn,
        L_no_unlearn, L_unlearn,
        R_no_unlearn, R_unlearn,
        X, y, 60, deletion_set
    )
    
    assert fig is not None
    assert len(fig.data) > 0


def test_visualize_learning_unlearning_trajectory():
    """Test trajectory visualization."""
    X, y, _ = stream_linear(T=100, d=2, seed=42)
    deletion_set = generate_deletion_set(tau=60, deletion_size=5)
    
    ws_no_unlearn, _ = run_ons(X, y, delta=1.0, eta=1.0, R=5.0)
    ws_unlearn, _ = run_ons(
        X, y, delta=1.0, eta=1.0, R=5.0,
        tau=60, deletion_set=deletion_set
    )
    
    fig = visualize_learning_unlearning_trajectory(
        ws_no_unlearn, ws_unlearn,
        X, y, 60, deletion_set
    )
    
    assert fig is not None
    assert len(fig.data) > 0


def test_visualize_3d_trajectory():
    """Test 3D trajectory visualization."""
    X, y, _ = stream_linear(T=100, d=2, seed=42)
    ws, _ = run_ons(X, y, delta=1.0, eta=1.0, R=5.0)
    
    fig = visualize_3d_trajectory(ws, X, y, 60)
    
    assert fig is not None
    assert len(fig.data) > 0


def test_visualize_curvature_evolution():
    """Test curvature evolution visualization."""
    X, y, _ = stream_linear(T=100, d=2, seed=42)
    ws, _ = run_ons(X, y, delta=1.0, eta=1.0, R=5.0)
    
    fig = visualize_curvature_evolution(ws, X, y, 60, delta=1.0, n_frames=20)
    
    assert fig is not None
    assert len(fig.data) > 0

