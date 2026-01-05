"""Tests for online learning algorithms."""

from __future__ import annotations
import numpy as np
import pytest
from mulearn import run_ogd, run_ons, run_ftrl_ridge
from tests.fixtures import generate_test_data, generate_deletion_set


def test_ogd_basic():
    """Test basic OGD functionality."""
    X, y, _ = generate_test_data(T=100, d=2, seed=42)
    ws, losses = run_ogd(X, y, eta0=0.5, R=5.0)
    
    assert ws.shape == (100, 2)
    assert len(losses) == 100
    assert np.all(np.isfinite(ws))
    assert np.all(np.isfinite(losses))


def test_ogd_with_deletion():
    """Test OGD with deletion."""
    X, y, _ = generate_test_data(T=100, d=2, seed=42)
    deletion_set = generate_deletion_set(tau=60, deletion_size=5)
    
    ws, losses = run_ogd(
        X, y, eta0=0.5, R=5.0,
        tau=60, deletion_set=deletion_set
    )
    
    assert ws.shape == (100, 2)
    assert len(losses) == 100


def test_ons_basic():
    """Test basic ONS functionality."""
    X, y, _ = generate_test_data(T=100, d=2, seed=42)
    result = run_ons(X, y, delta=1.0, eta=1.0, R=5.0)
    
    if len(result) == 3:
        ws, losses, As_trajectory = result
    else:
        ws, losses = result
    
    assert ws.shape == (100, 2)
    assert len(losses) == 100
    assert np.all(np.isfinite(ws))
    assert np.all(np.isfinite(losses))


def test_ons_with_deletion():
    """Test ONS with deletion."""
    X, y, _ = generate_test_data(T=100, d=2, seed=42)
    deletion_set = generate_deletion_set(tau=60, deletion_size=5)
    
    result = run_ons(
        X, y, delta=1.0, eta=1.0, R=5.0,
        tau=60, deletion_set=deletion_set
    )
    
    if len(result) == 3:
        ws, losses, As_trajectory = result
    else:
        ws, losses = result
    
    assert ws.shape == (100, 2)
    assert len(losses) == 100


def test_ons_with_intervention():
    """Test ONS with intervention."""
    X, y, _ = generate_test_data(T=100, d=2, seed=42)
    deletion_set = generate_deletion_set(tau=60, deletion_size=5)
    
    ws, losses, As_trajectory = run_ons(
        X, y, delta=1.0, eta=1.0, R=5.0,
        tau=60, deletion_set=deletion_set,
        intervention_type="partial_reset",
        intervention_alpha=0.5
    )
    
    assert ws.shape == (100, 2)
    assert As_trajectory.shape == (100, 2, 2)


def test_ftrl_basic():
    """Test basic FTRL functionality."""
    X, y, _ = generate_test_data(T=100, d=2, seed=42)
    ws, losses = run_ftrl_ridge(X, y, lam=1.0)
    
    assert ws.shape == (100, 2)
    assert len(losses) == 100
    assert np.all(np.isfinite(ws))
    assert np.all(np.isfinite(losses))

