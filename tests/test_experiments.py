"""Tests for experiment orchestration."""

from __future__ import annotations
import numpy as np
import pytest
from mulearn.experiments import (
    run_deletion_experiment,
    aggregate_results,
    ExperimentConfig,
)
from mulearn import stream_linear


def test_run_deletion_experiment():
    """Test single deletion experiment."""
    X, y, wstars = stream_linear(T=100, d=2, seed=42)
    deletion_set = set(range(50, 60))
    
    result = run_deletion_experiment(
        "OGD", X, y, wstars, tau=60, deletion_set=deletion_set,
        drift=False, eta0=0.6, R=5.0, schedule="sqrt"
    )
    
    assert "regret_no_unlearn" in result
    assert "regret_unlearn" in result
    assert "param_shock" in result
    assert result["algorithm"] == "OGD"
    assert result["tau"] == 60


def test_aggregate_results():
    """Test result aggregation."""
    X, y, wstars = stream_linear(T=100, d=2, seed=42)
    deletion_set = set(range(50, 60))
    
    # Create multiple results
    results = []
    for seed in [42, 43, 44]:
        X_seed, y_seed, wstars_seed = stream_linear(T=100, d=2, seed=seed)
        result = run_deletion_experiment(
            "OGD", X_seed, y_seed, wstars_seed, tau=60, deletion_set=deletion_set,
            drift=False, eta0=0.6, R=5.0, schedule="sqrt"
        )
        results.append(result)
    
    aggregated = aggregate_results(results)
    
    assert "regret_unlearn_mean" in aggregated
    assert "regret_unlearn_std" in aggregated
    assert "param_shock_mean" in aggregated
    assert aggregated["n_seeds"] == 3


def test_experiment_config():
    """Test experiment configuration."""
    config = ExperimentConfig(
        T=400, d=2, tau=200, deletion_size=10,
        n_seeds=20, drift=False
    )
    
    assert config.T == 400
    assert config.d == 2
    assert config.tau == 200
    assert config.deletion_size == 10

