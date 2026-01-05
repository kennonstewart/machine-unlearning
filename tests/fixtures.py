"""Shared test fixtures."""

from __future__ import annotations
import numpy as np
from mulearn import stream_linear


def generate_test_data(T: int = 100, d: int = 2, drift: bool = False, seed: int = 42):
    """Generate test data for experiments."""
    return stream_linear(T=T, d=d, drift=drift, seed=seed)


def generate_deletion_set(tau: int = 50, deletion_size: int = 5):
    """Generate a test deletion set."""
    return set(range(tau - deletion_size, tau))

