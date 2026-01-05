"""Configuration for deletion experiments."""

from __future__ import annotations
from dataclasses import dataclass
from typing import Optional


@dataclass
class ExperimentConfig:
    """Configuration for deletion experiments."""
    T: int = 400
    d: int = 2
    tau: int = 200
    deletion_size: int = 10
    drift: bool = False
    n_seeds: int = 20
    seed_start: int = 0

    # Algorithm-specific
    ogd_eta0: float = 0.6
    ogd_schedule: str = "sqrt"
    ons_delta: float = 1.0
    ons_eta: float = 1.0
    R: float = 5.0

    # Interventions
    intervention_type: Optional[str] = None
    intervention_alpha: Optional[float] = None
    intervention_beta: Optional[float] = None

