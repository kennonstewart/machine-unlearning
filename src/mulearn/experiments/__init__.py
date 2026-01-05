"""Experiment orchestration and parameter sweeps."""

from .deletion import run_deletion_experiment
from .aggregation import aggregate_results
from .sweeps import (
    run_deletion_experiment_multi_seed,
    run_ons_delta_sweep,
    run_ogd_schedule_sweep,
    run_deletion_size_sweep,
    run_tau_sweep,
    create_summary_report,
    generate_spectral_visualizations,
)
from .config import ExperimentConfig

__all__ = [
    "run_deletion_experiment",
    "run_deletion_experiment_multi_seed",
    "aggregate_results",
    "run_ons_delta_sweep",
    "run_ogd_schedule_sweep",
    "run_deletion_size_sweep",
    "run_tau_sweep",
    "create_summary_report",
    "generate_spectral_visualizations",
    "ExperimentConfig",
]
