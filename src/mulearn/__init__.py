"""
Machine Unlearning: Online Convex Optimization with Deletions.

A research codebase for studying machine unlearning dynamics in online
convex optimization (OCO) algorithms.
"""

__version__ = "0.1.0"

# Data generation
from .data import stream_linear

# Algorithms
from .algorithms import run_ogd, run_ons, run_ftrl_ridge

# Metrics
from .metrics import cumulative_regret_static, tracking_error, compute_recovery_metrics

# Comparators
from .comparators import (
    hindsight_ridge_solution,
    hindsight_ridge_solution_with_deletions,
)

# Visualization (optional - can be heavy)
from .visualization import (
    create_unlearning_dashboard,
    visualize_learning_unlearning_trajectory,
    visualize_3d_trajectory,
    visualize_3d_trajectory_comparison,
    visualize_curvature_evolution,
    visualize_hessian_heatmap_animation,
    visualize_hessian_geometry_with_gradients,
    visualize_eigenspace_evolution,
    visualize_hessian_spectral_fingerprint,
)

# Experiments (optional - for parameter sweeps)
from .experiments import (
    run_deletion_experiment,
    run_deletion_experiment_multi_seed,
    aggregate_results,
    ExperimentConfig,
)

__all__ = [
    # Data
    "stream_linear",
    # Algorithms
    "run_ogd",
    "run_ons",
    "run_ftrl_ridge",
    # Metrics
    "cumulative_regret_static",
    "tracking_error",
    "compute_recovery_metrics",
    # Comparators
    "hindsight_ridge_solution",
    "hindsight_ridge_solution_with_deletions",
    # Visualization
    "create_unlearning_dashboard",
    "visualize_learning_unlearning_trajectory",
    "visualize_3d_trajectory",
    "visualize_3d_trajectory_comparison",
    "visualize_curvature_evolution",
    "visualize_hessian_heatmap_animation",
    "visualize_hessian_geometry_with_gradients",
    "visualize_eigenspace_evolution",
    "visualize_hessian_spectral_fingerprint",
    # Experiments
    "run_deletion_experiment",
    "run_deletion_experiment_multi_seed",
    "aggregate_results",
    "ExperimentConfig",
]
