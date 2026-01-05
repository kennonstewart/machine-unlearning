"""
DEPRECATED: This module is deprecated. Use 'mulearn' package instead.

This module provides compatibility shims that re-export functions from
the new mulearn package structure.
"""

from __future__ import annotations
import warnings

# Re-export everything from new package
from mulearn import (
    stream_linear,
    run_ogd,
    run_ons,
    run_ftrl_ridge,
    cumulative_regret_static,
    tracking_error,
    hindsight_ridge_solution,
    hindsight_ridge_solution_with_deletions,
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

# Re-export internal functions that might be used
from mulearn.losses import squared_loss_and_grad
from mulearn.projections import proj_l2_ball, mahalanobis_proj_l2_ball

# Issue deprecation warning
warnings.warn(
    "The 'deletions' module is deprecated. Use 'mulearn' package instead. "
    "Example: 'from mulearn import run_ogd' instead of 'from deletions import run_ogd'",
    DeprecationWarning,
    stacklevel=2
)

__all__ = [
    "stream_linear",
    "run_ogd",
    "run_ons",
    "run_ftrl_ridge",
    "cumulative_regret_static",
    "tracking_error",
    "hindsight_ridge_solution",
    "hindsight_ridge_solution_with_deletions",
    "squared_loss_and_grad",
    "proj_l2_ball",
    "mahalanobis_proj_l2_ball",
    "create_unlearning_dashboard",
    "visualize_learning_unlearning_trajectory",
    "visualize_3d_trajectory",
    "visualize_3d_trajectory_comparison",
    "visualize_curvature_evolution",
    "visualize_hessian_heatmap_animation",
    "visualize_hessian_geometry_with_gradients",
    "visualize_eigenspace_evolution",
    "visualize_hessian_spectral_fingerprint",
]
