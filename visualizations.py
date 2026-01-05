"""
Interactive Plotly visualizations for machine unlearning experiments.

DEPRECATED: This module is deprecated. Use 'mulearn.visualization' instead.

This module provides compatibility shims that re-export functions from
the new mulearn package structure.
"""

from __future__ import annotations
import warnings

# Re-export from new package
from mulearn.visualization import (
    visualize_learning_unlearning_trajectory,
    create_unlearning_dashboard,
    visualize_3d_trajectory,
)

# For visualize_curvature_evolution, we need to handle A_history parameter
# The new API uses As_trajectory (numpy array) instead
from mulearn.visualization.dashboard import visualize_curvature_evolution as _visualize_curvature_evolution_base
import numpy as np


def visualize_curvature_evolution(
    ws: np.ndarray,
    X: np.ndarray,
    y: np.ndarray,
    tau: int,
    delta: float = 1.0,
    n_frames: int = 50,
    A_history: list[np.ndarray] | None = None,
):
    """
    Show how the Hessian approximation A_t evolves and creates anisotropic geometry.
    
    DEPRECATED: Use mulearn.visualize_curvature_evolution instead.
    
    Note: A_history parameter is deprecated. The function will reconstruct A_t
    from the trajectory if not provided.
    """
    warnings.warn(
        "visualizations.visualize_curvature_evolution is deprecated. "
        "Use mulearn.visualize_curvature_evolution instead.",
        DeprecationWarning,
        stacklevel=2
    )
    
    # Convert A_history (list) to As_trajectory (numpy array) if provided
    As_trajectory = None
    if A_history is not None:
        As_trajectory = np.array(A_history)
    
    # Call the new function (which doesn't use As_trajectory in this signature)
    # The new function reconstructs from ws, so we just call it
    return _visualize_curvature_evolution_base(ws, X, y, tau, delta, n_frames)


# Issue deprecation warning on import
warnings.warn(
    "The 'visualizations' module is deprecated. Use 'mulearn.visualization' instead.",
    DeprecationWarning,
    stacklevel=2
)

__all__ = [
    "visualize_learning_unlearning_trajectory",
    "create_unlearning_dashboard",
    "visualize_curvature_evolution",
    "visualize_3d_trajectory",
]
