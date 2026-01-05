"""Interactive visualizations for machine unlearning experiments."""

from .trajectory import (
    visualize_learning_unlearning_trajectory,
    visualize_3d_trajectory,
    visualize_3d_trajectory_comparison,
)
from .dashboard import (
    create_unlearning_dashboard,
    visualize_curvature_evolution,
)
from .hessian import (
    visualize_hessian_heatmap_animation,
    visualize_hessian_geometry_with_gradients,
)
from .spectral import (
    visualize_eigenspace_evolution,
    visualize_hessian_spectral_fingerprint,
)

__all__ = [
    "visualize_learning_unlearning_trajectory",
    "visualize_3d_trajectory",
    "visualize_3d_trajectory_comparison",
    "create_unlearning_dashboard",
    "visualize_curvature_evolution",
    "visualize_hessian_heatmap_animation",
    "visualize_hessian_geometry_with_gradients",
    "visualize_eigenspace_evolution",
    "visualize_hessian_spectral_fingerprint",
]
