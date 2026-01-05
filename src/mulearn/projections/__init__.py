"""Projection operators for constrained optimization."""

from .l2 import proj_l2_ball, mahalanobis_proj_l2_ball

__all__ = ["proj_l2_ball", "mahalanobis_proj_l2_ball"]
