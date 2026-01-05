"""Comparator solutions for regret analysis."""

from .ridge import (
    hindsight_ridge_solution,
    hindsight_ridge_solution_with_deletions,
)

__all__ = [
    "hindsight_ridge_solution",
    "hindsight_ridge_solution_with_deletions",
]
