"""
DEPRECATED: This module is deprecated. Use 'scripts/run_deletion_sweeps.py' instead.

This module provides a compatibility shim that redirects to the new CLI.
"""

from __future__ import annotations
import warnings
import sys
from pathlib import Path

# Re-export main functions for backward compatibility
from mulearn.experiments.sweeps import (
    run_ons_delta_sweep,
    run_ogd_schedule_sweep,
    run_deletion_size_sweep,
    run_tau_sweep,
    create_summary_report,
    run_deletion_experiment_multi_seed,
)
from mulearn.experiments import (
    run_deletion_experiment,
    aggregate_results,
)
from mulearn.experiments.plotting import (
    plot_curves_save,
    plot_curves_with_confidence,
    plot_comparison_with_confidence,
    plot_recovery_metrics_comparison,
    plot_param_shock_comparison,
    save_plotly_figure,
    generate_filename,
    generate_param_string,
)
from mulearn.metrics import compute_recovery_metrics

# Issue deprecation warning
warnings.warn(
    "The 'deletion_sweeps' module is deprecated. "
    "Use 'scripts/run_deletion_sweeps.py' as a CLI instead, "
    "or import from 'mulearn.experiments' for programmatic access.",
    DeprecationWarning,
    stacklevel=2
)


def main():
    """Run all parameter sweeps (deprecated - use scripts/run_deletion_sweeps.py)."""
    warnings.warn(
        "deletion_sweeps.main() is deprecated. "
        "Use 'python scripts/run_deletion_sweeps.py' instead.",
        DeprecationWarning,
        stacklevel=2
    )
    
    # Import and call the new main
    from scripts.run_deletion_sweeps import main as new_main
    return new_main()


if __name__ == "__main__":
    main()
