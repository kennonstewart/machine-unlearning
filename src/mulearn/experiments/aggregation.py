"""Result aggregation and statistics."""

from __future__ import annotations
from typing import Dict, Any
import numpy as np
from ..metrics import compute_recovery_metrics


def aggregate_results(results: list[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Aggregate results across seeds.
    Computes mean, std, median, percentiles for time series,
    and full distributions for scalars.

    Args:
        results: List of result dictionaries from run_deletion_experiment

    Returns:
        Aggregated dictionary with statistics
    """
    if len(results) == 0:
        raise ValueError("Cannot aggregate empty results list")

    aggregated = {}

    # Time series metrics (regret, tracking_error, losses)
    time_series_keys = [
        "regret_no_unlearn", "regret_unlearn",
        "tracking_error_no_unlearn", "tracking_error_unlearn",
        "losses_no_unlearn", "losses_unlearn"
    ]

    for key in time_series_keys:
        if key in results[0]:
            arrays = [r[key] for r in results]
            stacked = np.stack(arrays)  # Shape: (n_seeds, T)
            aggregated[f"{key}_mean"] = np.mean(stacked, axis=0)
            aggregated[f"{key}_std"] = np.std(stacked, axis=0)
            aggregated[f"{key}_median"] = np.median(stacked, axis=0)
            aggregated[f"{key}_p25"] = np.percentile(stacked, 25, axis=0)
            aggregated[f"{key}_p75"] = np.percentile(stacked, 75, axis=0)
            aggregated[f"{key}_p5"] = np.percentile(stacked, 5, axis=0)
            aggregated[f"{key}_p95"] = np.percentile(stacked, 95, axis=0)

    # Scalar metrics (param_shock)
    scalar_keys = ["param_shock"]
    for key in scalar_keys:
        if key in results[0]:
            values = [r[key] for r in results]
            aggregated[f"{key}_values"] = np.array(values)
            aggregated[f"{key}_mean"] = float(np.mean(values))
            aggregated[f"{key}_std"] = float(np.std(values))
            aggregated[f"{key}_median"] = float(np.median(values))
            aggregated[f"{key}_p25"] = float(np.percentile(values, 25))
            aggregated[f"{key}_p75"] = float(np.percentile(values, 75))
            aggregated[f"{key}_p5"] = float(np.percentile(values, 5))
            aggregated[f"{key}_p95"] = float(np.percentile(values, 95))

    # Compute recovery metrics
    recovery_metrics = compute_recovery_metrics(results)
    aggregated.update(recovery_metrics)

    # Copy metadata from first result (algorithm, drift, tau, deletion_size, etc.)
    metadata_keys = [
        "algorithm", "drift", "tau", "deletion_size",
        "delta", "eta", "eta0", "schedule", "R",
        "intervention_type", "intervention_alpha", "intervention_beta"
    ]
    for key in metadata_keys:
        if key in results[0]:
            aggregated[key] = results[0][key]

    # Store number of seeds
    aggregated["n_seeds"] = len(results)

    return aggregated

