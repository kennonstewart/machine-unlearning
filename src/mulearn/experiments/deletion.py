"""Single deletion experiment logic."""

from __future__ import annotations
from typing import Dict, Any
import numpy as np
from ..algorithms import run_ogd, run_ons
from ..comparators import hindsight_ridge_solution_with_deletions
from ..metrics import cumulative_regret_static, tracking_error


def run_deletion_experiment(
    algorithm: str,  # "OGD" or "ONS"
    X: np.ndarray,
    y: np.ndarray,
    wstars: np.ndarray,
    tau: int,
    deletion_set: set[int],
    drift: bool,
    **kwargs,
) -> Dict[str, Any]:
    """
    Run a single deletion experiment and return metrics.

    Returns:
        Dictionary with keys: regrets (no_unlearn, unlearn), param_shock,
        tracking_error (if drift), and algorithm parameters.
    """
    # Run WITHOUT unlearning (baseline)
    if algorithm == "OGD":
        ws_no_unlearn, L_no_unlearn = run_ogd(
            X, y,
            eta0=kwargs.get("eta0", 0.6),
            R=kwargs.get("R", 5.0),
            schedule=kwargs.get("schedule", "sqrt"),
        )
        ws_unlearn, L_unlearn = run_ogd(
            X, y,
            eta0=kwargs.get("eta0", 0.6),
            R=kwargs.get("R", 5.0),
            schedule=kwargs.get("schedule", "sqrt"),
            tau=tau,
            deletion_set=deletion_set,
        )
    elif algorithm == "ONS":
        result_no_unlearn = run_ons(
            X, y,
            delta=kwargs.get("delta", 1.0),
            eta=kwargs.get("eta", 1.0),
            R=kwargs.get("R", 5.0),
        )
        if len(result_no_unlearn) == 3:
            ws_no_unlearn, L_no_unlearn, _ = result_no_unlearn
        else:
            ws_no_unlearn, L_no_unlearn = result_no_unlearn

        result_unlearn = run_ons(
            X, y,
            delta=kwargs.get("delta", 1.0),
            eta=kwargs.get("eta", 1.0),
            R=kwargs.get("R", 5.0),
            tau=tau,
            deletion_set=deletion_set,
            intervention_type=kwargs.get("intervention_type"),
            intervention_alpha=kwargs.get("intervention_alpha"),
            intervention_beta=kwargs.get("intervention_beta"),
        )
        if len(result_unlearn) == 3:
            ws_unlearn, L_unlearn, As_trajectory = result_unlearn
        else:
            ws_unlearn, L_unlearn = result_unlearn
            As_trajectory = None
    else:
        raise ValueError(f"Unknown algorithm: {algorithm}")

    # Compute deletion regret comparator
    w_star_del = hindsight_ridge_solution_with_deletions(X, y, deletion_set, lam=1e-6)

    # Compute deletion regrets
    R_no_unlearn = cumulative_regret_static(L_no_unlearn, X, y, w_star_del)
    R_unlearn = cumulative_regret_static(L_unlearn, X, y, w_star_del)

    # Parameter shock at deletion time
    param_shock = np.linalg.norm(ws_unlearn[tau+1] - ws_no_unlearn[tau+1])

    result = {
        "algorithm": algorithm,
        "drift": drift,
        "tau": tau,
        "deletion_size": len(deletion_set),
        "regret_no_unlearn": R_no_unlearn,
        "regret_unlearn": R_unlearn,
        "param_shock": float(param_shock),
        "losses_no_unlearn": L_no_unlearn,
        "losses_unlearn": L_unlearn,
        "ws_no_unlearn": ws_no_unlearn,
        "ws_unlearn": ws_unlearn,
        "As_trajectory": As_trajectory if algorithm == "ONS" else None,
        **kwargs,  # Include algorithm parameters
    }

    # Add tracking error for drift case
    if drift:
        result["tracking_error_no_unlearn"] = tracking_error(ws_no_unlearn, wstars)
        result["tracking_error_unlearn"] = tracking_error(ws_unlearn, wstars)

    return result

