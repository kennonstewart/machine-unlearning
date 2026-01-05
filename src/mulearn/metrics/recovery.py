"""Recovery metrics for deletion experiments."""

from __future__ import annotations
from typing import Dict, Any
import numpy as np


def compute_recovery_metrics(results: list[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Compute recovery metrics: time to recover, overshoot, recovery rate.
    
    Args:
        results: List of result dictionaries from run_deletion_experiment
        
    Returns:
        Dictionary with recovery metrics and their statistics
    """
    recovery_times = []
    overshoots = []
    recovery_rates = []
    
    for result in results:
        R_unlearn = result["regret_unlearn"]
        tau = result["tau"]
        
        # Regret at deletion time
        R_tau = R_unlearn[tau]
        
        # Find recovery time (when regret returns to pre-deletion level)
        post_deletion = R_unlearn[tau+1:]
        recovery_idx = np.where(post_deletion <= R_tau)[0]
        if len(recovery_idx) > 0:
            recovery_time = recovery_idx[0]
        else:
            recovery_time = len(post_deletion)  # Never recovered
        
        # Overshoot: maximum regret after deletion minus R_tau
        max_post = np.max(post_deletion) if len(post_deletion) > 0 else R_tau
        overshoot = max_post - R_tau
        
        # Recovery rate: slope of regret in first 20 steps after deletion
        if len(post_deletion) >= 20:
            recovery_rate = (post_deletion[19] - post_deletion[0]) / 20
        else:
            recovery_rate = (post_deletion[-1] - post_deletion[0]) / len(post_deletion) if len(post_deletion) > 0 else 0.0
        
        recovery_times.append(recovery_time)
        overshoots.append(overshoot)
        recovery_rates.append(recovery_rate)
    
    return {
        "recovery_time_values": np.array(recovery_times),
        "recovery_time_mean": float(np.mean(recovery_times)),
        "recovery_time_std": float(np.std(recovery_times)),
        "recovery_time_median": float(np.median(recovery_times)),
        "overshoot_values": np.array(overshoots),
        "overshoot_mean": float(np.mean(overshoots)),
        "overshoot_std": float(np.std(overshoots)),
        "overshoot_median": float(np.median(overshoots)),
        "recovery_rate_values": np.array(recovery_rates),
        "recovery_rate_mean": float(np.mean(recovery_rates)),
        "recovery_rate_std": float(np.std(recovery_rates)),
        "recovery_rate_median": float(np.median(recovery_rates)),
    }

