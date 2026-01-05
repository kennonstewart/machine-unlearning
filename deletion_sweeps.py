"""
Parameter sweep script for deletion dynamics experiments.

This script systematically varies key parameters to understand how deletion
dynamics depend on algorithm settings and deletion characteristics.
"""

from __future__ import annotations
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import json
import time
from typing import Dict, Any
import plotly.graph_objects as go

# Import functions from deletions.py
from deletions import (
    stream_linear,
    run_ogd,
    run_ons,
    hindsight_ridge_solution_with_deletions,
    cumulative_regret_static,
    tracking_error,
    squared_loss_and_grad,
    visualize_hessian_heatmap_animation,
    visualize_eigenspace_evolution,
    visualize_hessian_geometry_with_gradients,
    visualize_hessian_spectral_fingerprint,
)

# Setup results directory
RESULTS_DIR = Path("results/deletion_sweeps")
PLOTS_DIR = RESULTS_DIR / "plots"
METRICS_DIR = RESULTS_DIR / "metrics"
SPECTRAL_DIR = PLOTS_DIR / "spectral"
AGGREGATED_PLOTS_DIR = PLOTS_DIR / "aggregated"
AGGREGATED_METRICS_DIR = METRICS_DIR / "aggregated"
INDIVIDUAL_METRICS_DIR = METRICS_DIR / "individual"

PLOTS_DIR.mkdir(parents=True, exist_ok=True)
METRICS_DIR.mkdir(parents=True, exist_ok=True)
SPECTRAL_DIR.mkdir(parents=True, exist_ok=True)
AGGREGATED_PLOTS_DIR.mkdir(parents=True, exist_ok=True)
AGGREGATED_METRICS_DIR.mkdir(parents=True, exist_ok=True)
INDIVIDUAL_METRICS_DIR.mkdir(parents=True, exist_ok=True)


def plot_curves_save(
    curves: list[tuple[np.ndarray, str]],
    title: str,
    xlabel: str,
    ylabel: str,
    filename: str,
    save_dir: Path = PLOTS_DIR,
):
    """Plot curves and save to file."""
    plt.figure(figsize=(10, 6))
    for arr, label in curves:
        plt.plot(arr, label=label)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_dir / filename, dpi=150, bbox_inches="tight")
    plt.close()


def plot_curves_with_confidence(
    aggregated_result: Dict[str, Any],
    metric: str,  # e.g., "regret_unlearn"
    title: str,
    xlabel: str,
    ylabel: str,
    filename: str,
    confidence_level: float = 0.95,
    save_dir: Path = PLOTS_DIR,
    show_median: bool = False,
):
    """
    Plot mean curve with confidence bands.
    
    Args:
        aggregated_result: Result from aggregate_results()
        metric: Base metric name (e.g., "regret_unlearn")
        title: Plot title
        xlabel: X-axis label
        ylabel: Y-axis label
        filename: Output filename
        confidence_level: Confidence level (default 0.95 for 95% CI)
        save_dir: Directory to save plot
        show_median: Whether to also plot median curve
    """
    mean = aggregated_result[f"{metric}_mean"]
    p5 = aggregated_result.get(f"{metric}_p5")
    p95 = aggregated_result.get(f"{metric}_p95")
    tau = aggregated_result["tau"]
    
    # If percentiles not available, use std-based CI
    if p5 is None or p95 is None:
        std = aggregated_result.get(f"{metric}_std", np.zeros_like(mean))
        if confidence_level == 0.95:
            z_score = 1.96
        elif confidence_level == 0.90:
            z_score = 1.645
        else:
            z_score = 1.96  # Default to 95%
        p5 = mean - z_score * std
        p95 = mean + z_score * std
    
    t = np.arange(len(mean))
    
    plt.figure(figsize=(10, 6))
    
    # Plot confidence band
    plt.fill_between(t, p5, p95, alpha=0.3, label=f"{confidence_level*100:.0f}% CI")
    
    # Plot mean
    plt.plot(t, mean, label="Mean", linewidth=2, color='blue')
    
    # Optionally plot median
    if show_median:
        median = aggregated_result.get(f"{metric}_median")
        if median is not None:
            plt.plot(t, median, label="Median", linewidth=1.5, linestyle='--', color='green')
    
    # Mark deletion time
    plt.axvline(tau, color='r', linestyle='--', linewidth=1.5, 
                label=f"Deletion (τ={tau})", alpha=0.7)
    
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_dir / filename, dpi=150, bbox_inches="tight")
    plt.close()


def plot_comparison_with_confidence(
    curves_aggregated: list[tuple[Dict[str, Any], str, str]],  # (aggregated_result, metric, label)
    title: str,
    xlabel: str,
    ylabel: str,
    filename: str,
    confidence_level: float = 0.95,
    save_dir: Path = PLOTS_DIR,
):
    """
    Compare multiple aggregated curves with confidence bands.
    
    Args:
        curves_aggregated: List of (aggregated_result, metric, label) tuples
        title: Plot title
        xlabel: X-axis label
        ylabel: Y-axis label
        filename: Output filename
        confidence_level: Confidence level
        save_dir: Directory to save plot
    """
    plt.figure(figsize=(12, 7))
    
    colors = plt.cm.tab10(np.linspace(0, 1, len(curves_aggregated)))
    linestyles = ['-', '--', '-.', ':']
    
    for idx, (agg_result, metric, label) in enumerate(curves_aggregated):
        mean = agg_result[f"{metric}_mean"]
        p5 = agg_result.get(f"{metric}_p5")
        p95 = agg_result.get(f"{metric}_p95")
        tau = agg_result["tau"]
        
        # If percentiles not available, use std-based CI
        if p5 is None or p95 is None:
            std = agg_result.get(f"{metric}_std", np.zeros_like(mean))
            if confidence_level == 0.95:
                z_score = 1.96
            else:
                z_score = 1.96
            p5 = mean - z_score * std
            p95 = mean + z_score * std
        
        t = np.arange(len(mean))
        color = colors[idx]
        linestyle = linestyles[idx % len(linestyles)]
        
        # Plot confidence band
        plt.fill_between(t, p5, p95, alpha=0.2, color=color)
        
        # Plot mean
        plt.plot(t, mean, label=label, linewidth=2, color=color, linestyle=linestyle)
    
    # Mark deletion time (use first result's tau)
    if len(curves_aggregated) > 0:
        tau = curves_aggregated[0][0]["tau"]
        plt.axvline(tau, color='r', linestyle='--', linewidth=1.5, 
                    label=f"Deletion (τ={tau})", alpha=0.7)
    
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_dir / filename, dpi=150, bbox_inches="tight")
    plt.close()


def plot_recovery_metrics_comparison(
    aggregated_results: list[Dict[str, Any]],
    labels: list[str],
    save_dir: Path = PLOTS_DIR,
):
    """
    Compare recovery metrics across configurations using box plots.
    
    Args:
        aggregated_results: List of aggregated result dictionaries
        labels: Labels for each configuration
        save_dir: Directory to save plot
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # Recovery time
    recovery_times = [r["recovery_time_values"] for r in aggregated_results]
    axes[0].boxplot(recovery_times, labels=labels)
    axes[0].set_title("Recovery Time Distribution")
    axes[0].set_ylabel("Steps to Recover")
    axes[0].tick_params(axis='x', rotation=45)
    axes[0].grid(True, alpha=0.3)
    
    # Overshoot
    overshoots = [r["overshoot_values"] for r in aggregated_results]
    axes[1].boxplot(overshoots, labels=labels)
    axes[1].set_title("Overshoot Distribution")
    axes[1].set_ylabel("Overshoot Magnitude")
    axes[1].tick_params(axis='x', rotation=45)
    axes[1].grid(True, alpha=0.3)
    
    # Recovery rate
    rates = [r["recovery_rate_values"] for r in aggregated_results]
    axes[2].boxplot(rates, labels=labels)
    axes[2].set_title("Recovery Rate Distribution")
    axes[2].set_ylabel("Recovery Rate")
    axes[2].tick_params(axis='x', rotation=45)
    axes[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_dir / "recovery_metrics_comparison.png", dpi=150, bbox_inches="tight")
    plt.close()


def plot_param_shock_comparison(
    aggregated_results: list[Dict[str, Any]],
    labels: list[str],
    save_dir: Path = PLOTS_DIR,
):
    """
    Compare parameter shock across configurations.
    
    Args:
        aggregated_results: List of aggregated result dictionaries
        labels: Labels for each configuration
        save_dir: Directory to save plot
    """
    shocks = [r["param_shock_values"] for r in aggregated_results]
    
    plt.figure(figsize=(10, 6))
    plt.boxplot(shocks, labels=labels)
    plt.title("Parameter Shock Distribution")
    plt.ylabel("||w_{τ+1} - w_{τ+1}^{no_unlearn}||")
    plt.xticks(rotation=45)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_dir / "param_shock_comparison.png", dpi=150, bbox_inches="tight")
    plt.close()


def save_plotly_figure(
    fig: go.Figure,
    filename: str,
    save_dir: Path = SPECTRAL_DIR,
):
    """
    Save Plotly figure as both HTML (interactive) and PNG (static).
    
    Args:
        fig: Plotly figure object
        filename: Base filename (without extension)
        save_dir: Directory to save files
    """
    # Save as HTML (always works, preserves interactivity)
    html_path = save_dir / f"{filename}.html"
    fig.write_html(str(html_path))
    
    # Try to save as PNG (requires kaleido)
    try:
        png_path = save_dir / f"{filename}.png"
        fig.write_image(str(png_path), width=1200, height=800, scale=2)
    except Exception as e:
        # Gracefully fall back to HTML only if PNG export fails
        print(f"    Warning: Could not save PNG for {filename}: {e}")
        print(f"    HTML saved successfully: {html_path}")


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


def run_deletion_experiment_multi_seed(
    algorithm: str,
    seeds: list[int],
    T: int,
    d: int,
    tau: int,
    deletion_size: int,
    drift: bool,
    save_individual: bool = False,
    **kwargs,
) -> Dict[str, Any]:
    """
    Run deletion experiment across multiple seeds and aggregate results.
    
    Args:
        algorithm: "OGD" or "ONS"
        seeds: List of random seeds to run
        T: Total time steps
        d: Dimension
        tau: Deletion time
        deletion_size: Number of points to delete
        drift: Whether to use drifting stream
        save_individual: Whether to save individual seed results
        **kwargs: Algorithm parameters
        
    Returns:
        Aggregated dictionary with statistics
    """
    all_results = []
    
    if save_individual:
        INDIVIDUAL_METRICS_DIR.mkdir(parents=True, exist_ok=True)
    
    for seed_idx, seed in enumerate(seeds):
        # Generate data for this seed
        X, y, wstars = stream_linear(T, d=d, drift=drift, seed=seed)
        deletion_set = set(range(tau - deletion_size, tau))
        
        # Run experiment
        result = run_deletion_experiment(
            algorithm, X, y, wstars, tau, deletion_set, drift, **kwargs
        )
        result["seed"] = seed
        all_results.append(result)
        
        # Optionally save individual seed results
        if save_individual:
            param_str = generate_param_string(
                tau=tau, deletion_size=deletion_size,
                intervention_type=kwargs.get("intervention_type"),
                intervention_alpha=kwargs.get("intervention_alpha"),
                intervention_beta=kwargs.get("intervention_beta"),
                **{k: v for k, v in kwargs.items() if k in ["delta", "eta", "eta0", "schedule"]}
            )
            stream_type = "drift" if drift else "stationary"
            seed_dir = INDIVIDUAL_METRICS_DIR / f"seed_{seed}"
            seed_dir.mkdir(parents=True, exist_ok=True)
            metrics_file = seed_dir / generate_filename(algorithm, stream_type, param_str, "metrics", "npz")
            np.savez(
                metrics_file,
                regret_no_unlearn=result["regret_no_unlearn"],
                regret_unlearn=result["regret_unlearn"],
                param_shock=result["param_shock"],
                **{k: v for k, v in result.items() if k not in ["regret_no_unlearn", "regret_unlearn", "param_shock"] and isinstance(v, np.ndarray)}
            )
    
    # Aggregate results
    aggregated = aggregate_results(all_results)
    
    # Store all individual results for potential later use (e.g., representative seed selection)
    aggregated["_all_results"] = all_results
    
    return aggregated


def generate_filename(algorithm: str, stream_type: str, param_str: str, metric: str, ext: str = "png") -> str:
    """Generate descriptive filename for saving results."""
    return f"{algorithm}_{stream_type}_{param_str}_{metric}.{ext}"


def generate_param_string(**kwargs) -> str:
    """Generate parameter string for filenames."""
    parts = []
    if "delta" in kwargs:
        parts.append(f"delta{kwargs['delta']}")
    if "eta0" in kwargs:
        parts.append(f"eta0{kwargs['eta0']}")
    if "eta" in kwargs:
        parts.append(f"eta{kwargs['eta']}")
    if "schedule" in kwargs:
        parts.append(f"schedule{kwargs['schedule']}")
    if "tau" in kwargs:
        parts.append(f"tau{kwargs['tau']}")
    if "deletion_size" in kwargs:
        parts.append(f"del{kwargs['deletion_size']}")
    if "intervention_type" in kwargs and kwargs.get("intervention_type") is not None:
        parts.append(f"interv{kwargs['intervention_type']}")
        if kwargs.get("intervention_alpha") is not None:
            parts.append(f"alpha{kwargs['intervention_alpha']}")
        if kwargs.get("intervention_beta") is not None:
            parts.append(f"beta{kwargs['intervention_beta']}")
    return "_".join(parts)


def generate_spectral_visualizations(
    algorithm: str,
    stream_type: str,
    X: np.ndarray,
    y: np.ndarray,
    ws: np.ndarray,
    tau: int,
    deletion_set: set[int],
    delta: float,
    param_str: str,
    n_frames: int = 50,
    As_trajectory: np.ndarray | None = None,
    intervention_type: str | None = None,
    intervention_alpha: float | None = None,
    intervention_beta: float | None = None,
    representative_seed: int | None = None,
):
    """
    Generate all four spectral analysis visualizations for ONS experiments.
    
    Args:
        algorithm: Algorithm name (e.g., "ONS")
        stream_type: "stationary" or "drift"
        X: Feature matrix
        y: Target vector
        ws: Weight trajectory
        tau: Deletion time
        deletion_set: Set of deleted indices
        delta: ONS delta parameter
        param_str: Parameter string for filename
        n_frames: Number of frames for animated visualizations
        As_trajectory: Optional A_t trajectory from run_ons()
        intervention_type: Type of intervention ("partial_reset", "decay", or None)
        intervention_alpha: Alpha parameter for partial reset
        intervention_beta: Beta parameter for decay
        representative_seed: Optional seed identifier for filename (if using representative seed)
    """
    # Add seed identifier to filename if provided
    if representative_seed is not None:
        param_str = f"{param_str}_seed{representative_seed}"
    
    print(f"      Generating spectral visualizations...", end=" ", flush=True)
    
    # 1. Hessian heatmap animation
    try:
        fig_heatmap = visualize_hessian_heatmap_animation(
            X, y, ws, tau, deletion_set, delta=delta, n_frames=n_frames,
            As_trajectory=As_trajectory,
            intervention_type=intervention_type,
            intervention_alpha=intervention_alpha,
            intervention_beta=intervention_beta,
        )
        filename = generate_filename(algorithm, stream_type, param_str, "hessian_heatmap")
        save_plotly_figure(fig_heatmap, filename, SPECTRAL_DIR)
    except Exception as e:
        print(f"      Warning: Failed to generate heatmap: {e}")
    
    # 2. Eigenspace evolution
    try:
        fig_eigenspace = visualize_eigenspace_evolution(
            X, y, ws, tau, deletion_set, delta=delta, n_frames=n_frames,
            As_trajectory=As_trajectory,
            intervention_type=intervention_type,
            intervention_alpha=intervention_alpha,
            intervention_beta=intervention_beta,
        )
        filename = generate_filename(algorithm, stream_type, param_str, "eigenspace")
        save_plotly_figure(fig_eigenspace, filename, SPECTRAL_DIR)
    except Exception as e:
        print(f"      Warning: Failed to generate eigenspace: {e}")
    
    # 3. Hessian geometry with gradients
    try:
        fig_geometry = visualize_hessian_geometry_with_gradients(
            X, y, ws, tau, deletion_set, delta=delta, n_frames=n_frames,
            As_trajectory=As_trajectory,
            intervention_type=intervention_type,
            intervention_alpha=intervention_alpha,
            intervention_beta=intervention_beta,
        )
        filename = generate_filename(algorithm, stream_type, param_str, "geometry")
        save_plotly_figure(fig_geometry, filename, SPECTRAL_DIR)
    except Exception as e:
        print(f"      Warning: Failed to generate geometry: {e}")
    
    # 4. Spectral fingerprint
    try:
        fig_fingerprint = visualize_hessian_spectral_fingerprint(
            X, y, ws, tau, deletion_set, delta=delta,
            As_trajectory=As_trajectory,
            intervention_type=intervention_type,
            intervention_alpha=intervention_alpha,
            intervention_beta=intervention_beta,
        )
        filename = generate_filename(algorithm, stream_type, param_str, "spectral_fingerprint")
        save_plotly_figure(fig_fingerprint, filename, SPECTRAL_DIR)
    except Exception as e:
        print(f"      Warning: Failed to generate fingerprint: {e}")
    
    print("done")


def run_ons_delta_sweep(
    T: int = 400, 
    d: int = 5, 
    seeds: list[int] = [0],
    intervention_type: str | None = None,
    intervention_alpha: float | None = None,
    intervention_beta: float | None = None,
    save_individual: bool = False,
):
    """Sweep over ONS delta parameter (curvature strength)."""
    print("\n=== ONS Delta Sweep ===")
    print(f"  Running {len(seeds)} seeds")
    if intervention_type:
        print(f"  Using intervention: {intervention_type}")
        if intervention_alpha is not None:
            print(f"    alpha={intervention_alpha}")
        if intervention_beta is not None:
            print(f"    beta={intervention_beta}")
    delta_values = [0.1, 1.0, 10.0]
    tau = 200
    deletion_size = 10
    
    for drift in [False, True]:
        stream_type = "drift" if drift else "stationary"
        print(f"\n  Stream: {stream_type}")
        
        all_aggregated_results = []
        
        for i, delta in enumerate(delta_values, 1):
            print(f"    [{i}/{len(delta_values)}] Running delta={delta} across {len(seeds)} seeds...", end=" ", flush=True)
            exp_start = time.time()
            
            # Run multi-seed experiment
            aggregated = run_deletion_experiment_multi_seed(
                "ONS", seeds, T, d, tau, deletion_size, drift,
                delta=delta, eta=1.0, R=5.0,
                intervention_type=intervention_type,
                intervention_alpha=intervention_alpha,
                intervention_beta=intervention_beta,
                save_individual=save_individual,
            )
            all_aggregated_results.append(aggregated)
            
            print(f"done ({time.time() - exp_start:.1f}s)")
            
            # Save aggregated plot with confidence intervals
            param_str = generate_param_string(
                delta=delta, tau=tau, deletion_size=deletion_size,
                intervention_type=intervention_type,
                intervention_alpha=intervention_alpha,
                intervention_beta=intervention_beta,
            )
            filename = generate_filename("ONS", stream_type, param_str, "deletion_regret_with_ci")
            plot_curves_with_confidence(
                aggregated,
                "regret_unlearn",
                f"Deletion Regret: ONS (delta={delta}, {stream_type})",
                "t", "Cumulative Regret",
                filename,
                save_dir=AGGREGATED_PLOTS_DIR,
            )
            
            # Also plot no_unlearn for comparison
            filename_no_unlearn = generate_filename("ONS", stream_type, param_str, "deletion_regret_no_unlearn_with_ci")
            plot_curves_with_confidence(
                aggregated,
                "regret_no_unlearn",
                f"Deletion Regret (No Unlearning): ONS (delta={delta}, {stream_type})",
                "t", "Cumulative Regret",
                filename_no_unlearn,
                save_dir=AGGREGATED_PLOTS_DIR,
            )
            
            # Save aggregated metrics
            metrics_file = AGGREGATED_METRICS_DIR / generate_filename("ONS", stream_type, param_str, "metrics", "npz")
            # Save only aggregated statistics, not individual arrays
            metrics_to_save = {
                k: v for k, v in aggregated.items()
                if k.endswith(("_mean", "_std", "_median", "_p5", "_p25", "_p75", "_p95", "_values")) or
                k in ["algorithm", "drift", "tau", "deletion_size", "delta", "eta", "R", "n_seeds",
                      "recovery_time_mean", "recovery_time_std", "overshoot_mean", "overshoot_std",
                      "recovery_rate_mean", "recovery_rate_std", "param_shock_mean", "param_shock_std"]
            }
            np.savez(metrics_file, **metrics_to_save)
            
            # Select representative seed (median final regret) for spectral visualizations
            all_results = aggregated.get("_all_results", [])
            if len(all_results) > 0:
                final_regrets = [r["regret_unlearn"][-1] for r in all_results]
                median_idx = np.argsort(final_regrets)[len(final_regrets) // 2]
                representative_result = all_results[median_idx]
                representative_seed = representative_result.get("seed", seeds[median_idx])
                
                # Generate spectral visualizations using representative seed
                generate_spectral_visualizations(
                    algorithm="ONS",
                    stream_type=stream_type,
                    X=stream_linear(T, d=d, drift=drift, seed=representative_seed)[0],  # Regenerate X for this seed
                    y=stream_linear(T, d=d, drift=drift, seed=representative_seed)[1],  # Regenerate y for this seed
                    ws=representative_result["ws_unlearn"],
                    tau=tau,
                    deletion_set=set(range(tau - deletion_size, tau)),
                    delta=delta,
                    param_str=generate_param_string(
                        delta=delta, tau=tau, deletion_size=deletion_size,
                        intervention_type=intervention_type,
                        intervention_alpha=intervention_alpha,
                        intervention_beta=intervention_beta,
                    ),
                    n_frames=50,
                    As_trajectory=representative_result.get("As_trajectory"),
                    intervention_type=representative_result.get("intervention_type"),
                    intervention_alpha=representative_result.get("intervention_alpha"),
                    intervention_beta=representative_result.get("intervention_beta"),
                    representative_seed=representative_seed,
                )
        
        # Comparative plot: all deltas together with confidence intervals
        param_str = generate_param_string(
            tau=tau, deletion_size=deletion_size,
            intervention_type=intervention_type,
            intervention_alpha=intervention_alpha,
            intervention_beta=intervention_beta,
        )
        filename = generate_filename("ONS", stream_type, param_str, "delta_comparison_with_ci")
        curves_aggregated = []
        for agg_result in all_aggregated_results:
            delta = agg_result["delta"]
            curves_aggregated.append((agg_result, "regret_unlearn", f"delta={delta} (with unlearning)"))
            curves_aggregated.append((agg_result, "regret_no_unlearn", f"delta={delta} (no unlearning)"))
        plot_comparison_with_confidence(
            curves_aggregated,
            f"ONS Deletion Regret: Delta Comparison ({stream_type})",
            "t", "Cumulative Regret",
            filename,
            save_dir=AGGREGATED_PLOTS_DIR,
        )
        
        # Recovery metrics comparison
        if len(all_aggregated_results) > 1:
            labels = [f"delta={r['delta']}" for r in all_aggregated_results]
            plot_recovery_metrics_comparison(all_aggregated_results, labels, save_dir=AGGREGATED_PLOTS_DIR)
            plot_param_shock_comparison(all_aggregated_results, labels, save_dir=AGGREGATED_PLOTS_DIR)


def run_ogd_schedule_sweep(
    T: int = 400, 
    d: int = 5, 
    seeds: list[int] = [0],
    intervention_type: str | None = None,
    intervention_alpha: float | None = None,
    intervention_beta: float | None = None,
    save_individual: bool = False,
):
    """Sweep over OGD schedule parameter."""
    print("\n=== OGD Schedule Sweep ===")
    print(f"  Running {len(seeds)} seeds")
    if intervention_type:
        print(f"  Using intervention: {intervention_type}")
        if intervention_alpha is not None:
            print(f"    alpha={intervention_alpha}")
        if intervention_beta is not None:
            print(f"    beta={intervention_beta}")
    schedules = ["sqrt", "constant"]
    tau = 200
    deletion_size = 10
    
    for drift in [False, True]:
        stream_type = "drift" if drift else "stationary"
        print(f"\n  Stream: {stream_type}")
        
        all_aggregated_results = []
        
        for schedule in schedules:
            print(f"    Running schedule={schedule} across {len(seeds)} seeds...", end=" ", flush=True)
            exp_start = time.time()
            
            # Run multi-seed experiment
            aggregated = run_deletion_experiment_multi_seed(
                "OGD", seeds, T, d, tau, deletion_size, drift,
                eta0=0.6, R=5.0, schedule=schedule,
                intervention_type=intervention_type,
                intervention_alpha=intervention_alpha,
                intervention_beta=intervention_beta,
                save_individual=save_individual,
            )
            all_aggregated_results.append(aggregated)
            
            print(f"done ({time.time() - exp_start:.1f}s)")
            
            # Save aggregated plot with confidence intervals
            param_str = generate_param_string(
                schedule=schedule, tau=tau, deletion_size=deletion_size,
                intervention_type=intervention_type,
                intervention_alpha=intervention_alpha,
                intervention_beta=intervention_beta,
            )
            filename = generate_filename("OGD", stream_type, param_str, "deletion_regret_with_ci")
            plot_curves_with_confidence(
                aggregated,
                "regret_unlearn",
                f"Deletion Regret: OGD (schedule={schedule}, {stream_type})",
                "t", "Cumulative Regret",
                filename,
                save_dir=AGGREGATED_PLOTS_DIR,
            )
            
            # Save aggregated metrics
            metrics_file = AGGREGATED_METRICS_DIR / generate_filename("OGD", stream_type, param_str, "metrics", "npz")
            metrics_to_save = {
                k: v for k, v in aggregated.items()
                if k.endswith(("_mean", "_std", "_median", "_p5", "_p25", "_p75", "_p95", "_values")) or
                k in ["algorithm", "drift", "tau", "deletion_size", "schedule", "eta0", "R", "n_seeds",
                      "recovery_time_mean", "recovery_time_std", "overshoot_mean", "overshoot_std",
                      "recovery_rate_mean", "recovery_rate_std", "param_shock_mean", "param_shock_std"]
            }
            np.savez(metrics_file, **metrics_to_save)
        
        # Comparative plot: both schedules together with confidence intervals
        param_str = generate_param_string(
            tau=tau, deletion_size=deletion_size,
            intervention_type=intervention_type,
            intervention_alpha=intervention_alpha,
            intervention_beta=intervention_beta,
        )
        filename = generate_filename("OGD", stream_type, param_str, "schedule_comparison_with_ci")
        curves_aggregated = []
        for agg_result in all_aggregated_results:
            schedule = agg_result["schedule"]
            curves_aggregated.append((agg_result, "regret_unlearn", f"schedule={schedule} (with unlearning)"))
            curves_aggregated.append((agg_result, "regret_no_unlearn", f"schedule={schedule} (no unlearning)"))
        plot_comparison_with_confidence(
            curves_aggregated,
            f"OGD Deletion Regret: Schedule Comparison ({stream_type})",
            "t", "Cumulative Regret",
            filename,
            save_dir=AGGREGATED_PLOTS_DIR,
        )
        
        # Recovery metrics comparison
        if len(all_aggregated_results) > 1:
            labels = [f"schedule={r['schedule']}" for r in all_aggregated_results]
            plot_recovery_metrics_comparison(all_aggregated_results, labels, save_dir=AGGREGATED_PLOTS_DIR)
            plot_param_shock_comparison(all_aggregated_results, labels, save_dir=AGGREGATED_PLOTS_DIR)


def run_deletion_size_sweep(
    T: int = 400, 
    d: int = 5, 
    seeds: list[int] = [0],
    intervention_type: str | None = None,
    intervention_alpha: float | None = None,
    intervention_beta: float | None = None,
    save_individual: bool = False,
):
    """Sweep over deletion size."""
    print("\n=== Deletion Size Sweep ===")
    print(f"  Running {len(seeds)} seeds")
    if intervention_type:
        print(f"  Using intervention: {intervention_type}")
        if intervention_alpha is not None:
            print(f"    alpha={intervention_alpha}")
        if intervention_beta is not None:
            print(f"    beta={intervention_beta}")
    deletion_sizes = [5, 10, 20]
    tau = 200
    
    for drift in [False, True]:
        stream_type = "drift" if drift else "stationary"
        print(f"\n  Stream: {stream_type}")
        
        for algorithm in ["OGD", "ONS"]:
            print(f"    Algorithm: {algorithm}")
            all_aggregated_results = []
            
            for deletion_size in deletion_sizes:
                print(f"      Running deletion_size={deletion_size} across {len(seeds)} seeds...", end=" ", flush=True)
                exp_start = time.time()
                
                if algorithm == "OGD":
                    aggregated = run_deletion_experiment_multi_seed(
                        "OGD", seeds, T, d, tau, deletion_size, drift,
                        eta0=0.6, R=5.0, schedule="sqrt",
                        intervention_type=intervention_type,
                        intervention_alpha=intervention_alpha,
                        intervention_beta=intervention_beta,
                        save_individual=save_individual,
                    )
                else:  # ONS
                    aggregated = run_deletion_experiment_multi_seed(
                        "ONS", seeds, T, d, tau, deletion_size, drift,
                        delta=1.0, eta=1.0, R=5.0,
                        intervention_type=intervention_type,
                        intervention_alpha=intervention_alpha,
                        intervention_beta=intervention_beta,
                        save_individual=save_individual,
                    )
                
                all_aggregated_results.append(aggregated)
                print(f"done ({time.time() - exp_start:.1f}s)")
                
                # Save aggregated plot with confidence intervals
                param_str = generate_param_string(
                    tau=tau, deletion_size=deletion_size,
                    intervention_type=intervention_type,
                    intervention_alpha=intervention_alpha,
                    intervention_beta=intervention_beta,
                )
                filename = generate_filename(algorithm, stream_type, param_str, "deletion_regret_with_ci")
                plot_curves_with_confidence(
                    aggregated,
                    "regret_unlearn",
                    f"Deletion Regret: {algorithm} (deletion_size={deletion_size}, {stream_type})",
                    "t", "Cumulative Regret",
                    filename,
                    save_dir=AGGREGATED_PLOTS_DIR,
                )
                
                # Save aggregated metrics
                metrics_file = AGGREGATED_METRICS_DIR / generate_filename(algorithm, stream_type, param_str, "metrics", "npz")
                metrics_to_save = {
                    k: v for k, v in aggregated.items()
                    if k.endswith(("_mean", "_std", "_median", "_p5", "_p25", "_p75", "_p95", "_values")) or
                    k in ["algorithm", "drift", "tau", "deletion_size", "delta", "eta", "eta0", "schedule", "R", "n_seeds",
                          "recovery_time_mean", "recovery_time_std", "overshoot_mean", "overshoot_std",
                          "recovery_rate_mean", "recovery_rate_std", "param_shock_mean", "param_shock_std"]
                }
                np.savez(metrics_file, **metrics_to_save)
                
                # Generate spectral visualizations for ONS only
                if algorithm == "ONS":
                    all_results = aggregated.get("_all_results", [])
                    if len(all_results) > 0:
                        final_regrets = [r["regret_unlearn"][-1] for r in all_results]
                        median_idx = np.argsort(final_regrets)[len(final_regrets) // 2]
                        representative_result = all_results[median_idx]
                        representative_seed = representative_result.get("seed", seeds[median_idx])
                        
                        generate_spectral_visualizations(
                            algorithm="ONS",
                            stream_type=stream_type,
                            X=stream_linear(T, d=d, drift=drift, seed=representative_seed)[0],
                            y=stream_linear(T, d=d, drift=drift, seed=representative_seed)[1],
                            ws=representative_result["ws_unlearn"],
                            tau=tau,
                            deletion_set=set(range(tau - deletion_size, tau)),
                            delta=representative_result.get("delta", 1.0),
                            param_str=generate_param_string(
                                tau=tau, deletion_size=deletion_size,
                                intervention_type=intervention_type,
                                intervention_alpha=intervention_alpha,
                                intervention_beta=intervention_beta,
                            ),
                            n_frames=50,
                            As_trajectory=representative_result.get("As_trajectory"),
                            intervention_type=representative_result.get("intervention_type"),
                            intervention_alpha=representative_result.get("intervention_alpha"),
                            intervention_beta=representative_result.get("intervention_beta"),
                            representative_seed=representative_seed,
                        )
            
            # Comparative plot: all deletion sizes together with confidence intervals
            param_str = generate_param_string(
                tau=tau,
                intervention_type=intervention_type,
                intervention_alpha=intervention_alpha,
                intervention_beta=intervention_beta,
            )
            filename = generate_filename(algorithm, stream_type, param_str, "deletion_size_comparison_with_ci")
            curves_aggregated = []
            for agg_result in all_aggregated_results:
                del_size = agg_result["deletion_size"]
                curves_aggregated.append((agg_result, "regret_unlearn", f"size={del_size} (with unlearning)"))
                curves_aggregated.append((agg_result, "regret_no_unlearn", f"size={del_size} (no unlearning)"))
            plot_comparison_with_confidence(
                curves_aggregated,
                f"{algorithm} Deletion Regret: Deletion Size Comparison ({stream_type})",
                "t", "Cumulative Regret",
                filename,
                save_dir=AGGREGATED_PLOTS_DIR,
            )
            
            # Recovery metrics comparison
            if len(all_aggregated_results) > 1:
                labels = [f"size={r['deletion_size']}" for r in all_aggregated_results]
                plot_recovery_metrics_comparison(all_aggregated_results, labels, save_dir=AGGREGATED_PLOTS_DIR)
                plot_param_shock_comparison(all_aggregated_results, labels, save_dir=AGGREGATED_PLOTS_DIR)


def run_tau_sweep(
    T: int = 400, 
    d: int = 5, 
    seeds: list[int] = [0],
    intervention_type: str | None = None,
    intervention_alpha: float | None = None,
    intervention_beta: float | None = None,
    save_individual: bool = False,
):
    """Sweep over deletion timing (tau)."""
    print("\n=== Deletion Timing (tau) Sweep ===")
    print(f"  Running {len(seeds)} seeds")
    if intervention_type:
        print(f"  Using intervention: {intervention_type}")
        if intervention_alpha is not None:
            print(f"    alpha={intervention_alpha}")
        if intervention_beta is not None:
            print(f"    beta={intervention_beta}")
    tau_values = [100, 200, 300]
    deletion_size = 10
    
    for drift in [False, True]:
        stream_type = "drift" if drift else "stationary"
        print(f"\n  Stream: {stream_type}")
        
        for algorithm in ["OGD", "ONS"]:
            print(f"    Algorithm: {algorithm}")
            all_aggregated_results = []
            
            for tau in tau_values:
                print(f"      Running tau={tau} across {len(seeds)} seeds...", end=" ", flush=True)
                exp_start = time.time()
                
                if algorithm == "OGD":
                    aggregated = run_deletion_experiment_multi_seed(
                        "OGD", seeds, T, d, tau, deletion_size, drift,
                        eta0=0.6, R=5.0, schedule="sqrt",
                        intervention_type=intervention_type,
                        intervention_alpha=intervention_alpha,
                        intervention_beta=intervention_beta,
                        save_individual=save_individual,
                    )
                else:  # ONS
                    aggregated = run_deletion_experiment_multi_seed(
                        "ONS", seeds, T, d, tau, deletion_size, drift,
                        delta=1.0, eta=1.0, R=5.0,
                        intervention_type=intervention_type,
                        intervention_alpha=intervention_alpha,
                        intervention_beta=intervention_beta,
                        save_individual=save_individual,
                    )
                
                all_aggregated_results.append(aggregated)
                print(f"done ({time.time() - exp_start:.1f}s)")
                
                # Save aggregated plot with confidence intervals
                param_str = generate_param_string(
                    tau=tau, deletion_size=deletion_size,
                    intervention_type=intervention_type,
                    intervention_alpha=intervention_alpha,
                    intervention_beta=intervention_beta,
                )
                filename = generate_filename(algorithm, stream_type, param_str, "deletion_regret_with_ci")
                plot_curves_with_confidence(
                    aggregated,
                    "regret_unlearn",
                    f"Deletion Regret: {algorithm} (tau={tau}, {stream_type})",
                    "t", "Cumulative Regret",
                    filename,
                    save_dir=AGGREGATED_PLOTS_DIR,
                )
                
                # Save aggregated metrics
                metrics_file = AGGREGATED_METRICS_DIR / generate_filename(algorithm, stream_type, param_str, "metrics", "npz")
                metrics_to_save = {
                    k: v for k, v in aggregated.items()
                    if k.endswith(("_mean", "_std", "_median", "_p5", "_p25", "_p75", "_p95", "_values")) or
                    k in ["algorithm", "drift", "tau", "deletion_size", "delta", "eta", "eta0", "schedule", "R", "n_seeds",
                          "recovery_time_mean", "recovery_time_std", "overshoot_mean", "overshoot_std",
                          "recovery_rate_mean", "recovery_rate_std", "param_shock_mean", "param_shock_std"]
                }
                np.savez(metrics_file, **metrics_to_save)
                
                # Generate spectral visualizations for ONS only
                if algorithm == "ONS":
                    all_results = aggregated.get("_all_results", [])
                    if len(all_results) > 0:
                        final_regrets = [r["regret_unlearn"][-1] for r in all_results]
                        median_idx = np.argsort(final_regrets)[len(final_regrets) // 2]
                        representative_result = all_results[median_idx]
                        representative_seed = representative_result.get("seed", seeds[median_idx])
                        
                        generate_spectral_visualizations(
                            algorithm="ONS",
                            stream_type=stream_type,
                            X=stream_linear(T, d=d, drift=drift, seed=representative_seed)[0],
                            y=stream_linear(T, d=d, drift=drift, seed=representative_seed)[1],
                            ws=representative_result["ws_unlearn"],
                            tau=tau,
                            deletion_set=set(range(tau - deletion_size, tau)),
                            delta=representative_result.get("delta", 1.0),
                            param_str=generate_param_string(
                                tau=tau, deletion_size=deletion_size,
                                intervention_type=intervention_type,
                                intervention_alpha=intervention_alpha,
                                intervention_beta=intervention_beta,
                            ),
                            n_frames=50,
                            As_trajectory=representative_result.get("As_trajectory"),
                            intervention_type=representative_result.get("intervention_type"),
                            intervention_alpha=representative_result.get("intervention_alpha"),
                            intervention_beta=representative_result.get("intervention_beta"),
                            representative_seed=representative_seed,
                        )
            
            # Comparative plot: all tau values together with confidence intervals
            param_str = generate_param_string(
                deletion_size=deletion_size,
                intervention_type=intervention_type,
                intervention_alpha=intervention_alpha,
                intervention_beta=intervention_beta,
            )
            filename = generate_filename(algorithm, stream_type, param_str, "tau_comparison_with_ci")
            curves_aggregated = []
            for agg_result in all_aggregated_results:
                tau_val = agg_result["tau"]
                curves_aggregated.append((agg_result, "regret_unlearn", f"tau={tau_val} (with unlearning)"))
                curves_aggregated.append((agg_result, "regret_no_unlearn", f"tau={tau_val} (no unlearning)"))
            plot_comparison_with_confidence(
                curves_aggregated,
                f"{algorithm} Deletion Regret: Tau Comparison ({stream_type})",
                "t", "Cumulative Regret",
                filename,
                save_dir=AGGREGATED_PLOTS_DIR,
            )
            
            # Recovery metrics comparison
            if len(all_aggregated_results) > 1:
                labels = [f"tau={r['tau']}" for r in all_aggregated_results]
                plot_recovery_metrics_comparison(all_aggregated_results, labels, save_dir=AGGREGATED_PLOTS_DIR)
                plot_param_shock_comparison(all_aggregated_results, labels, save_dir=AGGREGATED_PLOTS_DIR)


def create_summary_report(n_seeds: int = 20, save_individual: bool = False):
    """Create a summary JSON file with experiment parameters."""
    summary = {
        "multi_seed": {
            "n_seeds": n_seeds,
            "save_individual": save_individual,
            "statistics_computed": ["mean", "std", "median", "p5", "p25", "p75", "p95"],
            "confidence_level": 0.95,
            "recovery_metrics": {
                "recovery_time": "Steps until regret returns to pre-deletion level",
                "overshoot": "Maximum regret after deletion minus regret at tau",
                "recovery_rate": "Slope of regret in first 20 steps after deletion"
            }
        },
        "experiments": {
            "ONS_delta_sweep": {
                "delta_values": [0.1, 1.0, 10.0],
                "tau": 200,
                "deletion_size": 10,
                "streams": ["stationary", "drift"],
                "spectral_visualizations": True,
            },
            "OGD_schedule_sweep": {
                "schedules": ["sqrt", "constant"],
                "tau": 200,
                "deletion_size": 10,
                "streams": ["stationary", "drift"],
                "spectral_visualizations": False,
            },
            "deletion_size_sweep": {
                "deletion_sizes": [5, 10, 20],
                "tau": 200,
                "algorithms": ["OGD", "ONS"],
                "streams": ["stationary", "drift"],
                "spectral_visualizations": "ONS only",
            },
            "tau_sweep": {
                "tau_values": [100, 200, 300],
                "deletion_size": 10,
                "algorithms": ["OGD", "ONS"],
                "streams": ["stationary", "drift"],
                "spectral_visualizations": "ONS only",
            },
        },
        "default_parameters": {
            "T": 400,
            "d": 2,
            "OGD": {"eta0": 0.6, "R": 5.0, "schedule": "sqrt"},
            "ONS": {"delta": 1.0, "eta": 1.0, "R": 5.0},
        },
        "spectral_visualizations": {
            "description": "Hessian evolution visualizations for ONS experiments",
            "types": [
                "hessian_heatmap",
                "eigenspace",
                "geometry",
                "spectral_fingerprint"
            ],
            "formats": ["html", "png"],
            "location": "results/deletion_sweeps/plots/spectral/",
            "n_frames": 50,
        },
        "interventions": {
            "description": "Partial reset and decay interventions for ONS experiments",
            "types": ["partial_reset", "decay"],
            "partial_reset": {
                "parameter": "intervention_alpha",
                "description": "Pushes eigenvalues toward alpha * delta"
            },
            "decay": {
                "parameter": "intervention_beta",
                "description": "Uniformly rescales eigenvalues by beta"
            },
            "usage": "python deletion_sweeps.py [sweeps] --intervention_type TYPE [--intervention_alpha ALPHA|--intervention_beta BETA]"
        },
    }
    
    with open(RESULTS_DIR / "experiment_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    
    print(f"\nSummary saved to {RESULTS_DIR / 'experiment_summary.json'}")


def main():
    """Run all parameter sweeps."""
    import sys
    import time
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Run deletion dynamics parameter sweeps with optional interventions",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run all sweeps without interventions
  python deletion_sweeps.py
  
  # Run delta sweep with partial reset intervention
  python deletion_sweeps.py delta --intervention_type partial_reset --intervention_alpha 0.5
  
  # Run tau sweep with decay intervention
  python deletion_sweeps.py tau --intervention_type decay --intervention_beta 0.8
        """
    )
    parser.add_argument(
        "sweeps",
        nargs="*",
        default=["all"],
        help="Which sweeps to run: 'all', 'delta', 'schedule', 'size', or 'tau' (default: all). Can specify multiple."
    )
    parser.add_argument(
        "--intervention_type",
        type=str,
        choices=["partial_reset", "decay"],
        default=None,
        help="Type of intervention to apply: 'partial_reset' or 'decay'"
    )
    parser.add_argument(
        "--intervention_alpha",
        type=float,
        default=None,
        help="Alpha parameter for partial_reset intervention (required if intervention_type=partial_reset)"
    )
    parser.add_argument(
        "--intervention_beta",
        type=float,
        default=None,
        help="Beta parameter for decay intervention (required if intervention_type=decay)"
    )
    parser.add_argument(
        "--n_seeds",
        type=int,
        default=20,
        help="Number of random seeds to run (default: 20)"
    )
    parser.add_argument(
        "--save_individual",
        action="store_true",
        help="Save individual seed results in addition to aggregated statistics"
    )
    parser.add_argument(
        "--seed_start",
        type=int,
        default=0,
        help="Starting seed value (seeds will be range(seed_start, seed_start + n_seeds), default: 0)"
    )
    
    args = parser.parse_args()
    
    # Validate intervention parameters
    if args.intervention_type == "partial_reset" and args.intervention_alpha is None:
        parser.error("--intervention_alpha is required when --intervention_type=partial_reset")
    if args.intervention_type == "decay" and args.intervention_beta is None:
        parser.error("--intervention_beta is required when --intervention_type=decay")
    if args.intervention_type is None and (args.intervention_alpha is not None or args.intervention_beta is not None):
        parser.error("--intervention_type must be specified when using intervention parameters")
    
    # Generate seeds list
    seeds = list(range(args.seed_start, args.seed_start + args.n_seeds))
    
    print("=" * 60)
    print("Deletion Dynamics Parameter Sweeps")
    print(f"Running {args.n_seeds} seeds (seeds {args.seed_start} to {args.seed_start + args.n_seeds - 1})")
    if args.save_individual:
        print("  Saving individual seed results")
    if args.intervention_type:
        print(f"Intervention: {args.intervention_type}")
        if args.intervention_alpha is not None:
            print(f"  alpha={args.intervention_alpha}")
        if args.intervention_beta is not None:
            print(f"  beta={args.intervention_beta}")
    print("=" * 60)
    
    T, d = 400, 2
    
    start_time = time.time()
    
    # Allow running specific sweeps via command line
    sweeps_to_run = args.sweeps if args.sweeps else ["all"]
    if "all" in sweeps_to_run:
        sweeps_to_run = ["delta", "schedule", "size", "tau"]
    
    # Validate sweep names
    valid_sweeps = ["all", "delta", "schedule", "size", "tau"]
    invalid = [s for s in sweeps_to_run if s not in valid_sweeps]
    if invalid:
        parser.error(f"Invalid sweep names: {invalid}. Valid options: {valid_sweeps}")
    
    if "delta" in sweeps_to_run:
        print("\n[1/4] Running ONS delta sweep...")
        run_ons_delta_sweep(
            T=T, d=d, seeds=seeds,
            intervention_type=args.intervention_type,
            intervention_alpha=args.intervention_alpha,
            intervention_beta=args.intervention_beta,
            save_individual=args.save_individual,
        )
        print(f"  Completed in {time.time() - start_time:.1f}s")
    
    if "schedule" in sweeps_to_run:
        sweep_start = time.time()
        print("\n[2/4] Running OGD schedule sweep...")
        run_ogd_schedule_sweep(
            T=T, d=d, seeds=seeds,
            intervention_type=args.intervention_type,
            intervention_alpha=args.intervention_alpha,
            intervention_beta=args.intervention_beta,
            save_individual=args.save_individual,
        )
        print(f"  Completed in {time.time() - sweep_start:.1f}s")
    
    if "size" in sweeps_to_run:
        sweep_start = time.time()
        print("\n[3/4] Running deletion size sweep...")
        run_deletion_size_sweep(
            T=T, d=d, seeds=seeds,
            intervention_type=args.intervention_type,
            intervention_alpha=args.intervention_alpha,
            intervention_beta=args.intervention_beta,
            save_individual=args.save_individual,
        )
        print(f"  Completed in {time.time() - sweep_start:.1f}s")
    
    if "tau" in sweeps_to_run:
        sweep_start = time.time()
        print("\n[4/4] Running tau (timing) sweep...")
        run_tau_sweep(
            T=T, d=d, seeds=seeds,
            intervention_type=args.intervention_type,
            intervention_alpha=args.intervention_alpha,
            intervention_beta=args.intervention_beta,
            save_individual=args.save_individual,
        )
        print(f"  Completed in {time.time() - sweep_start:.1f}s")
    
    # Create summary
    create_summary_report(n_seeds=args.n_seeds, save_individual=args.save_individual)
    
    total_time = time.time() - start_time
    print("\n" + "=" * 60)
    print("All sweeps completed!")
    print(f"Total time: {total_time:.1f}s ({total_time/60:.1f} minutes)")
    print(f"Results saved to: {RESULTS_DIR}")
    print(f"  Aggregated plots: {AGGREGATED_PLOTS_DIR}")
    print(f"  Spectral visualizations: {SPECTRAL_DIR}")
    print(f"  Aggregated metrics: {AGGREGATED_METRICS_DIR}")
    if args.save_individual:
        print(f"  Individual seed metrics: {INDIVIDUAL_METRICS_DIR}")
    print("=" * 60)
    print("\nUsage: python deletion_sweeps.py [delta|schedule|size|tau|all] [--n_seeds N] [--save_individual] [--intervention_type TYPE] [--intervention_alpha ALPHA] [--intervention_beta BETA]")
    print("  Run specific sweeps: python deletion_sweeps.py delta schedule")
    print("  Run all (default):   python deletion_sweeps.py")
    print("  With 50 seeds:       python deletion_sweeps.py --n_seeds 50")
    print("  Save individual:     python deletion_sweeps.py --save_individual")
    print("  With interventions:  python deletion_sweeps.py delta --intervention_type partial_reset --intervention_alpha 0.5")


if __name__ == "__main__":
    main()

