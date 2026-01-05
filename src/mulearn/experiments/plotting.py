"""Plotting utilities for experiments."""

from __future__ import annotations
from typing import Dict, Any
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import plotly.graph_objects as go


def plot_curves_save(
    curves: list[tuple[np.ndarray, str]],
    title: str,
    xlabel: str,
    ylabel: str,
    filename: str,
    save_dir: Path,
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
    save_dir: Path = None,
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
    if save_dir is None:
        raise ValueError("save_dir must be provided")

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
    save_dir: Path = None,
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
    if save_dir is None:
        raise ValueError("save_dir must be provided")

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
    save_dir: Path = None,
):
    """
    Compare recovery metrics across configurations using box plots.

    Args:
        aggregated_results: List of aggregated result dictionaries
        labels: Labels for each configuration
        save_dir: Directory to save plot
    """
    if save_dir is None:
        raise ValueError("save_dir must be provided")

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
    save_dir: Path = None,
):
    """
    Compare parameter shock across configurations.

    Args:
        aggregated_results: List of aggregated result dictionaries
        labels: Labels for each configuration
        save_dir: Directory to save plot
    """
    if save_dir is None:
        raise ValueError("save_dir must be provided")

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
    save_dir: Path = None,
):
    """
    Save Plotly figure as both HTML (interactive) and PNG (static).

    Args:
        fig: Plotly figure object
        filename: Base filename (without extension)
        save_dir: Directory to save files
    """
    if save_dir is None:
        raise ValueError("save_dir must be provided")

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

