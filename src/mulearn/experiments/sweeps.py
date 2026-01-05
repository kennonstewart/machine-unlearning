"""Parameter sweep experiment logic."""

from __future__ import annotations
from typing import Dict, Any
from pathlib import Path
import time
import json
import numpy as np
from ..data import stream_linear
from .deletion import run_deletion_experiment
from .aggregation import aggregate_results
from .plotting import (
    plot_curves_with_confidence,
    plot_comparison_with_confidence,
    plot_recovery_metrics_comparison,
    plot_param_shock_comparison,
    save_plotly_figure,
    generate_filename,
    generate_param_string,
)
from ..visualization import (
    visualize_hessian_heatmap_animation,
    visualize_eigenspace_evolution,
    visualize_hessian_geometry_with_gradients,
    visualize_hessian_spectral_fingerprint,
)


# Default intervention configurations to run when --run_all_interventions is enabled
DEFAULT_INTERVENTION_CONFIGS = [
    {"type": None, "alpha": None, "beta": None},  # Baseline (standard unlearning)
    {"type": "partial_reset", "alpha": 0.3, "beta": None},
    {"type": "partial_reset", "alpha": 0.5, "beta": None},
    {"type": "partial_reset", "alpha": 0.7, "beta": None},
    {"type": "decay", "alpha": None, "beta": 0.5},
    {"type": "decay", "alpha": None, "beta": 0.7},
    {"type": "decay", "alpha": None, "beta": 0.9},
]


def get_intervention_configs(
    intervention_configs: list[dict] | None = None,
    intervention_type: str | None = None,
    intervention_alpha: float | None = None,
    intervention_beta: float | None = None,
    run_all_interventions: bool = True,
) -> list[dict]:
    """
    Determine which intervention configurations to use.
    
    Args:
        intervention_configs: Explicit list of configs (takes precedence)
        intervention_type: Single intervention type (backward compatibility)
        intervention_alpha: Alpha for single intervention
        intervention_beta: Beta for single intervention
        run_all_interventions: If True and no explicit configs, use defaults
    
    Returns:
        List of intervention config dictionaries
    """
    # If explicit configs provided, use them
    if intervention_configs is not None:
        return intervention_configs
    
    # If specific intervention type provided, create single config (backward compatibility)
    if intervention_type is not None:
        return [{"type": intervention_type, "alpha": intervention_alpha, "beta": intervention_beta}]
    
    # If run_all_interventions is True, use defaults
    if run_all_interventions:
        return DEFAULT_INTERVENTION_CONFIGS
    
    # Otherwise, just baseline (no intervention)
    return [{"type": None, "alpha": None, "beta": None}]


def run_deletion_experiment_multi_seed(
    algorithm: str,
    seeds: list[int],
    T: int,
    d: int,
    tau: int,
    deletion_size: int,
    drift: bool,
    results_dir: Path,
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
        results_dir: Base results directory
        save_individual: Whether to save individual seed results
        **kwargs: Algorithm parameters

    Returns:
        Aggregated dictionary with statistics
    """
    all_results = []

    if save_individual:
        individual_metrics_dir = results_dir / "metrics" / "individual"
        individual_metrics_dir.mkdir(parents=True, exist_ok=True)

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
            seed_dir = individual_metrics_dir / f"seed_{seed}"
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
    spectral_dir: Path,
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
        spectral_dir: Directory to save spectral visualizations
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
        save_plotly_figure(fig_heatmap, filename, spectral_dir)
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
        save_plotly_figure(fig_eigenspace, filename, spectral_dir)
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
        save_plotly_figure(fig_geometry, filename, spectral_dir)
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
        save_plotly_figure(fig_fingerprint, filename, spectral_dir)
    except Exception as e:
        print(f"      Warning: Failed to generate fingerprint: {e}")

    print("done")


def run_ons_delta_sweep(
    T: int = 400,
    d: int = 2,
    seeds: list[int] = [0],
    results_dir: Path = None,
    intervention_configs: list[dict] | None = None,
    intervention_type: str | None = None,
    intervention_alpha: float | None = None,
    intervention_beta: float | None = None,
    run_all_interventions: bool = True,
    save_individual: bool = False,
):
    """Sweep over ONS delta parameter (curvature strength)."""
    if results_dir is None:
        results_dir = Path("results/deletion_sweeps")

    # Setup directories
    plots_dir = results_dir / "plots"
    metrics_dir = results_dir / "metrics"
    spectral_dir = plots_dir / "spectral"
    aggregated_plots_dir = plots_dir / "aggregated"
    aggregated_metrics_dir = metrics_dir / "aggregated"

    for dir_path in [spectral_dir, aggregated_plots_dir, aggregated_metrics_dir]:
        dir_path.mkdir(parents=True, exist_ok=True)

    # Get intervention configurations to run
    configs = get_intervention_configs(
        intervention_configs=intervention_configs,
        intervention_type=intervention_type,
        intervention_alpha=intervention_alpha,
        intervention_beta=intervention_beta,
        run_all_interventions=run_all_interventions,
    )

    print("\n=== ONS Delta Sweep ===")
    print(f"  Running {len(seeds)} seeds")
    print(f"  Running {len(configs)} intervention configuration(s)")
    for idx, config in enumerate(configs, 1):
        if config["type"] is None:
            print(f"    [{idx}/{len(configs)}] Baseline (no intervention)")
        else:
            print(f"    [{idx}/{len(configs)}] {config['type']}", end="")
            if config["alpha"] is not None:
                print(f" (alpha={config['alpha']})", end="")
            if config["beta"] is not None:
                print(f" (beta={config['beta']})", end="")
            print()

    delta_values = [0.1, 1.0, 10.0]
    tau = 200
    deletion_size = 10

    # Loop over intervention configurations
    for config_idx, intervention_config in enumerate(configs, 1):
        interv_type = intervention_config["type"]
        interv_alpha = intervention_config["alpha"]
        interv_beta = intervention_config["beta"]
        
        config_label = "baseline"
        if interv_type is not None:
            config_label = interv_type
            if interv_alpha is not None:
                config_label += f"_alpha{interv_alpha}"
            if interv_beta is not None:
                config_label += f"_beta{interv_beta}"
        
        print(f"\n  --- Intervention Config {config_idx}/{len(configs)}: {config_label} ---")

        for drift in [False, True]:
            stream_type = "drift" if drift else "stationary"
            print(f"\n    Stream: {stream_type}")

            all_aggregated_results = []

            for i, delta in enumerate(delta_values, 1):
                print(f"      [{i}/{len(delta_values)}] Running delta={delta} across {len(seeds)} seeds...", end=" ", flush=True)
                exp_start = time.time()

                # Run multi-seed experiment
                aggregated = run_deletion_experiment_multi_seed(
                    "ONS", seeds, T, d, tau, deletion_size, drift,
                    results_dir=results_dir,
                    delta=delta, eta=1.0, R=5.0,
                    intervention_type=interv_type,
                    intervention_alpha=interv_alpha,
                    intervention_beta=interv_beta,
                    save_individual=save_individual,
                )
                all_aggregated_results.append(aggregated)

                print(f"done ({time.time() - exp_start:.1f}s)")

                # Save aggregated plot with confidence intervals
                param_str = generate_param_string(
                    delta=delta, tau=tau, deletion_size=deletion_size,
                    intervention_type=interv_type,
                    intervention_alpha=interv_alpha,
                    intervention_beta=interv_beta,
                )
            filename = generate_filename("ONS", stream_type, param_str, "deletion_regret_with_ci")
            plot_curves_with_confidence(
                aggregated,
                "regret_unlearn",
                f"Deletion Regret: ONS (delta={delta}, {stream_type})",
                "t", "Cumulative Regret",
                filename,
                save_dir=aggregated_plots_dir,
            )

            # Also plot no_unlearn for comparison
            filename_no_unlearn = generate_filename("ONS", stream_type, param_str, "deletion_regret_no_unlearn_with_ci")
            plot_curves_with_confidence(
                aggregated,
                "regret_no_unlearn",
                f"Deletion Regret (No Unlearning): ONS (delta={delta}, {stream_type})",
                "t", "Cumulative Regret",
                filename_no_unlearn,
                save_dir=aggregated_plots_dir,
            )

            # Save aggregated metrics
            metrics_file = aggregated_metrics_dir / generate_filename("ONS", stream_type, param_str, "metrics", "npz")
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
                    X=stream_linear(T, d=d, drift=drift, seed=representative_seed)[0],
                    y=stream_linear(T, d=d, drift=drift, seed=representative_seed)[1],
                    ws=representative_result["ws_unlearn"],
                    tau=tau,
                    deletion_set=set(range(tau - deletion_size, tau)),
                    delta=delta,
                    param_str=generate_param_string(
                        delta=delta, tau=tau, deletion_size=deletion_size,
                        intervention_type=interv_type,
                        intervention_alpha=interv_alpha,
                        intervention_beta=interv_beta,
                    ),
                    spectral_dir=spectral_dir,
                    n_frames=50,
                    As_trajectory=representative_result.get("As_trajectory"),
                    intervention_type=interv_type,
                    intervention_alpha=interv_alpha,
                    intervention_beta=interv_beta,
                    representative_seed=representative_seed,
                )

            # Comparative plot: all deltas together with confidence intervals
            param_str = generate_param_string(
                tau=tau, deletion_size=deletion_size,
                intervention_type=interv_type,
                intervention_alpha=interv_alpha,
                intervention_beta=interv_beta,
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
            save_dir=aggregated_plots_dir,
        )

        # Recovery metrics comparison
        if len(all_aggregated_results) > 1:
            labels = [f"delta={r['delta']}" for r in all_aggregated_results]
            plot_recovery_metrics_comparison(all_aggregated_results, labels, save_dir=aggregated_plots_dir)
            plot_param_shock_comparison(all_aggregated_results, labels, save_dir=aggregated_plots_dir)


def run_ogd_schedule_sweep(
    T: int = 400,
    d: int = 2,
    seeds: list[int] = [0],
    results_dir: Path = None,
    intervention_configs: list[dict] | None = None,
    intervention_type: str | None = None,
    intervention_alpha: float | None = None,
    intervention_beta: float | None = None,
    run_all_interventions: bool = True,
    save_individual: bool = False,
):
    """Sweep over OGD schedule parameter."""
    if results_dir is None:
        results_dir = Path("results/deletion_sweeps")

    # Setup directories
    plots_dir = results_dir / "plots"
    metrics_dir = results_dir / "metrics"
    aggregated_plots_dir = plots_dir / "aggregated"
    aggregated_metrics_dir = metrics_dir / "aggregated"

    for dir_path in [aggregated_plots_dir, aggregated_metrics_dir]:
        dir_path.mkdir(parents=True, exist_ok=True)

    # Get intervention configurations to run
    configs = get_intervention_configs(
        intervention_configs=intervention_configs,
        intervention_type=intervention_type,
        intervention_alpha=intervention_alpha,
        intervention_beta=intervention_beta,
        run_all_interventions=run_all_interventions,
    )

    print("\n=== OGD Schedule Sweep ===")
    print(f"  Running {len(seeds)} seeds")
    print(f"  Running {len(configs)} intervention configuration(s)")
    for idx, config in enumerate(configs, 1):
        if config["type"] is None:
            print(f"    [{idx}/{len(configs)}] Baseline (no intervention)")
        else:
            print(f"    [{idx}/{len(configs)}] {config['type']}", end="")
            if config["alpha"] is not None:
                print(f" (alpha={config['alpha']})", end="")
            if config["beta"] is not None:
                print(f" (beta={config['beta']})", end="")
            print()

    schedules = ["sqrt", "constant"]
    tau = 200
    deletion_size = 10

    # Loop over intervention configurations
    for config_idx, intervention_config in enumerate(configs, 1):
        interv_type = intervention_config["type"]
        interv_alpha = intervention_config["alpha"]
        interv_beta = intervention_config["beta"]
        
        config_label = "baseline"
        if interv_type is not None:
            config_label = interv_type
            if interv_alpha is not None:
                config_label += f"_alpha{interv_alpha}"
            if interv_beta is not None:
                config_label += f"_beta{interv_beta}"
        
        print(f"\n  --- Intervention Config {config_idx}/{len(configs)}: {config_label} ---")

        for drift in [False, True]:
            stream_type = "drift" if drift else "stationary"
            print(f"\n    Stream: {stream_type}")

            all_aggregated_results = []

            for schedule in schedules:
                print(f"      Running schedule={schedule} across {len(seeds)} seeds...", end=" ", flush=True)
                exp_start = time.time()

                # Run multi-seed experiment
                aggregated = run_deletion_experiment_multi_seed(
                    "OGD", seeds, T, d, tau, deletion_size, drift,
                    results_dir=results_dir,
                    eta0=0.6, R=5.0, schedule=schedule,
                    intervention_type=interv_type,
                    intervention_alpha=interv_alpha,
                    intervention_beta=interv_beta,
                    save_individual=save_individual,
                )
                all_aggregated_results.append(aggregated)

                print(f"done ({time.time() - exp_start:.1f}s)")

                # Save aggregated plot with confidence intervals
                param_str = generate_param_string(
                    schedule=schedule, tau=tau, deletion_size=deletion_size,
                    intervention_type=interv_type,
                    intervention_alpha=interv_alpha,
                    intervention_beta=interv_beta,
                )
            filename = generate_filename("OGD", stream_type, param_str, "deletion_regret_with_ci")
            plot_curves_with_confidence(
                aggregated,
                "regret_unlearn",
                f"Deletion Regret: OGD (schedule={schedule}, {stream_type})",
                "t", "Cumulative Regret",
                filename,
                save_dir=aggregated_plots_dir,
            )

            # Save aggregated metrics
            metrics_file = aggregated_metrics_dir / generate_filename("OGD", stream_type, param_str, "metrics", "npz")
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
                intervention_type=interv_type,
                intervention_alpha=interv_alpha,
                intervention_beta=interv_beta,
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
            save_dir=aggregated_plots_dir,
        )

        # Recovery metrics comparison
        if len(all_aggregated_results) > 1:
            labels = [f"schedule={r['schedule']}" for r in all_aggregated_results]
            plot_recovery_metrics_comparison(all_aggregated_results, labels, save_dir=aggregated_plots_dir)
            plot_param_shock_comparison(all_aggregated_results, labels, save_dir=aggregated_plots_dir)


def run_deletion_size_sweep(
    T: int = 400,
    d: int = 2,
    seeds: list[int] = [0],
    results_dir: Path = None,
    intervention_configs: list[dict] | None = None,
    intervention_type: str | None = None,
    intervention_alpha: float | None = None,
    intervention_beta: float | None = None,
    run_all_interventions: bool = True,
    save_individual: bool = False,
):
    """Sweep over deletion size."""
    if results_dir is None:
        results_dir = Path("results/deletion_sweeps")

    # Setup directories
    plots_dir = results_dir / "plots"
    metrics_dir = results_dir / "metrics"
    spectral_dir = plots_dir / "spectral"
    aggregated_plots_dir = plots_dir / "aggregated"
    aggregated_metrics_dir = metrics_dir / "aggregated"

    for dir_path in [spectral_dir, aggregated_plots_dir, aggregated_metrics_dir]:
        dir_path.mkdir(parents=True, exist_ok=True)

    # Get intervention configurations to run
    configs = get_intervention_configs(
        intervention_configs=intervention_configs,
        intervention_type=intervention_type,
        intervention_alpha=intervention_alpha,
        intervention_beta=intervention_beta,
        run_all_interventions=run_all_interventions,
    )

    print("\n=== Deletion Size Sweep ===")
    print(f"  Running {len(seeds)} seeds")
    print(f"  Running {len(configs)} intervention configuration(s)")
    for idx, config in enumerate(configs, 1):
        if config["type"] is None:
            print(f"    [{idx}/{len(configs)}] Baseline (no intervention)")
        else:
            print(f"    [{idx}/{len(configs)}] {config['type']}", end="")
            if config["alpha"] is not None:
                print(f" (alpha={config['alpha']})", end="")
            if config["beta"] is not None:
                print(f" (beta={config['beta']})", end="")
            print()

    deletion_sizes = [5, 10, 20]
    tau = 200

    # Loop over intervention configurations
    for config_idx, intervention_config in enumerate(configs, 1):
        interv_type = intervention_config["type"]
        interv_alpha = intervention_config["alpha"]
        interv_beta = intervention_config["beta"]
        
        config_label = "baseline"
        if interv_type is not None:
            config_label = interv_type
            if interv_alpha is not None:
                config_label += f"_alpha{interv_alpha}"
            if interv_beta is not None:
                config_label += f"_beta{interv_beta}"
        
        print(f"\n  --- Intervention Config {config_idx}/{len(configs)}: {config_label} ---")

        for drift in [False, True]:
            stream_type = "drift" if drift else "stationary"
            print(f"\n    Stream: {stream_type}")

            for algorithm in ["OGD", "ONS"]:
                print(f"      Algorithm: {algorithm}")
                all_aggregated_results = []

                for deletion_size in deletion_sizes:
                    print(f"        Running deletion_size={deletion_size} across {len(seeds)} seeds...", end=" ", flush=True)
                    exp_start = time.time()

                    if algorithm == "OGD":
                        aggregated = run_deletion_experiment_multi_seed(
                            "OGD", seeds, T, d, tau, deletion_size, drift,
                            results_dir=results_dir,
                            eta0=0.6, R=5.0, schedule="sqrt",
                            intervention_type=interv_type,
                            intervention_alpha=interv_alpha,
                            intervention_beta=interv_beta,
                            save_individual=save_individual,
                        )
                    else:  # ONS
                        aggregated = run_deletion_experiment_multi_seed(
                            "ONS", seeds, T, d, tau, deletion_size, drift,
                            results_dir=results_dir,
                            delta=1.0, eta=1.0, R=5.0,
                            intervention_type=interv_type,
                            intervention_alpha=interv_alpha,
                            intervention_beta=interv_beta,
                            save_individual=save_individual,
                        )

                    all_aggregated_results.append(aggregated)
                    print(f"done ({time.time() - exp_start:.1f}s)")

                    # Save aggregated plot with confidence intervals
                    param_str = generate_param_string(
                        tau=tau, deletion_size=deletion_size,
                        intervention_type=interv_type,
                        intervention_alpha=interv_alpha,
                        intervention_beta=interv_beta,
                    )
                filename = generate_filename(algorithm, stream_type, param_str, "deletion_regret_with_ci")
                plot_curves_with_confidence(
                    aggregated,
                    "regret_unlearn",
                    f"Deletion Regret: {algorithm} (deletion_size={deletion_size}, {stream_type})",
                    "t", "Cumulative Regret",
                    filename,
                    save_dir=aggregated_plots_dir,
                )

                # Save aggregated metrics
                metrics_file = aggregated_metrics_dir / generate_filename(algorithm, stream_type, param_str, "metrics", "npz")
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
                                intervention_type=interv_type,
                                intervention_alpha=interv_alpha,
                                intervention_beta=interv_beta,
                            ),
                            spectral_dir=spectral_dir,
                            n_frames=50,
                            As_trajectory=representative_result.get("As_trajectory"),
                            intervention_type=interv_type,
                            intervention_alpha=interv_alpha,
                            intervention_beta=interv_beta,
                            representative_seed=representative_seed,
                        )

                # Comparative plot: all deletion sizes together with confidence intervals
                param_str = generate_param_string(
                    tau=tau,
                    intervention_type=interv_type,
                    intervention_alpha=interv_alpha,
                    intervention_beta=interv_beta,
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
                save_dir=aggregated_plots_dir,
            )

            # Recovery metrics comparison
            if len(all_aggregated_results) > 1:
                labels = [f"size={r['deletion_size']}" for r in all_aggregated_results]
                plot_recovery_metrics_comparison(all_aggregated_results, labels, save_dir=aggregated_plots_dir)
                plot_param_shock_comparison(all_aggregated_results, labels, save_dir=aggregated_plots_dir)


def run_tau_sweep(
    T: int = 400,
    d: int = 2,
    seeds: list[int] = [0],
    results_dir: Path = None,
    intervention_configs: list[dict] | None = None,
    intervention_type: str | None = None,
    intervention_alpha: float | None = None,
    intervention_beta: float | None = None,
    run_all_interventions: bool = True,
    save_individual: bool = False,
):
    """Sweep over deletion timing (tau)."""
    if results_dir is None:
        results_dir = Path("results/deletion_sweeps")

    # Setup directories
    plots_dir = results_dir / "plots"
    metrics_dir = results_dir / "metrics"
    spectral_dir = plots_dir / "spectral"
    aggregated_plots_dir = plots_dir / "aggregated"
    aggregated_metrics_dir = metrics_dir / "aggregated"

    for dir_path in [spectral_dir, aggregated_plots_dir, aggregated_metrics_dir]:
        dir_path.mkdir(parents=True, exist_ok=True)

    # Get intervention configurations to run
    configs = get_intervention_configs(
        intervention_configs=intervention_configs,
        intervention_type=intervention_type,
        intervention_alpha=intervention_alpha,
        intervention_beta=intervention_beta,
        run_all_interventions=run_all_interventions,
    )

    print("\n=== Deletion Timing (tau) Sweep ===")
    print(f"  Running {len(seeds)} seeds")
    print(f"  Running {len(configs)} intervention configuration(s)")
    for idx, config in enumerate(configs, 1):
        if config["type"] is None:
            print(f"    [{idx}/{len(configs)}] Baseline (no intervention)")
        else:
            print(f"    [{idx}/{len(configs)}] {config['type']}", end="")
            if config["alpha"] is not None:
                print(f" (alpha={config['alpha']})", end="")
            if config["beta"] is not None:
                print(f" (beta={config['beta']})", end="")
            print()

    tau_values = [100, 200, 300]
    deletion_size = 10

    # Loop over intervention configurations
    for config_idx, intervention_config in enumerate(configs, 1):
        interv_type = intervention_config["type"]
        interv_alpha = intervention_config["alpha"]
        interv_beta = intervention_config["beta"]
        
        config_label = "baseline"
        if interv_type is not None:
            config_label = interv_type
            if interv_alpha is not None:
                config_label += f"_alpha{interv_alpha}"
            if interv_beta is not None:
                config_label += f"_beta{interv_beta}"
        
        print(f"\n  --- Intervention Config {config_idx}/{len(configs)}: {config_label} ---")

        for drift in [False, True]:
            stream_type = "drift" if drift else "stationary"
            print(f"\n    Stream: {stream_type}")

            for algorithm in ["OGD", "ONS"]:
                print(f"      Algorithm: {algorithm}")
                all_aggregated_results = []

                for tau in tau_values:
                    print(f"        Running tau={tau} across {len(seeds)} seeds...", end=" ", flush=True)
                    exp_start = time.time()

                    if algorithm == "OGD":
                        aggregated = run_deletion_experiment_multi_seed(
                            "OGD", seeds, T, d, tau, deletion_size, drift,
                            results_dir=results_dir,
                            eta0=0.6, R=5.0, schedule="sqrt",
                            intervention_type=interv_type,
                            intervention_alpha=interv_alpha,
                            intervention_beta=interv_beta,
                            save_individual=save_individual,
                        )
                    else:  # ONS
                        aggregated = run_deletion_experiment_multi_seed(
                            "ONS", seeds, T, d, tau, deletion_size, drift,
                            results_dir=results_dir,
                            delta=1.0, eta=1.0, R=5.0,
                            intervention_type=interv_type,
                            intervention_alpha=interv_alpha,
                            intervention_beta=interv_beta,
                            save_individual=save_individual,
                        )

                    all_aggregated_results.append(aggregated)
                    print(f"done ({time.time() - exp_start:.1f}s)")

                    # Save aggregated plot with confidence intervals
                    param_str = generate_param_string(
                        tau=tau, deletion_size=deletion_size,
                        intervention_type=interv_type,
                        intervention_alpha=interv_alpha,
                        intervention_beta=interv_beta,
                    )
                filename = generate_filename(algorithm, stream_type, param_str, "deletion_regret_with_ci")
                plot_curves_with_confidence(
                    aggregated,
                    "regret_unlearn",
                    f"Deletion Regret: {algorithm} (tau={tau}, {stream_type})",
                    "t", "Cumulative Regret",
                    filename,
                    save_dir=aggregated_plots_dir,
                )

                # Save aggregated metrics
                metrics_file = aggregated_metrics_dir / generate_filename(algorithm, stream_type, param_str, "metrics", "npz")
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
                                intervention_type=interv_type,
                                intervention_alpha=interv_alpha,
                                intervention_beta=interv_beta,
                            ),
                            spectral_dir=spectral_dir,
                            n_frames=50,
                            As_trajectory=representative_result.get("As_trajectory"),
                            intervention_type=interv_type,
                            intervention_alpha=interv_alpha,
                            intervention_beta=interv_beta,
                            representative_seed=representative_seed,
                        )

                # Comparative plot: all tau values together with confidence intervals
                param_str = generate_param_string(
                    deletion_size=deletion_size,
                    intervention_type=interv_type,
                    intervention_alpha=interv_alpha,
                    intervention_beta=interv_beta,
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
                save_dir=aggregated_plots_dir,
            )

            # Recovery metrics comparison
            if len(all_aggregated_results) > 1:
                labels = [f"tau={r['tau']}" for r in all_aggregated_results]
                plot_recovery_metrics_comparison(all_aggregated_results, labels, save_dir=aggregated_plots_dir)
                plot_param_shock_comparison(all_aggregated_results, labels, save_dir=aggregated_plots_dir)


def create_summary_report(results_dir: Path, n_seeds: int = 20, save_individual: bool = False):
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
            "description": "Partial reset and decay interventions for ONS experiments. By default, all intervention configurations are run.",
            "types": ["partial_reset", "decay"],
            "partial_reset": {
                "parameter": "intervention_alpha",
                "description": "Pushes eigenvalues toward alpha * delta"
            },
            "decay": {
                "parameter": "intervention_beta",
                "description": "Uniformly rescales eigenvalues by beta"
            },
            "default_configurations": [
                {"type": None, "alpha": None, "beta": None, "label": "Baseline (standard unlearning)"},
                {"type": "partial_reset", "alpha": 0.3, "beta": None, "label": "Partial reset (light)"},
                {"type": "partial_reset", "alpha": 0.5, "beta": None, "label": "Partial reset (medium)"},
                {"type": "partial_reset", "alpha": 0.7, "beta": None, "label": "Partial reset (strong)"},
                {"type": "decay", "alpha": None, "beta": 0.5, "label": "Decay (strong)"},
                {"type": "decay", "alpha": None, "beta": 0.7, "label": "Decay (medium)"},
                {"type": "decay", "alpha": None, "beta": 0.9, "label": "Decay (light)"},
            ],
            "usage": {
                "run_all_interventions": "python scripts/run_deletion_sweeps.py [sweeps]  # Runs all interventions by default",
                "run_single_intervention": "python scripts/run_deletion_sweeps.py [sweeps] --intervention_type TYPE [--intervention_alpha ALPHA|--intervention_beta BETA]",
                "run_baseline_only": "python scripts/run_deletion_sweeps.py [sweeps] --no_all_interventions"
            }
        },
    }

    summary_file = results_dir / "experiment_summary.json"
    with open(summary_file, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nSummary saved to {summary_file}")

