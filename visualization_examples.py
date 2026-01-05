"""
Integration examples for interactive visualizations.

This script demonstrates how to use the visualization functions with existing
experiment data from deletion experiments.
"""

from __future__ import annotations
import numpy as np
from deletions import (
    stream_linear,
    run_ogd,
    run_ons,
    hindsight_ridge_solution_with_deletions,
    cumulative_regret_static,
)
from visualizations import (
    visualize_learning_unlearning_trajectory,
    create_unlearning_dashboard,
    visualize_curvature_evolution,
    visualize_3d_trajectory,
)


def example_stationary_stream():
    """Example visualization for stationary stream with deletion."""
    print("Running stationary stream example...")
    
    T, d = 400, 2
    tau = 200
    deletion_size = 10
    deletion_set = set(range(tau - deletion_size, tau))
    
    # Generate stationary stream
    X, y, _ = stream_linear(T, d=d, drift=False, seed=0)
    
    # Run ONS without unlearning
    ws_ons_no_unlearn, L_ons_no_unlearn = run_ons(
        X, y, delta=1.0, eta=1.0, R=5.0
    )
    
    # Run ONS with unlearning
    ws_ons_unlearn, L_ons_unlearn = run_ons(
        X, y, delta=1.0, eta=1.0, R=5.0,
        tau=tau, deletion_set=deletion_set
    )
    
    # Compute deletion regret comparator
    w_star_del = hindsight_ridge_solution_with_deletions(X, y, deletion_set, lam=1e-6)
    
    # Compute deletion regrets
    R_ons_no_unlearn = cumulative_regret_static(L_ons_no_unlearn, X, y, w_star_del)
    R_ons_unlearn = cumulative_regret_static(L_ons_unlearn, X, y, w_star_del)
    
    # Create visualizations
    print("  Creating dashboard...")
    fig_dashboard = create_unlearning_dashboard(
        ws_ons_no_unlearn, ws_ons_unlearn,
        L_ons_no_unlearn, L_ons_unlearn,
        R_ons_no_unlearn, R_ons_unlearn,
        X, y, tau, deletion_set
    )
    fig_dashboard.show()
    
    print("  Creating trajectory visualization...")
    fig_trajectory = visualize_learning_unlearning_trajectory(
        ws_ons_no_unlearn, ws_ons_unlearn,
        X, y, tau, deletion_set
    )
    fig_trajectory.show()
    
    print("  Creating 3D trajectory...")
    fig_3d = visualize_3d_trajectory(ws_ons_unlearn, X, y, tau)
    fig_3d.show()
    
    print("  Creating curvature evolution (this may take a moment)...")
    # Run ONS with A_history for accurate Hessian tracking
    ws_ons_with_A, L_ons_with_A, A_history = run_ons(
        X, y, delta=1.0, eta=1.0, R=5.0,
        tau=tau, deletion_set=deletion_set,
        return_A_history=True
    )
    fig_hessian = visualize_curvature_evolution(
        ws_ons_with_A, X, y, tau, delta=1.0, n_frames=50, A_history=A_history
    )
    fig_hessian.show()
    
    print("Stationary stream example complete!")


def example_drift_stream():
    """Example visualization for drift stream with deletion."""
    print("Running drift stream example...")
    
    T, d = 400, 2
    tau = 200
    deletion_size = 10
    deletion_set = set(range(tau - deletion_size, tau))
    
    # Generate drift stream
    X, y, _ = stream_linear(T, d=d, drift=True, seed=0)
    
    # Run ONS without unlearning
    ws_ons_no_unlearn, L_ons_no_unlearn = run_ons(
        X, y, delta=1.0, eta=1.0, R=5.0
    )
    
    # Run ONS with unlearning
    ws_ons_unlearn, L_ons_unlearn = run_ons(
        X, y, delta=1.0, eta=1.0, R=5.0,
        tau=tau, deletion_set=deletion_set
    )
    
    # Compute deletion regret comparator
    w_star_del = hindsight_ridge_solution_with_deletions(X, y, deletion_set, lam=1e-6)
    
    # Compute deletion regrets
    R_ons_no_unlearn = cumulative_regret_static(L_ons_no_unlearn, X, y, w_star_del)
    R_ons_unlearn = cumulative_regret_static(L_ons_unlearn, X, y, w_star_del)
    
    # Create dashboard
    print("  Creating dashboard...")
    fig_dashboard = create_unlearning_dashboard(
        ws_ons_no_unlearn, ws_ons_unlearn,
        L_ons_no_unlearn, L_ons_unlearn,
        R_ons_no_unlearn, R_ons_unlearn,
        X, y, tau, deletion_set
    )
    fig_dashboard.show()
    
    print("Drift stream example complete!")


def example_ogd_comparison():
    """Example comparing OGD and ONS visualizations."""
    print("Running OGD vs ONS comparison example...")
    
    T, d = 400, 2
    tau = 200
    deletion_size = 10
    deletion_set = set(range(tau - deletion_size, tau))
    
    # Generate stationary stream
    X, y, _ = stream_linear(T, d=d, drift=False, seed=0)
    
    # Run OGD
    ws_ogd_no_unlearn, L_ogd_no_unlearn = run_ogd(
        X, y, eta0=0.6, R=5.0, schedule="sqrt"
    )
    ws_ogd_unlearn, L_ogd_unlearn = run_ogd(
        X, y, eta0=0.6, R=5.0, schedule="sqrt",
        tau=tau, deletion_set=deletion_set
    )
    
    # Compute deletion regret comparator
    w_star_del = hindsight_ridge_solution_with_deletions(X, y, deletion_set, lam=1e-6)
    
    # Compute deletion regrets
    R_ogd_no_unlearn = cumulative_regret_static(L_ogd_no_unlearn, X, y, w_star_del)
    R_ogd_unlearn = cumulative_regret_static(L_ogd_unlearn, X, y, w_star_del)
    
    # Create dashboard for OGD
    print("  Creating OGD dashboard...")
    fig_dashboard_ogd = create_unlearning_dashboard(
        ws_ogd_no_unlearn, ws_ogd_unlearn,
        L_ogd_no_unlearn, L_ogd_unlearn,
        R_ogd_no_unlearn, R_ogd_unlearn,
        X, y, tau, deletion_set
    )
    fig_dashboard_ogd.show()
    
    print("OGD comparison example complete!")


if __name__ == "__main__":
    print("=" * 60)
    print("Interactive Visualization Examples")
    print("=" * 60)
    print("\nNote: These examples will open interactive Plotly figures.")
    print("Close each figure to proceed to the next.\n")
    
    # Run examples
    example_stationary_stream()
    print("\n" + "-" * 60 + "\n")
    example_drift_stream()
    print("\n" + "-" * 60 + "\n")
    example_ogd_comparison()
    
    print("\n" + "=" * 60)
    print("All examples complete!")
    print("=" * 60)

