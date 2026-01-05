"""
Test script for visualization functions.

This script validates that all visualization functions work correctly
without requiring interactive display.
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


def test_visualizations():
    """Test all visualization functions with sample data."""
    print("Testing visualization functions...")
    
    T, d = 400, 2
    tau = 200
    deletion_size = 10
    deletion_set = set(range(tau - deletion_size, tau))
    
    # Generate test data
    print("  Generating test data...")
    X, y, _ = stream_linear(T, d=d, drift=False, seed=0)
    
    # Run experiments
    print("  Running ONS experiments...")
    ws_ons_no_unlearn, L_ons_no_unlearn = run_ons(
        X, y, delta=1.0, eta=1.0, R=5.0
    )
    ws_ons_unlearn, L_ons_unlearn = run_ons(
        X, y, delta=1.0, eta=1.0, R=5.0,
        tau=tau, deletion_set=deletion_set
    )
    
    # Compute metrics
    print("  Computing metrics...")
    w_star_del = hindsight_ridge_solution_with_deletions(X, y, deletion_set, lam=1e-6)
    R_ons_no_unlearn = cumulative_regret_static(L_ons_no_unlearn, X, y, w_star_del)
    R_ons_unlearn = cumulative_regret_static(L_ons_unlearn, X, y, w_star_del)
    
    # Test 1: Dashboard
    print("  Testing dashboard...")
    try:
        fig_dashboard = create_unlearning_dashboard(
            ws_ons_no_unlearn, ws_ons_unlearn,
            L_ons_no_unlearn, L_ons_unlearn,
            R_ons_no_unlearn, R_ons_unlearn,
            X, y, tau, deletion_set
        )
        assert fig_dashboard is not None, "Dashboard returned None"
        assert len(fig_dashboard.data) > 0, "Dashboard has no traces"
        print("    ✓ Dashboard test passed")
    except Exception as e:
        print(f"    ✗ Dashboard test failed: {e}")
        raise
    
    # Test 2: Trajectory visualization
    print("  Testing trajectory visualization...")
    try:
        fig_trajectory = visualize_learning_unlearning_trajectory(
            ws_ons_no_unlearn, ws_ons_unlearn,
            X, y, tau, deletion_set
        )
        assert fig_trajectory is not None, "Trajectory returned None"
        assert len(fig_trajectory.data) > 0, "Trajectory has no traces"
        print("    ✓ Trajectory test passed")
    except Exception as e:
        print(f"    ✗ Trajectory test failed: {e}")
        raise
    
    # Test 3: 3D trajectory
    print("  Testing 3D trajectory...")
    try:
        fig_3d = visualize_3d_trajectory(ws_ons_unlearn, X, y, tau)
        assert fig_3d is not None, "3D trajectory returned None"
        assert len(fig_3d.data) > 0, "3D trajectory has no traces"
        print("    ✓ 3D trajectory test passed")
    except Exception as e:
        print(f"    ✗ 3D trajectory test failed: {e}")
        raise
    
    # Test 4: Curvature evolution (with A_history)
    print("  Testing curvature evolution...")
    try:
        ws_ons_with_A, L_ons_with_A, A_history = run_ons(
            X, y, delta=1.0, eta=1.0, R=5.0,
            tau=tau, deletion_set=deletion_set,
            return_A_history=True
        )
        fig_hessian = visualize_curvature_evolution(
            ws_ons_with_A, X, y, tau, delta=1.0, n_frames=20, A_history=A_history
        )
        assert fig_hessian is not None, "Hessian visualization returned None"
        assert len(fig_hessian.data) > 0, "Hessian visualization has no traces"
        print("    ✓ Curvature evolution test passed")
    except Exception as e:
        print(f"    ✗ Curvature evolution test failed: {e}")
        raise
    
    # Test 5: Curvature evolution (without A_history - reconstruction)
    print("  Testing curvature evolution (reconstruction)...")
    try:
        fig_hessian2 = visualize_curvature_evolution(
            ws_ons_unlearn, X, y, tau, delta=1.0, n_frames=20, A_history=None
        )
        assert fig_hessian2 is not None, "Hessian visualization (reconstruction) returned None"
        assert len(fig_hessian2.data) > 0, "Hessian visualization (reconstruction) has no traces"
        print("    ✓ Curvature evolution (reconstruction) test passed")
    except Exception as e:
        print(f"    ✗ Curvature evolution (reconstruction) test failed: {e}")
        raise
    
    # Test 6: Drift stream
    print("  Testing with drift stream...")
    try:
        X_drift, y_drift, _ = stream_linear(T, d=d, drift=True, seed=0)
        ws_drift_no, L_drift_no = run_ons(X_drift, y_drift, delta=1.0, eta=1.0, R=5.0)
        ws_drift_un, L_drift_un = run_ons(
            X_drift, y_drift, delta=1.0, eta=1.0, R=5.0,
            tau=tau, deletion_set=deletion_set
        )
        w_star_drift = hindsight_ridge_solution_with_deletions(X_drift, y_drift, deletion_set, lam=1e-6)
        R_drift_no = cumulative_regret_static(L_drift_no, X_drift, y_drift, w_star_drift)
        R_drift_un = cumulative_regret_static(L_drift_un, X_drift, y_drift, w_star_drift)
        
        fig_drift = create_unlearning_dashboard(
            ws_drift_no, ws_drift_un,
            L_drift_no, L_drift_un,
            R_drift_no, R_drift_un,
            X_drift, y_drift, tau, deletion_set
        )
        assert fig_drift is not None, "Drift dashboard returned None"
        print("    ✓ Drift stream test passed")
    except Exception as e:
        print(f"    ✗ Drift stream test failed: {e}")
        raise
    
    # Test 7: OGD
    print("  Testing with OGD...")
    try:
        ws_ogd_no, L_ogd_no = run_ogd(X, y, eta0=0.6, R=5.0, schedule="sqrt")
        ws_ogd_un, L_ogd_un = run_ogd(
            X, y, eta0=0.6, R=5.0, schedule="sqrt",
            tau=tau, deletion_set=deletion_set
        )
        R_ogd_no = cumulative_regret_static(L_ogd_no, X, y, w_star_del)
        R_ogd_un = cumulative_regret_static(L_ogd_un, X, y, w_star_del)
        
        fig_ogd = create_unlearning_dashboard(
            ws_ogd_no, ws_ogd_un,
            L_ogd_no, L_ogd_un,
            R_ogd_no, R_ogd_un,
            X, y, tau, deletion_set
        )
        assert fig_ogd is not None, "OGD dashboard returned None"
        print("    ✓ OGD test passed")
    except Exception as e:
        print(f"    ✗ OGD test failed: {e}")
        raise
    
    print("\n" + "=" * 60)
    print("All visualization tests passed!")
    print("=" * 60)


if __name__ == "__main__":
    test_visualizations()

