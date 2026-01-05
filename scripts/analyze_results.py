"""Analysis script for experimental results with volatility and intervention comparisons."""

from __future__ import annotations
import argparse
import sys
from typing import Dict, Any, Optional
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Import from query_metrics in the same directory
scripts_dir = Path(__file__).parent
sys.path.insert(0, str(scripts_dir))

from query_metrics import (
    load_metrics_file,
    query_metrics,
    get_time_series,
    get_scalar_metric,
    get_metadata,
)


def analyze_volatility_vs_performance(data: Dict[str, Any], tau: int) -> Dict[str, Any]:
    """
    Analyze parameter shock vs tracking error and regret trajectories.
    
    Note: param_shock is a scalar (computed at tau+1), while tracking_error
    and regret are time series. This function extracts trajectories and
    computes statistics for comparison.
    
    Note: tracking_error is only available for drift streams, not stationary.
    
    Args:
        data: Dictionary from load_metrics_file()
        tau: Deletion time
        
    Returns:
        Dictionary with statistics and time series data
    """
    # Extract time series
    param_shock = data.get('param_shock_mean')
    # Convert scalar to float if it's a numpy scalar
    if param_shock is not None:
        if isinstance(param_shock, np.ndarray) and param_shock.ndim == 0:
            param_shock = float(param_shock)
        elif isinstance(param_shock, np.generic):
            param_shock = float(param_shock)
    
    # Tracking error is only available for drift streams
    tracking_error_mean = None
    tracking_error_post_mean = np.nan
    tracking_error_post_std = np.nan
    final_tracking_error = np.nan
    
    try:
        tracking_error_mean = get_time_series(data, 'tracking_error_unlearn', 'mean')
        # Get post-deletion statistics
        post_tau = slice(tau, None)
        tracking_error_post = tracking_error_mean[post_tau]
        tracking_error_post_mean = np.mean(tracking_error_post) if len(tracking_error_post) > 0 else np.nan
        tracking_error_post_std = np.std(tracking_error_post) if len(tracking_error_post) > 0 else np.nan
        final_tracking_error = tracking_error_mean[-1] if len(tracking_error_mean) > 0 else np.nan
    except KeyError:
        # tracking_error not available (stationary stream)
        pass
    
    regret_mean = get_time_series(data, 'regret_unlearn', 'mean')
    
    # Get post-deletion statistics
    post_tau = slice(tau, None)
    regret_post = regret_mean[post_tau]
    
    # Compute statistics on post-deletion trajectories
    regret_post_mean = np.mean(regret_post) if len(regret_post) > 0 else np.nan
    regret_post_std = np.std(regret_post) if len(regret_post) > 0 else np.nan
    
    # Final values
    final_regret = regret_mean[-1] if len(regret_mean) > 0 else np.nan
    
    return {
        'param_shock': param_shock,
        'tracking_error_mean': tracking_error_mean,
        'regret_mean': regret_mean,
        'tracking_error_post_mean': tracking_error_post_mean,
        'tracking_error_post_std': tracking_error_post_std,
        'regret_post_mean': regret_post_mean,
        'regret_post_std': regret_post_std,
        'final_tracking_error': final_tracking_error,
        'final_regret': final_regret,
        'tau': tau,
    }


def plot_volatility_comparison(results: list[Dict[str, Any]], labels: list[str], save_dir: Path):
    """
    Create plots showing parameter shock vs tracking error/regret.
    
    Args:
        results: List of analysis dictionaries from analyze_volatility_vs_performance()
        labels: Labels for each result
        save_dir: Directory to save plots
    """
    if len(results) == 0:
        print("No results to plot for volatility comparison")
        return
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    tau = results[0]['tau']
    colors = plt.cm.tab10(np.linspace(0, 1, len(results)))
    
    # Plot 1: Parameter shock comparison (bar chart, since it's a scalar)
    ax = axes[0, 0]
    param_shocks = []
    valid_labels = []
    valid_colors = []
    for idx, (result, label, color) in enumerate(zip(results, labels, colors)):
        param_shock = result.get('param_shock')
        if param_shock is not None and not np.isnan(param_shock):
            param_shocks.append(param_shock)
            valid_labels.append(label)
            valid_colors.append(color)
    if len(param_shocks) > 0:
        x = np.arange(len(valid_labels))
        ax.bar(x, param_shocks, color=valid_colors, alpha=0.7)
        ax.set_xticks(x)
        ax.set_xticklabels(valid_labels, rotation=45, ha='right')
        ax.set_ylabel('Parameter Shock (at τ+1)')
        ax.set_title('Parameter Shock Comparison')
        ax.grid(True, alpha=0.3, axis='y')
    else:
        ax.text(0.5, 0.5, 'No parameter shock data', ha='center', va='center')
        ax.set_title('Parameter Shock Comparison')
    
    # Plot 2: Tracking error over time (only if available)
    ax = axes[0, 1]
    has_tracking_error = any(r.get('tracking_error_mean') is not None for r in results)
    if has_tracking_error:
        for idx, (result, label, color) in enumerate(zip(results, labels, colors)):
            tracking_error = result.get('tracking_error_mean')
            if tracking_error is not None:
                t = np.arange(len(tracking_error))
                ax.plot(t, tracking_error, label=label, color=color, linewidth=2)
        ax.axvline(tau, color='r', linestyle='--', linewidth=1.5, label=f'Deletion (τ={tau})', alpha=0.7)
        ax.set_xlabel('Time Step')
        ax.set_ylabel('Tracking Error')
        ax.set_title('Tracking Error Over Time')
        ax.legend()
        ax.grid(True, alpha=0.3)
    else:
        ax.text(0.5, 0.5, 'Tracking error not available\n(for stationary streams)', 
                ha='center', va='center', fontsize=12,
                bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.5))
        ax.set_title('Tracking Error Over Time')
    
    # Plot 3: Regret over time
    ax = axes[1, 0]
    for idx, (result, label, color) in enumerate(zip(results, labels, colors)):
        regret = result['regret_mean']
        t = np.arange(len(regret))
        ax.plot(t, regret, label=label, color=color, linewidth=2)
    ax.axvline(tau, color='r', linestyle='--', linewidth=1.5, label=f'Deletion (τ={tau})', alpha=0.7)
    ax.set_xlabel('Time Step')
    ax.set_ylabel('Cumulative Regret')
    ax.set_title('Regret Over Time')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 4: Summary statistics comparison
    if len(results) > 1:
        ax = axes[1, 1]
        param_shocks = [r.get('param_shock', np.nan) for r in results]
        final_tracking = [r.get('final_tracking_error', np.nan) for r in results]
        final_regret = [r.get('final_regret', np.nan) for r in results]
        
        # Check if tracking error is available
        has_tracking = any(not np.isnan(t) for t in final_tracking)
        
        x = np.arange(len(labels))
        if has_tracking:
            width = 0.25
            
            # Normalize for comparison (use relative values)
            max_shock = max([s for s in param_shocks if not np.isnan(s)], default=1.0)
            max_tracking = max([t for t in final_tracking if not np.isnan(t)], default=1.0)
            max_regret = max([r for r in final_regret if not np.isnan(r)], default=1.0)
            
            # Normalize to [0, 1] for visualization
            shocks_norm = [s / max_shock if not np.isnan(s) else 0 for s in param_shocks]
            tracking_norm = [t / max_tracking if not np.isnan(t) else 0 for t in final_tracking]
            regret_norm = [r / max_regret if not np.isnan(r) else 0 for r in final_regret]
            
            ax.bar(x - width, shocks_norm, width, label='Param Shock (norm)', alpha=0.8)
            ax.bar(x, tracking_norm, width, label='Final Tracking Error (norm)', alpha=0.8)
            ax.bar(x + width, regret_norm, width, label='Final Regret (norm)', alpha=0.8)
        else:
            width = 0.35
            
            # Normalize for comparison (use relative values)
            max_shock = max([s for s in param_shocks if not np.isnan(s)], default=1.0)
            max_regret = max([r for r in final_regret if not np.isnan(r)], default=1.0)
            
            # Normalize to [0, 1] for visualization
            shocks_norm = [s / max_shock if not np.isnan(s) else 0 for s in param_shocks]
            regret_norm = [r / max_regret if not np.isnan(r) else 0 for r in final_regret]
            
            ax.bar(x - width/2, shocks_norm, width, label='Param Shock (norm)', alpha=0.8)
            ax.bar(x + width/2, regret_norm, width, label='Final Regret (norm)', alpha=0.8)
        
        ax.set_xlabel('Configuration')
        ax.set_ylabel('Normalized Value')
        ax.set_title('Volatility vs Performance (Normalized)')
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=45, ha='right')
        ax.legend()
        ax.grid(True, alpha=0.3, axis='y')
    else:
        # Single result: show summary statistics
        ax = axes[1, 1]
        ax.axis('off')
        result = results[0]
        param_shock = result.get('param_shock', np.nan)
        final_tracking = result.get('final_tracking_error', np.nan)
        final_regret = result.get('final_regret', np.nan)
        text = f"Summary Statistics:\n\n"
        text += f"Parameter Shock: {param_shock:.4f}\n"
        if not np.isnan(final_tracking):
            text += f"Final Tracking Error: {final_tracking:.4f}\n"
        text += f"Final Regret: {final_regret:.4f}"
        ax.text(0.5, 0.5, text, ha='center', va='center', fontsize=12,
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    plt.savefig(save_dir / "volatility_comparison.png", dpi=150, bbox_inches="tight")
    plt.close()


def compare_interventions(
    metrics_dir: Path,
    algorithm: str,
    stream_type: str,
    base_params: dict
) -> Dict[str, Any]:
    """
    Load baseline and all intervention variants for given parameters.
    
    Args:
        metrics_dir: Directory containing .npz files
        algorithm: Algorithm name ("OGD" or "ONS")
        stream_type: Stream type ("stationary" or "drift")
        base_params: Dictionary with base parameters (tau, deletion_size, delta/schedule, etc.)
        
    Returns:
        Dictionary with intervention comparisons organized by intervention type
    """
    # Define intervention configurations
    intervention_configs = [
        {"type": None, "alpha": None, "beta": None, "label": "Baseline"},
        {"type": "partial_reset", "alpha": 0.3, "beta": None, "label": "Partial Reset (α=0.3)"},
        {"type": "partial_reset", "alpha": 0.5, "beta": None, "label": "Partial Reset (α=0.5)"},
        {"type": "partial_reset", "alpha": 0.7, "beta": None, "label": "Partial Reset (α=0.7)"},
        {"type": "decay", "alpha": None, "beta": 0.5, "label": "Decay (β=0.5)"},
        {"type": "decay", "alpha": None, "beta": 0.7, "label": "Decay (β=0.7)"},
        {"type": "decay", "alpha": None, "beta": 0.9, "label": "Decay (β=0.9)"},
    ]
    
    comparison = {
        'algorithm': algorithm,
        'stream_type': stream_type,
        'base_params': base_params,
        'interventions': {}
    }
    
    for config in intervention_configs:
        # Build query parameters
        query_params = {
            'algorithm': algorithm,
            'stream_type': stream_type,
            'tau': base_params.get('tau'),
            'deletion_size': base_params.get('deletion_size'),
        }
        
        # Add algorithm-specific parameters
        if 'delta' in base_params:
            query_params['delta'] = base_params['delta']
        if 'schedule' in base_params:
            query_params['schedule'] = base_params['schedule']
        
        # Add intervention parameters
        if config['type'] is not None:
            query_params['intervention_type'] = config['type']
            if config['alpha'] is not None:
                query_params['intervention_alpha'] = config['alpha']
            if config['beta'] is not None:
                query_params['intervention_beta'] = config['beta']
        else:
            # Baseline: no intervention
            query_params['intervention_type'] = None
        
        # Query for matching files
        files = query_metrics(metrics_dir, **query_params)
        
        if len(files) > 0:
            # Load the first matching file (should be unique)
            data = load_metrics_file(files[0])
            comparison['interventions'][config['label']] = {
                'data': data,
                'config': config,
                'file': files[0]
            }
        else:
            # Mark as missing
            comparison['interventions'][config['label']] = None
    
    return comparison


def plot_intervention_comparison(intervention_data: Dict[str, Any], metric_name: str, save_dir: Path):
    """
    Plot comparison across intervention types for a given metric.
    
    Args:
        intervention_data: Dictionary from compare_interventions()
        metric_name: Base metric name (e.g., "regret_unlearn", "tracking_error_unlearn")
        save_dir: Directory to save plot
    """
    interventions = intervention_data['interventions']
    algorithm = intervention_data['algorithm']
    stream_type = intervention_data['stream_type']
    
    # Filter out missing interventions
    available = {label: data for label, data in interventions.items() if data is not None}
    
    if len(available) == 0:
        print(f"No data available for {metric_name} comparison")
        return
    
    # Skip tracking_error plots for stationary streams
    if metric_name == 'tracking_error_unlearn':
        # Check if any file has tracking_error data
        has_data = False
        for data_dict in available.values():
            data = data_dict['data']
            if f"{metric_name}_mean" in data:
                has_data = True
                break
        if not has_data:
            print(f"   Skipping {metric_name} plot (not available for stationary streams)")
            return
    
    tau = None
    for data_dict in available.values():
        if data_dict['data'].get('tau') is not None:
            tau = data_dict['data']['tau']
            break
    
    plt.figure(figsize=(12, 7))
    
    colors = plt.cm.tab10(np.linspace(0, 1, len(available)))
    
    for idx, (label, data_dict) in enumerate(available.items()):
        data = data_dict['data']
        
        # Get mean and std
        mean_key = f"{metric_name}_mean"
        std_key = f"{metric_name}_std"
        
        if mean_key not in data:
            continue
        
        mean = data[mean_key]
        std = data.get(std_key, np.zeros_like(mean))
        p5 = data.get(f"{metric_name}_p5")
        p95 = data.get(f"{metric_name}_p95")
        
        # Use percentiles if available, otherwise std-based CI
        if p5 is not None and p95 is not None:
            lower = p5
            upper = p95
        else:
            lower = mean - 1.96 * std
            upper = mean + 1.96 * std
        
        t = np.arange(len(mean))
        color = colors[idx]
        
        # Plot confidence band
        plt.fill_between(t, lower, upper, alpha=0.2, color=color)
        # Plot mean
        plt.plot(t, mean, label=label, linewidth=2, color=color)
    
    if tau is not None:
        plt.axvline(tau, color='r', linestyle='--', linewidth=1.5,
                    label=f'Deletion (τ={tau})', alpha=0.7)
    
    plt.title(f'{metric_name.replace("_", " ").title()} Comparison: {algorithm} ({stream_type})')
    plt.xlabel('Time Step')
    plt.ylabel(metric_name.replace('_', ' ').title())
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    # Save with sanitized filename
    safe_metric = metric_name.replace('_', '-')
    filename = f"{algorithm}_{stream_type}_intervention_comparison_{safe_metric}.png"
    plt.savefig(save_dir / filename, dpi=150, bbox_inches="tight")
    plt.close()


def intervention_statistics_table(intervention_data: Dict[str, Any]) -> pd.DataFrame:
    """
    Create summary statistics table comparing interventions.
    
    Args:
        intervention_data: Dictionary from compare_interventions()
        
    Returns:
        pandas DataFrame with summary statistics
    """
    interventions = intervention_data['interventions']
    
    rows = []
    for label, data_dict in interventions.items():
        if data_dict is None:
            continue
        
        data = data_dict['data']
        
        row = {
            'Intervention': label,
            'Recovery Time (mean)': data.get('recovery_time_mean', np.nan),
            'Recovery Time (std)': data.get('recovery_time_std', np.nan),
            'Overshoot (mean)': data.get('overshoot_mean', np.nan),
            'Overshoot (std)': data.get('overshoot_std', np.nan),
            'Recovery Rate (mean)': data.get('recovery_rate_mean', np.nan),
            'Recovery Rate (std)': data.get('recovery_rate_std', np.nan),
            'Param Shock (mean)': data.get('param_shock_mean', np.nan),
            'Param Shock (std)': data.get('param_shock_std', np.nan),
        }
        
        # Get final regret value
        regret_mean = data.get('regret_unlearn_mean')
        if regret_mean is not None and len(regret_mean) > 0:
            row['Final Regret'] = regret_mean[-1]
        else:
            row['Final Regret'] = np.nan
        
        rows.append(row)
    
    if len(rows) == 0:
        return pd.DataFrame()
    
    df = pd.DataFrame(rows)
    return df


def main():
    """Main execution function."""
    parser = argparse.ArgumentParser(
        description="Analyze experimental results with volatility and intervention comparisons",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Analyze ONS drift experiments with default parameters
  python scripts/analyze_results.py --algorithm ONS --stream_type drift
  
  # Analyze OGD stationary experiments with specific parameters
  python scripts/analyze_results.py --algorithm OGD --stream_type stationary --tau 200 --deletion_size 10
  
  # Specify custom output directory
  python scripts/analyze_results.py --algorithm ONS --stream_type drift --output_dir results/analysis
        """
    )
    
    parser.add_argument(
        '--algorithm',
        type=str,
        choices=['OGD', 'ONS'],
        required=True,
        help='Algorithm to analyze (OGD or ONS)'
    )
    parser.add_argument(
        '--stream_type',
        type=str,
        choices=['stationary', 'drift'],
        required=True,
        help='Stream type (stationary or drift)'
    )
    parser.add_argument(
        '--tau',
        type=int,
        default=200,
        help='Deletion time tau (default: 200)'
    )
    parser.add_argument(
        '--deletion_size',
        type=int,
        default=10,
        help='Deletion size (default: 10)'
    )
    parser.add_argument(
        '--delta',
        type=float,
        default=None,
        help='Delta parameter for ONS (default: 1.0 if algorithm is ONS)'
    )
    parser.add_argument(
        '--schedule',
        type=str,
        choices=['sqrt', 'constant'],
        default=None,
        help='Schedule parameter for OGD (default: sqrt if algorithm is OGD)'
    )
    parser.add_argument(
        '--metrics_dir',
        type=Path,
        default=Path('results/deletion_sweeps/metrics/aggregated'),
        help='Directory containing .npz metric files (default: results/deletion_sweeps/metrics/aggregated)'
    )
    parser.add_argument(
        '--output_dir',
        type=Path,
        default=Path('results/deletion_sweeps/analysis'),
        help='Output directory for plots and tables (default: results/deletion_sweeps/analysis)'
    )
    
    args = parser.parse_args()
    
    # Set defaults for algorithm-specific parameters
    base_params = {
        'tau': args.tau,
        'deletion_size': args.deletion_size,
    }
    
    if args.algorithm == 'ONS':
        base_params['delta'] = args.delta if args.delta is not None else 1.0
    else:  # OGD
        base_params['schedule'] = args.schedule if args.schedule is not None else 'sqrt'
    
    # Create output directory
    args.output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"=== Analyzing {args.algorithm} {args.stream_type} experiments ===")
    print(f"Parameters: {base_params}")
    print(f"Output directory: {args.output_dir}")
    print()
    
    # ===== INTERVENTION COMPARISON ANALYSIS =====
    print("1. Intervention Comparison Analysis...")
    intervention_data = compare_interventions(
        args.metrics_dir,
        args.algorithm,
        args.stream_type,
        base_params
    )
    
    # Count available interventions
    available_count = sum(1 for v in intervention_data['interventions'].values() if v is not None)
    print(f"   Found {available_count} intervention configurations")
    
    if available_count > 0:
        # Generate intervention comparison plots
        print("   Generating intervention comparison plots...")
        metrics_to_plot = ['regret_unlearn', 'tracking_error_unlearn']
        for metric in metrics_to_plot:
            plot_intervention_comparison(intervention_data, metric, args.output_dir)
        
        # Generate statistics table
        print("   Generating statistics table...")
        stats_df = intervention_statistics_table(intervention_data)
        if not stats_df.empty:
            # Save to CSV
            csv_path = args.output_dir / f"{args.algorithm}_{args.stream_type}_intervention_statistics.csv"
            stats_df.to_csv(csv_path, index=False)
            print(f"   Statistics table saved to {csv_path}")
            
            # Print table
            print("\n   Intervention Statistics Summary:")
            print(stats_df.to_string(index=False))
            print()
    
    # ===== VOLATILITY ANALYSIS =====
    print("2. Volatility Analysis...")
    
    # For volatility analysis, compare baseline vs interventions
    volatility_results = []
    volatility_labels = []
    
    # Get baseline
    baseline_label = "Baseline"
    if baseline_label in intervention_data['interventions']:
        baseline_data_dict = intervention_data['interventions'][baseline_label]
        if baseline_data_dict is not None:
            baseline_data = baseline_data_dict['data']
            baseline_analysis = analyze_volatility_vs_performance(baseline_data, args.tau)
            volatility_results.append(baseline_analysis)
            volatility_labels.append(baseline_label)
    
    # Get a few key interventions for comparison
    key_interventions = [
        "Partial Reset (α=0.5)",
        "Decay (β=0.5)",
    ]
    
    for label in key_interventions:
        if label in intervention_data['interventions']:
            interv_data_dict = intervention_data['interventions'][label]
            if interv_data_dict is not None:
                interv_data = interv_data_dict['data']
                interv_analysis = analyze_volatility_vs_performance(interv_data, args.tau)
                volatility_results.append(interv_analysis)
                volatility_labels.append(label)
    
    if len(volatility_results) > 0:
        print(f"   Analyzing {len(volatility_results)} configurations")
        plot_volatility_comparison(volatility_results, volatility_labels, args.output_dir)
        print(f"   Volatility comparison plot saved to {args.output_dir / 'volatility_comparison.png'}")
    else:
        print("   No data available for volatility analysis")
    
    print("\n=== Analysis complete ===")
    print(f"Results saved to: {args.output_dir}")


if __name__ == "__main__":
    main()

