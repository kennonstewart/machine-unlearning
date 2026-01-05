"""CLI entry point for deletion dynamics parameter sweeps."""

from __future__ import annotations
import argparse
import time
from pathlib import Path
from mulearn.experiments.sweeps import (
    run_ons_delta_sweep,
    run_ogd_schedule_sweep,
    run_deletion_size_sweep,
    run_tau_sweep,
    create_summary_report,
)


def main():
    """Run all parameter sweeps."""
    parser = argparse.ArgumentParser(
        description="Run deletion dynamics parameter sweeps with optional interventions",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run all sweeps with all interventions by default (baseline + 6 intervention configs)
  python scripts/run_deletion_sweeps.py
  
  # Run only baseline (no interventions)
  python scripts/run_deletion_sweeps.py --no_all_interventions
  
  # Run delta sweep with specific intervention only
  python scripts/run_deletion_sweeps.py delta --intervention_type partial_reset --intervention_alpha 0.5
  
  # Run tau sweep with decay intervention only
  python scripts/run_deletion_sweeps.py tau --intervention_type decay --intervention_beta 0.8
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
        help="Type of intervention to apply: 'partial_reset' or 'decay'. If not specified, all interventions will run by default (unless --no_all_interventions is set)."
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
        "--no_all_interventions",
        action="store_true",
        help="Disable running all interventions by default. If set, only baseline (no intervention) will run unless --intervention_type is specified."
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
    parser.add_argument(
        "--results_dir",
        type=str,
        default="results/deletion_sweeps",
        help="Directory to save results (default: results/deletion_sweeps)"
    )

    args = parser.parse_args()

    # Determine if we should run all interventions
    run_all_interventions = not args.no_all_interventions
    
    # Validate intervention parameters
    if args.intervention_type == "partial_reset" and args.intervention_alpha is None:
        parser.error("--intervention_alpha is required when --intervention_type=partial_reset")
    if args.intervention_type == "decay" and args.intervention_beta is None:
        parser.error("--intervention_beta is required when --intervention_type=decay")
    if args.intervention_type is None and (args.intervention_alpha is not None or args.intervention_beta is not None):
        parser.error("--intervention_type must be specified when using intervention parameters")
    
    # If a specific intervention type is provided, we're not running all interventions
    if args.intervention_type is not None:
        run_all_interventions = False

    # Generate seeds list
    seeds = list(range(args.seed_start, args.seed_start + args.n_seeds))
    results_dir = Path(args.results_dir)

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
    elif run_all_interventions:
        print("Running all intervention configurations by default")
    else:
        print("Running baseline only (no interventions)")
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
            results_dir=results_dir,
            intervention_type=args.intervention_type,
            intervention_alpha=args.intervention_alpha,
            intervention_beta=args.intervention_beta,
            run_all_interventions=run_all_interventions,
            save_individual=args.save_individual,
        )
        print(f"  Completed in {time.time() - start_time:.1f}s")

    if "schedule" in sweeps_to_run:
        sweep_start = time.time()
        print("\n[2/4] Running OGD schedule sweep...")
        run_ogd_schedule_sweep(
            T=T, d=d, seeds=seeds,
            results_dir=results_dir,
            intervention_type=args.intervention_type,
            intervention_alpha=args.intervention_alpha,
            intervention_beta=args.intervention_beta,
            run_all_interventions=run_all_interventions,
            save_individual=args.save_individual,
        )
        print(f"  Completed in {time.time() - sweep_start:.1f}s")

    if "size" in sweeps_to_run:
        sweep_start = time.time()
        print("\n[3/4] Running deletion size sweep...")
        run_deletion_size_sweep(
            T=T, d=d, seeds=seeds,
            results_dir=results_dir,
            intervention_type=args.intervention_type,
            intervention_alpha=args.intervention_alpha,
            intervention_beta=args.intervention_beta,
            run_all_interventions=run_all_interventions,
            save_individual=args.save_individual,
        )
        print(f"  Completed in {time.time() - sweep_start:.1f}s")

    if "tau" in sweeps_to_run:
        sweep_start = time.time()
        print("\n[4/4] Running tau (timing) sweep...")
        run_tau_sweep(
            T=T, d=d, seeds=seeds,
            results_dir=results_dir,
            intervention_type=args.intervention_type,
            intervention_alpha=args.intervention_alpha,
            intervention_beta=args.intervention_beta,
            run_all_interventions=run_all_interventions,
            save_individual=args.save_individual,
        )
        print(f"  Completed in {time.time() - sweep_start:.1f}s")

    # Create summary
    create_summary_report(results_dir=results_dir, n_seeds=args.n_seeds, save_individual=args.save_individual)

    total_time = time.time() - start_time
    print("\n" + "=" * 60)
    print("All sweeps completed!")
    print(f"Total time: {total_time:.1f}s ({total_time/60:.1f} minutes)")
    print(f"Results saved to: {results_dir}")
    print(f"  Aggregated plots: {results_dir / 'plots' / 'aggregated'}")
    print(f"  Spectral visualizations: {results_dir / 'plots' / 'spectral'}")
    print(f"  Aggregated metrics: {results_dir / 'metrics' / 'aggregated'}")
    if args.save_individual:
        print(f"  Individual seed metrics: {results_dir / 'metrics' / 'individual'}")
    print("=" * 60)
    print("\nUsage: python scripts/run_deletion_sweeps.py [delta|schedule|size|tau|all] [--n_seeds N] [--save_individual] [--intervention_type TYPE] [--intervention_alpha ALPHA] [--intervention_beta BETA]")
    print("  Run specific sweeps: python scripts/run_deletion_sweeps.py delta schedule")
    print("  Run all (default):   python scripts/run_deletion_sweeps.py")
    print("  With 50 seeds:       python scripts/run_deletion_sweeps.py --n_seeds 50")
    print("  Save individual:     python scripts/run_deletion_sweeps.py --save_individual")
    print("  With interventions:  python scripts/run_deletion_sweeps.py delta --intervention_type partial_reset --intervention_alpha 0.5")


if __name__ == "__main__":
    main()

