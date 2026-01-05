# Machine Unlearning

A research codebase for studying machine unlearning dynamics in online convex optimization (OCO) algorithms. This repository implements deletion-aware versions of Online Gradient Descent (OGD) and Online Newton Step (ONS) algorithms, with comprehensive visualization tools and parameter sweep experiments.

## Overview

This project explores how online learning algorithms behave when data points are deleted from the training stream. The codebase implements:

- **Online Convex Optimization Algorithms**: OGD and ONS with deletion support
- **Interactive Visualizations**: Plotly-based dashboards for exploring unlearning dynamics
- **Parameter Sweeps**: Systematic experiments varying algorithm parameters and deletion characteristics
- **Metrics**: Regret analysis, tracking error, and parameter trajectory comparisons

## Installation

Install the package in development mode:

```bash
pip install -e .
```

Or install with development dependencies:

```bash
pip install -e ".[dev]"
```

This installs the `mulearn` package and all required dependencies (numpy, matplotlib, plotly).

## Project Structure

```
machine-unlearning/
├── src/
│   └── mulearn/              # Main package
│       ├── data/             # Data stream generation
│       ├── algorithms/       # OCO algorithms (OGD, ONS, FTRL)
│       ├── losses/           # Loss functions
│       ├── projections/      # Projection operators
│       ├── metrics/          # Evaluation metrics
│       ├── comparators/      # Comparator solutions
│       ├── visualization/    # Interactive visualizations
│       └── experiments/      # Experiment orchestration
├── scripts/
│   └── run_deletion_sweeps.py  # CLI for parameter sweeps
├── tests/                    # Test suite
├── docs/                     # Documentation
│   ├── unlearning-paper.md
│   ├── interactive-metrics.md
│   ├── hysteresis-decomposition.md
│   └── ons-experiment-instructions.md
├── deletions.py              # DEPRECATED: Use mulearn package
├── deletion_sweeps.py        # DEPRECATED: Use scripts/run_deletion_sweeps.py
├── visualizations.py         # DEPRECATED: Use mulearn.visualization
├── visualization_examples.py  # Example visualization scripts
├── test_visualizations.py    # Visualization tests
├── oco.py                    # Basic OCO playground
├── ons.py                    # ONS-specific implementations
└── results/
    └── deletion_sweeps/       # Experiment results
        ├── plots/             # Generated plots (PNG/HTML)
        ├── metrics/           # Saved metrics (NPZ)
        └── experiment_summary.json
```

## Core Functionality

### Data Generation

Generate linear regression streams with optional drift:

```python
from mulearn import stream_linear

# Stationary stream
X, y, w_stars = stream_linear(T=400, d=2, drift=False, seed=0)

# Drift stream (w* changes over time)
X, y, w_stars = stream_linear(T=400, d=2, drift=True, seed=0)
```

### Running Algorithms

#### Online Gradient Descent (OGD)

```python
from mulearn import run_ogd

# Without deletions
ws, L = run_ogd(X, y, eta0=0.6, R=5.0, schedule="sqrt")

# With deletions at time tau
deletion_set = set(range(190, 200))
ws, L = run_ogd(X, y, eta0=0.6, R=5.0, schedule="sqrt", 
                tau=200, deletion_set=deletion_set)
```

#### Online Newton Step (ONS)

```python
from mulearn import run_ons

# Without deletions
ws, L = run_ons(X, y, delta=1.0, eta=1.0, R=5.0)

# With deletions at time tau
ws, L = run_ons(X, y, delta=1.0, eta=1.0, R=5.0,
                tau=200, deletion_set=deletion_set)

# With interventions (partial reset or decay)
ws, L, As_trajectory = run_ons(
    X, y, delta=1.0, eta=1.0, R=5.0,
    tau=200, deletion_set=deletion_set,
    intervention_type="partial_reset",
    intervention_alpha=0.5
)
```

### Computing Metrics

```python
from mulearn import (
    hindsight_ridge_solution_with_deletions,
    cumulative_regret_static,
    tracking_error
)

# Compute optimal solution excluding deleted points
w_star_del = hindsight_ridge_solution_with_deletions(X, y, deletion_set, lam=1e-6)

# Compute cumulative regret
R = cumulative_regret_static(L, X, y, w_star_del)

# Compute tracking error
error = tracking_error(ws, w_stars)
```

## Interactive Visualizations

This repository includes comprehensive Plotly-based visualizations for exploring machine unlearning dynamics.

### Quick Start

```python
from mulearn import (
    stream_linear, run_ons, hindsight_ridge_solution_with_deletions,
    cumulative_regret_static, create_unlearning_dashboard
)

# Generate data and run experiments
T, d = 400, 2
tau = 200
deletion_set = set(range(190, 200))
X, y, _ = stream_linear(T, d=d, drift=False, seed=0)

ws_no_unlearn, L_no_unlearn = run_ons(X, y, delta=1.0, eta=1.0, R=5.0)
ws_unlearn, L_unlearn = run_ons(X, y, delta=1.0, eta=1.0, R=5.0, tau=tau, deletion_set=deletion_set)

# Compute metrics
w_star_del = hindsight_ridge_solution_with_deletions(X, y, deletion_set, lam=1e-6)
R_no_unlearn = cumulative_regret_static(L_no_unlearn, X, y, w_star_del)
R_unlearn = cumulative_regret_static(L_unlearn, X, y, w_star_del)

# Create visualization
fig = create_unlearning_dashboard(
    ws_no_unlearn, ws_unlearn,
    L_no_unlearn, L_unlearn,
    R_no_unlearn, R_unlearn,
    X, y, tau, deletion_set
)
fig.show()
```

### Available Visualizations

#### 1. Unlearning Dashboard (`create_unlearning_dashboard`)

4-panel synchronized view showing:
- Parameter trajectory in 2D space
- Cumulative regret over time
- Instantaneous loss over time
- Parameter distance between unlearned and no-unlearning trajectories

#### 2. Learning/Unlearning Trajectory (`visualize_learning_unlearning_trajectory`)

Interactive parameter trajectory overlaid on loss landscape:
- Contour plot of loss surface (excluding deleted points)
- Trajectories for both unlearned and no-unlearning cases
- Deletion time marker

#### 3. Curvature Evolution (`visualize_curvature_evolution`)

Animated visualization of Hessian approximation evolution:
- Confidence ellipses in parameter space
- Eigenvalue evolution over time
- Time slider for animation

#### 4. 3D Space-Time Trajectory (`visualize_3d_trajectory`)

3D visualization of parameter evolution:
- Parameters (w[0], w[1]) vs time
- Color-coded before/after deletion segments
- Deletion event marker

### Examples

See `visualization_examples.py` for complete examples:
- Stationary stream visualizations
- Drift stream visualizations
- OGD vs ONS comparisons

Run examples:
```bash
python visualization_examples.py
```

### Testing

Test all visualizations:
```bash
python test_visualizations.py
```

### Visualization Notes

- All visualizations assume d=2 parameter space (current experiments)
- Visualizations are designed for Jupyter notebook use (`.show()` method)
- Can save static versions using `fig.write_image()` if needed
- For accurate Hessian tracking, use `intervention_type` parameter in `run_ons()` to get `As_trajectory`

## Deletion Dynamics Parameter Sweeps

The `deletion_sweeps.py` script systematically varies key parameters to understand how deletion dynamics depend on algorithm settings and deletion characteristics.

### Running the Sweeps

#### Run all sweeps (takes ~5-10 minutes):
```bash
python scripts/run_deletion_sweeps.py
```

#### Run specific sweeps:
```bash
# Just ONS delta sweep
python scripts/run_deletion_sweeps.py delta

# OGD schedule and deletion size sweeps
python scripts/run_deletion_sweeps.py schedule size

# Multiple sweeps
python scripts/run_deletion_sweeps.py delta schedule tau

# With interventions
python scripts/run_deletion_sweeps.py delta --intervention_type partial_reset --intervention_alpha 0.5
```

### Experiment Types

1. **ONS Delta Sweep** (`delta`)
   - Varies ONS curvature parameter: delta ∈ {0.1, 1.0, 10.0}
   - Tests: stationary and drift streams

2. **OGD Schedule Sweep** (`schedule`)
   - Varies OGD learning rate schedule: {"sqrt", "constant"}
   - Tests: stationary and drift streams

3. **Deletion Size Sweep** (`size`)
   - Varies number of points deleted: {5, 10, 20}
   - Tests: OGD and ONS on stationary and drift streams

4. **Deletion Timing Sweep** (`tau`)
   - Varies deletion time: tau ∈ {100, 200, 300}
   - Tests: OGD and ONS on stationary and drift streams

### Results Directory Structure

Results are saved in `results/deletion_sweeps/`:
- `plots/` - All generated plots (PNG format)
- `metrics/` - Saved metrics and data (NPZ format)
- `experiment_summary.json` - Summary of experiment parameters

### File Naming Convention

Files are named using the pattern:
```
{Algorithm}_{StreamType}_{ParamString}_{Metric}.{ext}
```

Examples:
- `ONS_stationary_delta0.1_tau200_del10_deletion_regret.png`
- `OGD_drift_schedulesqrt_tau200_del10_metrics.npz`

### Default Parameters

- T = 400 (time steps)
- d = 2 (dimensions)
- Default deletion: size=10, tau=200
- OGD defaults: eta0=0.6, R=5.0, schedule="sqrt"
- ONS defaults: delta=1.0, eta=1.0, R=5.0

## Documentation

Additional documentation is available in the `docs/` directory:

- `unlearning-paper.md` - Paper notes and theoretical background
- `interactive-metrics.md` - Detailed metrics documentation
- `hysteresis-decomposition.md` - Hysteresis analysis
- `ons-experiment-instructions.md` - ONS-specific experiment guidelines

## Usage Examples

### Basic Experiment

```python
from mulearn import stream_linear, run_ons, hindsight_ridge_solution_with_deletions, cumulative_regret_static

# Setup
T, d = 400, 2
tau = 200
deletion_set = set(range(190, 200))

# Generate data
X, y, w_stars = stream_linear(T, d=d, drift=False, seed=0)

# Run algorithm with deletions
ws_unlearn, L_unlearn = run_ons(
    X, y, 
    delta=1.0, eta=1.0, R=5.0,
    tau=tau, deletion_set=deletion_set
)

# Compute regret
w_star_del = hindsight_ridge_solution_with_deletions(X, y, deletion_set, lam=1e-6)
R_unlearn = cumulative_regret_static(L_unlearn, X, y, w_star_del)

print(f"Final cumulative regret: {R_unlearn[-1]:.4f}")
```

### Comparing Algorithms

```python
from mulearn import run_ogd, run_ons

# Run both algorithms
ws_ogd, L_ogd = run_ogd(X, y, eta0=0.6, R=5.0, schedule="sqrt",
                        tau=tau, deletion_set=deletion_set)
ws_ons, L_ons = run_ons(X, y, delta=1.0, eta=1.0, R=5.0,
                        tau=tau, deletion_set=deletion_set)

# Compare final regrets
R_ogd = cumulative_regret_static(L_ogd, X, y, w_star_del)
R_ons = cumulative_regret_static(L_ons, X, y, w_star_del)

print(f"OGD final regret: {R_ogd[-1]:.4f}")
print(f"ONS final regret: {R_ons[-1]:.4f}")
```

## Development

### Running Tests

```bash
# Run all tests
pytest tests/

# Run specific test file
pytest tests/test_algorithms.py

# With coverage
pytest tests/ --cov=mulearn
```

### Code Quality

```bash
# Format code
make format

# Lint code
make lint

# Run tests
make test
```

### Package Structure

The `mulearn` package is organized into logical modules:

- **`mulearn.data`**: Data stream generation
- **`mulearn.algorithms`**: Online learning algorithms (OGD, ONS, FTRL)
- **`mulearn.losses`**: Loss functions
- **`mulearn.projections`**: Projection operators
- **`mulearn.metrics`**: Evaluation metrics (regret, tracking, recovery)
- **`mulearn.comparators`**: Comparator solutions for regret analysis
- **`mulearn.visualization`**: Interactive Plotly visualizations
- **`mulearn.experiments`**: Experiment orchestration and parameter sweeps

### Migration from Old Code

The old `deletions.py` and `deletion_sweeps.py` modules are deprecated but still functional. They now re-export from the new `mulearn` package with deprecation warnings.

**Old imports (deprecated):**
```python
from deletions import run_ogd, run_ons
from deletion_sweeps import run_ons_delta_sweep
```

**New imports (recommended):**
```python
from mulearn import run_ogd, run_ons
from mulearn.experiments import run_ons_delta_sweep
```

## License

[Add license information if applicable]

## Citation

[Add citation information if applicable]

