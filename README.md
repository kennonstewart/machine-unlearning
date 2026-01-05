# Machine Unlearning

A research codebase for studying machine unlearning dynamics in online convex optimization (OCO) algorithms. This repository implements deletion-aware versions of Online Gradient Descent (OGD) and Online Newton Step (ONS) algorithms, with comprehensive visualization tools and parameter sweep experiments.

## Overview

This project explores how online learning algorithms behave when data points are deleted from the training stream. The codebase implements:

- **Online Convex Optimization Algorithms**: OGD and ONS with deletion support
- **Interactive Visualizations**: Plotly-based dashboards for exploring unlearning dynamics
- **Parameter Sweeps**: Systematic experiments varying algorithm parameters and deletion characteristics
- **Metrics**: Regret analysis, tracking error, and parameter trajectory comparisons

## Installation

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Or install individually:
```bash
pip install numpy matplotlib plotly
```

## Project Structure

```
machine-unlearning/
├── deletions.py              # Core deletion-aware OCO algorithms
├── deletion_sweeps.py         # Parameter sweep experiments
├── visualizations.py          # Interactive Plotly visualizations
├── visualization_examples.py  # Example visualization scripts
├── test_visualizations.py     # Visualization tests
├── oco.py                     # Basic OCO playground (OGD, FTRL, ONS)
├── ons.py                     # ONS-specific implementations
├── docs/                      # Documentation
│   ├── unlearning-paper.md
│   ├── interactive-metrics.md
│   ├── hysteresis-decomposition.md
│   └── ons-experiment-instructions.md
└── results/
    └── deletion_sweeps/       # Experiment results
        ├── plots/             # Generated plots (PNG)
        ├── metrics/           # Saved metrics (NPZ)
        └── experiment_summary.json
```

## Core Functionality

### Data Generation

Generate linear regression streams with optional drift:

```python
from deletions import stream_linear

# Stationary stream
X, y, w_stars = stream_linear(T=400, d=2, drift=False, seed=0)

# Drift stream (w* changes over time)
X, y, w_stars = stream_linear(T=400, d=2, drift=True, seed=0)
```

### Running Algorithms

#### Online Gradient Descent (OGD)

```python
from deletions import run_ogd

# Without deletions
ws, L = run_ogd(X, y, eta0=0.6, R=5.0, schedule="sqrt")

# With deletions at time tau
deletion_set = set(range(190, 200))
ws, L = run_ogd(X, y, eta0=0.6, R=5.0, schedule="sqrt", 
                tau=200, deletion_set=deletion_set)
```

#### Online Newton Step (ONS)

```python
from deletions import run_ons

# Without deletions
ws, L = run_ons(X, y, delta=1.0, eta=1.0, R=5.0)

# With deletions at time tau
ws, L = run_ons(X, y, delta=1.0, eta=1.0, R=5.0,
                tau=200, deletion_set=deletion_set)
```

### Computing Metrics

```python
from deletions import (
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
from deletions import stream_linear, run_ons, hindsight_ridge_solution_with_deletions, cumulative_regret_static
from visualizations import create_unlearning_dashboard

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
- For accurate Hessian tracking, use `run_ons(..., return_A_history=True)` and pass `A_history` to `visualize_curvature_evolution()`

## Deletion Dynamics Parameter Sweeps

The `deletion_sweeps.py` script systematically varies key parameters to understand how deletion dynamics depend on algorithm settings and deletion characteristics.

### Running the Sweeps

#### Run all sweeps (takes ~5-10 minutes):
```bash
python deletion_sweeps.py
```

#### Run specific sweeps:
```bash
# Just ONS delta sweep
python deletion_sweeps.py delta

# OGD schedule and deletion size sweeps
python deletion_sweeps.py schedule size

# Multiple sweeps
python deletion_sweeps.py delta schedule tau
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
from deletions import stream_linear, run_ons, hindsight_ridge_solution_with_deletions, cumulative_regret_static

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
from deletions import run_ogd, run_ons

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

## License

[Add license information if applicable]

## Citation

[Add citation information if applicable]

