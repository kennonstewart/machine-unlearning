## Suggested Visualizations (leveraging existing code)

### 1. **Interactive Parameter Trajectory with Loss Landscape**
**What to show:**
- Background: contour plot of loss surface at different time slices
- Foreground: animated trajectory of `w_t` over time
- Highlight: sudden jump at deletion time `tau`

**Implementation suggestion:**
```python
import plotly.graph_objects as go
from plotly.subplots import make_subplots

def visualize_learning_unlearning_trajectory(
    ws_no_unlearn:  np.ndarray,
    ws_unlearn: np.ndarray, 
    X:  np.ndarray,
    y: np.ndarray,
    tau: int,
    deletion_set: set[int]
):
    """
    Interactive visualization comparing learning trajectories with/without unlearning.
    Uses plotly for interactivity - you already have matplotlib, this adds animation. 
    """
    # Build loss surface on a grid
    grid_res = 50
    w0_range = np.linspace(ws_unlearn[: , 0].min() - 1, ws_unlearn[:, 0].max() + 1, grid_res)
    w1_range = np. linspace(ws_unlearn[: , 1].min() - 1, ws_unlearn[:, 1].max() + 1, grid_res)
    W0, W1 = np.meshgrid(w0_range, w1_range)
    
    # Compute cumulative loss at each grid point
    Z = np.zeros_like(W0)
    for i in range(grid_res):
        for j in range(grid_res):
            w_test = np.array([W0[i, j], W1[i, j]])
            # Loss excluding deleted points
            for t in range(len(X)):
                if t not in deletion_set:
                    loss, _ = squared_loss_and_grad(w_test, X[t], y[t])
                    Z[i, j] += loss
    
    # Create figure with animation frames
    fig = go.Figure()
    
    # Add contour of loss landscape
    fig.add_trace(go.Contour(
        x=w0_range, y=w1_range, z=Z,
        colorscale='Viridis', opacity=0.6,
        name='Loss Surface (excluding deletions)'
    ))
    
    # Add trajectories
    fig.add_trace(go. Scatter(
        x=ws_no_unlearn[:tau, 0], y=ws_no_unlearn[:tau, 1],
        mode='lines+markers', name='Before deletion (both)',
        line=dict(color='blue', width=2)
    ))
    
    fig.add_trace(go. Scatter(
        x=ws_no_unlearn[tau:, 0], y=ws_no_unlearn[tau:, 1],
        mode='lines+markers', name='After deletion (no unlearning)',
        line=dict(color='red', width=2, dash='dash')
    ))
    
    fig.add_trace(go.Scatter(
        x=ws_unlearn[tau:, 0], y=ws_unlearn[tau:, 1],
        mode='lines+markers', name='After deletion (with unlearning)',
        line=dict(color='green', width=2)
    ))
    
    # Mark deletion point
    fig.add_trace(go.Scatter(
        x=[ws_no_unlearn[tau, 0]], y=[ws_no_unlearn[tau, 1]],
        mode='markers', name=f'Deletion at tau={tau}',
        marker=dict(size=15, color='orange', symbol='star')
    ))
    
    fig.update_layout(
        title='Learning and Unlearning Trajectory in Parameter Space',
        xaxis_title='w[0]', yaxis_title='w[1]',
        hovermode='closest'
    )
    
    return fig
```

### 2. **Hessian/Curvature Ellipsoid Animation**
**What to show:**
- Evolving confidence ellipsoid from `A_t` (for ONS)
- How unlearning shifts the ellipsoid
- Comparison of OGD (isotropic) vs ONS (anisotropic) geometry

**Implementation suggestion:**
```python
def visualize_curvature_evolution(
    ws: np.ndarray,
    X: np.ndarray, 
    y: np.ndarray,
    tau: int,
    delta:  float = 1. 0,
    n_frames: int = 50
):
    """
    Show how the Hessian approximation A_t evolves and creates 
    anisotropic geometry.  Visualize as ellipses.
    """
    T = len(X)
    frames_to_plot = np.linspace(0, T-1, n_frames, dtype=int)
    
    fig = make_subplots(rows=1, cols=2, 
                        subplot_titles=('Parameter Space', 'Eigenvalue Evolution'))
    
    # Track eigenvalues over time
    eigenvalues_over_time = []
    
    for frame_idx, t in enumerate(frames_to_plot):
        # Reconstruct A_t
        A = delta * np.eye(2)
        for s in range(t):
            _, grad = squared_loss_and_grad(ws[s], X[s], y[s])
            A += np.outer(grad, grad)
        
        # Eigendecomposition for ellipse
        eigvals, eigvecs = np. linalg.eigh(A)
        eigenvalues_over_time.append(eigvals)
        
        # Draw confidence ellipse (A-norm ball)
        angle = np.linspace(0, 2*np.pi, 100)
        # Ellipse in standard form: (A^{-1})^{1/2} * circle
        circle = np.array([np.cos(angle), np.sin(angle)])
        ellipse = eigvecs @ np.diag(1/np.sqrt(eigvals)) @ circle
        ellipse += ws[t: t+1]. T  # Center at w_t
        
        visible = (frame_idx == 0)
        
        # Add ellipse to plot
        fig. add_trace(go.Scatter(
            x=ellipse[0], y=ellipse[1],
            mode='lines', 
            name=f't={t}',
            visible=visible,
            line=dict(color='red' if t >= tau else 'blue')
        ), row=1, col=1)
        
        # Add current parameter point
        fig.add_trace(go.Scatter(
            x=[ws[t, 0]], y=[ws[t, 1]],
            mode='markers',
            marker=dict(size=10, color='orange'),
            visible=visible,
            showlegend=False
        ), row=1, col=1)
    
    # Add eigenvalue evolution plot
    eigenvalues_over_time = np.array(eigenvalues_over_time)
    fig.add_trace(go.Scatter(
        x=frames_to_plot, y=eigenvalues_over_time[: , 0],
        mode='lines', name='λ₁ (smaller)',
        line=dict(color='purple')
    ), row=1, col=2)
    
    fig.add_trace(go.Scatter(
        x=frames_to_plot, y=eigenvalues_over_time[:, 1],
        mode='lines', name='λ₂ (larger)',
        line=dict(color='magenta')
    ), row=1, col=2)
    
    # Add slider for animation
    steps = []
    for i in range(n_frames):
        step = dict(
            method="update",
            args=[{"visible":  [False] * len(fig.data)}],
            label=f't={frames_to_plot[i]}'
        )
        step["args"][0]["visible"][2*i] = True  # Ellipse
        step["args"][0]["visible"][2*i + 1] = True  # Point
        step["args"][0]["visible"][-2] = True  # Eigenvalue traces
        step["args"][0]["visible"][-1] = True
        steps.append(step)
    
    sliders = [dict(active=0, steps=steps, y=0, x=0.1, len=0.8)]
    
    fig.update_layout(
        sliders=sliders,
        title='Curvature Evolution (ONS Hessian Approximation)',
        xaxis_title='w[0]', yaxis_title='w[1]'
    )
    
    return fig
```

### 3. **Side-by-Side Metric Dashboard** (using your existing infrastructure)
**What to show:**
- Multi-panel view with synchronized time slider
- Panels:  trajectory, cumulative regret, instantaneous loss, parameter shock

**Implementation suggestion:**
```python
def create_unlearning_dashboard(
    ws_no_unlearn, ws_unlearn,
    L_no_unlearn, L_unlearn,
    R_no_unlearn, R_unlearn,
    X, y, tau, deletion_set
):
    """
    4-panel dashboard showing all metrics synchronized with time slider. 
    """
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=(
            'Parameter Trajectory',
            'Cumulative Regret', 
            'Instantaneous Loss',
            'Parameter Distance from No-Unlearning'
        ),
        specs=[[{'type': 'scatter'}, {'type': 'scatter'}],
               [{'type': 'scatter'}, {'type': 'scatter'}]]
    )
    
    T = len(L_no_unlearn)
    
    # Panel 1: Trajectory
    fig.add_trace(go. Scatter(x=ws_no_unlearn[: , 0], y=ws_no_unlearn[:, 1],
                             mode='lines', name='No unlearning',
                             line=dict(color='red')), row=1, col=1)
    fig.add_trace(go.Scatter(x=ws_unlearn[:, 0], y=ws_unlearn[:, 1],
                             mode='lines', name='With unlearning',
                             line=dict(color='green')), row=1, col=1)
    
    # Panel 2: Cumulative regret
    fig.add_trace(go.Scatter(x=np.arange(T), y=R_no_unlearn,
                             name='No unlearning', line=dict(color='red')),
                  row=1, col=2)
    fig.add_trace(go. Scatter(x=np.arange(T), y=R_unlearn,
                             name='With unlearning', line=dict(color='green')),
                  row=1, col=2)
    fig.add_vline(x=tau, line=dict(color='orange', dash='dash'), row=1, col=2)
    
    # Panel 3: Instantaneous loss
    fig.add_trace(go.Scatter(x=np.arange(T), y=L_no_unlearn,
                             name='No unlearning', line=dict(color='red')),
                  row=2, col=1)
    fig.add_trace(go. Scatter(x=np.arange(T), y=L_unlearn,
                             name='With unlearning', line=dict(color='green')),
                  row=2, col=1)
    fig.add_vline(x=tau, line=dict(color='orange', dash='dash'), row=2, col=1)
    
    # Panel 4: Parameter divergence
    param_distance = np.linalg.norm(ws_unlearn - ws_no_unlearn, axis=1)
    fig.add_trace(go.Scatter(x=np.arange(T), y=param_distance,
                             name='||w_unlearn - w_no_unlearn||',
                             line=dict(color='purple')),
                  row=2, col=2)
    fig.add_vline(x=tau, line=dict(color='orange', dash='dash'), row=2, col=2)
    
    fig.update_layout(height=800, title_text="Unlearning Analysis Dashboard")
    
    return fig
```

### 4. **3D Loss Surface Over Time** (advanced)
**What to show:**
- Animated 3D surface showing how loss landscape changes as data arrives
- Parameter trajectory as a 3D curve over (w[0], w[1], time)

```python
def visualize_3d_trajectory(ws, X, y, tau):
    """
    3D visualization:  w[0] × w[1] × time
    Shows how parameters evolve in augmented space.
    """
    T = len(ws)
    
    fig = go.Figure()
    
    # Before deletion
    fig.add_trace(go.Scatter3d(
        x=ws[:tau, 0], y=ws[: tau, 1], z=np.arange(tau),
        mode='lines+markers',
        name='Before deletion',
        line=dict(color='blue', width=4),
        marker=dict(size=3)
    ))
    
    # After deletion
    fig.add_trace(go.Scatter3d(
        x=ws[tau:, 0], y=ws[tau:, 1], z=np.arange(tau, T),
        mode='lines+markers',
        name='After deletion',
        line=dict(color='red', width=4),
        marker=dict(size=3)
    ))
    
    # Deletion event marker
    fig.add_trace(go.Scatter3d(
        x=[ws[tau, 0]], y=[ws[tau, 1]], z=[tau],
        mode='markers',
        name='Deletion event',
        marker=dict(size=10, color='orange', symbol='diamond')
    ))
    
    fig.update_layout(
        scene=dict(
            xaxis_title='w[0]',
            yaxis_title='w[1]',
            zaxis_title='Time t'
        ),
        title='Parameter Evolution in Space-Time'
    )
    
    return fig
```

## Recommended Implementation Plan

1. **Start simple** (uses existing matplotlib):
   - Enhance your `plot_trajectory` to overlay deleted points' influence regions
   - Add arrows showing gradient directions at key timesteps

2. **Add interactivity** (add plotly - minimal dependency):
   ```python
   # Add to your notebook
   # ! pip install plotly
   ```
   - Implement dashboard (#3 above) first - immediate value
   - Add trajectory visualization (#1) next

3. **Advanced geometry** (if going deeper):
   - Hessian ellipsoid animation (#2) - shows ONS vs OGD difference beautifully
   - 3D space-time view (#4) - good for presentations

## Code Integration Example

```python
# Add this cell after your deletion experiments
# %% 
# ----------------------------
# Interactive Visualization
# ----------------------------
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Reuse your existing variables from the deletion experiment
fig_dashboard = create_unlearning_dashboard(
    ws_ons_no_unlearn, ws_ons_unlearn,
    L_ons_no_unlearn, L_ons_unlearn,
    R_ons_no_unlearn_del, R_ons_unlearn_del,
    Xs_del, ys_del, tau, deletion_set
)
fig_dashboard.show()

fig_3d = visualize_3d_trajectory(ws_ons_unlearn, Xs_del, ys_del, tau)
fig_3d.show()
```

## Why This Works Well

✅ **Leverages existing code**: All functions reuse your `ws`, `X`, `y`, `tau`, `deletion_set`  
✅ **Minimal new dependencies**: Just `plotly` for interactivity  
✅ **Jupyter-native**: Works directly in your notebook  
✅ **Scientifically valuable**: Visualizes key theoretical concepts (curvature, geometry)  
✅ **Presentation-ready**: Interactive plots work great for talks/demos  
