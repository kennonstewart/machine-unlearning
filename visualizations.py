"""
Interactive Plotly visualizations for machine unlearning experiments.

This module provides four main visualization functions:
1. Interactive parameter trajectory with loss landscape
2. Hessian/curvature ellipsoid animation
3. Side-by-side metric dashboard
4. 3D loss surface over time
"""

from __future__ import annotations
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Import from deletions.py
from deletions import squared_loss_and_grad


def visualize_learning_unlearning_trajectory(
    ws_no_unlearn: np.ndarray,
    ws_unlearn: np.ndarray,
    X: np.ndarray,
    y: np.ndarray,
    tau: int,
    deletion_set: set[int],
    grid_res: int = 50,
) -> go.Figure:
    """
    Interactive visualization comparing learning trajectories with/without unlearning.
    
    Shows loss surface contour plot with parameter trajectories overlaid.
    Uses plotly for interactivity.
    
    Args:
        ws_no_unlearn: Parameter trajectory without unlearning (T, d)
        ws_unlearn: Parameter trajectory with unlearning (T, d)
        X: Feature matrix (T, d)
        y: Target vector (T,)
        tau: Deletion time
        deletion_set: Set of indices to delete
        grid_res: Resolution for loss surface grid
        
    Returns:
        Plotly figure object
    """
    if ws_no_unlearn.shape[1] != 2:
        raise ValueError("Trajectory visualization only supported for d=2.")
    
    T = len(X)
    
    # Build loss surface on a grid
    w0_range = np.linspace(ws_unlearn[:, 0].min() - 1, ws_unlearn[:, 0].max() + 1, grid_res)
    w1_range = np.linspace(ws_unlearn[:, 1].min() - 1, ws_unlearn[:, 1].max() + 1, grid_res)
    W0, W1 = np.meshgrid(w0_range, w1_range)
    
    # Compute cumulative loss at each grid point (excluding deleted points)
    Z = np.zeros_like(W0)
    for i in range(grid_res):
        for j in range(grid_res):
            w_test = np.array([W0[i, j], W1[i, j]])
            # Loss excluding deleted points
            for t in range(T):
                if t not in deletion_set:
                    loss, _ = squared_loss_and_grad(w_test, X[t], y[t])
                    Z[i, j] += loss
    
    # Create figure
    fig = go.Figure()
    
    # Add contour of loss landscape
    fig.add_trace(go.Contour(
        x=w0_range, y=w1_range, z=Z,
        colorscale='Viridis', opacity=0.6,
        name='Loss Surface (excluding deletions)'
    ))
    
    # Add trajectories
    fig.add_trace(go.Scatter(
        x=ws_no_unlearn[:tau, 0], y=ws_no_unlearn[:tau, 1],
        mode='lines+markers', name='Before deletion (both)',
        line=dict(color='blue', width=2)
    ))
    
    fig.add_trace(go.Scatter(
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
        hovermode='closest',
        width=800, height=600
    )
    
    return fig


def visualize_curvature_evolution(
    ws: np.ndarray,
    X: np.ndarray,
    y: np.ndarray,
    tau: int,
    delta: float = 1.0,
    n_frames: int = 50,
    A_history: list[np.ndarray] | None = None,
) -> go.Figure:
    """
    Show how the Hessian approximation A_t evolves and creates anisotropic geometry.
    Visualize as ellipses.
    
    Args:
        ws: Parameter trajectory (T, d)
        X: Feature matrix (T, d)
        y: Target vector (T,)
        tau: Deletion time
        delta: ONS delta parameter (curvature strength)
        n_frames: Number of frames for animation
        A_history: Optional list of A_t matrices. If provided, uses these instead of reconstructing.
        
    Returns:
        Plotly figure object with animation slider
    """
    if ws.shape[1] != 2:
        raise ValueError("Curvature visualization only supported for d=2.")
    
    T = len(X)
    frames_to_plot = np.linspace(0, T-1, n_frames, dtype=int)
    
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=('Parameter Space', 'Eigenvalue Evolution'),
        specs=[[{'type': 'scatter'}, {'type': 'scatter'}]]
    )
    
    # Track eigenvalues over time
    eigenvalues_over_time = []
    ellipse_traces = []
    point_traces = []
    
    for frame_idx, t in enumerate(frames_to_plot):
        # Use A_history if provided, otherwise reconstruct A_t
        if A_history is not None and t < len(A_history):
            A = A_history[t]
        else:
            # Reconstruct A_t
            A = delta * np.eye(2)
            for s in range(t):
                _, grad = squared_loss_and_grad(ws[s], X[s], y[s])
                A += np.outer(grad, grad)
        
        # Eigendecomposition for ellipse
        eigvals, eigvecs = np.linalg.eigh(A)
        eigenvalues_over_time.append(eigvals)
        
        # Draw confidence ellipse (A-norm ball)
        angle = np.linspace(0, 2*np.pi, 100)
        # Ellipse in standard form: (A^{-1})^{1/2} * circle
        circle = np.array([np.cos(angle), np.sin(angle)])
        ellipse = eigvecs @ np.diag(1/np.sqrt(eigvals)) @ circle
        ellipse += ws[t:t+1].T  # Center at w_t
        
        visible = (frame_idx == 0)
        
        # Add ellipse to plot
        fig.add_trace(go.Scatter(
            x=ellipse[0], y=ellipse[1],
            mode='lines',
            name=f't={t}',
            visible=visible,
            line=dict(color='red' if t >= tau else 'blue', width=2),
            showlegend=False
        ), row=1, col=1)
        ellipse_traces.append(len(fig.data) - 1)
        
        # Add current parameter point
        fig.add_trace(go.Scatter(
            x=[ws[t, 0]], y=[ws[t, 1]],
            mode='markers',
            marker=dict(size=10, color='orange'),
            visible=visible,
            showlegend=False
        ), row=1, col=1)
        point_traces.append(len(fig.data) - 1)
    
    # Add eigenvalue evolution plot
    eigenvalues_over_time = np.array(eigenvalues_over_time)
    fig.add_trace(go.Scatter(
        x=frames_to_plot, y=eigenvalues_over_time[:, 0],
        mode='lines', name='λ₁ (smaller)',
        line=dict(color='purple', width=2)
    ), row=1, col=2)
    
    fig.add_trace(go.Scatter(
        x=frames_to_plot, y=eigenvalues_over_time[:, 1],
        mode='lines', name='λ₂ (larger)',
        line=dict(color='magenta', width=2)
    ), row=1, col=2)
    
    # Add slider for animation
    steps = []
    for i in range(n_frames):
        visible_list = [False] * len(fig.data)
        # Show ellipse and point for this frame
        visible_list[ellipse_traces[i]] = True
        visible_list[point_traces[i]] = True
        # Always show eigenvalue traces
        visible_list[-2] = True
        visible_list[-1] = True
        
        step = dict(
            method="update",
            args=[{"visible": visible_list}],
            label=f't={frames_to_plot[i]}'
        )
        steps.append(step)
    
    sliders = [dict(
        active=0,
        steps=steps,
        y=0,
        x=0.1,
        len=0.8,
        currentvalue={"prefix": "Time: "}
    )]
    
    fig.update_layout(
        sliders=sliders,
        title='Curvature Evolution (ONS Hessian Approximation)',
        xaxis_title='w[0]', yaxis_title='w[1]',
        xaxis2_title='Time t', yaxis2_title='Eigenvalue',
        height=500, width=1200
    )
    
    return fig


def create_unlearning_dashboard(
    ws_no_unlearn: np.ndarray,
    ws_unlearn: np.ndarray,
    L_no_unlearn: np.ndarray,
    L_unlearn: np.ndarray,
    R_no_unlearn: np.ndarray,
    R_unlearn: np.ndarray,
    X: np.ndarray,
    y: np.ndarray,
    tau: int,
    deletion_set: set[int],
) -> go.Figure:
    """
    4-panel dashboard showing all metrics synchronized with time slider.
    
    Panels:
    1. Parameter Trajectory
    2. Cumulative Regret
    3. Instantaneous Loss
    4. Parameter Distance from No-Unlearning
    
    Args:
        ws_no_unlearn: Parameter trajectory without unlearning (T, d)
        ws_unlearn: Parameter trajectory with unlearning (T, d)
        L_no_unlearn: Losses without unlearning (T,)
        L_unlearn: Losses with unlearning (T,)
        R_no_unlearn: Cumulative regret without unlearning (T,)
        R_unlearn: Cumulative regret with unlearning (T,)
        X: Feature matrix (T, d)
        y: Target vector (T,)
        tau: Deletion time
        deletion_set: Set of indices to delete
        
    Returns:
        Plotly figure object
    """
    if ws_no_unlearn.shape[1] != 2:
        raise ValueError("Dashboard visualization only supported for d=2.")
    
    T = len(L_no_unlearn)
    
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
    
    # Panel 1: Trajectory
    fig.add_trace(go.Scatter(
        x=ws_no_unlearn[:, 0], y=ws_no_unlearn[:, 1],
        mode='lines', name='No unlearning',
        line=dict(color='red', width=2)
    ), row=1, col=1)
    fig.add_trace(go.Scatter(
        x=ws_unlearn[:, 0], y=ws_unlearn[:, 1],
        mode='lines', name='With unlearning',
        line=dict(color='green', width=2)
    ), row=1, col=1)
    
    # Panel 2: Cumulative regret
    fig.add_trace(go.Scatter(
        x=np.arange(T), y=R_no_unlearn,
        name='No unlearning', line=dict(color='red', width=2)
    ), row=1, col=2)
    fig.add_trace(go.Scatter(
        x=np.arange(T), y=R_unlearn,
        name='With unlearning', line=dict(color='green', width=2)
    ), row=1, col=2)
    fig.add_vline(x=tau, line=dict(color='orange', dash='dash', width=2), row=1, col=2)
    
    # Panel 3: Instantaneous loss
    fig.add_trace(go.Scatter(
        x=np.arange(T), y=L_no_unlearn,
        name='No unlearning', line=dict(color='red', width=2)
    ), row=2, col=1)
    fig.add_trace(go.Scatter(
        x=np.arange(T), y=L_unlearn,
        name='With unlearning', line=dict(color='green', width=2)
    ), row=2, col=1)
    fig.add_vline(x=tau, line=dict(color='orange', dash='dash', width=2), row=2, col=1)
    
    # Panel 4: Parameter divergence
    param_distance = np.linalg.norm(ws_unlearn - ws_no_unlearn, axis=1)
    fig.add_trace(go.Scatter(
        x=np.arange(T), y=param_distance,
        name='||w_unlearn - w_no_unlearn||',
        line=dict(color='purple', width=2)
    ), row=2, col=2)
    fig.add_vline(x=tau, line=dict(color='orange', dash='dash', width=2), row=2, col=2)
    
    # Update axis labels
    fig.update_xaxes(title_text="w[0]", row=1, col=1)
    fig.update_yaxes(title_text="w[1]", row=1, col=1)
    fig.update_xaxes(title_text="t", row=1, col=2)
    fig.update_yaxes(title_text="Cumulative Regret", row=1, col=2)
    fig.update_xaxes(title_text="t", row=2, col=1)
    fig.update_yaxes(title_text="Loss", row=2, col=1)
    fig.update_xaxes(title_text="t", row=2, col=2)
    fig.update_yaxes(title_text="Parameter Distance", row=2, col=2)
    
    fig.update_layout(
        height=800, width=1200,
        title_text="Unlearning Analysis Dashboard",
        showlegend=True
    )
    
    return fig


def visualize_3d_trajectory(
    ws: np.ndarray,
    X: np.ndarray,
    y: np.ndarray,
    tau: int,
) -> go.Figure:
    """
    3D visualization: w[0] × w[1] × time
    
    Shows how parameters evolve in augmented space.
    
    Args:
        ws: Parameter trajectory (T, d)
        X: Feature matrix (T, d)
        y: Target vector (T,)
        tau: Deletion time
        
    Returns:
        Plotly figure object
    """
    if ws.shape[1] != 2:
        raise ValueError("3D trajectory visualization only supported for d=2.")
    
    T = len(ws)
    
    fig = go.Figure()
    
    # Before deletion
    fig.add_trace(go.Scatter3d(
        x=ws[:tau, 0], y=ws[:tau, 1], z=np.arange(tau),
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
        title='Parameter Evolution in Space-Time',
        width=800, height=600
    )
    
    return fig

