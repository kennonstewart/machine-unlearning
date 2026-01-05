"""Dashboard visualization functions."""

from __future__ import annotations
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from ..losses.squared import squared_loss_and_grad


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
    fig.add_trace(go.Scatter(x=ws_no_unlearn[:, 0], y=ws_no_unlearn[:, 1],
                             mode='lines', name='No unlearning',
                             line=dict(color='red')), row=1, col=1)
    fig.add_trace(go.Scatter(x=ws_unlearn[:, 0], y=ws_unlearn[:, 1],
                             mode='lines', name='With unlearning',
                             line=dict(color='green')), row=1, col=1)

    # Panel 2: Cumulative regret
    fig.add_trace(go.Scatter(x=np.arange(T), y=R_no_unlearn,
                             name='No unlearning', line=dict(color='red')),
                  row=1, col=2)
    fig.add_trace(go.Scatter(x=np.arange(T), y=R_unlearn,
                             name='With unlearning', line=dict(color='green')),
                  row=1, col=2)
    fig.add_vline(x=tau, line=dict(color='orange', dash='dash'), row=1, col=2)

    # Panel 3: Instantaneous loss
    fig.add_trace(go.Scatter(x=np.arange(T), y=L_no_unlearn,
                             name='No unlearning', line=dict(color='red')),
                  row=2, col=1)
    fig.add_trace(go.Scatter(x=np.arange(T), y=L_unlearn,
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


def visualize_curvature_evolution(
    ws: np.ndarray,
    X: np.ndarray,
    y: np.ndarray,
    tau: int,
    delta: float = 1.0,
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
        x=frames_to_plot, y=eigenvalues_over_time[:, 0],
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
            args=[{"visible": [False] * len(fig.data)}],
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

