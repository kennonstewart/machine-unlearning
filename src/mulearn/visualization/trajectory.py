"""Trajectory visualization functions."""

from __future__ import annotations
import numpy as np
import plotly.graph_objects as go
from ..losses.squared import squared_loss_and_grad


def visualize_learning_unlearning_trajectory(
    ws_no_unlearn: np.ndarray,
    ws_unlearn: np.ndarray,
    X: np.ndarray,
    y: np.ndarray,
    tau: int,
    deletion_set: set[int],
):
    """
    Interactive visualization comparing learning trajectories with/without unlearning.
    Uses plotly for interactivity - you already have matplotlib, this adds animation.
    """
    # Build loss surface on a grid
    grid_res = 50
    w0_range = np.linspace(ws_unlearn[:, 0].min() - 1, ws_unlearn[:, 0].max() + 1, grid_res)
    w1_range = np.linspace(ws_unlearn[:, 1].min() - 1, ws_unlearn[:, 1].max() + 1, grid_res)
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
        hovermode='closest'
    )

    return fig


def visualize_3d_trajectory(ws, X, y, tau):
    """
    3D visualization:  w[0] × w[1] × time
    Shows how parameters evolve in augmented space.
    """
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
        title='Parameter Evolution in Space-Time'
    )

    return fig


def visualize_3d_trajectory_comparison(ws_trajectories, labels, colors, X, y, tau):
    """
    3D visualization comparing multiple trajectories:  w[0] × w[1] × time
    Shows how parameters evolve for different intervention types.

    Args:
        ws_trajectories: list of parameter trajectories, each shape (T, d)
        labels: list of labels for each trajectory
        colors: list of colors for each trajectory
        X: feature matrix (unused but kept for consistency)
        y: target vector (unused but kept for consistency)
        tau: deletion time
    """
    T = ws_trajectories[0].shape[0]
    fig = go.Figure()

    for ws, label, color in zip(ws_trajectories, labels, colors):
        # Before deletion
        fig.add_trace(go.Scatter3d(
            x=ws[:tau, 0],
            y=ws[:tau, 1],
            z=np.arange(tau),
            mode='lines+markers',
            name=f'{label} (before)',
            line=dict(color=color, width=3),
            marker=dict(size=2),
            legendgroup=label
        ))

        # After deletion
        fig.add_trace(go.Scatter3d(
            x=ws[tau:, 0],
            y=ws[tau:, 1],
            z=np.arange(tau, T),
            mode='lines+markers',
            name=f'{label} (after)',
            line=dict(color=color, width=3, dash='dash'),
            marker=dict(size=2),
            legendgroup=label,
            showlegend=True
        ))

    # Deletion event marker (only add once)
    fig.add_trace(go.Scatter3d(
        x=[ws_trajectories[0][tau, 0]],
        y=[ws_trajectories[0][tau, 1]],
        z=[tau],
        mode='markers',
        name='Deletion event',
        marker=dict(size=12, color='orange', symbol='diamond')
    ))

    fig.update_layout(
        scene=dict(
            xaxis_title='w[0]',
            yaxis_title='w[1]',
            zaxis_title='Time t'
        ),
        title='Parameter Evolution: Intervention Comparison',
        height=700
    )

    return fig

