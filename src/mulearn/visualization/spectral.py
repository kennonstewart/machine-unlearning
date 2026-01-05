"""Spectral analysis visualization functions."""

from __future__ import annotations
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from ..losses.squared import squared_loss_and_grad


def visualize_eigenspace_evolution(
    X: np.ndarray,
    y: np.ndarray,
    ws: np.ndarray,
    tau: int,
    deletion_set: set[int],
    delta: float = 1.0,
    n_frames: int = 100,
    As_trajectory: np.ndarray | None = None,
    intervention_type: str | None = None,
    intervention_alpha: float | None = None,
    intervention_beta: float | None = None,
):
    """
    Visualize how the eigenspace of the Hessian evolves.
    Shows eigenvector directions and eigenvalue magnitudes.
    """
    T = len(X)
    frames_to_plot = np.linspace(0, T-1, n_frames, dtype=int)

    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=('Eigenvector Directions in Parameter Space',
                       'Eigenvalue Magnitudes'),
        specs=[[{'type': 'scatter'}, {'type': 'scatter'}]]
    )

    eigenvalues_1 = []
    eigenvalues_2 = []

    for i, t in enumerate(frames_to_plot):
        # Use actual A_t trajectory if available, otherwise reconstruct
        if As_trajectory is not None and t < len(As_trajectory):
            A = As_trajectory[t].copy()
        else:
            # Reconstruct A_t
            A = delta * np.eye(2)
            for s in range(t):
                _, grad = squared_loss_and_grad(ws[s], X[s], y[s])
                A += np.outer(grad, grad)

            # Apply intervention at deletion time if reconstructing
            if t == tau and intervention_type is not None:
                if intervention_type == "partial_reset" and intervention_alpha is not None:
                    eigvals, eigvecs = np.linalg.eigh(A)
                    target_eigval = intervention_alpha * delta
                    eigvals_new = intervention_alpha * eigvals + (1 - intervention_alpha) * target_eigval
                    A = eigvecs @ np.diag(eigvals_new) @ eigvecs.T
                elif intervention_type == "decay" and intervention_beta is not None:
                    eigvals, eigvecs = np.linalg.eigh(A)
                    eigvals_new = intervention_beta * eigvals
                    A = eigvecs @ np.diag(eigvals_new) @ eigvecs.T

        # Eigendecomposition
        eigvals, eigvecs = np.linalg.eigh(A)
        eigenvalues_1.append(eigvals[0])
        eigenvalues_2.append(eigvals[1])

        visible = (i == 0)

        # Scale eigenvectors by sqrt of eigenvalues for visualization
        scale_1 = np.sqrt(eigvals[0])
        scale_2 = np.sqrt(eigvals[1])

        # Current parameter location
        w_curr = ws[t]

        # Eigenvector 1 (smaller eigenvalue - less certain direction)
        fig.add_trace(go.Scatter(
            x=[w_curr[0], w_curr[0] + scale_1 * eigvecs[0, 0]],
            y=[w_curr[1], w_curr[1] + scale_1 * eigvecs[1, 0]],
            mode='lines+markers',
            name=f'v₁ (λ₁={eigvals[0]:.2f})',
            line=dict(color='blue', width=4),
            marker=dict(size=[8, 12], symbol=['circle', 'arrow-bar-up']),
            visible=visible,
            showlegend=(i == 0)
        ), row=1, col=1)

        # Eigenvector 2 (larger eigenvalue - more certain direction)
        fig.add_trace(go.Scatter(
            x=[w_curr[0], w_curr[0] + scale_2 * eigvecs[0, 1]],
            y=[w_curr[1], w_curr[1] + scale_2 * eigvecs[1, 1]],
            mode='lines+markers',
            name=f'v₂ (λ₂={eigvals[1]:.2f})',
            line=dict(color='red', width=4),
            marker=dict(size=[8, 12], symbol=['circle', 'arrow-bar-up']),
            visible=visible,
            showlegend=(i == 0)
        ), row=1, col=1)

        # Parameter location
        fig.add_trace(go.Scatter(
            x=[w_curr[0]],
            y=[w_curr[1]],
            mode='markers',
            marker=dict(size=10, color='black'),
            visible=visible,
            showlegend=False
        ), row=1, col=1)

    # Eigenvalue evolution (always visible)
    fig.add_trace(go.Scatter(
        x=frames_to_plot,
        y=eigenvalues_1,
        mode='lines+markers',
        name='λ₁ (smaller)',
        line=dict(color='blue', width=2),
        marker=dict(size=4),
        visible=True
    ), row=1, col=2)

    fig.add_trace(go.Scatter(
        x=frames_to_plot,
        y=eigenvalues_2,
        mode='lines+markers',
        name='λ₂ (larger)',
        line=dict(color='red', width=2),
        marker=dict(size=4),
        visible=True
    ), row=1, col=2)

    # Mark deletion
    fig.add_vline(x=tau, line=dict(color='orange', dash='dash', width=2),
                  annotation_text=f'τ={tau}',
                  row=1, col=2)

    # Create slider
    steps = []
    for i, t in enumerate(frames_to_plot):
        step = dict(
            method="update",
            args=[{"visible": [False] * len(fig.data)}],
            label=f't={t}'
        )
        # Show current eigenvectors (3 traces per frame)
        step["args"][0]["visible"][3*i] = True      # eigvec 1
        step["args"][0]["visible"][3*i + 1] = True  # eigvec 2
        step["args"][0]["visible"][3*i + 2] = True  # current w
        # Always show eigenvalue evolution (last 2 traces)
        step["args"][0]["visible"][-2] = True
        step["args"][0]["visible"][-1] = True

        # Add vertical line at current time
        step["args"].append({
            "shapes": [{
                "type": "line",
                "x0": t, "x1": t,
                "y0": 0, "y1": 1,
                "xref": "x2", "yref": "y2 domain",
                "line": {"color": "green", "width": 2, "dash": "dot"}
            }]
        })

        steps.append(step)

    sliders = [dict(
        active=0,
        steps=steps,
        y=0,
        x=0.1,
        len=0.85,
        currentvalue=dict(prefix="Time: ", visible=True),
        transition=dict(duration=50)
    )]

    fig.update_layout(
        sliders=sliders,
        title='Eigenspace Evolution of Hessian A_t',
        height=500
    )

    fig.update_xaxes(title_text="w[0]", row=1, col=1)
    fig.update_yaxes(title_text="w[1]", row=1, col=1)
    fig.update_xaxes(title_text="Time t", row=1, col=2)
    fig.update_yaxes(title_text="Eigenvalue", type="log", row=1, col=2)

    return fig


def visualize_hessian_spectral_fingerprint(
    X: np.ndarray,
    y: np.ndarray,
    ws: np.ndarray,
    tau: int,
    deletion_set: set[int],
    delta: float = 1.0,
    As_trajectory: np.ndarray | None = None,
    intervention_type: str | None = None,
    intervention_alpha: float | None = None,
    intervention_beta: float | None = None,
):
    """
    Create a 'fingerprint' visualization showing:
    - Eigenvalue spectrum evolution as a heatmap
    - Eigenvector angle evolution
    - Determinant and trace
    """
    T = len(X)

    eigenvalues = np.zeros((T, 2))
    eigenvector_angles = np.zeros(T)
    determinants = np.zeros(T)
    traces = np.zeros(T)

    for t in range(T):
        # Use actual A_t trajectory if available, otherwise reconstruct
        if As_trajectory is not None and t < len(As_trajectory):
            A = As_trajectory[t].copy()
        else:
            # Reconstruct A_t
            A = delta * np.eye(2)
            for s in range(t):
                _, grad = squared_loss_and_grad(ws[s], X[s], y[s])
                A += np.outer(grad, grad)

            # Apply intervention at deletion time if reconstructing
            if t == tau and intervention_type is not None:
                if intervention_type == "partial_reset" and intervention_alpha is not None:
                    eigvals_temp, eigvecs_temp = np.linalg.eigh(A)
                    target_eigval = intervention_alpha * delta
                    eigvals_new = intervention_alpha * eigvals_temp + (1 - intervention_alpha) * target_eigval
                    A = eigvecs_temp @ np.diag(eigvals_new) @ eigvecs_temp.T
                elif intervention_type == "decay" and intervention_beta is not None:
                    eigvals_temp, eigvecs_temp = np.linalg.eigh(A)
                    eigvals_new = intervention_beta * eigvals_temp
                    A = eigvecs_temp @ np.diag(eigvals_new) @ eigvecs_temp.T

        eigvals, eigvecs = np.linalg.eigh(A)
        eigenvalues[t] = eigvals

        # Angle of first eigenvector
        eigenvector_angles[t] = np.arctan2(eigvecs[1, 0], eigvecs[0, 0]) * 180 / np.pi

        determinants[t] = np.linalg.det(A)
        traces[t] = np.trace(A)

    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=(
            'Eigenvalue Evolution',
            'Eigenvector Orientation (deg)',
            'Determinant (volume scaling)',
            'Trace (sum of curvatures)'
        ),
        specs=[[{'type': 'scatter'}, {'type': 'scatter'}],
               [{'type': 'scatter'}, {'type': 'scatter'}]]
    )

    # Eigenvalues
    fig.add_trace(go.Scatter(
        x=np.arange(T), y=eigenvalues[:, 0],
        mode='lines', name='λ₁ (min)',
        line=dict(color='blue', width=2)
    ), row=1, col=1)

    fig.add_trace(go.Scatter(
        x=np.arange(T), y=eigenvalues[:, 1],
        mode='lines', name='λ₂ (max)',
        line=dict(color='red', width=2)
    ), row=1, col=1)

    # Fill between eigenvalues (spectral gap)
    fig.add_trace(go.Scatter(
        x=np.arange(T), y=eigenvalues[:, 1],
        mode='lines', line=dict(width=0),
        showlegend=False, hoverinfo='skip'
    ), row=1, col=1)

    fig.add_trace(go.Scatter(
        x=np.arange(T), y=eigenvalues[:, 0],
        mode='lines', line=dict(width=0),
        fill='tonexty', fillcolor='rgba(150, 150, 150, 0.3)',
        name='Spectral gap',
        hoverinfo='skip'
    ), row=1, col=1)

    # Eigenvector angle
    fig.add_trace(go.Scatter(
        x=np.arange(T), y=eigenvector_angles,
        mode='lines', name='Principal direction',
        line=dict(color='purple', width=2)
    ), row=1, col=2)

    # Determinant
    fig.add_trace(go.Scatter(
        x=np.arange(T), y=determinants,
        mode='lines', name='det(A_t)',
        line=dict(color='green', width=2)
    ), row=2, col=1)

    # Trace
    fig.add_trace(go.Scatter(
        x=np.arange(T), y=traces,
        mode='lines', name='tr(A_t)',
        line=dict(color='orange', width=2)
    ), row=2, col=2)

    # Mark deletion event on all subplots
    for row in [1, 2]:
        for col in [1, 2]:
            fig.add_vline(
                x=tau, line=dict(color='red', dash='dash', width=2),
                annotation_text='τ' if (row == 1 and col == 1) else '',
                row=row, col=col
            )

            # Shade deleted region
            if len(deletion_set) > 0:
                del_min, del_max = min(deletion_set), max(deletion_set)
                fig.add_vrect(
                    x0=del_min, x1=del_max,
                    fillcolor='orange', opacity=0.2,
                    line_width=0,
                    row=row, col=col
                )

    fig.update_layout(
        title='Hessian Spectral Fingerprint',
        height=700,
        showlegend=True
    )

    # Log scale for eigenvalues and determinant
    fig.update_yaxes(type="log", row=1, col=1)
    fig.update_yaxes(type="log", row=2, col=1)

    # Label axes
    for col in [1, 2]:
        fig.update_xaxes(title_text="Time t", row=2, col=col)

    fig.update_yaxes(title_text="Eigenvalue", row=1, col=1)
    fig.update_yaxes(title_text="Angle (deg)", row=1, col=2)
    fig.update_yaxes(title_text="det(A_t)", row=2, col=1)
    fig.update_yaxes(title_text="tr(A_t)", row=2, col=2)

    return fig

