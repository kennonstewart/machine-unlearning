"""Hessian visualization functions."""

from __future__ import annotations
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from ..losses.squared import squared_loss_and_grad


def visualize_hessian_heatmap_animation(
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
    Animated heatmap showing how the Hessian matrix A_t evolves.
    Shows both the matrix structure and its inverse.
    """
    T = len(X)
    frames_to_plot = np.linspace(0, T-1, n_frames, dtype=int)

    fig = make_subplots(
        rows=1, cols=3,
        subplot_titles=('Hessian A_t', 'Inverse A_t^{-1}', 'Condition Number'),
        specs=[[{'type': 'heatmap'}, {'type': 'heatmap'}, {'type': 'scatter'}]]
    )

    # Track condition numbers
    condition_numbers = []
    all_A = []
    all_invA = []

    for t in frames_to_plot:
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

        invA = np.linalg.inv(A)
        eigvals = np.linalg.eigvalsh(A)
        cond = eigvals.max() / eigvals.min()

        all_A.append(A)
        all_invA.append(invA)
        condition_numbers.append(cond)

    # Create frames
    for i, (t, A, invA) in enumerate(zip(frames_to_plot, all_A, all_invA)):
        visible = (i == 0)

        # Hessian heatmap
        fig.add_trace(go.Heatmap(
            z=A,
            colorscale='RdBu',
            zmid=0,
            visible=visible,
            showscale=(i == 0),
            colorbar=dict(x=0.28, len=0.7) if i == 0 else None,
            text=np.round(A, 2),
            texttemplate='%{text}',
            textfont={"size": 14}
        ), row=1, col=1)

        # Inverse heatmap
        fig.add_trace(go.Heatmap(
            z=invA,
            colorscale='Viridis',
            visible=visible,
            showscale=(i == 0),
            colorbar=dict(x=0.63, len=0.7) if i == 0 else None,
            text=np.round(invA, 3),
            texttemplate='%{text}',
            textfont={"size": 14}
        ), row=1, col=2)

    # Condition number trace (always visible)
    fig.add_trace(go.Scatter(
        x=frames_to_plot,
        y=condition_numbers,
        mode='lines+markers',
        name='κ(A_t)',
        line=dict(color='purple', width=3),
        visible=True
    ), row=1, col=3)

    # Mark deletion time
    fig.add_vline(x=tau, line=dict(color='orange', dash='dash', width=2),
                  annotation_text=f'Deletion τ={tau}',
                  row=1, col=3)

    # Mark deleted region
    if len(deletion_set) > 0:
        del_min, del_max = min(deletion_set), max(deletion_set)
        fig.add_vrect(
            x0=del_min, x1=del_max,
            fillcolor='orange', opacity=0.2,
            line_width=0,
            row=1, col=3
        )

    # Create animation slider
    steps = []
    for i, t in enumerate(frames_to_plot):
        step = dict(
            method="update",
            args=[{"visible": [False] * len(fig.data)}],
            label=f't={t}'
        )
        # Show current heatmaps
        step["args"][0]["visible"][2*i] = True      # A_t
        step["args"][0]["visible"][2*i + 1] = True  # invA_t
        step["args"][0]["visible"][-1] = True       # Condition number (always on)

        # Add annotation for current time on condition plot
        step["args"].append({
            "shapes": [{
                "type": "line",
                "x0": t, "x1": t,
                "y0": 0, "y1": 1,
                "xref": "x3", "yref": "y3 domain",
                "line": {"color": "red", "width": 2, "dash": "dot"}
            }]
        })

        steps.append(step)

    sliders = [dict(
        active=0,
        steps=steps,
        y=0,
        x=0.1,
        len=0.85,
        currentvalue=dict(prefix="Time: ", visible=True, xanchor="center"),
        transition=dict(duration=50)
    )]

    fig.update_layout(
        sliders=sliders,
        title='Hessian Evolution Over Time',
        height=500,
        showlegend=False
    )

    # Fix axis labels
    fig.update_xaxes(title_text="w[0]", row=1, col=1)
    fig.update_yaxes(title_text="w[1]", row=1, col=1)
    fig.update_xaxes(title_text="w[0]", row=1, col=2)
    fig.update_yaxes(title_text="w[1]", row=1, col=2)
    fig.update_xaxes(title_text="Time t", row=1, col=3)
    fig.update_yaxes(title_text="κ(A_t)", type="log", row=1, col=3)

    return fig


def visualize_hessian_geometry_with_gradients(
    X: np.ndarray,
    y: np.ndarray,
    ws: np.ndarray,
    tau: int,
    deletion_set: set[int],
    delta: float = 1.0,
    n_frames: int = 50,
    As_trajectory: np.ndarray | None = None,
    intervention_type: str | None = None,
    intervention_alpha: float | None = None,
    intervention_beta: float | None = None,
):
    """
    Show the confidence ellipsoid (from A_t) along with:
    - Current gradient direction
    - Natural gradient direction (A^{-1} * grad)
    - Recent data point contributions
    """
    T = len(X)
    frames_to_plot = np.linspace(0, T-1, n_frames, dtype=int)

    fig = go.Figure()

    # Create loss landscape background (computed once)
    grid_res = 40
    w0_range = np.linspace(ws[:, 0].min() - 1, ws[:, 0].max() + 1, grid_res)
    w1_range = np.linspace(ws[:, 1].min() - 1, ws[:, 1].max() + 1, grid_res)
    W0, W1 = np.meshgrid(w0_range, w1_range)

    Z = np.zeros_like(W0)
    for i in range(grid_res):
        for j in range(grid_res):
            w_test = np.array([W0[i, j], W1[i, j]])
            for t in range(T):
                if t not in deletion_set:
                    loss, _ = squared_loss_and_grad(w_test, X[t], y[t])
                    Z[i, j] += loss

    # Add loss contours (always visible)
    fig.add_trace(go.Contour(
        x=w0_range, y=w1_range, z=Z,
        colorscale='Greys', opacity=0.3,
        showscale=False,
        contours=dict(showlabels=False),
        name='Loss Landscape',
        hoverinfo='skip'
    ))

    for i, t in enumerate(frames_to_plot):
        visible = (i == 0)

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

        invA = np.linalg.inv(A)
        eigvals, eigvecs = np.linalg.eigh(A)

        # Draw confidence ellipsoid (scaled for visibility)
        angle = np.linspace(0, 2*np.pi, 100)
        circle = np.array([np.cos(angle), np.sin(angle)])
        # Ellipse represents uncertainty:  directions with small eigenvalues
        # have large extent in A^{-1}
        ellipse = eigvecs @ np.diag(0.3 / np.sqrt(eigvals)) @ circle
        ellipse += ws[t:t+1].T

        fig.add_trace(go.Scatter(
            x=ellipse[0], y=ellipse[1],
            mode='lines',
            name='Confidence (A⁻¹)',
            line=dict(color='rgba(100, 100, 255, 0.6)', width=3),
            fill='toself',
            fillcolor='rgba(100, 100, 255, 0.1)',
            visible=visible,
            showlegend=(i == 0)
        ))

        # Current parameter
        fig.add_trace(go.Scatter(
            x=[ws[t, 0]], y=[ws[t, 1]],
            mode='markers',
            marker=dict(size=12, color='black', symbol='circle'),
            name='w_t',
            visible=visible,
            showlegend=(i == 0)
        ))

        if t > 0:
            # Current gradient (standard direction)
            _, grad_curr = squared_loss_and_grad(ws[t], X[t], y[t])
            grad_curr_norm = grad_curr / (np.linalg.norm(grad_curr) + 1e-10)

            fig.add_trace(go.Scatter(
                x=[ws[t, 0], ws[t, 0] + 0.5 * grad_curr_norm[0]],
                y=[ws[t, 1], ws[t, 1] + 0.5 * grad_curr_norm[1]],
                mode='lines+markers',
                line=dict(color='red', width=3),
                marker=dict(size=[0, 15], symbol=['circle', 'arrow']),
                name='Gradient ∇f_t',
                visible=visible,
                showlegend=(i == 0)
            ))

            # Natural gradient (preconditioned by A^{-1})
            nat_grad = invA @ grad_curr
            nat_grad_norm = nat_grad / (np.linalg.norm(nat_grad) + 1e-10)

            fig.add_trace(go.Scatter(
                x=[ws[t, 0], ws[t, 0] + 0.5 * nat_grad_norm[0]],
                y=[ws[t, 1], ws[t, 1] + 0.5 * nat_grad_norm[1]],
                mode='lines+markers',
                line=dict(color='green', width=3, dash='dash'),
                marker=dict(size=[0, 15], symbol=['circle', 'arrow']),
                name='Natural Gradient A⁻¹∇f_t',
                visible=visible,
                showlegend=(i == 0)
            ))

            # Show recent data point that contributed
            recent_x = X[t-1]
            fig.add_trace(go.Scatter(
                x=[ws[t, 0], ws[t, 0] + 0.3 * recent_x[0]],
                y=[ws[t, 1], ws[t, 1] + 0.3 * recent_x[1]],
                mode='lines+markers',
                line=dict(color='orange', width=2, dash='dot'),
                marker=dict(size=[0, 10], symbol=['circle', 'diamond']),
                name=f'Recent data x_{t-1}',
                visible=visible,
                showlegend=(i == 0)
            ))
        else:
            # Add dummy traces to keep indexing consistent
            for _ in range(3):
                fig.add_trace(go.Scatter(x=[None], y=[None], visible=visible, showlegend=False))

    # Create slider
    steps = []
    for i, t in enumerate(frames_to_plot):
        step = dict(
            method="update",
            args=[{"visible": [False] * len(fig.data)}],
            label=f't={t}'
        )
        step["args"][0]["visible"][0] = True  # Loss landscape (always on)

        # Each frame has 5 traces:  ellipse, point, grad, nat_grad, data
        base_idx = 1 + 5*i
        for j in range(5):
            step["args"][0]["visible"][base_idx + j] = True

        # Update title with deletion info
        title_text = f'Hessian Geometry at t={t}'
        if t == tau:
            title_text += ' <b>[DELETION EVENT]</b>'
        elif t in deletion_set:
            title_text += ' [deleted point]'

        step["args"].append({"title": title_text})

        steps.append(step)

    sliders = [dict(
        active=0,
        steps=steps,
        y=-0.05,
        x=0.1,
        len=0.85,
        currentvalue=dict(prefix="", visible=False),
        transition=dict(duration=30)
    )]

    fig.update_layout(
        sliders=sliders,
        title=f'Hessian Geometry Evolution (τ={tau})',
        xaxis_title='w[0]',
        yaxis_title='w[1]',
        height=600,
        showlegend=True,
        legend=dict(x=0.02, y=0.98, bgcolor='rgba(255,255,255,0.8)')
    )

    return fig

