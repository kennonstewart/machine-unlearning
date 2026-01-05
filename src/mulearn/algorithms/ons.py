"""Online Newton Step (ONS) algorithm."""

from __future__ import annotations
import numpy as np
from ..losses.squared import squared_loss_and_grad
from ..projections.l2 import mahalanobis_proj_l2_ball


def run_ons(
    X: np.ndarray,
    y: np.ndarray,
    delta: float = 1.0,
    eta: float = 1.0,
    R: float = 5.0,
    tau: int | None = None,  # Deletion time (None = no deletion)
    deletion_set: set[int] | None = None,  # Set of indices to delete
    intervention_type: str | None = None,  # "standard", "partial_reset", "decay"
    intervention_alpha: float | None = None,  # For partial reset
    intervention_beta: float | None = None,  # For decay
) -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Online Newton Step (ONS) with Mahalanobis projection onto L2 ball.

    Standard ONS form:
      A_0 = delta I
      A_t = A_{t-1} + g_t g_t^T
      w_{t+1} = Π_{W}^{A_t} ( w_t - (eta) * A_t^{-1} g_t )

    We maintain invA via Sherman–Morrison to avoid matrix inversion every step.
    
    If tau and deletion_set are provided, applies curvature-aware deletion at time tau
    (Step 3, Option B from planning document):
        w_{tau} <- w_{tau} + A_tau^{-1} * grad_u(w_u) for each u in deletion_set
    Note: A_t is NOT updated (only the point estimate w is moved).
    """
    T, d = X.shape
    w = np.zeros(d)

    A = delta * np.eye(d)
    invA = (1.0 / delta) * np.eye(d)

    ws = np.zeros((T, d))
    losses = np.zeros(T)
    # Store A_t trajectory for visualization (only if interventions are used)
    As_trajectory = None
    if intervention_type is not None:
        As_trajectory = np.zeros((T, d, d))

    for t in range(T):
        loss, grad = squared_loss_and_grad(w, X[t], y[t])
        losses[t] = loss
        ws[t] = w

        # Update A and invA with rank-1 update: A <- A + g g^T
        g = grad.reshape(-1, 1)
        denom = 1.0 + (g.T @ invA @ g).item()
        invA = invA - (invA @ g @ g.T @ invA) / denom
        A = A + (g @ g.T)
        
        # Store A_t if tracking trajectory
        if As_trajectory is not None:
            As_trajectory[t] = A.copy()

        # Newton-like step
        step = eta * (invA @ grad)
        v = w - step

        # Mahalanobis projection with metric A (not invA!)
        w = mahalanobis_proj_l2_ball(v, A, R)
        
        # Apply unlearning intervention at deletion time tau
        if tau is not None and t == tau and deletion_set is not None:
            # Option B: Curvature-aware deletion (standard unlearning)
            # For each deleted point u, add back the gradient using A^{-1} (pre-conditioned)
            for u in deletion_set:
                if 0 <= u < t:  # Only delete points from the past
                    # Compute gradient at the weight that was used at time u
                    _, grad_u = squared_loss_and_grad(ws[u], X[u], y[u])
                    # Apply curvature-aware update: w <- w + A^{-1} * grad
                    w = w + invA @ grad_u
                    w = mahalanobis_proj_l2_ball(w, A, R)
            
            # Apply intervention to A_t if specified
            if intervention_type == "partial_reset" and intervention_alpha is not None:
                # Partial Reset: push eigenvalues toward 0 (toward alpha * delta)
                eigvals, eigvecs = np.linalg.eigh(A)
                target_eigval = intervention_alpha * delta
                # Interpolate eigenvalues toward target
                eigvals_new = intervention_alpha * eigvals + (1 - intervention_alpha) * target_eigval
                A = eigvecs @ np.diag(eigvals_new) @ eigvecs.T
                # Recompute invA
                invA = np.linalg.inv(A)
                
            elif intervention_type == "decay" and intervention_beta is not None:
                # Exponential Decay: uniformly rescale eigenvalues by beta
                eigvals, eigvecs = np.linalg.eigh(A)
                eigvals_new = intervention_beta * eigvals
                A = eigvecs @ np.diag(eigvals_new) @ eigvecs.T
                # Recompute invA
                invA = np.linalg.inv(A)
            
            # Store modified A_t after intervention
            if As_trajectory is not None:
                As_trajectory[t] = A.copy()

    # Always return 3 values if intervention_type was provided (even if intervention wasn't applied)
    # This ensures consistent return signature when interventions are requested
    if intervention_type is not None:
        # If As_trajectory wasn't initialized for some reason, initialize it now
        # This is defensive code - should never be needed since we initialize at start
        if As_trajectory is None:
            As_trajectory = np.zeros((T, d, d))
            # Reconstruct A_t trajectory from ws (fallback - not ideal but ensures return value consistency)
            A_temp = delta * np.eye(d)
            for t_idx in range(T):
                if t_idx > 0:
                    # Reconstruct gradient and update A
                    _, grad_temp = squared_loss_and_grad(ws[t_idx-1], X[t_idx-1], y[t_idx-1])
                    A_temp = A_temp + np.outer(grad_temp, grad_temp)
                As_trajectory[t_idx] = A_temp.copy()
        return ws, losses, As_trajectory
    
    return ws, losses

