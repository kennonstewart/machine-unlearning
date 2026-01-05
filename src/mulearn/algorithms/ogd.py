"""Online Gradient Descent (OGD) algorithm."""

from __future__ import annotations
import numpy as np
from ..losses.squared import squared_loss_and_grad
from ..projections.l2 import proj_l2_ball


def run_ogd(
    X: np.ndarray,
    y: np.ndarray,
    eta0: float = 0.5,
    R: float = 5.0,
    schedule: str = "sqrt",  # "sqrt" or "constant"
    tau: int | None = None,  # Deletion time (None = no deletion)
    deletion_set: set[int] | None = None,  # Set of indices to delete
) -> tuple[np.ndarray, np.ndarray]:
    """
    Online Gradient Descent with projection onto L2 ball.
    
    If tau and deletion_set are provided, applies gradient subtraction unlearning
    at time tau (Step 3, Option A from planning document):
        w_{tau} <- w_{tau} + eta * grad_u(w_u) for each u in deletion_set
    """
    T, d = X.shape
    w = np.zeros(d)
    ws = np.zeros((T, d))
    losses = np.zeros(T)

    for t in range(T):
        loss, grad = squared_loss_and_grad(w, X[t], y[t])
        losses[t] = loss
        ws[t] = w

        if schedule == "sqrt":
            eta_t = eta0 / np.sqrt(t + 1)
        elif schedule == "constant":
            eta_t = eta0
        else:
            raise ValueError("schedule must be 'sqrt' or 'constant'.")

        w = w - eta_t * grad
        w = proj_l2_ball(w, R)
        
        # Apply unlearning intervention at deletion time tau
        if tau is not None and t == tau and deletion_set is not None:
            # Option A: Gradient subtraction
            # For each deleted point u, add back the gradient (reversing the update)
            for u in deletion_set:
                if 0 <= u < t:  # Only delete points from the past
                    # Compute gradient at the weight that was used at time u
                    _, grad_u = squared_loss_and_grad(ws[u], X[u], y[u])
                    # Use the learning rate that was used at time u
                    if schedule == "sqrt":
                        eta_u = eta0 / np.sqrt(u + 1)
                    else:
                        eta_u = eta0
                    # Reverse the gradient step: w <- w + eta * grad
                    w = w + eta_u * grad_u
                    w = proj_l2_ball(w, R)

    return ws, losses

