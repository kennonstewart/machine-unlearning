# %% [markdown]
# ### Deletions Experiments
# 
# The goal here is to evaluate the dynamics of the regret curves, now that we have some baselines against which we can compare.

# %%
from __future__ import annotations
import numpy as np
import matplotlib.pyplot as plt

# %%
def stream_linear(
    T: int,
    d: int = 2,
    noise: float = 0.1,
    drift: bool = False,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate a stream (x_t, y_t) for online linear regression.

    If drift=False: y_t = x_t^T w* + noise
    If drift=True : y_t = x_t^T w*_t + noise, with w*_t drifting over time
    """
    rng = np.random.default_rng(seed)

    X = rng.normal(size=(T, d))
    # Normalize features (helps stability + makes step-size interpretation cleaner)
    X /= np.maximum(1e-12, np.linalg.norm(X, axis=1, keepdims=True))

    if not drift:
        w_star = rng.normal(size=d)
        w_stars = np.repeat(w_star[None, :], T, axis=0)
    else:
        base = rng.normal(size=d)
        direction = rng.normal(size=d)
        direction /= np.maximum(1e-12, np.linalg.norm(direction))
        w_stars = np.array([
            base + 0.5 * np.sin(2 * np.pi * t / T) * direction
            for t in range(T)
        ])

    y = np.sum(X * w_stars, axis=1) + noise * rng.normal(size=T)
    return X, y, w_stars

# %%
# ----------------------------
# Loss + gradient (squared loss)
# ----------------------------

def squared_loss_and_grad(w: np.ndarray, x: np.ndarray, y: float) -> tuple[float, np.ndarray]:
    """
    l_t(w) = 0.5 * (w^T x - y)^2
    grad  = (w^T x - y) * x
    """
    pred = float(w @ x)
    err = pred - float(y)
    loss = 0.5 * err * err
    grad = err * x
    return loss, grad

# %%
# ----------------------------
# Projections
# ----------------------------

def proj_l2_ball(w: np.ndarray, R: float) -> np.ndarray:
    """Euclidean projection onto ||w||_2 <= R."""
    n = np.linalg.norm(w)
    if n <= R:
        return w
    return (R / n) * w


def mahalanobis_proj_l2_ball(v: np.ndarray, A: np.ndarray, R: float,
                             tol: float = 1e-8, max_iter: int = 60) -> np.ndarray:
    """
    Projection in A-norm onto L2 ball:
        argmin_{||w||<=R} (w - v)^T A (w - v)

    Closed form requires solving (A + λI)w = Av for λ>=0 s.t. ||w||=R when v is outside.
    We find λ via binary search.

    This is the correct projection used in standard ONS with an L2 constraint set.
    """
    v = v.astype(float)
    if np.linalg.norm(v) <= R:
        return v

    d = v.shape[0]
    I = np.eye(d)
    Av = A @ v

    def w_of(lam: float) -> np.ndarray:
        return np.linalg.solve(A + lam * I, Av)

    def norm_of(lam: float) -> float:
        return float(np.linalg.norm(w_of(lam)))

    # Find an upper bound where norm <= R
    lam_lo, lam_hi = 0.0, 1.0
    while norm_of(lam_hi) > R:
        lam_hi *= 2.0
        if lam_hi > 1e12:
            break

    # Binary search on λ
    for _ in range(max_iter):
        lam_mid = 0.5 * (lam_lo + lam_hi)
        nmid = norm_of(lam_mid)
        if abs(nmid - R) <= tol:
            lam_lo = lam_mid
            break
        if nmid > R:
            lam_lo = lam_mid
        else:
            lam_hi = lam_mid

    return w_of(lam_lo)

# %%
# ----------------------------
# Algorithms
# ----------------------------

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


def run_ftrl_ridge(
    X: np.ndarray,
    y: np.ndarray,
    lam: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    FTRL / Online Ridge Regression for squared loss.

    Maintains:
      A_t = lam*I + sum_{s<t} x_s x_s^T
      b_t = sum_{s<t} x_s y_s
      w_t = A_t^{-1} b_t
    """
    T, d = X.shape
    A = lam * np.eye(d)
    b = np.zeros(d)

    ws = np.zeros((T, d))
    losses = np.zeros(T)

    w = np.zeros(d)
    for t in range(T):
        pred = float(w @ X[t])
        losses[t] = 0.5 * (pred - float(y[t])) ** 2
        ws[t] = w

        A += np.outer(X[t], X[t])
        b += X[t] * y[t]
        w = np.linalg.solve(A, b)

    return ws, losses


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

# %%
# ----------------------------
# Comparators + metrics
# ----------------------------

def hindsight_ridge_solution(X: np.ndarray, y: np.ndarray, lam: float = 1e-6) -> np.ndarray:
    """Static comparator for squared loss (ridge-stabilized)."""
    d = X.shape[1]
    A = X.T @ X + lam * np.eye(d)
    b = X.T @ y
    return np.linalg.solve(A, b)


def hindsight_ridge_solution_with_deletions(
    X: np.ndarray,
    y: np.ndarray,
    deletion_set: set[int],
    lam: float = 1e-6,
) -> np.ndarray:
    """
    Static comparator for squared loss excluding deleted points.
    
    Computes w*_{-U} = argmin_w sum_{t notin U} l_t(w)
    where U is the deletion_set.
    """
    T, d = X.shape
    # Create mask for non-deleted points
    keep_mask = np.array([t not in deletion_set for t in range(T)])
    
    X_keep = X[keep_mask]
    y_keep = y[keep_mask]
    
    if len(X_keep) == 0:
        # If all points are deleted, return zero vector
        return np.zeros(d)
    
    A = X_keep.T @ X_keep + lam * np.eye(d)
    b = X_keep.T @ y_keep
    return np.linalg.solve(A, b)


def cumulative_regret_static(losses: np.ndarray, X: np.ndarray, y: np.ndarray, w_star: np.ndarray) -> np.ndarray:
    """Cumulative static regret against a fixed comparator w_star."""
    preds = X @ w_star
    comp_losses = 0.5 * (preds - y) ** 2
    return np.cumsum(losses) - np.cumsum(comp_losses)


def tracking_error(ws: np.ndarray, w_stars: np.ndarray) -> np.ndarray:
    """||w_t - w*_t|| for drift diagnostics."""
    return np.linalg.norm(ws - w_stars, axis=1)

# %%
# ----------------------------
# Plot helpers
# ----------------------------

def plot_curves(curves: list[tuple[np.ndarray, str]], title: str, xlabel: str, ylabel: str):
    plt.figure()
    for arr, label in curves:
        plt.plot(arr, label=label)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.legend()
    plt.show()


def plot_trajectory(ws: np.ndarray, title: str):
    if ws.shape[1] != 2:
        raise ValueError("Trajectory plot only supported for d=2.")
    plt.figure()
    plt.scatter(ws[:, 0], ws[:, 1], s=10)
    plt.title(title)
    plt.xlabel("w[0]")
    plt.ylabel("w[1]")
    plt.show()

# %% [markdown]
# ### Experiment Results
# 
#  I simulate a dataset to compare the performance of Online Gradient Descent and the Online Newton Step algorithms on the basis of loss. The performance of the algorithms is measured in cumulative loss and regret against some comparator.
# 
#  In this particular experiment, comparator was static, meaning that it was the ERM of the data in hindsight. The data stream against which the models were compared was changed from drift terms versus a model of fixed parameters.
# 
#  The change in performance when changing tendencies of the data stream was very distinct. Notably, the Online Newton Step (ONS) performed much better when the stream displayed some sort of drifting parameters.
# 
#  On the contrary, the OGD method worked much better when the stream parameters were fixed. This is an area where the ONS method struggled, exeriencing a regret curve that was linear in $T.$

# %%
# ----------------------------
# Example usage (good notebook cells)
# ----------------------------
T, d = 400, 2

# Stationary vs drift
Xs, ys, wstars_s = stream_linear(T, d=d, drift=False, seed=0)
Xd, yd, wstars_d = stream_linear(T, d=d, drift=True, seed=0)

# Run algorithms (pick one setting at a time)
ws_ogd_s, L_ogd_s = run_ogd(Xs, ys, eta0=0.6, R=5.0)
result_ons_s = run_ons(Xs, ys, delta=1.0, eta=1.0, R=5.0)
ws_ons_s, L_ons_s = result_ons_s[0], result_ons_s[1]

ws_ogd_d, L_ogd_d = run_ogd(Xd, yd, eta0=0.6, R=5.0)
result_ons_d = run_ons(Xd, yd, delta=1.0, eta=1.0, R=5.0)
ws_ons_d, L_ons_d = result_ons_d[0], result_ons_d[1]

# Static comparator (note: in drift this comparator is intentionally "mis-specified")
w_star_s = hindsight_ridge_solution(Xs, ys, lam=1e-6)
w_star_d = hindsight_ridge_solution(Xd, yd, lam=1e-6)

R_ogd_s = cumulative_regret_static(L_ogd_s, Xs, ys, w_star_s)
R_ons_s = cumulative_regret_static(L_ons_s, Xs, ys, w_star_s)

R_ogd_d = cumulative_regret_static(L_ogd_d, Xd, yd, w_star_d)
R_ons_d = cumulative_regret_static(L_ons_d, Xd, yd, w_star_d)

plot_curves(
    [(np.cumsum(L_ogd_s), "OGD"), (np.cumsum(L_ons_s), "ONS")],
    "Cumulative Loss (Stationary)",
    "t", "Cumulative Loss"
)
plot_curves(
    [(R_ogd_s, "OGD"), (R_ons_s, "ONS")],
    "Static Regret (Stationary)",
    "t", "Regret"
)

plot_curves(
    [(np.cumsum(L_ogd_d), "OGD"), (np.cumsum(L_ons_d), "ONS")],
    "Cumulative Loss (Drift)",
    "t", "Cumulative Loss"
)
plot_curves(
    [(R_ogd_d, "OGD"), (R_ons_d, "ONS")],
    "Static Regret (Drift)",
    "t", "Regret"
)

plot_curves(
    [(tracking_error(ws_ogd_d, wstars_d), "OGD"),
        (tracking_error(ws_ons_d, wstars_d), "ONS")],
    "Tracking Error to True Drift w*_t",
    "t", "||w_t - w*_t||"
)

plot_trajectory(ws_ogd_s, "Trajectory (OGD, Stationary)")
plot_trajectory(ws_ons_s, "Trajectory (ONS, Stationary)")

# %% [markdown]
# ### Parameter Trajectory Analysis
# 
#  In the last two cells, we calculate the trajectory of the parameters over the duration of the simulation. In the stationary case, the parameter values were most stable in the OGD algorithm. They appear to have quickly found the correct parameter values.
# 
#  The ONS method, though, struggled with the fixed comparator weights. It finds the general area of the global optimum, but never quite settles on it as strongly as the OGD algorithm.
# 
#  ### Tracking Error in the Stationary and Nonstationary Regimes
# 
#  The tracking error was the difference in weight between the true and estimated weights. In the nonstationary regime, the tracking error remains low throughout the simulation. The OGD struggled in the nonstationary scenario and even experienced late(r)-stage increases in tracking error.
# 
#  ### Analyzing Static Regret
# 
#  In the nonstationary regime, there are indications that static regret isn't the strongest choice in comparator. The regret curves seem to follow a wave-like pattern (though regret remains consistently negative). I wonder whether the dynamic comparator horizon can be determined on the period of the waves in regret.

# %%
# ----------------------------
# Deletion experiments (Step 3: Minimal unlearning interventions)
# ----------------------------
# Demonstrate deletion regret and unlearning interventions on static baselines.

T, d = 400, 2
tau = 200  # Deletion time
deletion_size = 10  # Number of points to delete
deletion_set = set(range(tau - deletion_size, tau))  # Delete last 'deletion_size' points before tau

# Intervention parameters
intervention_alpha = 0.5  # For partial_reset: interpolate toward alpha * delta
intervention_beta = 0.8   # For decay: scale eigenvalues by beta

# Generate stationary stream
Xs_del, ys_del, wstars_del = stream_linear(T, d=d, drift=False, seed=0)

# Run algorithms WITHOUT unlearning (baseline)
ws_ogd_no_unlearn, L_ogd_no_unlearn = run_ogd(Xs_del, ys_del, eta0=0.6, R=5.0)
result_ons_no_unlearn = run_ons(Xs_del, ys_del, delta=1.0, eta=1.0, R=5.0)
ws_ons_no_unlearn, L_ons_no_unlearn = result_ons_no_unlearn[0], result_ons_no_unlearn[1]

# Run algorithms WITH unlearning (Step 3 interventions)
ws_ogd_unlearn, L_ogd_unlearn = run_ogd(
    Xs_del, ys_del, eta0=0.6, R=5.0,
    tau=tau, deletion_set=deletion_set
)
result_ons_unlearn_standard = run_ons(
    Xs_del, ys_del, delta=1.0, eta=1.0, R=5.0,
    tau=tau, deletion_set=deletion_set,
    intervention_type=None  # Standard curvature-aware deletion
)
ws_ons_unlearn_standard, L_ons_unlearn_standard = result_ons_unlearn_standard[0], result_ons_unlearn_standard[1]

# Run ONS with partial_reset intervention
result_ons_unlearn_partial = run_ons(
    Xs_del, ys_del, delta=1.0, eta=1.0, R=5.0,
    tau=tau, deletion_set=deletion_set,
    intervention_type="partial_reset",
    intervention_alpha=intervention_alpha
)
ws_ons_unlearn_partial, L_ons_unlearn_partial, As_partial = result_ons_unlearn_partial

# Run ONS with decay intervention
result_ons_unlearn_decay = run_ons(
    Xs_del, ys_del, delta=1.0, eta=1.0, R=5.0,
    tau=tau, deletion_set=deletion_set,
    intervention_type="decay",
    intervention_beta=intervention_beta
)
ws_ons_unlearn_decay, L_ons_unlearn_decay, As_decay = result_ons_unlearn_decay

# Compute deletion regret comparator (excludes deleted points)
w_star_del = hindsight_ridge_solution_with_deletions(Xs_del, ys_del, deletion_set, lam=1e-6)

# Deletion regret: regret against comparator that excludes deleted points
R_ogd_no_unlearn_del = cumulative_regret_static(L_ogd_no_unlearn, Xs_del, ys_del, w_star_del)
R_ons_no_unlearn_del = cumulative_regret_static(L_ons_no_unlearn, Xs_del, ys_del, w_star_del)
R_ogd_unlearn_del = cumulative_regret_static(L_ogd_unlearn, Xs_del, ys_del, w_star_del)
R_ons_unlearn_standard_del = cumulative_regret_static(L_ons_unlearn_standard, Xs_del, ys_del, w_star_del)
R_ons_unlearn_partial_del = cumulative_regret_static(L_ons_unlearn_partial, Xs_del, ys_del, w_star_del)
R_ons_unlearn_decay_del = cumulative_regret_static(L_ons_unlearn_decay, Xs_del, ys_del, w_star_del)

# Plot deletion regret comparison
plot_curves(
    [
        (R_ogd_no_unlearn_del, "OGD (no unlearning)"),
        (R_ogd_unlearn_del, "OGD (with unlearning)"),
    ],
    f"Deletion Regret: OGD (deletion at tau={tau})",
    "t", "Cumulative Regret"
)
plot_curves(
    [
        (R_ons_no_unlearn_del, "ONS (no unlearning)"),
        (R_ons_unlearn_standard_del, "ONS (standard unlearning)"),
        (R_ons_unlearn_partial_del, f"ONS (partial_reset α={intervention_alpha})"),
        (R_ons_unlearn_decay_del, f"ONS (decay β={intervention_beta})"),
    ],
    f"Deletion Regret: ONS Interventions (deletion at tau={tau}) for Stationary Stream",
    "t", "Cumulative Regret"
)

# Plot parameter shock at deletion time
param_shock_ogd = np.linalg.norm(ws_ogd_unlearn[tau+1] - ws_ogd_no_unlearn[tau+1])
param_shock_ons_standard = np.linalg.norm(ws_ons_unlearn_standard[tau+1] - ws_ons_no_unlearn[tau+1])
param_shock_ons_partial = np.linalg.norm(ws_ons_unlearn_partial[tau+1] - ws_ons_no_unlearn[tau+1])
param_shock_ons_decay = np.linalg.norm(ws_ons_unlearn_decay[tau+1] - ws_ons_no_unlearn[tau+1])
print(f"Parameter shock at tau={tau+1}:")
print(f"  OGD: {param_shock_ogd:.16f}")
print(f"  ONS (standard): {param_shock_ons_standard:.16f}")
print(f"  ONS (partial_reset): {param_shock_ons_partial:.16f}")
print(f"  ONS (decay): {param_shock_ons_decay:.16f}")

# %% [markdown]
# ### Experiment Results
# 
# The OGD and ONS algorithms predictably perform differently after the deletion events. 
# 
# The OGD algorithm, which uses first-order information for optimization, performs much better than the ONS method, which uses second-order information. The OGD algorithm converges back to the ideal regret curve somewhere within 50 episodes, but the ONS model consistently remains below the algorithms for the remainder of the simulation.

# %%
# ----------------------------
# Deletion experiments (Step 3: Minimal unlearning interventions)
# ----------------------------
# Demonstrate deletion regret and unlearning interventions on dynamic baselines.

T, d = 400, 2
tau = 200  # Deletion time
deletion_size = 10  # Number of points to delete
deletion_set = set(range(tau - deletion_size, tau))  # Delete last 'deletion_size' points before tau

# Intervention parameters
intervention_alpha = 0.5  # For partial_reset: interpolate toward alpha * delta
intervention_beta = 0.8   # For decay: scale eigenvalues by beta

# Generate drift stream
Xs_del, ys_del, wstars_del = stream_linear(T, d=d, drift=True, seed=0)

# Run algorithms WITHOUT unlearning (baseline)
ws_ogd_no_unlearn, L_ogd_no_unlearn = run_ogd(Xs_del, ys_del, eta0=0.6, R=5.0)
result_ons_no_unlearn = run_ons(Xs_del, ys_del, delta=1.0, eta=1.0, R=5.0)
ws_ons_no_unlearn, L_ons_no_unlearn = result_ons_no_unlearn[0], result_ons_no_unlearn[1]

# Run algorithms WITH unlearning (Step 3 interventions)
ws_ogd_unlearn, L_ogd_unlearn = run_ogd(
    Xs_del, ys_del, eta0=0.6, R=5.0,
    tau=tau, deletion_set=deletion_set
)
result_ons_unlearn_standard = run_ons(
    Xs_del, ys_del, delta=1.0, eta=1.0, R=5.0,
    tau=tau, deletion_set=deletion_set,
    intervention_type=None  # Standard curvature-aware deletion
)
ws_ons_unlearn_standard, L_ons_unlearn_standard = result_ons_unlearn_standard[0], result_ons_unlearn_standard[1]

# Run ONS with partial_reset intervention
result_ons_unlearn_partial = run_ons(
    Xs_del, ys_del, delta=1.0, eta=1.0, R=5.0,
    tau=tau, deletion_set=deletion_set,
    intervention_type="partial_reset",
    intervention_alpha=intervention_alpha
)
ws_ons_unlearn_partial, L_ons_unlearn_partial, As_partial = result_ons_unlearn_partial

# Run ONS with decay intervention
result_ons_unlearn_decay = run_ons(
    Xs_del, ys_del, delta=1.0, eta=1.0, R=5.0,
    tau=tau, deletion_set=deletion_set,
    intervention_type="decay",
    intervention_beta=intervention_beta
)
ws_ons_unlearn_decay, L_ons_unlearn_decay, As_decay = result_ons_unlearn_decay

# Compute deletion regret comparator (excludes deleted points)
w_star_del = hindsight_ridge_solution_with_deletions(Xs_del, ys_del, deletion_set, lam=1e-6)

# Deletion regret: regret against comparator that excludes deleted points
R_ogd_no_unlearn_del = cumulative_regret_static(L_ogd_no_unlearn, Xs_del, ys_del, w_star_del)
R_ons_no_unlearn_del = cumulative_regret_static(L_ons_no_unlearn, Xs_del, ys_del, w_star_del)
R_ogd_unlearn_del = cumulative_regret_static(L_ogd_unlearn, Xs_del, ys_del, w_star_del)
R_ons_unlearn_standard_del = cumulative_regret_static(L_ons_unlearn_standard, Xs_del, ys_del, w_star_del)
R_ons_unlearn_partial_del = cumulative_regret_static(L_ons_unlearn_partial, Xs_del, ys_del, w_star_del)
R_ons_unlearn_decay_del = cumulative_regret_static(L_ons_unlearn_decay, Xs_del, ys_del, w_star_del)

# Plot deletion regret comparison
plot_curves(
    [
        (R_ogd_no_unlearn_del, "OGD (no unlearning)"),
        (R_ogd_unlearn_del, "OGD (with unlearning)"),
    ],
    f"Deletion Regret: OGD (deletion at tau={tau})",
    "t", "Regret"
)
plot_curves(
    [
        (R_ons_no_unlearn_del, "ONS (no unlearning)"),
        (R_ons_unlearn_standard_del, "ONS (standard unlearning)"),
        (R_ons_unlearn_partial_del, f"ONS (partial_reset α={intervention_alpha})"),
        (R_ons_unlearn_decay_del, f"ONS (decay β={intervention_beta})"),
    ],
    f"Deletion Regret: ONS Interventions (deletion at tau={tau}) for Drift Stream",
    "t", "Regret"
)

# Plot parameter shock at deletion time
param_shock_ogd = np.linalg.norm(ws_ogd_unlearn[tau+1] - ws_ogd_no_unlearn[tau+1])
param_shock_ons_standard = np.linalg.norm(ws_ons_unlearn_standard[tau+1] - ws_ons_no_unlearn[tau+1])
param_shock_ons_partial = np.linalg.norm(ws_ons_unlearn_partial[tau+1] - ws_ons_no_unlearn[tau+1])
param_shock_ons_decay = np.linalg.norm(ws_ons_unlearn_decay[tau+1] - ws_ons_no_unlearn[tau+1])
print(f"Parameter shock at tau={tau+1}:")
print(f"  OGD: {param_shock_ogd:.16f}")
print(f"  ONS (standard): {param_shock_ons_standard:.16f}")
print(f"  ONS (partial_reset): {param_shock_ons_partial:.16f}")
print(f"  ONS (decay): {param_shock_ons_decay:.16f}")

# %% [markdown]
# Funny enough, the trend is reversed when we switch to the nonstationary stream. The OGD algorithm performs worse after processing a single deletion when the data stream is nonstationary.But the ONS method perfectly tracks the ideal.
# 
# This indicates that the second-order optimization method is a better route for nonstationary stream measurements, since it descends in the steepest direction in the Hessian norm.

# %%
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

# %%
def visualize_curvature_evolution(
    ws: np.ndarray,
    X: np.ndarray, 
    y: np.ndarray,
    tau: int,
    delta:  float = 1.0,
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

# %%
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

# %%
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

# %%
# Add this cell after your deletion experiments
# %% 
# ----------------------------
# Interactive Visualization
# ----------------------------
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Reuse your existing variables from the deletion experiment
# Using standard unlearning for dashboard (can also use partial_reset or decay)
fig_dashboard = create_unlearning_dashboard(
    ws_ons_no_unlearn, ws_ons_unlearn_standard,
    L_ons_no_unlearn, L_ons_unlearn_standard,
    R_ons_no_unlearn_del, R_ons_unlearn_standard_del,
    Xs_del, ys_del, tau, deletion_set
)
fig_dashboard.show()

# Single trajectory 3D visualization (standard intervention)
fig_3d = visualize_3d_trajectory(ws_ons_unlearn_standard, Xs_del, ys_del, tau)
fig_3d.show()

# Compare all intervention types in 3D
fig_3d_comparison = visualize_3d_trajectory_comparison(
    ws_trajectories=[
        ws_ons_unlearn_standard,
        ws_ons_unlearn_partial,
        ws_ons_unlearn_decay
    ],
    labels=['Standard', 'Partial Reset', 'Decay'],
    colors=['blue', 'green', 'purple'],
    X=Xs_del,
    y=ys_del,
    tau=tau
)
fig_3d_comparison.show()

# %%
def visualize_hessian_heatmap_animation(
    X:  np.ndarray,
    y: np.ndarray,
    ws: np.ndarray,
    tau: int,
    deletion_set: set[int],
    delta:  float = 1.0,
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
        cond = eigvals. max() / eigvals.min()
        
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
        fig.add_trace(go. Heatmap(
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
            args=[{"visible":  [False] * len(fig.data)}],
            label=f't={t}'
        )
        # Show current heatmaps
        step["args"][0]["visible"][2*i] = True      # A_t
        step["args"][0]["visible"][2*i + 1] = True  # invA_t
        step["args"][0]["visible"][-1] = True       # Condition number (always on)
        
        # Add annotation for current time on condition plot
        step["args"]. append({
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

# %%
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
    frames_to_plot = np. linspace(0, T-1, n_frames, dtype=int)
    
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
        eigvals, eigvecs = np. linalg.eigh(A)
        eigenvalues_1.append(eigvals[0])
        eigenvalues_2.append(eigvals[1])
        
        visible = (i == 0)
        
        # Scale eigenvectors by sqrt of eigenvalues for visualization
        scale_1 = np.sqrt(eigvals[0])
        scale_2 = np.sqrt(eigvals[1])
        
        # Current parameter location
        w_curr = ws[t]
        
        # Eigenvector 1 (smaller eigenvalue - less certain direction)
        fig.add_trace(go. Scatter(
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
        fig.add_trace(go. Scatter(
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
                "line":  {"color": "green", "width": 2, "dash": "dot"}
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

# %%
def visualize_hessian_geometry_with_gradients(
    X:  np.ndarray,
    y: np.ndarray,
    ws: np.ndarray,
    tau: int,
    deletion_set: set[int],
    delta: float = 1.0,
    n_frames:  int = 50,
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
    w0_range = np.linspace(ws[: , 0].min() - 1, ws[:, 0].max() + 1, grid_res)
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
        ellipse += ws[t: t+1]. T
        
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
            
            fig.add_trace(go. Scatter(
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
            fig.add_trace(go. Scatter(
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
                fig.add_trace(go. Scatter(x=[None], y=[None], visible=visible, showlegend=False))
    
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
        
        step["args"]. append({"title": title_text})
        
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

# %%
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
        eigenvector_angles[t] = np. arctan2(eigvecs[1, 0], eigvecs[0, 0]) * 180 / np.pi
        
        determinants[t] = np.linalg.det(A)
        traces[t] = np. trace(A)
    
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=(
            'Eigenvalue Evolution',
            'Eigenvector Orientation (deg)',
            'Determinant (volume scaling)',
            'Trace (sum of curvatures)'
        ),
        specs=[[{'type': 'scatter'}, {'type': 'scatter'}],
               [{'type':  'scatter'}, {'type': 'scatter'}]]
    )
    
    # Eigenvalues
    fig.add_trace(go.Scatter(
        x=np.arange(T), y=eigenvalues[: , 0],
        mode='lines', name='λ₁ (min)',
        line=dict(color='blue', width=2)
    ), row=1, col=1)
    
    fig.add_trace(go. Scatter(
        x=np. arange(T), y=eigenvalues[:, 1],
        mode='lines', name='λ₂ (max)',
        line=dict(color='red', width=2)
    ), row=1, col=1)
    
    # Fill between eigenvalues (spectral gap)
    fig.add_trace(go. Scatter(
        x=np. arange(T), y=eigenvalues[:, 1],
        mode='lines', line=dict(width=0),
        showlegend=False, hoverinfo='skip'
    ), row=1, col=1)
    
    fig.add_trace(go. Scatter(
        x=np. arange(T), y=eigenvalues[:, 0],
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
    fig. add_trace(go.Scatter(
        x=np.arange(T), y=traces,
        mode='lines', name='tr(A_t)',
        line=dict(color='orange', width=2)
    ), row=2, col=2)
    
    # Mark deletion event on all subplots
    for row in [1, 2]:
        for col in [1, 2]: 
            fig.add_vline(
                x=tau, line=dict(color='red', dash='dash', width=2),
                annotation_text='τ' if (row==1 and col==1) else '',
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

# %%
# %%
# ----------------------------
# Hessian Geometry Visualizations
# ----------------------------

# Use your existing deletion experiment data
tau = 200
intervention_type = "partial_reset"
intervention_alpha = 0.5
deletion_set = set(range(tau - 10, tau))

# 1. Heatmap animation
fig_heatmap = visualize_hessian_heatmap_animation(
    Xs_del, ys_del, ws_ons_no_unlearn, tau, deletion_set, delta=1.0, n_frames=50, intervention_type=intervention_type, intervention_alpha=intervention_alpha
)
fig_heatmap.show()

# 2. Eigenspace evolution
fig_eigenspace = visualize_eigenspace_evolution(
    Xs_del, ys_del, ws_ons_no_unlearn, tau, deletion_set, delta=1.0, n_frames=50, intervention_type=intervention_type, intervention_alpha=intervention_alpha
)
fig_eigenspace.show()

# 3. Geometry with gradients
fig_geometry = visualize_hessian_geometry_with_gradients(
    Xs_del, ys_del, ws_ons_no_unlearn, tau, deletion_set, delta=1.0, n_frames=50, intervention_type=intervention_type, intervention_alpha=intervention_alpha
)
fig_geometry.show()

# 4. Spectral fingerprint
fig_fingerprint = visualize_hessian_spectral_fingerprint(
    Xs_del, ys_del, ws_ons_no_unlearn, tau, deletion_set, delta=1.0, intervention_type=intervention_type, intervention_alpha=intervention_alpha
)
fig_fingerprint.show()

# %% [markdown]
# ### Comparison:  ONS vs OGD Hessian Geometry
# Compare how ONS adapts to curvature while OGD uses isotropic updates

# For OGD, we can visualize the "implicit" Hessian (identity matrix scaled by iteration)
fig_geometry_ogd = visualize_hessian_geometry_with_gradients(
    Xs_del, ys_del, ws_ogd_no_unlearn, tau, deletion_set, 
    delta=1.0,  # OGD doesn't accumulate curvature, so this stays isotropic
    n_frames=50
)
fig_geometry_ogd.update_layout(title='OGD Geometry (Isotropic)')
fig_geometry_ogd.show()

# %%



