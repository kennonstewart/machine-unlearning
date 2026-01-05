# %%
# oco_clean.py
# A clean OCO playground: OGD + FTRL-Ridge + Online Newton Step (ONS)
# Designed to be copied into a Jupyter notebook cell-by-cell or run as a script.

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
) -> tuple[np.ndarray, np.ndarray]:
    """
    Online Gradient Descent with projection onto L2 ball.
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
) -> tuple[np.ndarray, np.ndarray]:
    """
    Online Newton Step (ONS) with Mahalanobis projection onto L2 ball.

    Standard ONS form:
      A_0 = delta I
      A_t = A_{t-1} + g_t g_t^T
      w_{t+1} = Π_{W}^{A_t} ( w_t - (eta) * A_t^{-1} g_t )

    We maintain invA via Sherman–Morrison to avoid matrix inversion every step.
    """
    T, d = X.shape
    w = np.zeros(d)

    A = delta * np.eye(d)
    invA = (1.0 / delta) * np.eye(d)

    ws = np.zeros((T, d))
    losses = np.zeros(T)

    for t in range(T):
        loss, grad = squared_loss_and_grad(w, X[t], y[t])
        losses[t] = loss
        ws[t] = w

        # Update A and invA with rank-1 update: A <- A + g g^T
        g = grad.reshape(-1, 1)
        denom = 1.0 + (g.T @ invA @ g).item()
        invA = invA - (invA @ g @ g.T @ invA) / denom
        A = A + (g @ g.T)

        # Newton-like step
        step = eta * (invA @ grad)
        v = w - step

        # Mahalanobis projection with metric A (not invA!)
        w = mahalanobis_proj_l2_ball(v, A, R)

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
# I simulate a dataset to compare the performance of Online Gradient Descent and the Online Newton Step algorithms on the basis of loss. The performance of the algorithms is measured in cumulative loss and regret against some comparator.
# 
# In this particular experiment, comparator was static, meaning that it was the ERM of the data in hindsight. The data stream against which the models were compared was changed from drift terms versus a model of fixed parameters.
# 
# The change in performance when changing tendencies of the data stream was very distinct. Notably, the Online Newton Step (ONS) performed much better when the stream displayed some sort of drifting parameters. 
# 
# On the contrary, the OGD method worked much better when the stream parameters were fixed. This is an area where the ONS method struggled, exeriencing a regret curve that was linear in $T.$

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
ws_ons_s, L_ons_s = run_ons(Xs, ys, delta=1.0, eta=1.0, R=5.0)

ws_ogd_d, L_ogd_d = run_ogd(Xd, yd, eta0=0.6, R=5.0)
ws_ons_d, L_ons_d = run_ons(Xd, yd, delta=1.0, eta=1.0, R=5.0)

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
    "t", "Σ loss"
)
plot_curves(
    [(R_ogd_s, "OGD"), (R_ons_s, "ONS")],
    "Static Regret (Stationary)",
    "t", "Regret"
)

plot_curves(
    [(np.cumsum(L_ogd_d), "OGD"), (np.cumsum(L_ons_d), "ONS")],
    "Cumulative Loss (Drift)",
    "t", "Σ loss"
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
# In the last two cells, we calculate the trajectory of the parameters over the duration of the simulation. In the stationary case, the parameter values were most stable in the OGD algorithm. They appear to have quickly found the correct parameter values.
# 
# The ONS method, though, struggled with the fixed comparator weights. It finds the general area of the global optimum, but never quite settles on it as strongly as the OGD algorithm.
# 
# ### Tracking Error in the Stationary and Nonstationary Regimes
# 
# The tracking error was the difference in weight between the true and estimated weights. In the nonstationary regime, the tracking error remains low throughout the simulation. The OGD struggled in the nonstationary scenario and even experienced late(r)-stage increases in tracking error.
# 
# ### Analyzing Static Regret
# 
# In the nonstationary regime, there are indications that static regret isn't the strongest choice in comparator. The regret curves seem to follow a wave-like pattern (though regret remains consistently negative). I wonder whether the dynamic comparator horizon can be determined on the period of the waves in regret.


