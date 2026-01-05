# %% [markdown]
# # Online Convex Optimization Notebook
# 
# A playground to play around with online convex optimization algorithms.

# %% [markdown]
# ### Two algorithms (baseline)
# 
# 1. **OGD (Online Gradient Descent) + projection**
#    One gradient per point, classic OCO workhorse.
# 
# 2. **FTRL / Online Ridge Regression (closed-form for squared loss)**
#    This is “Follow-The-Regularized-Leader” for least squares: at time (t), choose the minimizer of past losses + ridge penalty. It’s basically “cumulative ERM with regularization” and gives a very crisp baseline for regret plots.
# 
# > Formalize the meaning and benetits of online Ridge Regression. 

# %% [markdown]
# ### Starting out with a simple comparator baseline.
# 
# Use **online least squares** in (d=2) initially for geometry.
# 
# * Data stream: $(x_t, y_t)$, with $x_t \in \mathbb{R}^d$
# * Loss:
#   $$
#   \ell_t(w) = \tfrac12 (w^\top x_t - y_t)^2
#   $$
#   Optional: add boundedness by constraining $x_t$ and projecting $w_t$ onto an $\ell_2$ ball.
# 
# You’ll later swap in logistic regression once the plumbing works.
# 
# > Why would I want to swap in the logistic regression? Is it necessarily better? Or does it expand the theory to categorical random variables?

# %% [markdown]
# ### 1) Data generator (stationary + drifting regimes)
# 
# You want two modes from day one:
# 
# * **Stationary**: fixed ground truth $w^\star$, i.i.d. stream
# * **Drift**: $w^\star_t$ changes (slow drift or change-point)
# 

# %%
import numpy as np

def stream_linear(T, d=2, noise=0.1, drift=False, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(T, d))
    # Remove or comment out the normalization line:
    # X /= np.maximum(1e-12, np.linalg.norm(X, axis=1, keepdims=True))  # This forces a circle!

    if not drift:
        w_star = rng.normal(size=d)
        w_stars = np.repeat(w_star[None, :], T, axis=0)
    else:
        # slow sinusoidal drift
        base = rng.normal(size=d)
        direction = rng.normal(size=d)
        direction /= np.linalg.norm(direction)
        w_stars = np.array([base + 0.5*np.sin(2*np.pi*t/T)*direction for t in range(T)])

    y = np.sum(X * w_stars, axis=1) + noise * rng.normal(size=T)
    return X, y, w_stars


# %% [markdown]
# Doing diagnostic visualizations to verify the data stream works.

# %%
import matplotlib.pyplot as plt

# pull data
X_drift, y_drift, w_stars_drift = stream_linear(T=1000, d=2, drift=True)

X_stationary, y_stationary, w_stars_stationary = stream_linear(T=1000, d=2, drift=False)
# plot x and y data points
plt.scatter(X_drift[:, 0], X_drift[:, 1], c=y_drift, cmap='viridis')
plt.colorbar()
plt.scatter(w_stars_drift[:, 0], w_stars_drift[:, 1], c='red')
plt.title('Drift')
plt.show()

# plot x and y data points
plt.scatter(X_stationary[:, 0], X_stationary[:, 1], c=y_stationary, cmap='viridis')
plt.colorbar()
plt.scatter(w_stars_stationary[:, 0], w_stars_stationary[:, 1], c='red')
plt.title('Stationary')
plt.show()



# %%
def proj_l2_ball(w, R):
    norm = np.linalg.norm(w)
    if norm <= R:
        return w
    return (R / norm) * w

def run_ogd(X, y, eta0=0.5, R=5.0):
    T, d = X.shape
    w = np.zeros(d)
    ws = np.zeros((T, d))
    losses = np.zeros(T)

    for t in range(T):
        xt, yt = X[t], y[t]
        pred = w @ xt
        losses[t] = 0.5 * (pred - yt) ** 2

        grad = (pred - yt) * xt
        eta_t = eta0 / np.sqrt(t + 1)     # classic OCO schedule
        w = w - eta_t * grad
        w = proj_l2_ball(w, R)

        ws[t] = w

    return ws, losses

# %%
ws_drift, losses_drift = run_ogd(X_drift, y_drift, eta0=0.5, R=5.0)

ws_stationary, losses_stationary = run_ogd(X_stationary, y_stationary, eta0=0.5, R=5.0)

# %%
plt.plot(losses_drift)
plt.title('Losses for Drift Setting for Online Gradient Descent')
plt.xlabel('Time')
plt.ylabel('Loss')
plt.show()

# %%
plt.plot(losses_stationary)
plt.title('Losses for Stationary Setting for Online Gradient Descent')
plt.xlabel('Time')
plt.ylabel('Loss')
plt.show()

# %%
plt.scatter(ws_drift[:, 0], ws_drift[:, 1], c='red')
plt.title('Parameter Trajectory for Drift Setting for Online Gradient Descent')
plt.xlabel('Feature 1')
plt.ylabel('Feature 2')
plt.show()

# %%
plt.scatter(ws_stationary[:, 0], ws_stationary[:, 1], c='red')
plt.title('Parameter Trajectory for Stationary Setting for Online Gradient Descent')
plt.xlabel('Feature 1')
plt.ylabel('Feature 2')
plt.show()

# %%
plt.scatter(X_drift[:, 0], X_drift[:, 1], c=y_drift, cmap='viridis')
plt.colorbar()
plt.scatter(ws_drift[:, 0], ws_drift[:, 1], c='red')
plt.title('Parameter Trajectory for Drift Setting for Online Ridge Regression')
plt.xlabel('Feature 1')
plt.ylabel('Feature 2')
plt.show()

# %%
plt.scatter(X_stationary[:, 0], X_stationary[:, 1], c=y_stationary, cmap='viridis')
plt.colorbar()
plt.scatter(ws_stationary[:, 0], ws_stationary[:, 1], c='red')
plt.title('Parameter Trajectory for Stationary Setting for Online Ridge Regression')
plt.xlabel('Feature 1')
plt.ylabel('Feature 2')
plt.show()

# %% [markdown]
# ### 2) Online Ridge Regression
# Good news! The results for OGD demonstrates that the drift setting is working. The loss seems to oscillate in accordance with the drift.
# Similarly, the results for the stationary setting show loss that is consistently lower than that in the drift setting. This is expected, as the stationary setting is easier to learn.


# %% [markdown]
# #### (A) OGD + projection onto L2 ball
# 
# Update:
# $$
# w_{t+1} = \Pi_{|w|\le R}\left(w_t - \eta_t \nabla \ell_t(w_t)\right)
# $$
# with $\nabla \ell_t(w) = (w^\top x_t - y_t) x_t$.

# %% [markdown]
# **A) Cumulative loss**
# $$
# L_T = \sum_{t=1}^T \ell_t(w_t)
# $$
# 
# **B) Static regret vs best fixed $w$ in hindsight**
# Compute:
# $$
# w^\star_{\text{static}} = \arg\min_w \sum_{t=1}^T \ell_t(w)
# $$
# and regret:
# $$
# R_T = \sum_{t=1}^T \ell_t(w_t) - \sum_{t=1}^T \ell_t(w^\star_{\text{static}})
# $$

# %%
def run_ftrl_ridge(X, y, lam=1.0):
    T, d = X.shape
    A = lam * np.eye(d)
    b = np.zeros(d)

    ws = np.zeros((T, d))
    losses = np.zeros(T)

    # start at w0 = 0 (since b=0)
    w = np.zeros(d)

    for t in range(T):
        xt, yt = X[t], y[t]
        pred = w @ xt
        losses[t] = 0.5 * (pred - yt) ** 2
        ws[t] = w

        # incorporate (xt, yt) into next step's objective
        A += np.outer(xt, xt)
        b += xt * yt

        # solve A w = b (small d: direct solve is fine)
        w = np.linalg.solve(A, b)

    return ws, losses

# %% [markdown]
# # Online Ridge Regression
# Good news! The results for OGD demonstrates that the drift setting is working. The loss seems to oscillate in accordance with the drift. I also notice that the ORR experiences a regret trajectory in the drift setting. The first oscillation is very low, and in accordance with that of OGD, but the second oscillation is much higher and reaches 1.0.
# Similarly, the results for the stationary setting show loss that is consistently lower than that in the drift setting. This is expected, as the stationary setting is easier to learn. But similar to the drift setting, the ORR is outperformed by the OGD, though the regret does stay stable through the time horizon.

# %% [markdown]
# #### (A) OGD + projection onto L2 ball
# 
# Update:
# $$
# w_{t+1} = \Pi_{|w|\le R}\left(w_t - \eta_t \nabla \ell_t(w_t)\right)
# $$
# with $\nabla \ell_t(w) = (w^\top x_t - y_t) x_t$.

# %%
ws_drift, losses_drift = run_ftrl_ridge(X_drift, y_drift, lam=1.0)
ws_stationary, losses_stationary = run_ftrl_ridge(X_stationary, y_stationary, lam=1.0)

# %%
plt.plot(losses_drift)
plt.title('Losses for Drift Setting for Online Ridge Regression')
plt.xlabel('Time')
plt.ylabel('Loss')
plt.show()

# %%
plt.plot(losses_stationary)
plt.title('Losses for Stationary Setting for Online Ridge Regression')
plt.xlabel('Time')
plt.ylabel('Loss')
plt.show()

# %%
plt.scatter(ws_stationary[:, 0], ws_stationary[:, 1], c='red')
plt.title('Parameter Trajectory for Stationary Setting for Online Ridge Regression')
plt.xlabel('Feature 1')
plt.ylabel('Feature 2')
plt.show()

# %%
plt.scatter(ws_drift[:, 0], ws_drift[:, 1], c='red')
plt.title('Parameter Trajectory for Drift Setting for Online Ridge Regression')
plt.xlabel('Feature 1')
plt.ylabel('Feature 2')
plt.show()

# %%
plt.scatter(X_stationary[:, 0], X_stationary[:, 1], c=y_stationary, cmap='viridis')
plt.colorbar()
plt.scatter(ws_stationary[:, 0], ws_stationary[:, 1], c='red')
plt.title('Parameter Trajectory for Stationary Setting for Online Ridge Regression')
plt.xlabel('Feature 1')
plt.ylabel('Feature 2')
plt.show()

# %%
plt.scatter(X_stationary[:, 0], X_stationary[:, 1], c=y_stationary, cmap='viridis')
plt.colorbar()
plt.scatter(ws_drift[:, 0], ws_drift[:, 1], c='red')
plt.title('Parameter Trajectory for Drift Setting for Online Ridge Regression')
plt.xlabel('Feature 1')
plt.ylabel('Feature 2')
plt.show()
# %% [markdown]
# ### 3) Metrics to compute every run (keep it simple but rigorous)
# 
# **A) Cumulative loss**
# $$
# L_T = \sum_{t=1}^T \ell_t(w_t)
# $$
# 
# **B) Static regret vs best fixed (w) in hindsight**
# Compute:
# $$
# w^\star_{\text{static}} = \arg\min_w \sum_{t=1}^T \ell_t(w)
# $$
# and regret:
# $$
# R_T = \sum_{t=1}^T \ell_t(w_t) - \sum_{t=1}^T \ell_t(w^\star_{\text{static}})
# $$
# 
# For squared loss:

# %%
def hindsight_ridge_solution(X, y, lam=1e-6):
    T, d = X.shape
    A = X.T @ X + lam * np.eye(d)
    b = X.T @ y
    return np.linalg.solve(A, b)

def cumulative_regret(losses, X, y, w_star):
    # comparator losses
    preds = X @ w_star
    comp_losses = 0.5 * (preds - y) ** 2
    return np.cumsum(losses) - np.cumsum(comp_losses)

# %%
w_star = hindsight_ridge_solution(X_drift, y_drift, lam=1e-6)

w_star_stationary = hindsight_ridge_solution(X_stationary, y_stationary, lam=1e-6)
# %%
cumulative_regret(losses_drift, X_drift, y_drift, w_star)
cumulative_regret(losses_stationary, X_stationary, y_stationary, w_star_stationary)

# %%
plt.plot(cumulative_regret(losses_drift, X_drift, y_drift, w_star))
plt.plot(cumulative_regret(losses_stationary, X_stationary, y_stationary, w_star_stationary))
plt.title('Cumulative Regret for Drift and Stationary Setting for Online Ridge Regression')
plt.xlabel('Time')
plt.ylabel('Regret')
plt.legend(['Drift', 'Stationary'])
plt.show()

# %% [markdown]
# When comparing the cumulative regret for both drift and stationary settings, we see that cumulative regret starts at 0 and remains at such for the distribution. But the drift setting actually dips below the static regret line before coming back up and ending at 0. It actually looks like a parabola. But I don't know how to interpret this. Naive interpretation suggests that the drift setting is when the algorithm actually performs better. I'm skeptical.
# %% [markdown]
# **C) Tracking error for drift runs**
# $$
# |w_t - w_t^\star|
# $$
# (Only meaningful when you generate $w_t^\star$.)

# %%
def tracking_error(ws, w_stars):
    return np.linalg.norm(ws - w_stars, axis=1)
def hindsight_ogd_solution(X, y):
    return np.mean(X, axis=0)
# %%
w_star = hindsight_ogd_solution(X_drift, y_drift)

w_star_stationary = hindsight_ogd_solution(X_stationary, y_stationary)
# %%
cumulative_regret(losses_drift, X_drift, y_drift, w_star)
cumulative_regret(losses_stationary, X_stationary, y_stationary, w_star_stationary)

# %%
plt.plot(cumulative_regret(losses_drift, X_drift, y_drift, w_star))
plt.plot(cumulative_regret(losses_stationary, X_stationary, y_stationary, w_star_stationary))
plt.title('Cumulative Regret for Drift and Stationary Setting for Online Gradient Descent')
plt.xlabel('Time')
plt.ylabel('Cumulative Regret')
plt.legend(['Drift', 'Stationary'])
plt.show()

# %% [markdown]
# The results for the OGD look consistently strong. Both drift and stationary distributions have a negative regret trajectory. The drift setting has a dip in its trajectory, while the stationary setting has a more linear trajectory. This is unexpected, as the stationary setting should be easier to learn.

# %%
def tracking_error(ws, w_stars):
    return np.linalg.norm(ws - w_stars, axis=1)

# %%
plt.plot(tracking_error(ws_drift, w_stars_drift))
plt.title('Tracking Error for Drift Setting for Online Ridge Regression')
plt.xlabel('Time')
plt.ylabel('Tracking Error')
plt.show()

# %%
plt.plot(tracking_error(ws_stationary, w_stars_stationary))
plt.title('Tracking Error for Stationary Setting for Online Ridge Regression')
plt.xlabel('Time')
plt.ylabel('Tracking Error')
plt.show()

# %%
plt.plot(cumulative_regret(losses_drift, X_drift, y_drift, w_star))
plt.plot(cumulative_regret(losses_stationary, X_stationary, y_stationary, w_star_stationary))
plt.title('Cumulative Regret for Drift and Stationary Setting for Online Ridge Regression')
plt.xlabel('Time')
plt.ylabel('Regret')
plt.show()


# %%
# %% [markdown]
# ### 4) Visualizations (minimal set that teaches you something)
# 
# 1. **Cumulative loss** over time (two curves)
# 2. **Static regret** over time (two curves)
# 3. In (d=2): **parameter trajectory** plot of $w_t$ for each algorithm
#    (Optional: overlay $w_t^\star$ in drift runs.)
# 
# Keep a multi-seed wrapper for confidence bands later, but don’t start with that.
# 
# ---
# 
# ### 5) Sanity checks so you don’t gaslight yourself with plots
# 
# * Stationary setting: regret should grow sublinearly for OGD with $\eta_t \propto 1/\sqrt{t}$.
# * FTRL-ridge should look very stable and typically beat OGD on squared loss.
# * Drift setting: static regret may look ugly; tracking error becomes more meaningful.
# 
# ---
# 
# ## What this baseline sets you up for next
# 
# Once this works, the next two “obvious extensions” are:
# 
# * Add **SGD** as “buffered sampling from past” vs “latest point only” (you’ll have to define it carefully).
# * Add an **unlearning intervention** by removing a subset of points and measuring “regret recovery” or “trajectory divergence” (your later unlearning framing).
# 
# If you want to keep everything maximally OCO-faithful, the next algorithm after these two is **Online Newton Step (ONS)** (curvature-aware, very relevant to your paper), but it’s worth adding only after the loss/regret plumbing is correct.
# 

# %% [markdown]
# 


