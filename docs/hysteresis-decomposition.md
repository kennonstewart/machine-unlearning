Yep — these trends are coherent, and they’re basically screaming a single story:

**deletions are not just “data removal,” they’re a *state intervention*.**
First-order methods have *small state*. Second-order methods have *big state*. Big state = more things to repair.

That framing is exactly what you sketched in your “regime-switching OCO / unlearning as intervention” notes. 

## 1) Drifting regime: why both OGD and ONS show “hysteresis” in regret — but tracking error behaves differently

### OGD + drift

* **Regret hysteresis** after deletion: totally plausible. In drift, you’re measuring against a moving target (even if implicitly), and deletions create a comparator mismatch that can persist as a small offset.
* **Tracking error spike then rapid reconvergence**: this is the tell. It says:

  * the deletion causes an *instantaneous* state perturbation (parameter jump / gradient mismatch),
  * but the *dynamics* quickly return to the same tracking behavior as the “ideal” run.
    So OGD “forgets” the deletion *in the tracking sense* even if your regret metric still carries a persistent offset.

Interpretation: **your regret is integrating a small systematic difference that tracking error doesn’t care about** (or doesn’t resolve due to comparator definition). This is especially likely if:

* regret is computed against a particular comparator path that differs pre/post deletion,
* tracking error is computed against a time-varying comparator (or some projection of it) that quickly realigns once the dynamics match again.

### ONS + drift

* **Barely-worse hysteresis in regret** + **tracking error stationary except a sharp spike at deletion then immediate reconvergence**:

  * This says ONS is *excellent* at staying on the drifting manifold most of the time.
  * The deletion produces a **brief geometric shock** (since ONS has curvature state), but it re-stabilizes fast — *in tracking space*.

So in drift, second-order curvature “memory” is an asset most of the time, and the deletion is an isolated impulse that the algorithm damps out quickly.

## 2) The stationary + curvature reset interventions: what your results imply (and why decay/partial reset can look “bad”)

Your stationary ONS intervention results are the spiciest:

* **All four match until iteration ~200, then diverge**: that’s exactly what you’d see if

  * the *pre-deletion* trajectory is identical (same data, same updates),
  * the deletion induces a one-time perturbation,
  * and after that, small differences in how you treat curvature change the *effective step geometry*, giving different slopes.

* **ONS + unlearning + decay is worst; partial reset volatile; baseline/vanilla close together**:

  * This is classic “you touched the metric and it got moody.”
  * Decay/reset changes the conditioning of (A_t) (or its inverse), which changes the effective step sizes across directions.
  * If your decay is too aggressive or interacts badly with regularization, you can get **directional overshoot** or **noisy preconditioning**, i.e., volatility.

* **Parameter shock metrics recover quickly to 0, but decay/partial reset never converge / volatile**:

  * This strongly suggests your “parameter shock” statistic is measuring **parameter alignment**, not **curvature-state alignment**.
  * ONS can have (\theta_t) look fine while (A_t) stays off-manifold (or oscillatory), which then keeps feeding back into future steps.

* **Tracking error: all lines line up; no tracking gap for any treatment**:

  * This is actually great news: it says *despite* the curvature drama, everyone is tracking the comparator equally well.
  * Meaning: the volatility is mostly **internal geometry thrashing** that your tracking metric is insensitive to.
  * That’s consistent with stationary settings where the optimum is stable and many trajectories can track it similarly, even if their internal conditioning differs.

## 3) The hard-nosed diagnosis: you’re probably seeing “geometry hysteresis,” not “optimization failure”

Here’s the clean mental model:

* OGD state: (\theta_t)
* ONS state: ((\theta_t, A_t))

Deletion perturbs both. In stationary regimes, (\theta_t) can re-contract to the same basin, but (A_t) may not return unless you explicitly repair it *correctly*.

Your decay/partial reset interventions are *attempts* at repair, but they can easily become **mis-repair**:

* they destroy useful curvature structure,
* or they introduce time-varying conditioning that amplifies gradient noise.

That produces exactly what you described: same spikes, different slopes, volatility, and yet tracking remains fine.

## 4) What to do next (high leverage, no new theory required)

Two concrete checks will tell you immediately whether the above story is correct:

### A) Track curvature health directly

Log over time (especially around deletion):

* eigenvalues (or approximate spectrum via power iteration) of (A_t) / (A_t^{-1})
* condition number proxy: (\lambda_{\max}/\lambda_{\min})
* trace and Frobenius norm of (A_t)

Prediction:

* vanilla ONS: spectrum changes smoothly; deletion causes a spike then settles.
* decay/reset: spectrum will oscillate or drift (especially (\lambda_{\min}) collapsing or blowing up), matching your volatility.

### B) Decompose “regret hysteresis” into *comparator mismatch* vs *state mismatch*

Compute two regrets after deletion:

1. regret to “never saw deleted point” comparator (your current gold standard)
2. regret to a *shared* comparator that both runs can be fairly compared against post-deletion (e.g., a sliding-window oracle, or the same dynamic comparator path)

Prediction:

* OGD drift: the persistent regret gap shrinks a lot under comparator (2), confirming it’s mostly comparator-path mismatch.
* ONS stationary: regret gap persists even under (2), confirming it’s genuinely state/geometry hysteresis.