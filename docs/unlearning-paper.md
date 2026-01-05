## Introduction
User privacy remains at top of mind for many machine learning researchers. Machine unlearning, specifically, aims to remove the influence of a user's data from a learned machine learning model. The goal of the problem is to approximate as closely as possible the model having never seen the unlearned data. This framing has motivated a growing literature on certified removal, approximate unlearning guarantees, and empirical deletion rules. Yet across these lines of work, there is a persistent assumption: the learner is defined solely by its parameters.

This paper argues that unlearning problem is underspecified for second-order optimizers. We study online convex optimization with adversarial deletions and contrast the behavior of first-order and second-order learners under identical deletion protocols. Empirically, we observe a sharp divide: first-order methods such as Online Gradient Descent reliably realign with their counterfactual retraining trajectories after deletions, exhibiting only transient deviations. In contrast, Online Newton Step (ONS) displays persistent hysteresis: regret and parameter trajectories diverge from the retraining comparator at deletion time and fail to reconverge, even when external performance remains stable.

We show that this behavior is not explained by residual information encoded in parameters or by changes in loss curvature. Instead, it arises from misalignment in the optimizer’s internal geometry. ONS maintains a curvature accumulator that aggregates second-order information over time, defining a time-varying metric that informs its subsequent states. Deletion creates a discontinuity between the realized metric and the second-order information that would have come from the event sequence sans unlearned data. Because the deletion request does not uniquely specify how this accumulated geometry should be rewritten, naive unlearning interventions only modify first-order information, leaving the model optimizing for the wrong problem.

We calculate three kinds of geometries: that of the loss surface prior to deletion, the loss surface post-deletion, and the internal geometry of the model state itself. For each class of aggregate, we then apply to interventions meant to stress test the dynamics of the state with reduced information.

We hypothesize that current definitions of certified unlearning are insufficient for stateful optimization. First-order methods are unlearned easily with parameter perturbation, but second-order methods require correcting a misaligned state. Unlearning in these cases requires *control* over optimizer memory, rather than one-shot updates or blunt geometric resets.
## Learning Dynamics of Second-Order Optimizers
We study online convex optimization under adversarial deletions, following the standard regret framework. At each round $t$, the learner selects parameters $w_t \in \mathcal W \subset \mathbb R^d$, observes a convex loss $\ell_t(w_t)$, and incurs loss $\ell_t(w_t)$. Periodically, an adversary issues deletion requests that remove the influence of a past example from the learner’s state.

Crucially, the learner’s state is not limited to the parameter vector $w_t$. Second-order methods maintain an additional internal object that accumulates information over time, $A_t$. Unlearning therefore acts not only on parameters, but on this internal optimizer state. In our analysis, we use a second-order preconditioner similar to the Hessian.
### Online Gradient Descent (OGD)
As a first-order baseline, we consider Online Gradient Descent as described by Cesa-Bianchi,  
$$
w_{t+1} = w_{t} - \eta \nabla \ell_{t}(w_t), \quad g_t = \nabla \ell_t(w_t).  
$$
We chose it specifically because of its lack of second-order information. The model state only retains first-order gradient information, which contrasts with those retaining second-order aggregates in the Newton Step.
### Online Newton Step (ONS)
For second-order learning, we study Online Newton Step (ONS). ONS maintains some second-order compression
$$
A_t = \lambda I + \sum_{s=1}^t g_s g_s^\top,  
$$
where $\lambda > 0$ ensures convexity.

It's important to note that our second-order compression is constructed from observed gradients, including those to be unlearned. The matrix defines a time-varying metric  
$$
|x|_{A_t}^2 = x^\top A_t x,  
$$
and induces the update  

$$
w_{t+1} = w_{t} - \eta A_t^{-1} g_t, \quad g_t = \nabla \ell_t(w_t).  
$$

Geometrically, ONS performs a steepest descent step in the metric defined by $A_t$. 
## Stress Testing Optimizers with Second-Order Muting
We consider three unlearning mechanisms applied at deletion time $\tau$.

**Standard Unlearning** is considered a kind of baseline. At deletion time, the gradients of the deletion are removed without updating the model state.

**Partial Reset** is applied to the eigenvalues of $A_t$ to uniformly push them toward 0.

**Exponential Decay** is similar to Partial Reset, except the eigenvalues are uniformly re-scaled according to a parameter $\beta.$

It's worth noting that the interventions act on the optimizer state, which is very different from acting on the loss function itself. Prior to the noise, the state still contains information from the counterfactual scenario (unlearned data is present) on which it was trained. The transformations are designed to test the performance of the model when this geometry (and information) is reduced.
## Comparators and Metrics
We evaluate performance relative to a comparator trained from a sample in which deleted examples were never observed. This comparator evolves dynamically after deletion, reflecting the fact that the correct post-deletion reference path is itself time-dependent.

We track regret relative to a static comparator, the single best model state in hindsight. Tracking error $|w_t - w_t^{(-U)}|$ measures the distance of the learned model from the empirical risk minimizer. This is used as a proxy for model performance. 

We also measure parameter shock, the difference in the learned and unlearned models. This is currently restricted to first-order information, meaning the weights at time $t.$ 

Finally, we track some of the spectral tendencies of the compressed second-order information. Because our estimate takes the form of a positive semidefinite matrix (approximating the Hessian), the aggregate contains information on the model's dynamics and curvature/structural information. 
## Results
### First-Order vs. Second-Order Recovery After Deletion
In stationary environments with a static comparator, OGD exhibits transient divergence in regret following deletion but reliably reconverges after a finite number of rounds. ONS behaves qualitatively differently. In the stationary setting, regret curves for the unlearned and counterfactual trajectories diverge at deletion and don't converge again, despite remaining bounded. 
![[Pasted image 20260104191935.png]]
### Spectral Growth Reflects Accumulated Gradient Energy, Not Loss Curvature
The condition number isn't necessarily a direct measure of curvature. It instead measures the sensitivity of the model state in any particular direction of the parameter space. Since the stationary stream has no curvature, the condition numbers converge to 1, which is a state of isotropy. 

The trace of $A_t$ grows approximately linearly in time for all ONS variants, reflecting the accumulation of squared gradient norms. The deletion events do not affect this trend, which continues to exhibit similar dynamics post-deletion.

![[Pasted image 20260104193032.png]]
### Geometric Stress Tests and the Condition Number
The biggest takeaway is that our deletion-time interventions worked. At the point $t=200$ where the the aggregates were muted, the sensitivities of the ONS treatments changed dramatically. The partial reset treatment shows a discrete jump in proportion to the reset parameter $\alpha,$ while the decay treatment experiences twice the variation of the ONS baselines, which reflects the uniform re-scaling of the Hessian.

This effects is substantial considering that the interventions have very different methods of blunting structural information. Partial reset moves eigenvalues toward $\lambda$, while decay rescales all eigenvalues uniformly. But neither of these interventions is equivalent to setting the aggregate state to that of the ideal optimizer. Instead, we use them to remove information from the aggregate. The question then becomes: does the parameter trajectory persist? The evidence suggests so.

![[Pasted image 20260104194435.png]]
![[Pasted image 20260104194443.png]]
### Internal Volatility Without Performance Degradation
The most interesting result appears when comparing internal model state to its performance,.

After deletion with reset or decay, parameter trajectories exhibit large, persistent volatility relative to the counterfactual path. Parameter shock increases substantially, particularly under decay. Despite this, tracking error and regret remain tightly aligned across all ONS variants.

This decoupling implies that there is no single state that yields ideal performance. Instead, there is some weakly-flat subspace of the parameter space that are equipotential in their risk. This aligns nicely with Ginart's notion of certified unlearning.

Deletion pushes the learner to a different location within this subspace while leaving performance intact.
## Discussion
We test the hypothesis that unlearned information may persist in the state of second-order optimizers and find substantial evidence in support of the claim. While second-order methods are popular for their quick adaptation to nonstationarity, this memory comes at the price of stickiness. Any unlearning intervention needs to modify the *whole* state: parameters and aggregate.

The experiments show that unlearning difficulty in second-order methods is not primarily a performance issue but a state alignment problem. Reducing stored geometry increases volatility without improving model inference, suggesting a class of equivalently sufficient solutions in parameter space.

This suggests a fundamental trade-off: richer optimizer state enables faster adaptation but increases path dependence under deletions. Effective unlearning in such systems requires principled control over optimizer memory, not merely parameter updates.

## Appendix

A.1: Cumulative Loss for the Stationary Data Stream
![[Pasted image 20260105124836.png]]
A.2: Static Regret for the Stationary Data Stream
![[Pasted image 20260105124936.png]]

A.3: Cumulative Regret for Drifting Data Stream
![[Pasted image 20260105124954.png]]

A.4: Static Regret for Drifting Data Stream
![[Pasted image 20260105125010.png]]

A.5: Tracking Error due to Drift
![[Pasted image 20260105125038.png]]

