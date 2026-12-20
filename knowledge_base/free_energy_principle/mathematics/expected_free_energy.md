---
title: "Expected Free Energy: Planning, Curiosity, and Goal-Directed Behavior"
type: mathematical_concept
status: active
created: 2025-01-01
updated: 2025-02-06
tags:
  - free_energy_principle
  - expected_free_energy
  - active_inference
  - planning
  - exploration_exploitation
  - epistemic_value
  - pragmatic_value
semantic_relations:
  - type: foundation
    links:
      - "[[core_principle|Core Principle]]"
      - "[[variational_free_energy|Variational Free Energy]]"
  - type: implements
    links:
      - "[[knowledge_base/free_energy_principle/cognitive/decision_making|Decision Making]]"
      - "[[knowledge_base/free_energy_principle/AGENTS|Agent Architectures]]"
  - type: relates
    links:
      - "[[knowledge_base/free_energy_principle/cognitive/attention|Attention]]"
      - "[[knowledge_base/free_energy_principle/cognitive/learning|Learning]]"
      - "[[information_geometry|Information Geometry]]"
---

# Expected Free Energy: Planning, Curiosity, and Goal-Directed Behavior

## Introduction

While variational free energy (VFE) governs perception (what the agent believes now), **expected free energy** (EFE) governs planning and action selection (what the agent expects to happen under different courses of action). EFE is the quantity that active inference agents minimize when selecting policies -- sequences of actions extending into the future.

The objective trades off expected information gain against expected log preference.
[[knowledge_base/free_energy_principle/mathematics/variational_free_energy|Variational free energy]]
instead conditions on observations already seen. The
[[knowledge_base/mathematics/expected_free_energy|mathematics reference]] maps this convention to
the executable policy score.

## Definition

### The Expected Free Energy

For a policy $\pi$, propagate the current belief using its actions. At future time $\tau$,
the predictive joint is $J_\pi(o,s)=q(s_\tau=s\mid\pi)A(o\mid s)$, where $A$ is the observation
likelihood and the already observed history is implicit. In the equations below $q_\pi(s)$,
$q_\pi(o)$, and $q_\pi(s\mid o)$ come from this same joint. The normalized outcome preference
$p^*(o)$ is not the predicted outcome distribution. Define the *target* joint
$\widetilde p_\pi(o,s)=p^*(o)q_\pi(s\mid o)$ and the score

```math
G(\pi,\tau)=\mathbb E_{J_\pi}\big[\ln q_\pi(s)-\ln\widetilde p_\pi(o,s)\big],
\qquad G(\pi)=\sum_\tau G(\pi,\tau).
```

Future observations are averaged over, not fixed at measured values. The first log term
uses the predicted state distribution, not the posterior conditioned on each imagined
observation. This is not an expectation of ordinary observed-data VFE.

### Policy Selection

A common policy distribution is proportional to $P_0(\pi)e^{-\beta G(\pi)}$, where
$P_0$ is the policy prior and $\beta$ is inverse temperature. For a uniform prior, the
distribution approaches uniformity as $\beta\to0$ and concentrates on policies of minimum
EFE as $\beta\to\infty$. The runtime can also discount the sum and aggregate policies that
share a first action; see the mathematics reference above.

## Primary Decompositions

### Decomposition 1: Epistemic and Pragmatic Value

Substituting the target factorization gives:

```math
G = -\mathbb E_{q_\pi(o)}[\ln p^*(o)] -
     \mathbb E_{q_\pi(o)}[D_{\rm KL}(q_\pi(s\mid o)\,\|\,q_\pi(s))].
```

The first term is the cross-entropy (negative expected log preference). The second is
negative expected information gain: at equal expected log preference, more informative
observations lower the score. High state uncertainty alone does not imply information
gain; the predicted observations must distinguish among those states.

### Decomposition 2: Risk and Ambiguity

Bayes' rule gives $\ln q_\pi(s)-\ln q_\pi(s\mid o)=\ln q_\pi(o)-\ln A(o\mid s)$
on the support of $J_\pi$. Hence

```math
G = \underbrace{D_{\rm KL}(q_\pi(o)\,\|\,p^*(o))}_{\text{risk}}
    + \underbrace{\mathbb E_{q_\pi(s)}[H(A(\cdot\mid s))]}_{\text{ambiguity}}.
```

Risk compares predicted and preferred *outcome* distributions, not state distributions.
Ambiguity is the conditional entropy of observations given states. At fixed $J_\pi$,
changing preferences changes risk but not ambiguity.

### Decomposition 3: Mutual Information and Cross-Entropy (Alternative)

$G=\mathrm{CE}(q_\pi(o),p^*)-I_{J_\pi}(s;o)$. The marginal entropy cancels between
$\mathrm{CE}=\text{risk}+H(q_\pi(o))$ and $I_{J_\pi}=H(q_\pi(o))-\text{ambiguity}$.
Information gain is a diagnostic, not a third term to subtract from risk plus ambiguity.

## EFE in Discrete State Spaces

### Practical Computation

Use `B[s_next, s_prev, action]` to propagate a state belief and `A[o, s]` to predict
outcomes. Interpret `softmax(C)` as the preferred outcome law $p^*$. The exact
decomposition gives the two finite sums:

```text
risk      = sum_o q(o|pi) [ln q(o|pi) - ln p*(o)]
ambiguity = -sum_s q(s|pi) sum_o A(o|s) ln A(o|s)
```

The implementation evaluates these sums on their positive support. Zero-mass
terms contribute zero. For every positive predicted probability, it computes
$\ln p^*(o)$ directly from the logits using a shifted log-softmax. For example,
with $C=(0,-1000)$ the second preferred probability rounds to zero in double
precision, yet its negative log probability rounds to 1000 nats. A positive predicted
mass $p$ on that outcome contributes approximately $p(\ln p+1000)$ to risk.
See the
[[knowledge_base/mathematics/expected_free_energy#Implementation|runtime scoring conventions]]
for the full calculation, including the entropy term.

### Binary worked example

Let $s_0,s_1,o_0,o_1\in\{0,1\}$. The prior over $s_0$ is $(0.7,0.3)$ and the likelihood
(rows are outcomes, columns are states) is $A=\begin{pmatrix}0.9&0.3\\0.1&0.7\end{pmatrix}$.
Observe $o_0=1$ before choosing the next action. Its joint masses are $0.07$ and $0.21$,
so $p(o_0=1)=0.28$ and the posterior is $(0.25,0.75)$.

**VFE:** For a belief $r$ over $s_0$, the fixed-observation objective is
$F(r;1)=\sum_s r(s)\ln[r(s)/(A(1\mid s)p(s))]$. At the posterior both ratios are
$1/0.28$, giving $F=-\ln(0.28)$, the surprise of what was actually observed. Neither a
future policy nor an outcome preference appears in this calculation.

**EFE:** For the one-step policies `stay` (identity) and `swap` (exchange the states),
propagate $(0.25,0.75)$ and enumerate $J_\pi(o,s)=A(o\mid s)q_\pi(s)$:

| Policy | $J(0,0)$ | $J(0,1)$ | $J(1,0)$ | $J(1,1)$ | $q_\pi(o_1)$ |
|---|---:|---:|---:|---:|---|
| stay | 0.225 | 0.225 | 0.025 | 0.525 | (0.45, 0.55) |
| swap | 0.675 | 0.075 | 0.075 | 0.175 | (0.75, 0.25) |

For `swap`, when $p^*=(0.75,0.25)$, risk is zero. With
$h(x)=-x\ln x-(1-x)\ln(1-x)$, ambiguity is $0.75h(0.1)+0.25h(0.7)$ and information
gain is $h(0.25)$ minus this ambiguity. Both EFE decompositions give the ambiguity.
Changing only the preference to $(0.25,0.75)$ gives `swap` a risk of $0.5\ln 3$; its
ambiguity, information gain, and the original VFE stay the same. `swap` has lower EFE
before the change; `stay` has lower EFE afterwards.

**GFE:** Generalized free energy includes future outcomes among the latent variables of
a variational objective (Parr & Friston, 2019). To illustrate this in a finite model,
use $p^*(o_1)$ as the likelihood of an auxiliary observed indicator $y=1$ given $o_1$.
The resulting objective for a trial joint $R(o_1,s_1)$, with $o_0=1$ and $y=1$ fixed, is

```math
\mathcal F(R,\pi)
= -\ln 0.28 + \sum_{o,s} R(o,s)\ln\frac{R(o,s)}{J_\pi(o,s)p^*(o)}
= -\ln 0.28-\ln Z_\pi+D_{\rm KL}\!\left[R\,\middle\|\,J_\pi p^*/Z_\pi\right],
\qquad Z_\pi=\sum_{o,s}J_\pi(o,s)p^*(o).
```

Here $\pi$ enters through $J_\pi$. Preferences change both $Z_\pi$ and the optimal
future joint $R=J_\pi p^*/Z_\pi$. For `swap`, $Z_\pi$ changes from $0.625$ to $0.375$.
Even at the fixed trial joint $R=J_\pi$, the future term is cross-entropy, not the
cross-entropy minus information gain of EFE. This is one explicit preference-factor
model, not an identification of GFE with either EFE or an average of observed-data VFE.

The [binary regression](../../../code/tests/test_math_oracles.py) enumerates the cells
independently for both preferences and checks observed VFE and the executable policy
score. The package does not provide a generalized free energy solver for this joint
inference over states and future outcomes; the GFE calculation here is analytical.

### Example: T-Maze Task

The T-maze is the canonical example for demonstrating EFE-driven behavior:

**Setup**:
- A rat is at the center of a T-shaped maze
- A reward (food) is at one end (left or right, randomly assigned)
- A cue at the bottom of the T indicates which arm has the reward
- The rat can: go left, go right, or go to the cue location

**State factors**:
- Location: {center, left, right, cue}
- Reward location: {left, right} (hidden, does not change)

**The EFE predicts**:
1. **First move**: The rat goes to the cue location (epistemic value dominates -- it gains information about reward location)
2. **Second move**: The rat goes to the rewarded arm (pragmatic value dominates -- uncertainty is resolved, now pursue reward)

This reproduces the simulated behavior reported by Friston et al. (2015) and illustrates the natural exploration-then-exploitation sequence.

## EFE for Continuous State Spaces

### Formulation

For continuous states and observations:

```
G(pi, tau) = integral integral q(o, s | pi) [ln q(s | pi) - ln (p*(o) q(s | o, pi))] do ds
```

Under linear-Gaussian assumptions, with predicted outcomes `N(mu_o, Sigma_o)` under the policy, preferred outcomes `N(mu_C, Sigma_C)` with precision `Pi_C = Sigma_C^{-1}`, and likelihood covariance `Sigma_{o|s}`:

```
G(pi, tau) = 1/2 * [tr(Pi_C * Sigma_o) + (mu_o - mu_C)^T * Pi_C * (mu_o - mu_C)]
             - 1/2 * ln|Sigma_o| + 1/2 * ln|Sigma_{o|s}| + const
```

Where:
- The bracketed terms plus the preference normalization constant give the cross-entropy.
- The two log determinants together give `-I[o;s]`. To read the formula as risk plus
  ambiguity instead, include `-1/2 ln|Sigma_o|` in the risk and `1/2 ln|Sigma_{o|s}|`
  in the ambiguity, with their respective constants.

### Connection to KL Control

In the continuous case, EFE minimization is closely related to **KL control** (Todorov, 2009):

```
min_pi D_KL[q(tau | pi) || p(tau)]
```

Where `tau` denotes trajectories and `p(tau)` encodes the desired trajectory distribution. This connection bridges active inference with optimal control theory and the linearly-solvable MDP framework.

## Relationship to Other Frameworks

### EFE vs. Reward Maximization

| Aspect | EFE Minimization | Reward Maximization |
|--------|-----------------|-------------------|
| Objective | `min_pi G(pi)` | `max_pi E[sum_t R_t]` |
| Information seeking | Intrinsic (epistemic value) | Requires explicit bonus |
| Goal specification | Prior preferences `p*(o)` | Reward function `R(s,a)` |
| Special case | Negative expected log preference if information gain is zero | - |
| Temporal horizon | Finite (planning horizon) | Can be infinite |
| Discount factor | Optional in the runtime's policy sum | Can be explicit |

### EFE vs. Information-Theoretic Exploration

EFE is related to several information-theoretic exploration bonuses (see Millidge et al., 2021):

- **Intrinsic motivation** (Schmidhuber): Learning progress ~ rate of change of epistemic value
- **Empowerment** (Klyubin et al.): Channel capacity between actions and states ~ epistemic value
- **Curiosity** (Pathak et al.): Prediction error ~ special case of information gain
- **Count-based exploration**: Visitation counts ~ implicit uncertainty reduction

The advantage of EFE is that these are not ad-hoc bonuses added to a reward signal -- they emerge from a single principled objective.

### EFE vs. Bayesian Experimental Design

The epistemic component of EFE is formally equivalent to **Bayesian experimental design** (Lindley, 1956):

```
a* = argmax_a E_{p(o|a)}[D_KL[p(s|o,a) || p(s)]]
```

Choose the action (experiment) that maximizes expected information gain about hidden states. EFE extends this by adding the pragmatic component -- the agent seeks information AND pursues goals simultaneously.

## Sophisticated Inference

Standard EFE assumes the agent selects a full policy at the current time step and executes it open-loop. **Sophisticated inference** (Friston et al., 2021) extends this to closed-loop planning where the agent considers how it will update beliefs at each future step:

```
G_sophisticated(pi, tau) = E_{q(o_tau|pi)}[G(pi, tau+1, o_tau)]
```

The agent recursively imagines:
1. What it would observe at time tau
2. How it would update beliefs given those observations
3. What it would then do at time tau+1
4. And so on, to the planning horizon

This produces **tree-search** behavior -- the agent builds a decision tree of possible future trajectories and evaluates each. Sophisticated inference is more computationally expensive but captures the recursive nature of human planning.

## Temporal Depth and Habit Formation

### Temporal Depth

The planning horizon `T` determines how far into the future the agent considers:

```
G(pi) = sum_{tau=t+1}^{T} G(pi, tau)
```

Deeper temporal planning (larger T):
- More computationally expensive
- Enables more strategic behavior
- Can discover distal rewards

Shallow planning (small T):
- Computationally cheap
- Myopic behavior
- Fast but potentially suboptimal

### Habit Formation

As policies are repeatedly selected and confirmed, the agent can **amortize** policy selection:

```
E(pi) = -gamma * G(pi) + ln P_habit(pi)
```

Where `P_habit(pi)` is a learned prior over policies based on past successes. Initially, EFE dominates (deliberative control). Over time, the habit prior strengthens (automatic behavior).

This corresponds to the transition from **model-based** to **model-free** control in neuroscience -- from deliberative planning (prefrontal cortex) to habitual responding (basal ganglia).

## Open Questions

1. **Computational complexity**: How do biological agents compute EFE efficiently? The full computation scales exponentially with planning horizon and state space size.

2. **Monte Carlo approximations**: Can EFE be estimated with particle methods for continuous, high-dimensional problems? Recent work on "contrastive active inference" addresses this.

3. **Credit assignment**: How should EFE be decomposed across time steps for learning? This relates to the temporal difference learning problem in RL.

4. **Multi-agent EFE**: How should EFE be formulated when multiple agents interact? Each agent must model other agents' EFE computations (recursive modeling).

5. **Relationship to empowerment**: Is the epistemic component of EFE related to or distinct from empowerment (channel capacity between actions and future states)?

## See also

- [[knowledge_base/mathematics/expected_free_energy|Expected Free Energy]]

## References

- Friston, K., Rigoli, F., Ognibene, D., Mathys, C., FitzGerald, T., & Pezzulo, G. (2015). Active inference and epistemic value. *Cognitive Neuroscience*, 6(4), 187-214.
- Friston, K., FitzGerald, T., Rigoli, F., Schwartenbeck, P., & Pezzulo, G. (2017). Active inference: a process theory. *Neural Computation*, 29(1), 1-49.
- Da Costa, L., Parr, T., Sajid, N., Veselic, S., Neacsu, V., & Friston, K. (2020). Active inference on discrete state-spaces: a synthesis. *Journal of Mathematical Psychology*, 99, 102447.
- Friston, K., Da Costa, L., Hafner, D., Hesp, C., & Parr, T. (2021). Sophisticated inference. *Neural Computation*, 33(3), 713-763.
- Millidge, B., Tschantz, A., & Buckley, C. L. (2021). Whence the expected free energy? *Neural Computation*, 33(2), 447-482.
- Lindley, D. V. (1956). On a measure of the information provided by an experiment. *The Annals of Mathematical Statistics*, 27(4), 986-1005.
- Todorov, E. (2009). Efficient computation of optimal actions. *Proceedings of the National Academy of Sciences*, 106(28), 11478-11483.
- Parr, T., & Friston, K. J. (2019). Generalised free energy and active inference. *Biological Cybernetics*, 113(5-6), 495-513.
- Parr, T., Pezzulo, G., & Friston, K. J. (2022). *Active Inference: The Free Energy Principle in Mind, Brain, and Behavior*. MIT Press.
- Sajid, N., Ball, P. J., Parr, T., & Friston, K. J. (2021). Active inference: demystified and compared. *Neural Computation*, 33(3), 674-712.
- Tschantz, A., Baltieri, M., Seth, A. K., & Buckley, C. L. (2020). Scaling active inference. In *2020 International Joint Conference on Neural Networks (IJCNN)* (pp. 1-8). IEEE.
