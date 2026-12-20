---
title: Expected Free Energy
type: mathematical_concept
status: stable
created: 2024-03-20
tags:
- mathematics
- active-inference
- decision-theory
- information-theory
msc:
- 62F15
- 94A17
- 68T05
semantic_relations:
  - type: foundation
    links:
      - "[[free_energy_principle]]"
      - "[[information_theory]]"
      - "[[decision_theory]]"
  - type: implements
    links:
      - "[[active_inference]]"
      - "[[policy_selection]]"
      - "[[exploration_exploitation]]"
  - type: related
    links:
      - "[[variational_free_energy]]"
      - "[[kl_divergence]]"
      - "[[entropy]]"
---


# Expected Free Energy

## Overview

Expected Free Energy (EFE) is a fundamental quantity in active inference that guides action selection by balancing exploration (information gain) and exploitation (goal-seeking). It extends the [[free_energy_principle|Free Energy Principle]] to future states and actions.

## Mathematical Foundation

With the observed history fixed, let $q_\pi(s)$ be the future state prediction conditional
on policy $\pi$. The likelihood $A(o\mid s)$ gives the joint $J_\pi(o,s)=q_\pi(s)A(o\mid s)$
and hence $q_\pi(o)$ and $q_\pi(s\mid o)$. A separate distribution $p^*(o)$ specifies
preferred outcomes. With $p^*(o)q_\pi(s\mid o)$ as the target joint, the one-step score is

```math
\begin{aligned}
G(\pi,\tau)
 &= \mathbb E_{J_\pi}\!\left[\ln q_\pi(s)-\ln\big(p^*(o)q_\pi(s\mid o)\big)\right]\\
 &= D_{\mathrm{KL}}\big(q_\pi(o)\,\|\,p^*(o)\big)
    +\mathbb E_{q_\pi(s)}[H(A(\cdot\mid s))]\\
 &= -\mathbb E_{q_\pi(o)}[\ln p^*(o)]-I_{J_\pi}(s;o).
\end{aligned}
```

The second line follows from Bayes' rule in $J_\pi$: the outcome KL is **risk** and
the expected conditional entropy is **ambiguity**. The third line separates negative
expected log preference from negative information gain. Ambiguity is
$H(q_\pi(o))-I_{J_\pi}(s;o)$; subtracting the information gain from risk plus ambiguity
again changes the objective.

The score is not the expected VFE of each future observation. For example, with an exact
posterior and the predictive joint as the generative model, the VFE of a fixed observation
is $-\ln q_\pi(o)$, and its predictive average is $H(q_\pi(o))$, not $G$ in general.
The
[[knowledge_base/free_energy_principle/mathematics/expected_free_energy#Binary worked example|binary worked example]]
compares observed VFE, EFE, and a generalized free energy model with future outcomes
treated as latent variables.

## Implementation

- [`DiscreteGenerativeModel.expected_free_energy(beliefs, action)`](../../code/tools/src/models/active_inference/generative_model.py)
  first applies the action's transition, then returns `(G, risk, ambiguity, information_gain)`.
  Let $L=\ln\sum_j \exp C_j$. The implementation uses a shifted log-sum-exp
  and evaluates risk on the support of the predicted outcomes as
  $\sum_{o:q_\pi(o)>0} q_\pi(o)[\ln q_\pi(o)-(C_o-L)]$.
  Entropy sums omit zero terms and use every positive probability without
  clipping. For unit-sum columns in $A$ and the selected transition matrix,
  the top-level `cognitive.expected_free_energy` helper agrees with the
  model's total `G` up to roundoff.
- For identity likelihood and transition matrices, belief $(0,1)$ and log
  preferences $(0,-1000)$, ambiguity and information gain are zero. The
  second softmax probability underflows to zero in double precision, but its
  log cost remains available. Risk and EFE both round to $1000$ nats because
  the exact value is $1000+\ln(1+e^{-1000})$. For belief $(1-p,p)$ the
  expected log cost is $1000p+\ln(1+e^{-1000})$. Subtract the binary entropy
  $H(1-p,p)$ to obtain the risk, which still equals EFE.
- `DiscreteGenerativeModel.evaluate_policy` computes a discounted sum of the one-step
  scores along an action sequence. An explicit positive `epistemic_weight` subtracts an
  additional multiple of information gain; the default does not. The
  [dispatcher](../../code/tools/src/models/active_inference/dispatcher.py)
  can aggregate these scores by first action and infer an action distribution.
- The [discrete episode](../../examples/01_run_episode.py) records the four one-step
  EFE quantities for each candidate action. It records an observed-data VFE separately
  after updating on the chosen action's observation.
- The package has no generalized free energy solver over a joint belief in future
  outcomes and hidden states. The
  [[knowledge_base/free_energy_principle/mathematics/variational_free_energy|VFE page]] distinguishes
  observed-data VFE from other runtime diagnostics named `free_energy`.

### When normalization changes the score

The helper normalizes each column of $A$ and the selected transition matrix
before multiplying by a belief. The model accepts column sums within $10^{-8}$
of one and normalizes the state and outcome predictions after each matrix
product. If the column sums differ, the larger columns carry more weight
in the model's mixture.

Take $A=\operatorname{diag}(1,s)$, an identity transition, belief
$(0.5,0.5)$ and log preferences $(0,-1000)$. The helper predicts the
second outcome with probability $p=1/2$. The model predicts $p=s/(1+s)$.
Both have zero ambiguity. Using the binary risk above gives these totals.

| Column sum $s$ | Model $G$ (nats) | Helper $G$ (nats) |
|---:|---:|---:|
| 1.000000000 | 499.306852819 | 499.306852819 |
| 0.999999991 | 499.306850569 | 499.306852819 |

The same example works with the two matrices exchanged. Normalize the
columns before constructing the model to compare both APIs on equal terms.

## See also

- [[knowledge_base/free_energy_principle/mathematics/expected_free_energy|Expected Free Energy: Planning, Curiosity, and Goal-Directed Behavior]]
