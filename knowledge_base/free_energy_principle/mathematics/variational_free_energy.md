---
title: Variational Free Energy
type: mathematical_concept
id: fep_variational_free_energy_001
created: 2025-12-18
updated: 2025-12-18
tags:
  - variational_free_energy
  - free_energy_principle
  - variational_inference
  - information_theory
  - optimization
aliases: [variational_free_energy, variational_f, free_energy_variational]
semantic_relations:
  - type: foundation
    links:
      - "[[core_principle]]"
      - "[[knowledge_base/mathematics/variational_inference]]"
      - "[[knowledge_base/mathematics/kl_divergence]]"
      - "[[knowledge_base/mathematics/entropy]]"
  - type: implements
    links:
      - "[[knowledge_base/free_energy_principle/cognitive/perception]]"
      - "[[knowledge_base/cognitive/predictive_coding]]"
      - "[[knowledge_base/free_energy_principle/biology/neural_systems]]"
      - "[[knowledge_base/free_energy_principle/implementations/python_framework]]"
  - type: relates
    links:
      - "[[expected_free_energy]]"
      - "[[knowledge_base/free_energy_principle/mathematics/information_geometry]]"
      - "[[knowledge_base/mathematics/path_integral]]"
      - "[[knowledge_base/mathematics/thermodynamics]]"
---

# Variational Free Energy

Variational free energy is the core mathematical quantity minimized by adaptive systems according to the Free Energy Principle. It provides an upper bound on the surprise (negative log probability) of sensory signals and serves as the objective function for both perception and learning in biological and artificial systems.

## 🎯 Definition and Interpretation

### Formal Definition

Variational free energy $F[q]$ is defined as:

```math
F[q] = \mathbb{E}_q[\ln q(s) - \ln p(s,o)] = D_{KL}[q(s)||p(s|o)] - \ln p(o)
```

**Components**:
- $q(s)$: Variational posterior density over hidden states
- $p(s,o)$: Joint generative model
- $p(s|o)$: True posterior distribution
- $p(o)$: Marginal likelihood (evidence)
- $D_{KL}$: Kullback-Leibler divergence

### Information-Theoretic Interpretation

Variational free energy decomposes into accuracy and complexity terms:

```math
F[q] = \underbrace{D_{KL}[q(s)||p(s)]}_{\text{Complexity}}
       - \underbrace{\mathbb{E}_q[\ln p(o|s)]}_{\text{Accuracy}}.
```

- **Accuracy**: Expected log likelihood of the fixed observation. Its negative is the inaccuracy.
- **Complexity**: KL divergence between the variational belief and the generative prior.

For an observation following an action, the prior can depend on that action through the
transition. This is distinct from letting an unchosen future policy predict outcomes and score
them against preferences. See
[[knowledge_base/free_energy_principle/mathematics/expected_free_energy#Binary worked example|the binary worked example]]
for observed VFE, expected free energy (EFE), and generalized free energy (GFE) on the same model.

## 🔄 Variational Inference

### Perception as Variational Inference

The FEP recasts perception as minimizing variational free energy:

```math
q^*(s) = \arg\min_q F[q] \approx p(s|o)
```

### Gradient Flow Dynamics

Belief updating follows gradient descent on free energy:

```math
\frac{dq(s)}{dt} = -\frac{\delta F[q]}{\delta q(s)}
```

### Fixed-Point Equations

For a mean-field family $q(s)=\prod_i q_i(s_i)$, a coordinate optimum satisfies

```math
q_i(s_i) \propto \exp\left(\mathbb E_{\prod_{j\ne i}q_j(s_j)}[\ln p(s,o)]\right).
```

Without a restriction on $q$ the minimizer is the exact posterior $p(s\mid o)$.

## 📐 Mathematical Properties

### Bounds and Inequalities

Variational free energy provides an upper bound on surprise:

```math
F[q] \geq -\ln p(o)
```

With equality achieved when $q(s) = p(s|o)$.

### Convexity Properties

Variational free energy is convex in the density q for a fixed generative model (it equals a KL divergence plus a constant), but it is generally non-convex in the parameters of a restricted variational family, so optimization can reach local minima.

### Information Geometry

The space of variational distributions forms a statistical manifold with the Fisher information metric providing the natural geometry for optimization.

## 🧬 Biological Implementation

### Neural Predictive Coding

In neural systems, variational free energy minimization is implemented through predictive coding:

```math
\begin{aligned}
\epsilon_t &= o_t - \hat{o}_t \\
\dot{\mu}_t &= -\frac{\partial F}{\partial \mu} + \epsilon_t \\
\hat{o}_t &= g(\mu_t)
\end{aligned}
```

Where $\epsilon_t$ represents prediction errors and $\mu_t$ represents beliefs.

### Hierarchical Processing

Free energy minimization occurs at multiple hierarchical levels:

```math
F = \sum_{l=1}^L F_l + \sum_{l=1}^{L-1} F_{l,l+1}
```

Where $F_l$ is free energy at level $l$ and $F_{l,l+1}$ represents inter-level message passing.

## 🔧 Computational Implementation

The [discrete episode](../../../examples/01_run_episode.py) calls
[`run_episode`](../../../code/tools/src/simulation.py). For the received observation $o$,
let $r(s)$ be the state prediction after the action but before observing $o$, and
let $q(s)$ be the belief returned by the inference method. The trajectory
uses this belief to compute three diagnostics in nats.
For a positive likelihood $x$ let $\ell(x)=\ln x$. Only for an exactly zero
likelihood does the accuracy diagnostic use $\ell(0)=\ln(10^{-12})$.

```math
\begin{aligned}
\text{accuracy} &= \sum_s q(s)\,\ell(p(o\mid s)),\\
\text{complexity} &= \sum_{s:q(s)>0} q(s)\bigl[\ln q(s)-\ln r(s)\bigr],\\
\text{free\_energy} &= \text{complexity} - \text{accuracy}.
\end{aligned}
```

The [KL helper](../../../code/tools/src/utils/matrix_utils.py) returns infinity
if $q(s)>0$ where $r(s)=0$. It preserves arbitrarily small representable
positive probabilities. With one state and likelihood $10^{-15}$, complexity
is zero and accuracy is $-15\ln 10$. The recorded VFE is $15\ln 10$ nats.

### A rare state under two learning rates

Now take a two-state model with identity transitions, perfectly revealing
observations and prediction $r=(1-10^{-15},10^{-15})$. Observing state 1
gives the Bayesian posterior $b=(0,1)$. The variational dispatcher records
$q=(1-\alpha)r+\alpha b$, where $\alpha$ is the learning rate.
The full update uses $\alpha=1$. The discrete example sets $\alpha=0.6$
in `examples/configs/settings.yaml`. Applying each rate to this same forced
observation gives the following values, rounded to four decimal places.

| Learning rate | Recorded $q(1)$ | Accuracy | Complexity | Recorded VFE |
|---:|---:|---:|---:|---:|
| 1.0 | 1.0000 | 0.0000 | 34.5388 | 34.5388 |
| 0.6 | 0.6000 | -11.0524 | 20.0503 | 31.1027 |

At full rate, complexity alone supplies $15\ln 10$ nats. At the example
rate, state 0 retains about 40% of the mass despite its zero likelihood.
The accuracy contribution is then about $0.4\ln(10^{-12})$. The finite
diagnostic can fall below the surprise because it substitutes a finite
log value for $\ln 0$. The mathematical VFE for that partial belief is
infinite.

### An impossible observation

If the observation has zero probability on the entire predicted support,
Bayes' rule has a zero denominator. The model returns $r$ as a fallback.
The variational update therefore leaves $q=r$, giving zero complexity and
a recorded VFE of $12\ln 10$. When several states have positive mass,
sampling can return a different $q$. The recorded VFE then includes
$D_{\rm KL}(q\,\|\,r)$ in addition to $12\ln 10$. The mathematical
surprise remains infinite in both cases.

The separately recorded `efe` scores predicted outcomes before the action and
observation. Preferences can change which actions and observations are
encountered; at a fixed prior, observation, and variational belief they do not
enter VFE.

### The base model's prediction-error diagnostic

[`ActiveInferenceModel.calculate_free_energy`](../../../code/tools/src/models/active_inference/base.py)
uses the stored prediction error $e$. It clips negative entries in the beliefs
and configured prior to zero, then normalizes each vector, leaving an all-zero
vector at zero. A missing or scalar prior gives a uniform distribution.
Writing the resulting vectors as $q$ and $r$, the method stores and returns

```math
\frac{e}{2}+\sum_s q(s)\ln\frac{q(s)+\varepsilon}{r(s)+\varepsilon},
\qquad \varepsilon=10^{-12}.
```

Only the log ratio receives the offset. The weights remain $q(s)$.
For $q=(0,1)$ and $r=(1-p,p)$ the complexity term alone is
$\ln(1+\varepsilon)-\ln(p+\varepsilon)$. Compare it with the exact
KL used for the discrete episode's complexity above.

| Prior mass $p$ | Base complexity (nats) | Exact KL (nats) |
|---:|---:|---:|
| 1e-15 | 27.6300 | 34.5388 |
| 0 | 27.6310 | ∞ |

At $p=0$ the base diagnostic stays finite even though the belief assigns
positive mass to a state outside the prior's support.

The [continuous episode](../../../examples/07_continuous_episode.py) reports the
[`ContinuousActiveInference`](../../../code/Things/Continuous_Generic/continuous_generic.py)
precision-weighted sensory and dynamics errors. Its *generalized coordinates* are state
derivatives, not generalized free energy over latent future outcomes.

## 🔗 Related Concepts

### Foundational Links
- [[core_principle]] - Core FEP formulation
- [[knowledge_base/mathematics/variational_inference]] - General variational methods
- knowledge_base/mathematics/kullback_leibler_divergence - Information divergence measure
- [[knowledge_base/mathematics/entropy]] - Information-theoretic entropy

### Implementation Links
- [[knowledge_base/cognitive/predictive_coding]] - Neural implementation
- [[knowledge_base/free_energy_principle/implementations/python_framework]] - Code implementations
- [[knowledge_base/free_energy_principle/mathematics/expected_free_energy]] - Policy scoring over predicted outcomes
- [[knowledge_base/free_energy_principle/mathematics/information_geometry]] - Geometric formulation

### Advanced Links
- [[knowledge_base/mathematics/path_integral]] - Path integral formulations
- [[knowledge_base/free_energy_principle/systems/self_organization]] - Complex systems perspective
- [[knowledge_base/free_energy_principle/biology/neural_systems]] - Biological implementations
- [[knowledge_base/free_energy_principle/applications/neuroscience]] - Neural applications

## 📚 Mathematical References

### Key Papers
- Friston (2009): "The free-energy principle: a rough guide to the brain?"
- Beal (2003): "Variational algorithms for approximate Bayesian inference"
- Winn & Bishop (2005): "Variational message passing"

### Advanced Topics
- Caticha (2012): "Entropic inference and the foundations of physics"
- Friston et al. (2016): "Active inference and learning"
- Parr & Friston (2018): "The anatomy of inference"

### Textbooks
- Bishop (2006): "Pattern Recognition and Machine Learning"
- Murphy (2012): "Machine Learning: A Probabilistic Perspective"
- Friston (2019): "A free energy principle for a particular physics"

---

> **Core Quantity**: Variational free energy serves as the fundamental objective function minimized by all adaptive systems according to the Free Energy Principle.

---

> **Information Trade-off**: Balances accuracy (goodness of fit) against complexity (regularization) in probabilistic inference and learning.

---

> **Computational Framework**: Provides a mathematically rigorous foundation for implementing perception, learning, and action in biological and artificial systems.

---

> **Optimization Objective**: Enables gradient-based optimization methods that respect the information geometry of probability distributions.

## See also

- [[knowledge_base/cognitive/variational_free_energy|Variational Free Energy]]
- [[knowledge_base/mathematics/variational_free_energy|Variational Free Energy]]

## References

- Friston, K. (2009). The free-energy principle: a rough guide to the brain? *Trends in Cognitive Sciences*, 13(7), 293-301.
- Beal, M. J. (2003). *Variational Algorithms for Approximate Bayesian Inference* [Doctoral dissertation]. Gatsby Computational Neuroscience Unit, University College London.
- Winn, J., & Bishop, C. M. (2005). Variational message passing. *Journal of Machine Learning Research*, 6, 661-694.
- Bishop, C. M. (2006). *Pattern Recognition and Machine Learning*. Springer.
- Blei, D. M., Kucukelbir, A., & McAuliffe, J. D. (2017). Variational inference: a review for statisticians. *Journal of the American Statistical Association*, 112(518), 859-877.
- Parr, T., & Friston, K. J. (2018). The anatomy of inference: generative models and brain structure. *Frontiers in Computational Neuroscience*, 12, 90.
- Friston, K. (2019). A free energy principle for a particular physics. arXiv:1906.10184.
