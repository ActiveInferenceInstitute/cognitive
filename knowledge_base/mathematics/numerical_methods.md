---
title: Numerical Methods
type: guide
status: stable
created: 2025-03-03
updated: 2026-10-09
tags:
- numerics
- stability
semantic_relations:
  - type: relates_to
    links:
      - "[[softmax_function]]"
      - "[[kl_divergence]]"
      - "[[entropy]]"
aliases:
  - numerical_analysis
---


# Numerical Methods

Active Inference computations are dominated by three operations: normalising vectors and matrices into probabilities, exponentiating and normalising logits (softmax), and taking logarithms of probabilities. Each has a standard failure mode in floating point, and the repository handles each in a specific, inspectable way.

## Stable softmax and log-sum-exp

Policy probabilities are $\mathrm{softmax}(-G/T)$. Evaluated naively, $e^{x_i} / \sum_j e^{x_j}$ overflows for large logits: with $x = (1000, 1001)$, NumPy returns `[nan, nan]`. Subtracting the maximum leaves the result unchanged, because the factor $e^{-\max x}$ cancels, and bounds every exponent by zero. The result for the same input is $(0.2689,\ 0.7311)$. The corresponding log-normaliser is $\ln \sum_j e^{x_j} = m + \ln \sum_j e^{x_j - m}$ with $m = \max_j x_j$, which equals $1001.3133$ here.

`MatrixOps.softmax` delegates to `softmax` in `code/tools/src/utils/matrix_utils.py`. The shared implementation subtracts the maximum before exponentiation and requires a finite positive temperature. It scales before centring when $T>1$ and centres first when $T<1$. A sufficiently negative shifted logit can underflow to zero. Temperature changes the sharpness smoothly: for $G = (1.1694, 0.7277)$ the second action receives $0.988$, $0.609$ and $0.511$ of the probability at $T = 0.1, 1, 10$.

## Logarithms of probabilities

For entropy, zero-mass terms vanish because $\lim_{p\to0^+}p\ln p=0$.
Both entropy helpers mask those terms and retain the logarithms of positive
probabilities. For `kl_divergence`, only indices with $p_i>0$ contribute.
Each contributes $p_i(\ln p_i-\ln q_i)$ when $q_i>0$. A single $q_i=0$
on this support makes the result infinite. For example,
$D_{\mathrm{KL}}((0.5,0.5)\,\|\,(1,0))=\infty$.

A softmax probability rounded to zero may still have a finite log probability.
Expected free energy computes risk from the log preferences directly. For
example, log preferences $(0,-800)$ give a cost of approximately $800$ nats
for the second outcome, even when `np.exp(-800.0)` returns zero.

## Normalisation and degenerate input

`MatrixOps.normalize_columns` clamps negatives to zero and normalises each
column with positive mass. An empty column becomes uniform. Thus `[0, 0]`
becomes `[0.5, 0.5]`, while both `[1, 3]` and `[1e-20, 3e-20]` become
`[0.25, 0.75]`. `DiscreteGenerativeModel` validates the stochastic columns
of `A` and `B` at construction.

## Conditioning and precision

Precision-weighted updates divide by prediction error: `ActiveInferenceModel.update_precision` computes the target $1/(\text{error} + 10^{-8})$, and `ActiveInferenceDispatcher.update_precision` clips its smoothed value to $[0.1, 10^{6}]$. The additive constant and clip bound the step when the prediction error approaches zero; see [[precision_parameter]]. Single precision is not adequate for these updates: in `float32`, $1 + 10^{-8}$ equals $1$.

## Checklist

- Work in log space for products of many probabilities; exponentiate once, after subtracting the maximum.
- Mask zero weights in entropy and KL sums. Check for missing support in the denominator.
- Validate stochasticity at model construction; normalise only when a fallback is intended.
- Compare against a closed form on a tiny case before trusting a large run.

```python
import numpy as np

from cognitive.models.matrices.matrix_ops import MatrixOps
from cognitive.utils.matrix_utils import kl_divergence, softmax

x = np.array([1000.0, 1001.0])
with np.errstate(all="ignore"):
    print(np.exp(x) / np.exp(x).sum())          # [nan nan]
print(softmax(x))                                # [0.2689 0.7311]
m = x.max()
print(m + np.log(np.exp(x - m).sum()))           # 1001.3133

G = np.array([1.1694, 0.7277])
for temperature in (0.1, 1.0, 10.0):
    print(temperature, softmax(-G, temperature=temperature).round(3))

print(kl_divergence(np.array([0.5, 0.5]), np.array([1.0, 0.0])))  # inf
print(MatrixOps.normalize_columns(np.array([[0.0, 1.0], [0.0, 3.0]])))
print(np.float32(1) + np.float32(1e-8) == np.float32(1))          # True
```

## Links

- [[numerical_stability]]
- [[precision_parameter]]
- [[softmax_function]] · [[kl_divergence]] · [[entropy]]

## References

- Higham, N. J. (2002). Accuracy and stability of numerical algorithms (2nd ed.). Society for Industrial and Applied Mathematics.
- Blanchard, P., Higham, D. J., & Higham, N. J. (2021). Accurately computing the log-sum-exp and softmax functions. IMA Journal of Numerical Analysis, 41(4), 2311-2330.
- Goldberg, D. (1991). What every computer scientist should know about floating-point arithmetic. ACM Computing Surveys, 23(1), 5-48.
- Cover, T. M., & Thomas, J. A. (2006). Elements of information theory (2nd ed.). Wiley.
