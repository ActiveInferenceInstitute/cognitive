# Gaussian perception lab settings and calculations

## Work the fixture

1. At the referenced START revision, open `examples/vfe/vfe-compiled.html` from the local checkout in a browser. Use the local copy for the no-provider path. The numerical controls operate offline. Styling can depend on an external Tailwind script, so a blocked request may affect presentation. Set observation to `2`, prior mean to `0`, prior precision to `1`, and sensory precision to `2`. Leave the optimal belief override off.
2. Compute posterior precision `τ = τ_prior + τ_sensory`, posterior mean `(τ_prior × μ_prior + τ_sensory × observation) / τ`, and posterior standard deviation `1 / sqrt(τ)`. Use the same positive precisions in the hand calculation and simulator.
3. Predict the result if sensory precision increases to `4`, then compare it with the simulator. Restore sensory precision to `2` and override only the belief mean to `1`. The simulator keeps the belief standard deviation fixed. Compare both free energy and surprisal.

The authored checks give the expected results below. Record any differences between actual simulator output and these rounded values. [Gaussian perception lab](https://github.com/ActiveInferenceInstitute/Start/blob/01c1af532416a4519daa5186b1f609bdba87f33e/docs/guides/gaussian_perception_lab.md)

| Setting | Posterior or proposed belief mean | Belief standard deviation | Variational free energy minus surprisal |
|---|---:|---:|---:|
| Sensory precision 2, exact posterior | 1.333 | 0.577 | 0.000 |
| Sensory precision 4, exact posterior | 1.600 | 0.447 | 0.000 |
| Sensory precision 2, manual mean 1 | 1.000 | 0.577 | 0.167 |

## Check whether inputs are variances or precisions

With prior mean 0 and variance 4, observation 3 and variance 1, the precisions are 0.25 and 1. The posterior precision is 1.25, mean 2.4, and variance 0.8. Feeding the two variances into the precision slots reverses the intended weighting. Check the reported parameterization before comparing the inferred mean and variance.

## Change the units of the same likelihood declaration

Represent the first sensory likelihood once with precision 2 and once with variance 1/2, following the interface's parameter convention in each calculation. With prior precision 1, the posterior precision is 3 in either parameterization. Treating the numeric value 2 as a variance would give posterior precision 3/2 and a different width. Compare the implied model parameters before comparing simulator output to the paper result.
