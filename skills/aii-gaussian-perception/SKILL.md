---
name: aii-gaussian-perception
description: "Compute and explain a Gaussian Bayesian percept, compare prior and sensory precision, or distinguish surprisal from variational free energy in the START lab."
---


# Explain Gaussian perception and precision

Use the authored START unit `start-gaussian-perception-lab`. Its three objectives cover posterior calculation, changing sensory precision, and distinguishing model evidence from belief changes. Prerequisites are basic familiarity with means and variance. For background, use the cognitive knowledge-base references `cognitive/bayesian_inference` and `cognitive/variational_free_energy`. Keep START's lab-specific glossary IDs, such as `gaussian-precision`, with the lab record. [START education bundle](https://github.com/ActiveInferenceInstitute/Start/blob/01c1af532416a4519daa5186b1f609bdba87f33e/specs/education/gaussian-perception.json) · [Cognitive Bayesian inference](https://github.com/ActiveInferenceInstitute/cognitive/blob/ed2259834f590634ee69590824c0e89e2423dda3/knowledge_base/cognitive/bayesian_inference.md) · [Cognitive variational free energy](https://github.com/ActiveInferenceInstitute/cognitive/blob/ed2259834f590634ee69590824c0e89e2423dda3/knowledge_base/cognitive/variational_free_energy.md)

## Procedure

1. Ask the learner to predict how increasing sensory precision changes the posterior mean and width, then calculate both from the specified Gaussian prior and likelihood.
2. Vary sensory precision under an exact update, then restore it and compare a manual belief against the exact posterior.
3. Keep the model and observation fixed when interpreting the difference between variational free energy and surprisal.

## Explain the result

Higher precision gives the observation more weight and narrows the posterior. For the fixed model and observation in the manual comparison, surprisal stays about `2.455`. The extra free energy is the KL divergence from the proposed belief to the exact posterior and equals `1/6` for the specified equal variances. These results describe this Gaussian likelihood, prior, and observation. Cite them as expected values if you checked the guide or worked the arithmetic without opening the simulator.

Record the source revision, input settings, predictions, measured values if available, and the learner's explanation. To move from a continuous to a categorical belief update, follow `aii-discrete-perception`.

## Check the direction before checking the values

In the retained START comparison, the posterior mean moves from about `1.3333` to `1.6000` while its standard deviation falls from about `0.5774` to `0.4472`. Verify that the prior and observation stayed fixed. If prior precision also changed, record a second intervention before attributing the result to sensory precision.

For each setting, record prior and observation values, both precisions, posterior mean and standard deviation, and whether the result came from a calculation or the simulator. If comparing a manual belief to the exact posterior, keep the same model and observation and record surprisal separately from the extra free energy.

## First check

For the two sensory precision settings in the reference, return the posterior means and standard deviations and state whether they were computed or observed. Repeat the first calculation using the reciprocal of the declared precision as a variance. If an implementation consumes variance, the two parameterizations should agree. If it consumes precision, passing the reciprocal changes the model.

## Choose a reference

- [Gaussian perception lab settings and calculations](references/precision-fixture.md). Open for the simulator path, settings, equations, and expected results.

## Inputs

- Basic means and variances
- START Gaussian perception fixture or explicitly specified Gaussian inputs

## Expected outputs

- Hand calculation and simulator comparison
- Explanation of surprise and free-energy change

## Sources

- <https://github.com/ActiveInferenceInstitute/Start/blob/01c1af532416a4519daa5186b1f609bdba87f33e/docs/guides/gaussian_perception_lab.md>
- <https://github.com/ActiveInferenceInstitute/Start/blob/01c1af532416a4519daa5186b1f609bdba87f33e/specs/education/gaussian-perception.json>
- <https://github.com/ActiveInferenceInstitute/cognitive/blob/ed2259834f590634ee69590824c0e89e2423dda3/knowledge_base/cognitive/variational_free_energy.md>
