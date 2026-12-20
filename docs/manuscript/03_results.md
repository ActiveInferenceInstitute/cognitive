# Results {#sec:results}

## Runtime configuration

The canonical build uses the model dimensions shown in [@tbl:model_dimensions]
and evaluates {{POLICY_COUNT}} policies at horizon {{HORIZON}}. The observed
sequence is {{OBS_SEQUENCE}}. These values are read from
`docs/manuscript/config.yaml` and are emitted again in
`manuscript_variables.json`; the prose is not maintained as a separate data
source.

| Quantity | Value |
| --- | ---: |
| Latent states | {{MODEL_STATES}} |
| Observations | {{MODEL_OBSERVATIONS}} |
| Actions | {{MODEL_ACTIONS}} |
| A shape | `{{MODEL_A_SHAPE}}` |
| B shape | `{{MODEL_B_SHAPE}}` |
| Planning horizon | {{HORIZON}} |
| Policy sequences | {{POLICY_COUNT}} |
| Random seed | {{SEED}} |

: Dimensions and deterministic experiment settings {#tbl:model_dimensions}

## Belief updates and policies

[@fig:belief_updates] compares the three dispatcher paths as they process the
same sequence. The particle path uses a seeded Dirichlet sample and therefore
has a controlled stochastic approximation; the variational and mean-field
paths are deterministic for this configuration. Every plotted trajectory is
the direct output of `dispatch_belief_update()`.

![Posterior trajectories for variational, mean-field, and sampling inference.](figures/belief_updates.png){#fig:belief_updates width=85%}

The policy distributions in [@fig:policy_distributions] are normalized over
the first action after sequence evaluation. For sampling, the bar heights show the
observed frequencies. An action with positive probability can receive no
draws in a finite sample.

![Policy distributions after horizon-based policy evaluation.](figures/policy_distributions.png){#fig:policy_distributions width=85%}

## Information terms

[@fig:efe_decomposition] decomposes the one-step expected free energy for each
action, evaluated at the belief the agent holds after the observation sequence,
$q(s) = ({{EFE_BELIEF}})$. Taking the decomposition at the prior $D$ instead
would show nothing: from a uniform prior both transition matrices in this
experiment predict the same state distribution, so every action would carry an
identical decomposition. Action {{EFE_MIN_ACTION}} carries the lowest total.

Risk measures deviation from the softmax of $C$. Ambiguity measures
uncertainty about the observation given the state, averaged over the predicted
states: $\mathbb{E}_{q(s)}[H(P(o\mid s))]$. Their sum gives the total in
[@eq:efe_decomposition]. Subtracting ambiguity from the entropy of the
predicted observations gives the information gain in [@eq:efe_surprise].

![Risk and ambiguity sum to expected free energy. The separate gray bar shows information gain.](figures/efe_decomposition.png){#fig:efe_decomposition width=85%}

## Continuous dynamics and matrix structure

The continuous trajectory in [@fig:continuous_trajectory] uses the same seed
and cycles through the discrete observation sequence as one-hot vectors.
Each plotted point records the belief before the corresponding update. [@fig:model_matrices]
shows the matrices used by the discrete generative model and makes the
stochastic orientation visually inspectable.

![Continuous generalized-coordinate belief means over the configured run.](figures/continuous_trajectory.png){#fig:continuous_trajectory width=85%}

![Observation and transition matrices used by the configured model.](figures/model_matrices.png){#fig:model_matrices width=85%}

## Evidence table

The tests in `code/tests/test_truth_audit.py` check the following observable
properties. Each row describes a check on a particular input.

| Inference path | What the regression test checks |
| :---------------- | :---------------------------------------------------------- |
| Variational and mean-field | Beliefs and action probabilities are nonnegative and sum to one. |
| Sampling | Two independently initialized dispatchers with the same seed produce the same belief update. |
| Simple POMDP | Saving and restoring the one-state model preserves the step count and beliefs. |
| Continuous | The saved animation has one frame for each of four recorded states. |
| Matrix operations | Entropy and KL divergence reject invalid distributions. Softmax normalizes along the requested axis. |

: Runtime evidence mapped to public behaviors {#tbl:evidence}
