---
title: Work through an experiment
type: guide
status: stable
updated: 2026-12-19
semantic_relations:
  - type: documents
    links:
      - "[[../cli/reference|Command reference]]"
      - "[[../visualization/gallery|Figure gallery]]"
      - "[[../../examples/README|Runnable examples]]"
---

# Work through an experiment

**How much should an agent trust its sensor?** Start with one mistaken
decision. Then find out whether changing the model helps across repeated
episodes. The same workflow works for studying planning horizons, action
priors and exploration.

From the repository root, follow the
[setup guide](../repo_docs/getting_started.md) and activate the environment
in the shell where you will run the commands.

```bash
uv sync --locked --extra dev --python 3.12
source .venv/bin/activate
```

The numbers below use the repository configuration, no environment overrides and the
locked dependencies. The four built-in report examples fix their own settings.

## 1. Locate the mistake

```bash
cognitive report --demo --output output/explorer.html
```

Open the file locally. Select **Noisy sensor**, then **Go to highest Brier
score**. Step 32 has a bright observation even though the new world state
is dark. The posterior assigns 98.63% probability to Light. Over this
48-step run the most probable state is correct 68.75% of the time, yet
the average confidence is 85.71%.

Choose **Actions** to see the probabilities used before drawing each action.
Select a point or use the slider with the arrow, Home and End keys. The
inspector and table show the same step. **Run JSON** downloads the selected
recording. The HTML contains every recording and needs no network access.

| At step `t` | Array entry | Question |
|---|---|---|
| Before moving | `beliefs[t]`, `policy_posteriors[t]` | What did the agent believe, and what might it do? |
| Act and observe | `actions[t]`, `states[t+1]`, `observations[t]` | What happened in the world, and what did the sensor say? |
| After learning | `beliefs[t+1]` | How well does the new estimate match the new state? |

For a posterior $q$ and true state $s$, the Brier score for one step is
$\sum_i(q_i-\mathbf{1}[i=s])^2$. It ranges from 0 to 2. At step 32 it is
about 1.946. The **episode** score is the average over all steps, about
0.445 here. This score uses the whole distribution. Top-state accuracy
records only whether the most likely state was correct, breaking ties by
the lowest index. The existing `belief_accuracy` is the average probability
assigned to the truth, a third quantity.

The calibration table groups steps by confidence, the largest posterior
probability. Each row compares average confidence with the fraction correct.
Expected calibration error averages the absolute gaps weighted by bin counts.
The default uses ten equal-width bins, with boundary values in the bin to
the right and 1 included in the last bin. Empty bins have no estimates.
A small bin can give a large gap by chance. In time series, nearby steps can
also share the same error.

## 2. Change the agent while holding the process fixed

```bash
python examples/09_calibration.py --output output/sensor
cognitive inspect output/sensor/overconfident.json --diagnostics --json
cognitive compare output/sensor/sweep.json --baseline 0.38 --metric brier_score --output output/sensor --figure output/sensor/change.png
```

The [script](../../examples/09_calibration.py) fixes the world's sensor
error rate at 0.38. One agent assumes 0.38 and the other assumes 0.10.
Both update with learning rate 1 and plan two steps ahead. Open
`output/sensor/calibration.html` to compare seed 7, then examine
`comparison.csv` and `change.png` for all 24 seeds.

| Brier score, lower is better | Assumed 0.38 | Assumed 0.10 | Difference |
|---|---:|---:|---:|
| Seed 7 | 0.4765 | 0.4450 | −0.0315 |
| Mean across seeds 0–23 | 0.4261 | 0.5332 | +0.1071 |

The apparent advantage on seed 7 reversed across the study. Assuming 0.10
increased error on 20 seeds and decreased it on four. The 95% paired
percentile interval for the mean difference was **+0.0624 to +0.1531**.
This result describes the specified simulator, policy and run length.

### What is paired?

Each difference subtracts the baseline score from the candidate score
on the same simulation seed. An agent that takes a different action can
visit a different state even with the same world model and random stream.
Pairing does not guarantee identical observations. The comparison samples
whole seed pairs with replacement 10,000 times by default and takes
percentiles of the resampled means. The intervals assume independent seeds
and apply separately to each candidate. They have no correction for
multiple comparisons. With one pair, variability and interval estimates
are unavailable.

`sweep.json` stores the complete summary grid. `comparison.json` retains the
sorted seeds and each candidate's aligned differences. Keep the experiment
script, configuration and code revision with those files. The grid alone
does not encode every generative matrix or the world dynamics.

## 3. Ask why a planner favors an action

```bash
cognitive explain --builtin corridor --beliefs 1,0,0,0 --prior 1,1,1
```

At the west end, the default planner evaluates 27 three-step policies.
Right has 52.46% probability. The best continuation starting with Right
continues right twice. Left and Stay receive 23.77% each. Look at
[the planning contract](../../code/tools/src/models/active_inference/README.md#explain-a-policy-decision)
for how the probability combines the prior, temperature and all evaluated
continuations. A search limit can leave out some continuations. Check
`truncated` before treating the search as exhaustive.

The explorer's action table shows **one-step** risk plus ambiguity and
reports information gain separately. Longer plans, settings and priors
can change the action ordering. For the sampling method, the planner
explains the target probabilities. A saved empirical distribution can
differ due to finite sampling.

## 4. Test a setting across seeds

```bash
cognitive sweep --builtin corridor --parameter temperature --values 0.25,0.5,1,2 --seeds 24 --steps 40 --no-figures --output output/grid
cognitive compare output/grid/sweep.json --baseline 1 --metric preference_rate --output output/deltas --figure output/deltas/paired.png
```

Temperature 0.5 increased the preferred-observation rate by 8.96 percentage
points on average relative to 1. The 95% interval ran from +6.56 to +11.56
points. The CSV stores the difference as a fraction, about 0.0896.
Changing the comparison metric reuses the saved grid. To study calibration,
include `--diagnostics` when running the sweep.

The [gallery](../visualization/gallery.md) shows the distinction between
spread across runs and uncertainty in a paired mean using a separate grid.

## 5. Transfer the checks to another agent

- **Changing goals** uses a two-level controller. The goal distribution
  holds between decisions. Goal match credits a top-preference observation
  under the active goal, including ties. The final short interval contributes
  its actual number of steps. Inspect `hierarchy.json` for both levels.
- **Continuous tracking** compares order-zero belief means with the world
  after each update. Bias is estimate minus world state. The pooled RMSE
  uses all step-coordinate pairs. The action enters the following world
  transition. Its energy objective has a different scale from the discrete one.

Continue with the [CLI reference](../cli/reference.md),
[analysis API](../../code/tools/src/analysis/README.md) and
[architecture diagrams](../architecture/README.md).
