---
title: Figure gallery
type: documentation
status: stable
updated: 2026-12-20
semantic_relations:
  - type: documents
    links:
      - "[[AGENTS|Visualization instructions]]"
      - "[[README|Visualization]]"
---

# Figure gallery

Every `plot_*` function returns a Matplotlib figure and leaves the backend alone. `save_figure` writes and closes a figure. Captions and figures are regenerated together.

```bash
uv run --locked --extra dev python -m scripts.regenerate_gallery --publish --steps 30 --seed 7 --seeds 10
```

The command writes recorded data and a hash receipt under `output/gallery`, then copies the figures and this page into the documentation with `--publish`. Without that option, it writes only under the chosen `--output` directory.

## Reproduction parameters

```json
{
  "steps": 30,
  "seed": 7,
  "temperatures": [
    0.1,
    0.3,
    1.0,
    3.0
  ],
  "seeds": 10,
  "comparison": {
    "baseline": 1.0,
    "metric": "preference_rate",
    "confidence": 0.95,
    "resamples": 10000,
    "seed": 0
  },
  "continuous_steps": 100,
  "continuous_sensor_noise": 0.05,
  "decision_interval": 5
}
```

The individual episodes use seed 7. Each temperature uses the same 10 seeds, from zero through 9.

## `plot_trajectory`

![Beliefs, true states, actions and free energy.](figures/episode.png)

The two-state model ran for 30 steps. White circles mark the true state. In the upper right, a square inside a ring means the action and observation share an index.

## `plot_efe_components`

![Expected free energy parts at step 0.](figures/efe_components.png)

The first decision uses the initial beliefs. Add risk and ambiguity to recover the solid navy total for each action. The hatched bar reports information gain.

## `plot_sweep`

![Means and population standard deviations across seeds.](figures/temperature_sweep.png)

Each temperature uses 30 steps per episode. Shading extends one population standard deviation above and below the mean across seeds.

## `plot_comparison`

![Paired differences in preference rate relative to the default temperature.](figures/temperature_comparison.png)

Each dot shows the change in preference rate from temperature 1.0 to the candidate for the same seed. Diamonds mark mean differences in percentage points. Whiskers show 95% pointwise percentile intervals from 10,000 paired bootstrap draws. These exploratory intervals apply separately to each candidate.

## `plot_model`

![Likelihood, transition, preference and prior matrices.](figures/model.png)

Read each column as a probability distribution on the same zero-to-one scale. The two B panels show how the action changes the next state. The C panel normalizes the log preferences.

## `plot_continuous_trajectory`

![Continuous states, belief means and residual actions.](figures/continuous.png)

The continuous episode ran for 100 steps with sensor noise 0.05. Solid lines show the underlying state and dashed lines the belief means. The agent uses residual control in an Euler world.

## `plot_hierarchical_trajectory`

![Upper beliefs and goals against lower states and actions.](figures/hierarchical.png)

The upper controller selects a goal every 5 world steps. The lower beliefs and physical state persist across decisions.

## `in_degree_distribution`

![Share of pages with at least k incoming links.](figures/kb_in_degree.png)

The graph contains 2,170 pages and 22,365 directed links. The median is 6 incoming links per page and the maximum is 333. The denominator includes pages without incoming links. Weakly connected components total 1. Isolated pages total 0.

## `domain_sizes`

![Pages per domain and the share of links staying inside.](figures/kb_domain_sizes.png)

Bars count pages. Dots show the fraction of outgoing links in a domain that lead to another page in the same domain.

## `domain_links`

![Links from row domain to column domain, colored by log(1 + links).](figures/kb_domain_links.png)

Rows are sources and columns are targets. Colors encode log(1 + links). The matrix covers all domains, including any top-level pages. Numbers show raw counts. Blank cells have zero links.

## `relations`

![The most frequent link relations on a logarithmic scale.](figures/kb_relations.png)

The chart shows up to twenty relations. Several relations can describe the same directed link, so the counts can overlap. Connectivity measures describe the documentation structure and cannot establish scientific validity.

## Saved-data plots

Use `cognitive plot` on a discrete or continuous `trajectory.json` or on `hierarchy.json`. The command redraws the recorded run without rerunning inference. The optional `--step` selects a discrete step for the energy bars. `plot_model` requires the original model.

To reproduce the paired comparison, read `sweep.json` from the gallery output. `comparison.json` retains each difference and the resampling settings.

```bash
cognitive compare output/gallery/sweep.json --baseline 1.0 --metric preference_rate --figure output/paired.png
```

`cognitive-kb-report` writes the four knowledge-base figures separately.
