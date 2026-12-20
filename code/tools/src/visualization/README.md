---
title: Matrix plotting API
type: documentation
status: stable
updated: 2026-12-20
---

# Matrix plotting API

`cognitive.visualization.matrix_plots.MatrixPlotter` writes matrix and vector
figures to a caller-provided output directory. Its methods are
`plot_heatmap`, `plot_multi_heatmap`, `plot_bar`, `plot_belief_evolution`,
`plot_free_energy_landscape`, and `save_figure`. The constructor
`MatrixPlotter(output_dir, style_config)` requires an output directory and a
style mapping (`theme`, `figure_size`, `dpi`) so generated paths are never
implicit. The same module also defines `StateSpacePlotter` and `NetworkPlotter`
(import them from `cognitive.visualization.matrix_plots`; only `MatrixPlotter`
is exported from `cognitive`).

For data-only adapters that do not create figures, use
`cognitive.models.matrices.matrix_ops.MatrixVisualizer`. The manuscript figure
pipeline is implemented in `code/scripts/build_manuscript.py` and is the
canonical example of deterministic figure generation.

## Episode and sweep figures

The functions in `cognitive.visualization.trajectory_plots` return a
Matplotlib figure. They leave the data unchanged and let the caller choose
the destination. Pass the figure to `save_figure` to write and close it,
or close it with `matplotlib.pyplot.close` after interactive use.

```python
from cognitive.settings import Settings
from cognitive.simulation import example_model, run_episode
from cognitive.visualization.trajectory_plots import plot_trajectory, save_figure

record = run_episode(example_model(), Settings().inference_config(), 30, seed=7)
save_figure(plot_trajectory(record), "episode.svg")
```

| Function | How to read the result |
| --- | --- |
| `plot_model(model)` | Every panel uses the same probability scale. A and B condition on the column state. C displays normalized preferences from the log scores. D shows the state prior. |
| `plot_trajectory(record)` | Step zero holds the initial state and prior. Rings mark observations and squares mark actions. A square inside a ring means their recorded indices coincide. |
| `plot_efe_components(record, step=0)` | The zero-based index selects the beliefs before a decision. Risk plus ambiguity gives one-step expected free energy. Hatched bars show information gain separately. |
| `plot_continuous_trajectory(record)` | Solid state traces and dashed belief means share a marker for each dimension. Actions and energy begin after the initial sample. |
| `plot_hierarchical_trajectory(record)` | Diamonds mark decisions. Each goal remains active up to the next decision or the end of the final interval. |
| `plot_sweep(summary)` | Numeric values appear in sorted order. Bands or error bars show one population standard deviation across seeds when supplied. A single numeric value uses an error bar. |

For paired differences, `cognitive.visualization.comparison.plot_comparison`
takes the result of `cognitive.sweeps.compare_sweep`. Its uncertainty intervals
refer to matched differences, distinct from the spread of individual runs in
`plot_sweep`.

Large plots show a subset of tick labels and abbreviate long names. The
underlying arrays retain all samples. See the [gallery](../../../../docs/visualization/gallery.md)
for rendered examples. The PNG, SVG and PDF writers produce repeatable files
for the same inputs, rendering environment and font set. SVG and PDF output
omit the creation timestamp.
