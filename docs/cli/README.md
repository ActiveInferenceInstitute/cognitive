---
title: Command line
description: Run and inspect episodes, explain discrete action choices and compare settings across matched seeds.
type: documentation
status: stable
updated: 2026-12-19
semantic_relations:
  - type: organizes
    links:
      - "[[reference|Command-line reference]]"
      - "[[AGENTS|Command-line documentation instructions]]"
      - "[[../config/settings|Settings reference]]"
      - "[[../visualization/README|Visualization]]"
      - "[[../README|Documentation hub]]"
---

# Command line

Use `cognitive` to simulate an episode, inspect its saved data and compare
the results of changing a parameter. The examples below use the repository
defaults. From the project root, run `uv sync --locked --extra dev` and
activate the environment with `source .venv/bin/activate`.

## Understand one run

```bash
cognitive simulate --steps 30 --seed 7 --output output/episode
cognitive inspect output/episode/trajectory.json --diagnostics --json
cognitive report output/episode/trajectory.json --output output/episode.html
```

The first command writes `trajectory.json`, `trajectory.csv` and three
figures. The second reads the JSON and scores the beliefs against the
simulated states. In this example the most probable state is correct on
28 of 30 steps. Open `output/episode.html` to explore individual steps
offline. The report embeds the recording, including the simulated states.

For a quick look at the interactive views without creating input files,
run `cognitive report --demo --output output/demo.html`.

## Compare settings using the same seeds

```bash
cognitive sweep --parameter temperature --values 0.3,1,3 --seeds 12 --steps 8 --output output/temperatures
cognitive compare output/temperatures/sweep.json --baseline 1 --metric preference_rate --seed 7 --output output/comparison --figure output/comparison/change.png --json
```

The sweep runs each temperature with the same 12 simulation seeds. The
comparison pairs the resulting episodes by seed and subtracts the baseline
value of the metric from each candidate. Open `change.png` to see individual
differences. The directory also contains `comparison.csv` and
`comparison.json`. You can choose a different baseline or metric and
reuse `sweep.json` without running more episodes.

## Commands

| Command | What it does |
|---|---|
| `cognitive settings` | Show the resolved settings. |
| `cognitive explain` | Show the exact action probabilities, costs and best policies for one belief. |
| `cognitive simulate` | Run a discrete episode and write the trajectory and figures. |
| `cognitive continuous` | Run a continuous agent in a controlled Euler world. |
| `cognitive hierarchical` | Run upper goal selection and lower corridor control. |
| `cognitive inspect` | Validate and summarize a saved run. Add `--diagnostics` for calibration or tracking errors. |
| `cognitive plot` | Redraw a saved discrete, continuous or hierarchical run. |
| `cognitive report` | Combine one or more recordings in a self-contained interactive HTML file. |
| `cognitive sweep` | Vary one inference parameter across values and seeds. |
| `cognitive compare` | Compare candidates with a baseline using matched simulation seeds. |
| `cognitive benchmark` | Time the runtime components. |

## Further reading

- [Command-line reference](reference.md) covers options, output files and exit status.
- [Settings reference](../config/settings.md) explains YAML, environment variables and overrides.
- [Figure gallery](../visualization/gallery.md) shows how to read the plots.
- [Python examples](../../examples/README.md) run experiments from scripts.
- [Architecture](../architecture/README.md) describes how the command is built.
