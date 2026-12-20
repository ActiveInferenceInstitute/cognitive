---
title: Analysis package
type: documentation
status: active
created: 2025-01-01
updated: 2026-10-10
tags:
  - analysis
  - tools
semantic_relations:
  - type: documents
    links:
      - "[[code/tools/README|Tools Overview]]"
      - "[[code/tools/src/models/active_inference/README|Active Inference runtime]]"
---

# Analysis package

Use the [experiment guide](../../../../docs/guides/experiments.md) for a worked
example. The package exports three functions from both `cognitive.analysis`
and `cognitive`. They load on demand and need no graphical backend.

| Function | Contract |
|---|---|
| `analyze_trajectory(record, *, bins=10)` | Return a JSON-ready dictionary for a validated discrete, continuous or hierarchical recording. Use 1–100 equal-width bins. |
| `write_report(records, output, *, title="Episode explorer")` | Validate a nonempty mapping of names to recordings and atomically replace the destination HTML file. Return its path. |
| `demo_recordings()` | Generate four seeded examples without local settings or input files. |

```python
from cognitive.analysis import analyze_trajectory, demo_recordings, write_report

runs = demo_recordings()
scores = analyze_trajectory(runs["Noisy sensor"])
print(round(scores["brier_score"], 3))
write_report(runs, "output/explorer.html")
```

This prints `0.445`. Load saved JSON with `cognitive.recordings.load_trajectory`
or use `parse_trajectory` for a decoded dictionary. Reports recompute summaries
from the validated arrays. They include every run, even when the viewer
selects only one. Share a report only with readers who may see all its data.

## Source map

- `diagnostics.py` computes state accuracy, confidence, reliability bins,
  multiclass Brier score, entropy, per-goal matches and order-zero tracking errors.
- `report.py` prepares the validated data and packages the HTML, CSS and scripts.
- `chart.js` selects series and draws their SVG paths at the available width.
  `report.js` connects keyboard, playback, download and step inspection.
- [Tests](../../../tests/README.md) cover numerical identities, escaped labels,
  round trips, packaging and browser behavior.
