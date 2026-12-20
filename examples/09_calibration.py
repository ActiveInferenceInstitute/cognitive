"""Compare a correctly modelled sensor with an overconfident one on the same world."""

import argparse
import json
from pathlib import Path

from cognitive.analysis import analyze_trajectory, write_report
from cognitive.settings import load_settings
from cognitive.simulation import example_model, run_episode
from cognitive.sweeps import save_sweep, sweep_model

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output", type=Path, default=Path("output/examples/09_calibration"))
parser.add_argument("--seeds", type=int, default=24, help="pairs for the sensor study")
args = parser.parse_args()

config = load_settings(environ={}).inference_config(temporal_horizon=2, learning_rate=1.0)
world = example_model(sensor_noise=0.38)
runs = {
    name: run_episode(agent, config, steps=48, seed=7, process=world)
    for name, agent in (("Matched", world), ("Overconfident", example_model(sensor_noise=0.1)))
}
report = write_report(runs, args.output / "calibration.html", title="Can I trust this sensor?")
scores = {}
for name, run in runs.items():
    run.save_json(args.output / f"{name.lower()}.json")
    scores[name] = analyze_trajectory(run)
    print(name, "Brier score", round(scores[name]["brier_score"], 4))
(args.output / "scores.json").write_text(
    json.dumps(scores, allow_nan=False, indent=2) + "\n", encoding="utf-8"
)
print(report)

# Keep the process fixed. Vary only the observation model used by the agent.
grid = sweep_model(
    example_model,
    "assumed_noise",
    [0.1, 0.38],
    config,
    process=world,
    diagnostics=True,
    steps=48,
    seeds=range(args.seeds),
)
print(save_sweep(grid, args.output / "sweep.json"))
