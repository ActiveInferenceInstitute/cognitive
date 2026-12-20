"""Reopen and inspect real episodes, with corruption controls for each schema."""

import json
from pathlib import Path

import numpy as np
import pytest
from cognitive.cli import main
from cognitive.episodes import (
    ContinuousTrajectory,
    HierarchicalTrajectory,
    corridor_hierarchy,
    run_continuous_episode,
    run_hierarchical_episode,
)
from cognitive.recordings import load_trajectory, summarize_trajectory
from cognitive.settings import Settings
from cognitive.simulation import Trajectory, example_model, run_episode
from Things.Continuous_Generic import ContinuousActiveInference


@pytest.fixture(scope="module")
def recordings(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    root = tmp_path_factory.mktemp("recordings")
    config = Settings().inference_config(temporal_horizon=1)
    continuous = ContinuousActiveInference(n_obs=1, dt=0.03, precision_learning_rate=0.1)
    continuous.step(np.ones(1))
    return {
        "continuous": run_continuous_episode(
            continuous, 7, process_noise=0.2, sensor_noise=0.1, seed=5
        ).save_json(root / "continuous.json"),
        "hierarchical": run_hierarchical_episode(
            corridor_hierarchy(), config, config, 7, decision_interval=3, seed=5
        ).save_json(root / "hierarchy.json"),
        "discrete": run_episode(example_model(), config, 7, seed=5).save_json(
            root / "discrete.json"
        ),
    }


@pytest.mark.parametrize("kind", ["discrete", "continuous", "hierarchical"])
def test_read_only_inspection_and_round_trip(
    recordings: dict[str, Path], kind: str, tmp_path: Path, capsys, monkeypatch
) -> None:
    path = recordings[kind]
    original = path.read_bytes()
    record = load_trajectory(path)
    assert json.loads(record.save_json(tmp_path / "copy.json").read_text()) == json.loads(original)
    # No dependence on settings from the current project.
    monkeypatch.chdir(tmp_path)
    (tmp_path / "config.yaml").write_text("simulation: [")
    assert main(["inspect", str(path), "--json"]) == 0
    stats = json.loads(capsys.readouterr().out)
    assert stats == summarize_trajectory(record)
    assert (stats["kind"], stats["steps"], stats["seed"]) == (kind, 7, 5)
    if isinstance(record, ContinuousTrajectory):
        assert stats["duration"] == pytest.approx(7 * 0.03)
        np.testing.assert_array_equal(stats["final_state"], record.states[-1])
        assert stats["mean_free_energy"] == pytest.approx(sum(record.free_energy) / 7)
    elif isinstance(record, HierarchicalTrajectory):
        assert stats["decisions"] == 3
        hits = sum(
            observed == np.argmax(record.goal_preferences[record.goals[t // 3]])
            for t, observed in enumerate(record.lower.observations)
        )
        assert stats["goal_match_rate"] == hits / 7
        assert stats["lower"] == record.lower.summary()
    else:
        assert isinstance(record, Trajectory) and sum(stats["action_counts"]) == 7
    assert main(["inspect", str(path)]) == 0
    assert f"kind: {kind}" in capsys.readouterr().out
    assert path.read_bytes() == original
    assert not (tmp_path / "output").exists()


@pytest.mark.parametrize(
    "kind,key,bad",
    [
        ("continuous", "kind", "other"),
        ("continuous", "schema_version", True),
        ("continuous", "extra", 1),
        ("continuous", "seed", -1),
        ("continuous", "config.n_obs", True),
        ("continuous", "config.dt", -1),
        ("continuous", "config.observation_precision", [1e9]),
        ("continuous", "config.state_precision", [2, 2]),
        ("continuous", "time", [1e12 + k * 0.1 for k in range(8)]),
        ("continuous", "config.alpha", "1.0"),
        ("continuous", "config.precision_learning_rate", 2),
        ("continuous", "config.observation_precision", [0]),
        ("continuous", "config.process_dynamics", [[1]]),
        ("continuous", "config.n_orders", 2),
        ("continuous", "time", [1]),
        ("continuous", "time", list(range(8))),
        ("continuous", "actions", [[0, True]] * 7),
        ("continuous", "observations", [[1, 2]] * 7),
        ("continuous", "free_energy", [-1] * 7),
        ("continuous", "states", [[1, 2]] * 7 + [[float("inf"), 2]]),
        ("hierarchical", "lower", None),
        ("hierarchical", "lower.actions", [True] * 7),
        ("hierarchical", "lower.observations", [4] * 7),
        ("hierarchical", "upper_config", None),
        ("hierarchical", "upper_config.temperature", None),
        ("hierarchical", "upper_config.decision_interval", 0),
        ("hierarchical", "upper_model.D", [0.5, 0.5]),
        ("hierarchical", "upper_model.A", [[1, 0], [1, 0]]),
        ("hierarchical", "decision_steps", [0, 3, 5]),
        ("hierarchical", "goals", [0, True, 0]),
        ("hierarchical", "goals", [0, 2, 0]),
        ("hierarchical", "observation_map", [0, 1, 1, 2]),
        ("hierarchical", "upper_posteriors", [[0.9, 0.3]] * 3),
        ("hierarchical", "upper_beliefs", [[0.5, 0.5]] * 3),
        ("hierarchical", "goal_preferences", [0, 1]),
        ("discrete", "config", {}),
        ("discrete", "config.method", "other"),
        ("discrete", "config.temperature", -1),
        ("discrete", "states", [0] * 7 + [2**63]),
        ("discrete", "policy_posteriors", [[0.5, 0.500005]] * 7),
    ],
)
def test_invalid_recording_produces_no_figures(
    kind: str, key: str, bad: object, recordings: dict[str, Path], tmp_path: Path, capsys
) -> None:
    raw = json.loads(recordings[kind].read_bytes())
    parent, _, field = key.rpartition(".")
    (raw[parent] if parent else raw)[field] = bad
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError):
        load_trajectory(path)
    assert main(["plot", str(path), "--output", str(tmp_path / "figures")]) == 2
    assert capsys.readouterr().err.startswith("error:")
    assert not (tmp_path / "figures").exists()


@pytest.mark.parametrize("key,field", [("upper_config", "temperature"), ("upper_model", "E")])
def test_hierarchy_cannot_silently_default_missing_parameters(
    key: str, field: str, recordings: dict[str, Path], tmp_path: Path
) -> None:
    raw = json.loads(recordings["hierarchical"].read_bytes())
    del raw[key][field]
    path = tmp_path / "missing.json"
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match=key):
        load_trajectory(path)


def test_duplicate_fields_and_false_decompositions_are_rejected(
    recordings: dict[str, Path], tmp_path: Path
) -> None:
    path = tmp_path / "bad.json"
    path.write_text('{"schema_version": 1, "schema_version": 1}')
    with pytest.raises(ValueError, match="Duplicate"):
        load_trajectory(path)
    raw = json.loads(recordings["discrete"].read_bytes())
    raw["risk"][0][0] = -1
    raw["ambiguity"][0][0] = raw["efe"][0][0] + 1
    with pytest.raises(ValueError, match="risk"):
        Trajectory.from_dict(raw)


@pytest.mark.visualization
@pytest.mark.parametrize("kind", ["continuous", "hierarchical"])
def test_redraw_leaves_original_intact(
    kind: str, recordings: dict[str, Path], tmp_path: Path, capsys
) -> None:
    path = recordings[kind]
    before = path.read_bytes()
    args = ["plot", str(path), "--output", str(tmp_path), "--json", "--set", "output.dpi=60"]
    if kind == "continuous":
        assert main([*args, "--step", "0"]) == 2
        assert "--step" in capsys.readouterr().err
        expected = ["episode.png"]
    else:
        args += ["--step", "6"]
        expected = ["episode.png", "efe_step6.png"]
    assert main(args) == 0
    files = [Path(name) for name in json.loads(capsys.readouterr().out)["files"]]
    assert [file.name for file in files] == expected
    assert all(file.read_bytes().startswith(b"\x89PNG") for file in files)
    assert path.read_bytes() == before


def test_continuous_cli_reproduces_explicit_world_parameters(tmp_path: Path) -> None:
    assert (
        main(
            [
                "continuous",
                "--steps",
                "5",
                "--seed",
                "23",
                "--output",
                str(tmp_path),
                "--control-gain",
                "0.8",
                "--process-noise",
                "0.2",
                "--no-figures",
            ]
        )
        == 0
    )
    record = load_trajectory(tmp_path / "trajectory.json")
    expected = run_continuous_episode(
        ContinuousActiveInference(), 5, seed=23, process_noise=0.2, control_gain=0.8
    )
    assert isinstance(record, ContinuousTrajectory)
    np.testing.assert_array_equal(record.states, expected.states)
    np.testing.assert_array_equal(record.actions, expected.actions)


def test_impossible_actions_are_rejected(recordings: dict[str, Path]) -> None:
    raw = json.loads(recordings["discrete"].read_bytes())
    raw["policy_posteriors"] = [[a, 1 - a] for a in raw["actions"]]
    with pytest.raises(ValueError, match="zero probability"):
        Trajectory.from_dict(raw)


def test_tied_goals_count_all_equal_maxima(recordings: dict[str, Path]) -> None:
    record = load_trajectory(recordings["hierarchical"])
    assert isinstance(record, HierarchicalTrajectory)
    record.goal_preferences.fill(0.0)
    assert summarize_trajectory(record)["goal_match_rate"] == 1.0


def test_goal_match_tracks_switches_and_the_partial_last_interval(recordings: dict[str, Path]):
    run = load_trajectory(recordings["hierarchical"])
    assert isinstance(run, HierarchicalTrajectory)
    # Score the recorded observations against a known schedule of changing goals.
    run.goals[:] = [0, 1, 0]
    run.lower.observations[:] = [0, 0, 3, 3, 3, 3, 0]
    assert summarize_trajectory(run)["goal_match_rate"] == 6 / 7
