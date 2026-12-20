"""Numerical oracles for diagnostics and schema 1 in-memory recording checks."""

from __future__ import annotations

import json
import math
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
from cognitive import analyze_trajectory
from cognitive.episodes import (
    corridor_hierarchy,
    run_continuous_episode,
    run_hierarchical_episode,
)
from cognitive.recordings import (
    Recording,
    goal_outcomes,
    load_trajectory,
    parse_trajectory,
    summarize_trajectory,
)
from cognitive.settings import Settings
from cognitive.simulation import corridor_model, run_episode
from Things.Continuous_Generic import ContinuousActiveInference


@pytest.fixture(scope="module")
def records() -> dict[str, Recording]:
    cfg = Settings().inference_config(temporal_horizon=1)
    continuous = ContinuousActiveInference(n_states=3, n_orders=2, n_obs=1)
    continuous.step(np.array([0.2]))  # Preserve a nonzero start time.
    return {
        "discrete": run_episode(corridor_model(length=3), cfg, 5, seed=5),
        "continuous": run_continuous_episode(continuous, 2, seed=5, process_noise=0.1),
        "hierarchical": run_hierarchical_episode(
            corridor_hierarchy(), cfg, cfg, 7, decision_interval=3, seed=5
        ),
    }


def _decoded(run: Recording) -> dict:
    """Simulate the result of an independent strict JSON round trip."""
    return json.loads(json.dumps(run.to_dict(), allow_nan=False))


@pytest.mark.parametrize("kind", ["discrete", "continuous", "hierarchical"])
def test_in_memory_and_file_parsers_agree(records, kind: str, tmp_path: Path) -> None:
    original = records[kind]
    raw = _decoded(original)
    from_mapping = parse_trajectory(raw)
    from_file = load_trajectory(original.save_json(tmp_path / "run.json"))
    assert type(from_mapping) is type(from_file) is type(original)
    assert from_mapping.to_dict() == from_file.to_dict() == raw
    scores = analyze_trajectory(from_mapping)
    assert scores["kind"] == kind
    assert json.loads(json.dumps(scores, allow_nan=False)) == analyze_trajectory(from_file)
    assert from_mapping.to_dict() == raw  # Analysis must leave the input data intact.


@pytest.mark.parametrize(
    "kind,field,key",
    [
        ("continuous", "config", "observation_matrix"),
        ("hierarchical", "upper_model", "A"),
        ("hierarchical", "upper_config", "temperature"),
    ],
)
def test_metadata_is_independent_across_decode_and_export(records, kind, field, key) -> None:
    # Use a fresh instance so a failure cannot alter a later test's fixture.
    raw = _decoded(records[kind])
    before = deepcopy(raw)
    parsed = parse_trajectory(raw)
    exported = parsed.to_dict()
    if key == "temperature":
        raw[field][key] = -1
        exported[field][key] = -2
    else:
        raw[field][key][0][0] = -1
        exported[field][key][0][0] = -2
    assert parsed.to_dict() == before


def test_continuous_metadata_keeps_additional_json_parameters(records) -> None:
    raw = _decoded(records["continuous"])
    raw["config"]["sensor_notes"] = {"channels": ["left"]}
    assert parse_trajectory(raw).to_dict() == raw


@pytest.mark.parametrize("bad", [None, [], 3, "{}", {"kind": "other"}, {"kind": "continuous"}])
def test_invalid_decoded_record_is_rejected(bad: object) -> None:
    with pytest.raises(ValueError):
        parse_trajectory(bad)


@pytest.mark.parametrize(
    "kind,path,value",
    [
        ("discrete", ("schema_version",), True),
        ("discrete", ("config", "discount_factor"), math.inf),
        ("discrete", ("beliefs", 1, 1), math.nan),
        ("discrete", ("states", 0), 3),
        ("continuous", ("actions", 0, 0), -math.inf),
        ("continuous", ("config", "dt"), math.nan),
        ("continuous", ("config", "dt"), 1e308),
        ("continuous", ("config", "alpha"), 10**400),
        ("continuous", ("config", "state_precision", 0), 0),
        ("continuous", ("time", 1), 9.0),
        ("hierarchical", ("goal_preferences", 1, 1), math.inf),
        ("hierarchical", ("lower", "observations", 0), 4),
        ("hierarchical", ("decision_steps", 2), 5),
        ("hierarchical", ("upper_posteriors", 1, 1), math.nan),
        ("hierarchical", ("upper_model", "B", 0, 1, 0), math.inf),
        ("hierarchical", ("upper_config", "decision_interval"), False),
    ],
)
def test_decoded_schema_checks_nested_fields(records, kind, path, value) -> None:
    raw = _decoded(records[kind])
    target = raw
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    with pytest.raises(ValueError):
        parse_trajectory(raw)


def test_nonfinite_values_in_additional_metadata_are_rejected(records) -> None:
    raw = _decoded(records["continuous"])
    raw["config"]["sensor_notes"] = {"channels": [math.nan]}
    with pytest.raises(ValueError):
        parse_trajectory(raw)


def test_summary_is_recomputed_after_decoding(records) -> None:
    raw = _decoded(records["hierarchical"])
    expected = raw["lower"]["summary"]
    raw["lower"]["summary"] = {"steps": 5000}
    record = parse_trajectory(raw)
    assert summarize_trajectory(record)["lower"] == expected
    assert record.to_dict()["lower"]["summary"] == expected


def test_discrete_scores_use_updated_beliefs_and_multiclass_brier(records) -> None:
    raw = _decoded(records["discrete"])
    # The deliberately wrong initial estimate is outside the scoring window.
    # Step one is correct only with lowest-index tie breaking.
    raw["states"] = [0, 0, 2, 1, 1, 0]
    raw["beliefs"] = [
        [0, 0, 1],
        [0.4, 0.4, 0.2],
        [0.6, 0.1, 0.3],
        [0.1, 0.8, 0.1],
        [0, 0, 1],
        [0.2, 0.4, 0.4],
    ]
    run = parse_trajectory(raw)
    before = run.to_dict()
    scores = analyze_trajectory(run, bins=5)
    assert scores["steps"] == 5
    assert scores["top_state_accuracy"] == 2 / 5
    assert scores["mean_confidence"] == pytest.approx(3.2 / 5)
    assert scores["mean_true_state_mass"] == pytest.approx(1.7 / 5)
    assert scores["brier_score"] == pytest.approx((0.56 + 0.86 + 0.06 + 2 + 0.96) / 5)
    entropy = -sum(p * math.log(p) for row in raw["beliefs"][1:] for p in row if p)
    assert scores["mean_state_entropy"] == pytest.approx(entropy / 5)
    calibration = scores["calibration"]
    bins = calibration["bins"]
    # Intervals start at their lower endpoint, and confidence 1 is in the last bin.
    assert [b["count"] for b in bins] == [0, 0, 2, 1, 2]
    assert bins[0] == {"low": 0, "high": 0.2, "count": 0, "accuracy": None, "confidence": None}
    assert [b["confidence"] for b in bins[2:]] == pytest.approx([0.4, 0.6, 0.9])
    assert [b["accuracy"] for b in bins[2:]] == [0.5, 0, 0.5]
    assert calibration["expected_calibration_error"] == pytest.approx((0.2 + 0.6 + 0.8) / 5)
    pooled = analyze_trajectory(run, bins=1)["calibration"]
    assert pooled["expected_calibration_error"] == pytest.approx(abs(0.64 - 0.4))
    assert run.to_dict() == before


@pytest.mark.parametrize("correct,expected_brier,expected_gap", [(True, 0, 0), (False, 2, 1)])
def test_certain_predictions_reach_brier_and_calibration_endpoints(
    records, correct, expected_brier, expected_gap
) -> None:
    raw = _decoded(records["discrete"])
    raw["states"] = [0] * 6
    raw["beliefs"] = [[1, 0, 0] if correct else [0, 1, 0]] * 6
    result = analyze_trajectory(parse_trajectory(raw), bins=100)
    assert result["brier_score"] == expected_brier
    assert result["mean_state_entropy"] == 0
    assert result["calibration"]["expected_calibration_error"] == expected_gap
    assert result["calibration"]["bins"][-1]["count"] == 5


@pytest.mark.parametrize("bins", [True, 0, 101, 1.5, "10"])
def test_bin_count_requires_an_integer_in_range(records, bins) -> None:
    with pytest.raises(ValueError, match="bins"):
        analyze_trajectory(records["discrete"], bins=bins)


def test_analysis_requires_a_parsed_record(records) -> None:
    with pytest.raises(TypeError):
        analyze_trajectory(_decoded(records["discrete"]))


def test_continuous_errors_use_only_order_zero_after_each_step(records) -> None:
    raw = _decoded(records["continuous"])
    raw["states"] = [[500, 500, 500], [1, 2, 3], [0, 1, 2]]
    # The initial means and higher derivatives would dominate the true errors
    # of (3, -1, 0) and (-4, 1, 0) if included by mistake.
    raw["belief_means"] = [
        [[0, 90]] * 3,
        [[4, 90], [1, 90], [3, 90]],
        [[-4, 90], [2, 90], [2, 90]],
    ]
    result = analyze_trajectory(parse_trajectory(raw))
    assert result["steps"] == 2
    assert result["bias_by_state"] == pytest.approx([-0.5, 0, 0])
    assert result["mae_by_state"] == pytest.approx([3.5, 1, 0])
    assert result["rmse_by_state"] == pytest.approx([math.sqrt(12.5), 1, 0])
    assert result["rmse"] == pytest.approx(math.sqrt(27 / 6))


@pytest.mark.parametrize("scale", [0.0, 1e-300, 1e300])
def test_continuous_rmse_avoids_squaring_extreme_errors(records, scale: float) -> None:
    raw = _decoded(records["continuous"])
    raw["states"] = [[0] * 3] * 3
    raw["belief_means"] = [[[value, 0]] * 3 for value in (0.0, scale, -scale)]
    with np.errstate(over="raise", invalid="raise", under="raise"):
        result = analyze_trajectory(parse_trajectory(raw))
    assert result["rmse"] == scale
    assert result["rmse_by_state"] == result["mae_by_state"] == [scale] * 3
    assert result["bias_by_state"] == [0.0] * 3


def test_unrepresentable_continuous_error_is_rejected(records) -> None:
    raw = _decoded(records["continuous"])
    raw["states"][1][0] = -1e308
    raw["belief_means"][1][0][0] = 1e308
    with pytest.raises(ValueError, match="numeric range"):
        analyze_trajectory(parse_trajectory(raw))


def test_finite_average_of_extreme_energies_is_json_serializable(records) -> None:
    raw = _decoded(records["continuous"])
    raw["free_energy"] = [1e308, 1e308]
    with np.errstate(over="raise", invalid="raise"):
        summary = summarize_trajectory(parse_trajectory(raw))
    assert summary["mean_free_energy"] == 1e308
    assert json.loads(json.dumps(summary, allow_nan=False)) == summary


def test_goal_scores_count_tied_maxima_and_partial_final_interval(records) -> None:
    raw = _decoded(records["hierarchical"])
    raw["goals"] = [0, 1, 0]
    raw["goal_preferences"] = [[1, 1, 0, 0], [0, 0, 1, 1]]
    raw["lower"]["observations"] = [1, 0, 3, 3, 1, 2, 1]
    run = parse_trajectory(raw)
    active, matches = goal_outcomes(run)
    np.testing.assert_array_equal(active, [0, 0, 0, 1, 1, 1, 0])
    np.testing.assert_array_equal(matches, [True, True, False, True, False, True, True])
    result = analyze_trajectory(run)
    assert result["goal_match_rate"] == 5 / 7
    assert result["goal_match_rate"] == summarize_trajectory(run)["goal_match_rate"]
    assert result["goals"] == [
        {"goal": 0, "decisions": 2, "steps": 4, "matches": 3, "match_rate": 3 / 4},
        {"goal": 1, "decisions": 1, "steps": 3, "matches": 2, "match_rate": 2 / 3},
    ]
    categorical = analyze_trajectory(run.lower)
    for key in ("calibration", "brier_score", "mean_state_entropy", "top_state_accuracy"):
        assert result[key] == categorical[key]


def test_unselected_goals_have_no_estimated_match_rate(records) -> None:
    raw = _decoded(records["hierarchical"])
    raw["goals"] = [1, 1, 1]
    result = analyze_trajectory(parse_trajectory(raw))
    assert result["goals"][0] == {
        "goal": 0,
        "decisions": 0,
        "steps": 0,
        "matches": 0,
        "match_rate": None,
    }
    assert result["goals"][1]["steps"] == 7
