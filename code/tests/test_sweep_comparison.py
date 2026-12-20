"""Matched-seed comparisons and reusable sweep files, including the public CLI."""

from __future__ import annotations

import csv
import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from cognitive import InferenceConfig, analyze_trajectory, simulation, sweeps
from cognitive.cli import main
from cognitive.simulation import example_model, run_episode
from cognitive.sweeps import (
    SWEEP_METRICS,
    SweepRow,
    compare_sweep,
    load_sweep,
    save_sweep,
    summarize_sweep,
    sweep,
    sweep_model,
)

DIAGNOSTICS = ("brier_score", "top_state_accuracy", "expected_calibration_error")


def _config() -> InferenceConfig:
    return InferenceConfig("variational", "discrete", 1, 1.0, 1.0)


def _rows() -> list[SweepRow]:
    # The proposal and reference orders differ. Paired differences by seed
    # are [-1, 0, 4] for value 2 and exactly [1, 1, 1] for value 4.
    return [
        SweepRow(
            "temperature",
            value,
            seed,
            {
                "steps": 5,
                "seed": seed,
                "action_counts": [1, 4],
                "mean_free_energy": energy,
                "mean_complexity": 0.0,
                "mean_accuracy": -energy,
                "belief_accuracy": 0.8,
                "preference_rate": 0.6,
                "mean_policy_entropy": 0.4,
            },
        )
        for value, observations in [
            (1.0, [(9, 6), (2, 2), (4, 4)]),
            (2.0, [(4, 4), (9, 10), (2, 1)]),
            (4.0, [(2, 3), (4, 5), (9, 7)]),
        ]
        for seed, energy in observations
    ]


def test_comparison_pairs_by_seed_with_hand_calculated_uncertainty() -> None:
    report = compare_sweep(_rows(), 1)
    assert report["seeds"] == [2, 4, 9]
    assert report["direction"] == "candidate - baseline"
    assert report["interval_scope"] == "pointwise"
    assert report["warnings"] and report["seed"] == 0
    first, second = report["comparisons"]
    assert first["pairs"] == 3
    assert first["value"] == 2
    assert first["baseline_mean"] == 4
    assert first["candidate_mean"] == 5
    assert first["differences"] == [-1, 0, 4]
    assert first["mean_difference"] == 1 and first["median_difference"] == 0
    assert first["sample_std"] == pytest.approx(math.sqrt(7))
    assert first["standard_error"] == pytest.approx(math.sqrt(7 / 3))
    assert first["negative"] == first["positive"] == first["zero"] == 1
    assert second["value"] == 4
    assert second["sample_std"] == second["standard_error"] == 0
    assert second["ci_low"] == second["ci_high"] == 1
    assert second["positive"] == 3
    assert compare_sweep(_rows()[::-1], "1") == report


def test_bootstrap_agrees_with_direct_paired_resampling_across_batches() -> None:
    # 100,000 draws exceed one internal block for three pairs.
    report = compare_sweep(_rows(), 1, confidence=0.8, resamples=100000, seed=17)
    candidate = report["comparisons"][0]
    rng = np.random.default_rng(17)
    means = rng.choice([-1.0, 0.0, 4.0], size=(100000, 3)).mean(axis=1)
    assert [candidate["ci_low"], candidate["ci_high"]] == pytest.approx(
        np.percentile(means, [10, 90])
    )
    assert report["method"] == "paired_percentile_bootstrap"
    assert report["confidence"] == 0.8 and report["seed"] == 17
    # Choosing a different baseline must also change the paired difference sign.
    reverse = compare_sweep(_rows(), 2, resamples=5)
    assert reverse["comparisons"][0]["differences"] == [1, 0, -4]
    assert any("draws" in warning for warning in reverse["warnings"])


def test_tiny_paired_differences_retain_sample_variability() -> None:
    rows = [
        replace(
            row,
            summary={
                **row.summary,
                "belief_accuracy": 1e-200 if row.value == 2 and row.seed == 2 else 0.0,
            },
        )
        for row in _rows()
        if row.value in (1, 2) and row.seed in (2, 4)
    ]
    result = compare_sweep(rows, 1, metric="belief_accuracy")["comparisons"][0]
    assert result["differences"] == [1e-200, 0.0]
    assert result["sample_std"] == pytest.approx(1e-200 / math.sqrt(2), abs=0, rel=1e-15)
    assert result["standard_error"] == pytest.approx(5e-201, abs=0, rel=1e-15)


def test_integer_model_label_preserves_saved_and_paired_contract(tmp_path: Path) -> None:
    rows = sweep_model(
        lambda x: example_model(preference=x), "temporal_horizon", [1, 2.0], _config(), steps=3
    )
    assert all(type(row.value) is int for row in rows)
    loaded = load_sweep(save_sweep(rows, tmp_path / "integer.json"))
    assert compare_sweep(loaded, "1")["comparisons"][0]["value"] == 2


@pytest.mark.parametrize(
    "label, values",
    [
        ("temporal_horizon", [1, 2.5]),
        ("method", [1]),
        ("policy_aggregation", [1]),
        ("temperature", [1, -1]),
        (" ", [1]),
    ],
)
def test_invalid_model_labels_or_values_fail_before_running(label, values) -> None:
    calls = []

    def factory(value):
        calls.append(value)
        return example_model(preference=value)

    with pytest.raises(ValueError):
        sweep_model(factory, label, values, _config(), steps=2)
    assert not calls


@pytest.mark.parametrize("metric", SWEEP_METRICS)
def test_one_seed_has_no_estimate_of_sampling_variability(metric: str) -> None:
    rows = sweep(example_model(), _config(), "temperature", [1.0, 2.0], steps=4, diagnostics=True)
    report = compare_sweep(rows, 1, metric=metric)
    assert report["warnings"]
    result = report["comparisons"][0]
    assert result["pairs"] == 1
    assert result["mean_difference"] == rows[1].summary[metric] - rows[0].summary[metric]
    assert result["sample_std"] is result["standard_error"] is None
    assert result["ci_low"] is result["ci_high"] is None


def test_model_sweep_can_hold_the_process_fixed_and_score_each_agent(tmp_path: Path) -> None:
    world = example_model(sensor_noise=0.38)
    values = [0.02, 0.38]
    seeds = [9, 1]
    rows = sweep_model(
        example_model,
        "sensor_noise",
        values,
        _config(),
        steps=12,
        seeds=seeds,
        process=world,
        diagnostics=True,
    )
    default = sweep_model(example_model, "sensor_noise", values, _config(), steps=12, seeds=seeds)
    assert default[0].summary == run_episode(example_model(0.02), _config(), 12, seed=9).summary()
    assert default[0].summary["belief_accuracy"] != rows[0].summary["belief_accuracy"]
    assert not set(DIAGNOSTICS).intersection(default[0].summary)
    for row in rows:
        run = run_episode(
            example_model(float(row.value)), _config(), 12, seed=row.seed, process=world
        )
        scores = analyze_trajectory(run)
        assert row.summary == {
            **run.summary(),
            "brier_score": scores["brier_score"],
            "top_state_accuracy": scores["top_state_accuracy"],
            "expected_calibration_error": scores["calibration"]["expected_calibration_error"],
        }
    saved = load_sweep(save_sweep(rows, tmp_path / "agents.json"))
    assert saved == rows
    summary = summarize_sweep(saved)
    for metric in DIAGNOSTICS:
        assert summary[0][metric] == np.mean([row.summary[metric] for row in rows[:2]])
        assert summary[0][f"{metric}_std"] == np.std([row.summary[metric] for row in rows[:2]])
        report = compare_sweep(saved, 0.02, metric=metric)
        assert report["seeds"] == sorted(seeds)
        assert report["comparisons"][0]["differences"] == [
            rows[i + 2].summary[metric] - rows[i].summary[metric] for i in (1, 0)
        ]


def test_diagnostics_are_optional_but_must_be_consistent_across_rows(tmp_path: Path) -> None:
    args = (example_model(), _config(), "temperature", [1.0, 2.0])
    plain = sweep(*args, steps=4)
    scored = sweep(*args, steps=4, diagnostics=True)
    for base, extra in zip(plain, scored, strict=True):
        assert set(extra.summary) - set(base.summary) == set(DIAGNOSTICS)
        assert base.summary == {key: extra.summary[key] for key in base.summary}
    with pytest.raises(ValueError, match="--diagnostics"):
        compare_sweep(plain, 1, metric="brier_score")
    partial = replace(plain[0], summary={**plain[0].summary, "brier_score": 0.3})
    for rows in ([plain[0], scored[1]], [scored[0], plain[1]], [partial, scored[1]]):
        with pytest.raises(ValueError, match="metrics|diagnostics"):
            summarize_sweep(rows)
        with pytest.raises(ValueError, match="metrics|diagnostics"):
            save_sweep(rows, tmp_path / "partial.json")
        with pytest.raises(ValueError, match="metrics|diagnostics"):
            compare_sweep(rows, 1)
    assert not (tmp_path / "partial.json").exists()
    with pytest.raises(ValueError, match="boolean"):
        sweep(*args, steps=4, diagnostics="false")
    with pytest.raises(ValueError, match="boolean"):
        sweep_model(example_model, "sensor_noise", [0.2], _config(), steps=2, diagnostics=1)


@pytest.mark.parametrize(
    "metric,invalid",
    [
        ("brier_score", -0.01),
        ("brier_score", 2.01),
        ("expected_calibration_error", -0.01),
        ("top_state_accuracy", 1.01),
        ("top_state_accuracy", True),
    ],
)
def test_saved_diagnostic_metrics_require_valid_scores(tmp_path: Path, metric, invalid) -> None:
    rows = sweep(example_model(), _config(), "temperature", [0.5, 1.0], steps=2, diagnostics=True)
    source = save_sweep(rows, tmp_path / "scored.json")
    data = json.loads(source.read_text())
    data["rows"][0]["summary"][metric] = invalid
    source.write_text(json.dumps(data))
    with pytest.raises(ValueError, match=metric):
        load_sweep(source)


@pytest.mark.parametrize(
    "samples,mean,std",
    [
        ([1e308, 1e308], 1e308, 0.0),
        ([-1e200, 1e200], 0.0, 1e200),
        ([-np.finfo(float).max, np.finfo(float).max], 0.0, np.finfo(float).max),
        ([-1e-200, 1e-200], 0.0, 1e-200),
    ],
)
def test_numeric_summary_handles_extreme_finite_inputs(samples, mean, std) -> None:
    rows = [
        replace(row, summary={**row.summary, "mean_free_energy": sample})
        for row, sample in zip(_rows()[:2], samples, strict=True)
    ]
    with np.errstate(all="raise"):
        result = summarize_sweep(rows)[0]
    assert result["mean_free_energy"] == mean
    assert result["mean_free_energy_std"] == std
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("invalid", [math.inf, -math.inf, math.nan, 10**400, True])
def test_numeric_summary_rejects_unrepresentable_values(invalid) -> None:
    row = _rows()[0]
    with pytest.raises(ValueError, match="finite"):
        summarize_sweep([replace(row, summary={**row.summary, "mean_free_energy": invalid})])
    with pytest.raises(ValueError, match="finite"):
        summarize_sweep([replace(row, value=invalid)])
    with pytest.raises(ValueError, match="finite"):
        sweep_model(lambda _: example_model(), "noise", [invalid], _config(), steps=1)


def test_sweep_accepts_the_same_stochastic_roundoff_as_an_episode(tmp_path: Path) -> None:
    model = replace(example_model(), A=np.array([[1 + 5e-9, 1 + 5e-9], [0.0, 0.0]]))
    rows = sweep(model, _config(), "temperature", [0.5, 1.0], steps=2)
    assert load_sweep(save_sweep(rows, tmp_path / "sweep.json")) == rows


def test_compatible_imports_and_model_sweep_roundtrip(tmp_path: Path) -> None:
    for name in ("SWEEPABLE", "SweepRow", "sweep", "sweep_model", "summarize_sweep", "save_table"):
        assert getattr(simulation, name) is getattr(sweeps, name)
    rows = sweep_model(
        example_model, "sensor_noise", [0.1, 0.3], _config(), steps=2, seeds=range(10)
    )
    target = save_sweep(rows, tmp_path / "nested/sweep.json")
    assert target.is_file()
    assert load_sweep(target) == rows
    assert compare_sweep(rows, 0.1, metric="mean_accuracy")["warnings"] == []
    data = json.loads(target.read_text())
    assert data["kind"] == "sweep" and data["schema_version"] == 1
    assert data["parameter"] == "sensor_noise" and data["values"] == [0.1, 0.3]
    assert data["steps"] == 2 and data["seeds"] == list(range(10))
    data["rows"].reverse()
    target.write_text(json.dumps(data))
    assert compare_sweep(load_sweep(target), "0.1") == compare_sweep(rows, 0.1)


@pytest.mark.parametrize(
    "parameter,values",
    [
        ("policy_aggregation", ["min", "marginal"]),
        ("temporal_horizon", [1, 2]),
        ("temperature", [0.25, 0.75]),
    ],
)
def test_real_sweep_roundtrip_and_baseline_types(tmp_path: Path, parameter, values) -> None:
    rows = sweep(example_model(), _config(), parameter, values, steps=4, seeds=[17, 2])
    saved = save_sweep(rows, tmp_path / "saved.json")
    loaded = load_sweep(saved)
    assert loaded == rows
    report = compare_sweep(loaded, str(values[1]))
    assert report["baseline"] == values[1]
    assert report["seeds"] == [2, 17]
    assert report["comparisons"][0]["value"] == values[0]


@pytest.mark.parametrize(
    "options",
    [
        {"baseline": 3},
        {"baseline": True},
        {"metric": "action_counts"},
        {"confidence": -0.5},
        {"confidence": 1},
        {"confidence": True},
        {"confidence": math.inf},
        {"resamples": 0},
        {"resamples": True},
        {"resamples": 1_000_001},
        {"seed": -5},
        {"seed": 1.5},
    ],
)
def test_invalid_comparison_options_are_rejected(options) -> None:
    with pytest.raises(ValueError):
        compare_sweep(_rows(), **{"baseline": 1, **options})


def test_only_matched_unique_equal_length_episodes_can_be_compared(tmp_path: Path) -> None:
    rows = _rows()
    first, *others = rows
    changed = {**first.summary, "steps": 1, "action_counts": [1, 0]}
    target = save_sweep(rows, tmp_path / "sweep.json")
    original = target.read_bytes()
    for bad, reason in [
        ([], "non-empty"),
        ([first, *rows], "Duplicate seed"),
        (others, "matched seeds"),
        (
            [replace(first, seed=18, summary={**first.summary, "seed": 18}), *others],
            "matched seeds",
        ),
        ([replace(first, parameter="discount_factor"), *others], "one parameter"),
        ([replace(first, summary=changed), *others], "same number of steps"),
    ]:
        with pytest.raises(ValueError, match=reason):
            compare_sweep(bad, 1)
        with pytest.raises(ValueError, match=reason):
            save_sweep(bad, target)
        assert target.read_bytes() == original
    with pytest.raises(ValueError, match="two distinct"):
        compare_sweep(rows[:3], 1)


@pytest.mark.parametrize(
    "field,invalid",
    [
        ("schema_version", True),
        ("kind", "trajectory"),
        ("additional", 0),
        ("parameter", ""),
        ("values", [1, 1, 4]),
        ("values", [1, 2]),
        ("steps", 1),
        ("seeds", [2, 4, 9.0]),
        ("seeds", [2, 4, 8]),
        ("rows", {}),
        ("rows", [[]]),
        ("row.seed", True),
        ("row.value", math.inf),
        ("row.extra", None),
        ("row.value", -1),
        ("row.summary", {}),
        ("summary.seed", 0),
        ("summary.steps", 0),
        ("summary.mean_free_energy", 100),
        ("summary.mean_accuracy", 0.5),
        ("summary.mean_complexity", -1.0),
        ("summary.preference_rate", math.nan),
        ("summary.belief_accuracy", 1.01),
        ("summary.mean_policy_entropy", 1.0),
        ("summary.action_counts", [True, 4]),
        ("summary.action_counts", [1, 3]),
    ],
)
def test_invalid_sweep_files_are_rejected(tmp_path: Path, field: str, invalid) -> None:
    path = save_sweep(_rows(), tmp_path / "sweep.json")
    data = json.loads(path.read_text())
    scope, _, key = field.rpartition(".")
    destination = {"": data, "row": data["rows"][0], "summary": data["rows"][0]["summary"]}[scope]
    destination[key] = invalid
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        load_sweep(path)


@pytest.mark.parametrize("payload", ["{", "[]", '{"seed": 1, "seed": 2}'])
def test_bad_json_names_the_sweep(tmp_path: Path, payload: str) -> None:
    path = tmp_path / "sweep.json"
    path.write_text(payload)
    with pytest.raises(ValueError, match="[Ss]weep"):
        load_sweep(path)


def test_compare_cli_consumes_a_saved_sweep_without_simulation(tmp_path: Path, capsys) -> None:
    source = save_sweep(_rows(), tmp_path / "sweep.json")
    original = source.read_bytes()
    output = tmp_path / "reports"
    args = ["compare", str(source), "--baseline", "1", "--seed", "9", "--confidence", "0.8"]
    assert main([*args, "--json", "--output", str(output)]) == 0
    report = json.loads(capsys.readouterr().out)
    files = report.pop("files")
    assert files == [str(output / name) for name in ("comparison.json", "comparison.csv")]
    assert report == json.loads((output / "comparison.json").read_text())
    assert report == compare_sweep(_rows(), 1, seed=9, confidence=0.8)
    with (output / "comparison.csv").open(newline="") as handle:
        table = list(csv.DictReader(handle))
    assert len(table) == 2 and float(table[0]["mean_difference"]) == 1
    assert main(args) == 0
    assert "80.00% bootstrap interval" in capsys.readouterr().out
    assert source.read_bytes() == original


def test_compare_cli_rejects_aliases_before_writing(tmp_path: Path, capsys) -> None:
    source = save_sweep(_rows(), tmp_path / "comparison.json")
    original = source.read_bytes()
    args = ["compare", str(source), "--baseline", "1", "--output", str(tmp_path)]
    assert main(args) == 2
    assert "Unsafe" in capsys.readouterr().err
    assert not (tmp_path / "comparison.csv").exists()
    assert source.read_bytes() == original
    target = tmp_path / "elsewhere"
    target.mkdir()
    (target / "comparison.json").write_text("previous")
    (target / "comparison.csv").hardlink_to(target / "comparison.json")
    assert main([*args[:-1], str(target)]) == 2
    assert "distinct" in capsys.readouterr().err
    assert (target / "comparison.json").read_text() == "previous"


def test_compare_cli_checks_every_output_parent_before_writing(tmp_path: Path, capsys) -> None:
    source = save_sweep(_rows(), tmp_path / "sweep.json")
    before = source.read_bytes()
    output = tmp_path / "results"
    figure = tmp_path / "chart.svg"
    for folder, chart in [(output, source / "chart.svg"), (source / "nested" / "folder", figure)]:
        assert (
            main(
                [
                    "compare",
                    str(source),
                    "--baseline",
                    "1",
                    "--output",
                    str(folder),
                    "--figure",
                    str(chart),
                ]
            )
            == 2
        )
        assert "not a directory" in capsys.readouterr().err
        assert not output.exists()
        assert not figure.exists()
        assert source.read_bytes() == before


def test_cli_sweep_then_compare_one_pair(tmp_path: Path, capsys) -> None:
    assert (
        main(
            [
                "sweep",
                "--parameter",
                "policy_aggregation",
                "--values",
                "min,marginal",
                "--seeds",
                "1",
                "--steps",
                "2",
                "--no-figures",
                "--output",
                str(tmp_path),
                "--json",
            ]
        )
        == 0
    )
    source = tmp_path / "sweep.json"
    assert str(source) in json.loads(capsys.readouterr().out)["files"]
    assert main(["compare", str(source), "--baseline", "min"]) == 0
    assert "interval unavailable" in capsys.readouterr().out
    assert main(["compare", str(source), "--baseline", "min", "--metric", "brier_score"]) == 2
    assert "--diagnostics" in capsys.readouterr().err


def test_cli_can_save_and_compare_diagnostic_metrics(tmp_path: Path, capsys) -> None:
    args = [
        "sweep",
        "--parameter",
        "temperature",
        "--values",
        "0.1,1",
        "--seeds",
        "2",
        "--steps",
        "4",
        "--no-figures",
        "--output",
        str(tmp_path),
        "--diagnostics",
        "--json",
    ]
    assert main(args) == 0
    result = json.loads(capsys.readouterr().out)
    source = tmp_path / "sweep.json"
    rows = load_sweep(source)
    assert result["summary"] == summarize_sweep(rows)
    for table in ("sweep_episodes.csv", "sweep_summary.csv"):
        with (tmp_path / table).open(newline="") as handle:
            assert set(DIAGNOSTICS).issubset(next(csv.DictReader(handle)))
    for metric in DIAGNOSTICS:
        assert main(["compare", str(source), "--baseline", "1", "--metric", metric, "--json"]) == 0
        report = json.loads(capsys.readouterr().out)
        assert report == {**compare_sweep(rows, 1, metric=metric), "files": []}


@pytest.mark.visualization
@pytest.mark.parametrize(
    "metric,title,unit,scale",
    [
        ("brier_score", "Brier score", "Brier score units", 1),
        ("top_state_accuracy", "Top-state accuracy", "percentage points", 100),
        ("expected_calibration_error", "Expected calibration error", "percentage points", 100),
    ],
)
def test_diagnostic_plots_preserve_metric_units(metric, title, unit, scale) -> None:
    import matplotlib.pyplot as plt
    from cognitive.visualization.comparison import plot_comparison

    rows = sweep_model(
        example_model,
        "sensor_noise",
        [0.05, 0.4],
        _config(),
        steps=10,
        seeds=[2, 4],
        diagnostics=True,
    )
    report = compare_sweep(rows, 0.05, metric=metric)
    fig = plot_comparison(report)
    try:
        fig.canvas.draw()
        assert any(title in text.get_text() for text in fig.texts)
        chart = fig.axes[0]
        assert unit in chart.get_xlabel()
        observed = chart.collections[0].get_offsets()[:, 0]
        expected = np.array(report["comparisons"][0]["differences"]) * scale
        np.testing.assert_allclose(observed, expected)
    finally:
        plt.close(fig)


@pytest.mark.visualization
def test_effect_plot_shows_matched_observations_estimates_and_intervals() -> None:
    import matplotlib.pyplot as plt
    from cognitive.visualization.comparison import plot_comparison

    report = compare_sweep(_rows(), 1)
    fig = plot_comparison(report)
    try:
        fig.canvas.draw()
        chart, table = fig.axes
        assert "nats" in chart.get_xlabel()
        assert [tick.get_text() for tick in chart.get_yticklabels()] == ["2.0", "4.0"]
        zero, mean = chart.lines
        assert zero.get_label() == "No change"
        np.testing.assert_array_equal(zero.get_xdata(), [0, 0])
        np.testing.assert_array_equal(mean.get_xdata(), [1, 1])
        seeds, intervals, _ = chart.collections
        np.testing.assert_array_equal(seeds.get_offsets()[:, 0], [-1, 0, 4, 1, 1, 1])
        for row, segment in zip(report["comparisons"], intervals.get_segments(), strict=True):
            assert segment[:, 0] == pytest.approx([row["ci_low"], row["ci_high"]])
        assert "95% interval" in [text.get_text() for text in table.texts]
    finally:
        plt.close(fig)


@pytest.mark.visualization
def test_rate_plot_preserves_all_dense_candidates_and_converts_display_units() -> None:
    import matplotlib.pyplot as plt
    from cognitive.visualization.comparison import plot_comparison

    rows = [
        replace(row, value=i, summary={**row.summary, "preference_rate": (i % 5) / 5})
        for i in range(1, 52)
        for row in _rows()[:3]
    ]
    report = compare_sweep(rows, 1, metric="preference_rate", resamples=100)
    fig = plot_comparison(report)
    try:
        fig.canvas.draw()
        chart = fig.axes[0]
        assert "percentage points" in chart.get_xlabel()
        assert len(chart.get_yticklabels()) < 50
        assert chart.collections[0].get_offsets().shape == (150, 2)
        assert chart.lines[-1].get_xdata()[0] == pytest.approx(20)
        assert report["comparisons"][0]["mean_difference"] == pytest.approx(0.2)
    finally:
        plt.close(fig)


@pytest.mark.visualization
@pytest.mark.parametrize(
    "suffix,magic", [("png", b"\x89PNG"), ("pdf", b"%PDF-"), ("svg", b"<?xml")]
)
def test_single_pair_figure_cli(tmp_path: Path, capsys, suffix: str, magic: bytes) -> None:
    import matplotlib.pyplot as plt
    from cognitive.visualization.comparison import plot_comparison

    rows = [row for row in _rows() if row.seed == 2]
    fig = plot_comparison(compare_sweep(rows, 1))
    try:
        assert any("Interval unavailable" in text.get_text() for text in fig.texts)
        assert len(fig.axes[0].collections) == 1
    finally:
        plt.close(fig)
    source = save_sweep(rows, tmp_path / "sweep.json")
    figure = tmp_path / "figures" / f"pairs.{suffix}"
    previous = plt.get_fignums()
    assert main(["compare", str(source), "--baseline", "1", "--figure", str(figure), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["files"] == [str(figure)]
    assert figure.read_bytes().startswith(magic)
    assert plt.get_fignums() == previous


@pytest.mark.visualization
def test_invalid_figure_path_cannot_clobber_input_or_create_partial_tables(
    tmp_path: Path, capsys
) -> None:
    source = save_sweep(_rows(), tmp_path / "sweep.json")
    before = source.read_bytes()
    figure = tmp_path / "alias.svg"
    figure.hardlink_to(source)
    output = tmp_path / "results"
    for target in (figure, tmp_path / "file.xyz", output / "comparison.csv" / "plot.svg"):
        assert (
            main(
                [
                    "compare",
                    str(source),
                    "--baseline",
                    "1",
                    "--output",
                    str(output),
                    "--figure",
                    str(target),
                ]
            )
            == 2
        )
        assert capsys.readouterr().err
        assert not output.exists()
        assert source.read_bytes() == before


@pytest.mark.visualization
def test_inconsistent_plot_records_fail_before_creating_a_figure() -> None:
    import matplotlib.pyplot as plt
    from cognitive.visualization.comparison import plot_comparison

    previous = plt.get_fignums()
    with pytest.raises(ValueError, match="sweep comparison"):
        plot_comparison({})
    for key, value in (
        ("ci_low", 1000),
        ("differences", [0.0, math.nan, 0.0]),
        ("mean_difference", math.inf),
    ):
        report = compare_sweep(_rows(), 1)
        report["comparisons"][0][key] = value
        with pytest.raises(ValueError):
            plot_comparison(report)
    assert plt.get_fignums() == previous
