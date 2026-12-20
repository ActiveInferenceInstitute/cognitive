"""Gallery captions and hash receipts are checked against their recorded data."""

from __future__ import annotations

import hashlib
import inspect
import json
import re
from pathlib import Path

import pytest
from cognitive.sweeps import compare_sweep, load_sweep
from PIL import Image
from scripts.regenerate_gallery import FIGURES, gallery_markdown, main, regenerate_gallery


def test_gallery_parameters_match_the_generator_defaults() -> None:
    root = Path(__file__).resolve().parents[2]
    text = (root / "docs/visualization/gallery.md").read_text()
    parameters = json.loads(re.search(r"```json\n(.*?)\n```", text, re.S).group(1))
    signature = inspect.signature(regenerate_gallery)
    for name in ("steps", "seed", "seeds"):
        assert parameters[name] == signature.parameters[name].default
    assert parameters["temperatures"] == [0.1, 0.3, 1.0, 3.0]
    assert parameters["comparison"]["baseline"] in parameters["temperatures"]
    assert parameters["comparison"]["metric"] == "preference_rate"
    assert set(re.findall(r"\]\(figures/([^)]+)\)", text)) == set(FIGURES)
    assert "`plot_comparison`" in text


@pytest.mark.visualization
def test_gallery_generator_writes_captions_figures_and_verifiable_hashes(tmp_path: Path) -> None:
    root = tmp_path / "vault"
    for name, content in {"one": "[[two]]", "two": "[[one]]"}.items():
        path = root / "knowledge_base/cognitive" / f"{name}.md"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"---\ntitle: {name}\ntype: concept\n---\n{content}\n")
    output = tmp_path / "generated"
    receipt = regenerate_gallery(root, output, steps=3, seed=2, seeds=1)
    assert "code/tools/src/utils/matrix_utils.py" in receipt["sources"]
    for source in ("sweeps.py", "visualization/_style.py", "visualization/comparison.py"):
        assert f"code/tools/src/{source}" in receipt["sources"]
    assert "code/Things/Continuous_Generic/__init__.py" in receipt["sources"]
    assert receipt["runtime"]["python"] and receipt["runtime"]["numpy"]
    for name in FIGURES:
        with Image.open(output / "figures" / name) as image:
            image.verify()
    for path, digest in receipt["outputs"].items():
        assert hashlib.sha256((output / path).read_bytes()).hexdigest() == digest
    assert set(receipt["outputs"]) == {
        str(path.relative_to(output))
        for path in output.rglob("*")
        if path.is_file() and path.name != "receipt.json"
    }
    comparison = json.loads((output / "comparison.json").read_text())
    samples = load_sweep(output / "sweep.json")
    assert comparison == compare_sweep(samples, **receipt["parameters"]["comparison"])
    assert all(row["ci_low"] is None for row in comparison["comparisons"])
    report = json.loads((output / "report.json").read_text())
    page = (output / "gallery.md").read_text()
    assert page == gallery_markdown(receipt["parameters"], report)
    assert "One matched seed cannot estimate an interval" in page
    assert "--steps 3 --seed 2 --seeds 1" in page
    data = json.loads(re.search(r"```json\n(.*?)\n```", page, re.S).group(1))
    assert data["steps"] == 3 and data["seed"] == 2 and data["seeds"] == 1
    assert not (root / "docs").exists()
    target = output / "figures" / "episode.png"
    target.write_bytes(b"corrupted")
    assert (
        hashlib.sha256(target.read_bytes()).hexdigest() != receipt["outputs"]["figures/episode.png"]
    )
    with pytest.raises(ValueError):
        regenerate_gallery(root, output, seeds=0)


@pytest.mark.visualization
def test_gallery_cli_publishes_only_with_the_flag(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = tmp_path / "vault"
    for name, link in (("one", "two"), ("two", "one")):
        path = root / "knowledge_base/cognitive" / f"{name}.md"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"---\ntitle: {name}\ntype: concept\n---\n[[{link}]]\n")
    output = tmp_path / "generated"
    (output / "figures").mkdir(parents=True)
    earlier = output / "figures" / "unrelated.png"
    earlier.write_bytes(b"previous run")
    (output / "notes.md").write_text("Keep me")
    assert (
        main(
            [
                "--root",
                str(root),
                "--output",
                str(output),
                "--publish",
                "--steps",
                "3",
                "--seeds",
                "3",
            ]
        )
        == 0
    )
    result = json.loads(capsys.readouterr().out)
    assert result["figures"] == len(FIGURES)
    assert earlier.read_bytes() == b"previous run"
    receipt = json.loads((output / "receipt.json").read_text())
    assert (output / "notes.md").read_text() == "Keep me"
    assert "notes.md" not in receipt["outputs"]
    assert "figures/unrelated.png" not in receipt["outputs"]
    assert len(receipt["outputs"]) == 23
    assert {"sweep.json", "comparison.json", "figures/temperature_comparison.png"} <= set(
        receipt["outputs"]
    )
    comparison = json.loads((output / "comparison.json").read_text())
    values = {
        (row.value, row.seed): row.summary["preference_rate"]
        for row in load_sweep(output / "sweep.json")
    }
    assert comparison["seeds"] == [0, 1, 2]
    for row in comparison["comparisons"]:
        assert row["differences"] == pytest.approx(
            [values[row["value"], seed] - values[1.0, seed] for seed in comparison["seeds"]]
        )
        assert row["ci_low"] <= row["ci_high"]
    assert "95% pointwise" in (output / "gallery.md").read_text()
    for filename in FIGURES:
        image = root / "docs/visualization/figures" / filename
        assert (
            hashlib.sha256(image.read_bytes()).hexdigest()
            == receipt["outputs"][f"figures/{filename}"]
        )
    assert "hierarchy.json" in (root / "docs/visualization/gallery.md").read_text()
    assert (root / "docs/visualization/gallery.md").read_bytes() == (
        output / "gallery.md"
    ).read_bytes()
    assert sorted(p.name for p in (root / "docs/visualization/figures").iterdir()) == sorted(
        FIGURES
    )
