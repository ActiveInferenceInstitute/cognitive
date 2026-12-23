"""The declaration reader ships in the wheel and must import without a checkout."""

from __future__ import annotations

import importlib.util
import shutil
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
MODULE = REPO_ROOT / "code" / "tools" / "src" / "models" / "active_inference" / "gnn_spec.py"


def _load_copy(directory: Path):
    copy = directory / "gnn_spec.py"
    shutil.copyfile(MODULE, copy)
    spec = importlib.util.spec_from_file_location("gnn_spec_wheel_probe", copy)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_import_outside_a_checkout_defers_the_root_lookup(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    module = _load_copy(tmp_path)  # importing must not raise

    for accessor in (module.root, module.spec_path, module.pin_path):
        with pytest.raises(FileNotFoundError):
            accessor()


def test_the_reader_still_finds_the_checkout_here(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(REPO_ROOT)
    module = _load_copy(tmp_path)
    assert module.spec_path().is_file()
    assert module.pin_path().is_file()
