"""Shared JSON and array checks for saved records."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


def read_record(path: str | Path, *, kind: str = "trajectory") -> dict[str, Any]:
    """Read one JSON object without silently discarding duplicate fields."""

    def unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        record = dict(pairs)
        if len(record) != len(pairs):
            raise ValueError(f"Duplicate field in {kind} JSON")
        return record

    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=unique)
    except (json.JSONDecodeError, UnicodeError, RecursionError) as error:
        raise ValueError(f"Invalid {kind} JSON: {error}") from error
    if not isinstance(raw, dict):
        raise ValueError(f"{kind.capitalize()} JSON must contain a mapping")
    return raw


def numeric(value: Any, name: str, shape: tuple[int, ...] | None = None) -> np.ndarray:
    """Reject booleans even in mixed arrays, ragged data and non-finite values."""
    try:
        items = np.asarray(value, dtype=object)
        if any(isinstance(item, (bool, np.bool_)) for item in items.flat):
            raise ValueError
        array = np.asarray(value)
        if array.dtype.kind not in "iuf":
            raise ValueError
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{name} must be a numeric array") from error
    if shape is not None and array.shape != shape:
        raise ValueError(f"{name} must have shape {shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain finite values")
    return array.astype(float)


def indices(value: Any, name: str, size: int, limit: int | None = None) -> np.ndarray:
    """Validate indices before conversion so large integers retain their exact value."""
    items = np.asarray(value, dtype=object)
    if items.shape != (size,):
        raise ValueError(f"{name} has inconsistent length")
    for item in items:
        if (
            isinstance(item, (bool, np.bool_))
            or not isinstance(item, (int, float, np.integer, np.floating))
            or not 0 <= item < 2**63
            or int(item) != item
        ):
            raise ValueError(f"{name} must contain non-negative 64-bit integers")
        if limit is not None and item >= limit:
            raise ValueError(f"{name} index out of range")
    return items.astype(np.int64)


def check_rows(array: np.ndarray, name: str) -> None:
    """Check the categorical distributions in an already dimensioned array."""
    if (
        np.any(array < 0)
        or np.any(array > 1)
        or not np.allclose(array.sum(axis=1), 1, rtol=0, atol=1e-8)
    ):
        raise ValueError(f"{name} must contain probability rows")


def record_mean(values: np.ndarray) -> float:
    """Average finite recording values without overflowing a large intermediate sum."""
    with np.errstate(over="raise", invalid="raise"):
        try:
            return float(np.mean(values))
        except FloatingPointError:
            scale = float(np.max(np.abs(values)))
            return scale * float(np.mean(values / scale))
