#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

# The gate is qualified on one uv release. `[tool.uv] required-version` in
# pyproject.toml is the wider install compatibility floor; this is the version
# the gate actually tests. Keep it in sync with the CI setup-uv pin.
UV_GATE_VERSION="0.13.6"

check_uv_version() {
    local have
    have="$(command -v uv >/dev/null 2>&1 && uv --version 2>/dev/null | awk '{print $2}' || true)"
    if [ -z "$have" ]; then
        echo "gate requires uv ${UV_GATE_VERSION}, found none on PATH" >&2
        echo "install it from https://docs.astral.sh/uv/ and retry" >&2
        exit 127
    fi
    if [ "$have" != "$UV_GATE_VERSION" ]; then
        echo "gate requires uv ${UV_GATE_VERSION}, found ${have} — run \`uv self update --version ${UV_GATE_VERSION}\` or use the pinned toolchain (e.g. \`uv tool run --from uv==${UV_GATE_VERSION} uv run ...\`)" >&2
        echo "the compatibility floor is declared by required-version; this gate tests ${UV_GATE_VERSION}" >&2
        exit 2
    fi
}
check_uv_version
# The project supports Python 3.12 only. PYTHON_VERSION can select a specific
# 3.12 interpreter; uv enforces the project's Python requirement.
PYTHON_VERSION="${PYTHON_VERSION:-3.12}"
exec uv run --locked --extra dev --python "$PYTHON_VERSION" python code/scripts/gate.py "$@"
