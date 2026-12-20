"""
Active Inference Framework for Cognitive Modeling.
"""

from importlib import import_module
from typing import TYPE_CHECKING, Any

from .models.active_inference import (
    ActionExplanation,
    ActiveInferenceDispatcher,
    ActiveInferenceFactory,
    ActiveInferenceModel,
    AdaptiveControl,
    DiscreteGenerativeModel,
    HomeostaticControl,
    HomeostaticFactory,
    HomeostaticInference,
    InferenceConfig,
    InferenceMethod,
    ModelState,
    PolicyAggregation,
    PolicyExplanation,
    PolicyType,
)
from .utils.matrix_utils import (
    compute_entropy,
    ensure_matrix_properties,
    expected_free_energy,
    kl_divergence,
    softmax,
)

if TYPE_CHECKING:
    from .analysis import analyze_trajectory, demo_recordings, write_report
    from .sweeps import compare_sweep, load_sweep, save_sweep
    from .visualization.matrix_plots import MatrixPlotter


_LAZY = {
    "MatrixPlotter": ".visualization.matrix_plots",
    "analyze_trajectory": ".analysis",
    "demo_recordings": ".analysis",
    "write_report": ".analysis",
    "compare_sweep": ".sweeps",
    "load_sweep": ".sweeps",
    "save_sweep": ".sweeps",
}


def __getattr__(name: str) -> Any:
    """Load reporting and plotting dependencies only on demand."""
    if name not in _LAZY:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(_LAZY[name], __name__), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))


__version__ = "2.1.0"

__all__ = [
    "ActionExplanation",
    "ActiveInferenceDispatcher",
    "ActiveInferenceFactory",
    "ActiveInferenceModel",
    "AdaptiveControl",
    "DiscreteGenerativeModel",
    "HomeostaticControl",
    "HomeostaticFactory",
    "HomeostaticInference",
    "InferenceConfig",
    "InferenceMethod",
    "MatrixPlotter",
    "ModelState",
    "PolicyAggregation",
    "PolicyExplanation",
    "PolicyType",
    "analyze_trajectory",
    "compare_sweep",
    "demo_recordings",
    "load_sweep",
    "save_sweep",
    "write_report",
    "compute_entropy",
    "ensure_matrix_properties",
    "expected_free_energy",
    "kl_divergence",
    "softmax",
]
