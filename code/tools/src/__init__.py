"""
Active Inference Framework for Cognitive Modeling.
"""

from typing import TYPE_CHECKING

from .models.active_inference import (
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
    from .visualization.matrix_plots import MatrixPlotter


def __getattr__(name: str) -> type:
    """Defer the graphical backend until a caller asks for the plotter."""
    if name != "MatrixPlotter":
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from .visualization.matrix_plots import MatrixPlotter

    globals()[name] = MatrixPlotter
    return MatrixPlotter


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))


__version__ = "2.1.0"

__all__ = [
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
    "PolicyType",
    "compute_entropy",
    "ensure_matrix_properties",
    "expected_free_energy",
    "kl_divergence",
    "softmax",
]
