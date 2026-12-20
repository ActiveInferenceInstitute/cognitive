from typing import TYPE_CHECKING

from .continuous_generic import ContinuousActiveInference, ContinuousState

if TYPE_CHECKING:
    from .visualization import ContinuousVisualizer


def __getattr__(name: str) -> type:
    """Defer the graphical backend until a caller asks for the plotter."""
    if name != "ContinuousVisualizer":
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from .visualization import ContinuousVisualizer

    globals()[name] = ContinuousVisualizer
    return ContinuousVisualizer


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))


__all__ = ["ContinuousActiveInference", "ContinuousState", "ContinuousVisualizer"]
