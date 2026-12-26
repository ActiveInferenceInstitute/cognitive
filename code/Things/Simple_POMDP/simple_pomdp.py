from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from numbers import Real
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import yaml
from cognitive.models.active_inference.generative_model import DiscreteGenerativeModel
from cognitive.utils.matrix_utils import as_integer, normalize_mass
from cognitive.utils.matrix_utils import softmax as _softmax

EPS = 1e-12
_STEP_HISTORY_FIELDS = (
    "states",
    "observations",
    "actions",
    "beliefs",
    "efe_total",
    "efe_epistemic",
    "efe_pragmatic",
)
_LEGACY_V1_SCORES_KEY = "legacy_v1_scores"


@dataclass
class SimplePOMDPState:
    current_state: int
    beliefs: np.ndarray
    time_step: int = 0
    history: dict[str, list[Any]] = field(
        default_factory=lambda: {
            key: [] for key in (*_STEP_HISTORY_FIELDS, "free_energy", _LEGACY_V1_SCORES_KEY)
        }
    )


def _normalize(vector: np.ndarray) -> np.ndarray:
    vector = np.asarray(vector, dtype=float).reshape(-1)
    if vector.size == 0 or not np.all(np.isfinite(vector)):
        raise ValueError("Probability vector must be finite and non-empty")
    return normalize_mass(np.maximum(vector, 0.0))


def compute_expected_free_energy(
    A: np.ndarray,
    B: np.ndarray,
    C: np.ndarray,
    beliefs: np.ndarray,
    action: int,
) -> tuple[float, float, float]:
    """Return ``(total, epistemic_gain, pragmatic)`` for one action.

    ``total`` is the canonical expected free energy ``risk + ambiguity``.
    ``pragmatic`` is the risk term alone -- the divergence between predicted and
    preferred observations -- so the three returned numbers are three distinct
    quantities rather than two names for the same sum.  ``epistemic_gain`` is
    the expected information gain ``I(s; o)``, already reflected inside
    ``ambiguity`` and reported here as a diagnostic.
    """
    transition = np.asarray(B, dtype=float)
    if transition.ndim != 3 or not transition.size:
        raise ValueError("B must have non-empty shape (states, states, actions)")
    states, _, actions = transition.shape
    model = DiscreteGenerativeModel(
        np.asarray(A, dtype=float),
        transition,
        np.asarray(C, dtype=float),
        np.full(states, 1.0 / states),
        np.full(actions, 1.0 / actions),
    )
    total, risk, ambiguity, epistemic_gain = model.expected_free_energy(beliefs, action)
    return float(total), float(epistemic_gain), float(risk)


class SimplePOMDP:
    """Seeded discrete POMDP agent with one-step expected-free-energy planning.

    Every ``inference`` field is either used or rejected:

    * ``learning_rate`` in ``[0, 1]`` blends the Bayesian posterior into the belief;
      out-of-range values are rejected during construction.
    * ``temperature`` makes action selection stochastic: ``step()`` samples an
      action from ``softmax(-(G - ln E) / temperature)``, where ``G`` is the
      one-step expected free energy and ``E`` the action prior. Omit it for
      greedy selection (the minimum of ``G - ln E``, the zero-temperature limit).
    * ``seed`` seeds the random generator that samples transitions,
      observations, and actions. The root-level ``seed`` does the same; giving
      both with different values raises ``ValueError``. With neither, the
      seed is 7.
    * ``time_horizon`` / ``temporal_horizon`` must be 1 when present: the agent
      scores single actions, so a longer horizon would be silently ignored.
      Use ``ActiveInferenceDispatcher`` for multi-step policies.
    * ``step()`` returns the variational free energy of the updated belief
      relative to the predicted state distribution; at unit learning rate it
      equals the negative log evidence.
    * ``num_iterations`` and ``policy_learning_rate`` are rejected: the belief
      update is one exact Bayes step and the action prior ``E`` is never
      learned, so nothing would read them.
    """

    PLOT_FORMATS = frozenset({"png", "pdf", "svg"})
    REQUIRED_SECTIONS = {
        "model",
        "state_space",
        "observation_space",
        "action_space",
        "matrices",
        "inference",
        "visualization",
    }

    def __init__(self, config: str | Path | dict[str, Any]):
        self.config = self._load_config(config)
        self._validate_config()
        self.rng = np.random.Generator(np.random.PCG64(self._resolve_seed()))

        observations = self.config["observation_space"]["num_observations"]
        states = self.config["state_space"]["num_states"]
        actions = self.config["action_space"]["num_actions"]
        self.A = self._initialize_matrix("A_matrix", (observations, states))
        self.B = self._initialize_matrix("B_matrix", (states, states, actions))
        self.C = self._initialize_matrix("C_matrix", (observations,))
        self.D = self._initialize_matrix("D_matrix", (states,))
        self.E = self._initialize_matrix("E_matrix", (actions,))

        self._validate_matrices()

        initial_state = as_integer(
            self.config["state_space"].get("initial_state", 0), "initial_state"
        )
        self.state = SimplePOMDPState(current_state=initial_state, beliefs=self.D.copy())
        self.plotter = _SimplePOMDPPlotter(self)

    def _load_config(self, config: str | Path | dict[str, Any]) -> dict[str, Any]:
        if isinstance(config, dict):
            return deepcopy(config)
        config_path = Path(config).expanduser().resolve()
        with config_path.open(encoding="utf-8") as config_file:
            try:
                loaded = yaml.safe_load(config_file)
            except yaml.YAMLError as error:
                raise ValueError("Malformed POMDP configuration") from error
        if not isinstance(loaded, dict):
            raise ValueError("Configuration file must contain a mapping")
        visualization = loaded.get("visualization")
        if (
            isinstance(visualization, dict)
            and isinstance(visualization.get("output_dir"), str)
            and visualization["output_dir"].strip()
        ):
            output_path = Path(visualization["output_dir"]).expanduser()
            if not output_path.is_absolute():
                visualization["output_dir"] = str((config_path.parent / output_path).resolve())
        return loaded

    def _validate_config(self) -> None:
        missing = self.REQUIRED_SECTIONS.difference(self.config)
        if missing:
            raise ValueError(f"Missing required configuration sections: {sorted(missing)}")
        allowed_root = self.REQUIRED_SECTIONS | {"seed"}
        unknown_root = set(self.config).difference(allowed_root)
        if unknown_root:
            raise ValueError(f"Unknown configuration sections: {sorted(unknown_root)}")
        self._validate_section("model", {"name", "description", "version"})
        self._validate_section("state_space", {"num_states", "state_labels", "initial_state"})
        self._validate_section("observation_space", {"num_observations", "observation_labels"})
        self._validate_section("action_space", {"num_actions", "action_labels"})
        for space in ("state", "observation", "action"):
            section = self.config[f"{space}_space"]
            name = f"num_{space}s"
            size = as_integer(section.get(name), name)
            if size < 1:
                raise ValueError(f"{name} must be positive")
            section[name] = size
        self._validate_section(
            "inference",
            # num_iterations and policy_learning_rate are named here only so that
            # _validate_inference can explain why they are rejected.
            {
                "time_horizon",
                "temporal_horizon",
                "learning_rate",
                "temperature",
                "seed",
                "num_iterations",
                "policy_learning_rate",
            },
        )
        self._validate_inference()
        self._validate_section("visualization", {"output_dir", "formats", "dpi", "style"})
        self._validate_visualization()
        matrices = self.config.get("matrices")
        if not isinstance(matrices, dict):
            raise ValueError("matrices must be a mapping")
        expected_matrices = {"A_matrix", "B_matrix", "C_matrix", "D_matrix", "E_matrix"}
        if set(matrices) != expected_matrices:
            raise ValueError(
                "matrices must define exactly A_matrix, B_matrix, C_matrix, D_matrix, and E_matrix"
            )
        for name, spec in matrices.items():
            if not isinstance(spec, dict):
                raise ValueError(f"{name} must be a mapping")
            allowed = {
                "shape",
                "initialization",
                "initialization_params",
                "constraints",
                "description",
            }
            if "learning_rate" in spec:
                raise ValueError(
                    f"{name}.learning_rate is not used by SimplePOMDP: the matrices are "
                    "fixed after initialization; remove it"
                )
            unknown = set(spec).difference(allowed)
            if unknown:
                raise ValueError(f"Unknown {name} fields: {sorted(unknown)}")

    def _validate_visualization(self) -> None:
        """Check the plot settings that ``_SimplePOMDPPlotter`` applies."""
        visualization = self.config["visualization"]
        output_dir = visualization.get("output_dir")
        if not isinstance(output_dir, (str, Path)) or not str(output_dir).strip():
            raise ValueError("visualization.output_dir must be a non-empty path")
        formats = visualization.get("formats", ["png"])
        if (
            not isinstance(formats, (list, tuple))
            or not formats
            or not all(isinstance(fmt, str) and fmt in self.PLOT_FORMATS for fmt in formats)
        ):
            raise ValueError(
                f"visualization.formats must be a non-empty list drawn from "
                f"{sorted(self.PLOT_FORMATS)}"
            )
        if "dpi" in visualization:
            dpi = visualization["dpi"]
            if isinstance(dpi, bool) or not isinstance(dpi, (int, float)) or not 0 < dpi < 10_000:
                raise ValueError("visualization.dpi must be a positive number below 10000")
        style = visualization.get("style", {})
        if not isinstance(style, dict) or not set(style) <= {"colormap", "font_size"}:
            raise ValueError(
                "visualization.style must be a mapping with only colormap and font_size"
            )
        if "colormap" in style and style["colormap"] not in plt.colormaps():
            raise ValueError(
                f"visualization.style.colormap {style['colormap']!r} is not a colormap"
            )
        if "font_size" in style:
            size = style["font_size"]
            if (
                isinstance(size, bool)
                or not isinstance(size, (int, float))
                or not 0 < size < float("inf")
            ):
                raise ValueError("visualization.style.font_size must be a positive number")

    def _validate_inference(self) -> None:
        """Validate inference settings before model construction."""
        inference = self.config["inference"]
        unused = sorted({"num_iterations", "policy_learning_rate"}.intersection(inference))
        if unused:
            raise ValueError(
                f"inference fields {unused} are not used by SimplePOMDP (one exact Bayes "
                "update per step, action prior never learned); remove them"
            )
        for key in ("time_horizon", "temporal_horizon"):
            if key in inference and as_integer(inference[key], f"inference.{key}") != 1:
                raise ValueError(
                    f"inference.{key} must be 1: SimplePOMDP plans one step ahead. "
                    "Use ActiveInferenceDispatcher for multi-step policies"
                )
        learning_rate = inference.get("learning_rate", 1.0)
        try:
            finite_rate = (
                isinstance(learning_rate, Real)
                and not isinstance(learning_rate, bool)
                and np.isfinite(float(learning_rate))
            )
        except OverflowError:
            finite_rate = False
        if not finite_rate:
            raise ValueError("inference.learning_rate must be a finite number")
        if not 0.0 <= float(learning_rate) <= 1.0:
            raise ValueError("inference.learning_rate must be in [0, 1]")
        if "temperature" in inference:
            temperature = inference["temperature"]
            if isinstance(temperature, bool) or not isinstance(temperature, (int, float)):
                raise ValueError("inference.temperature must be a positive number")
            if not 0 < temperature < float("inf"):
                raise ValueError("inference.temperature must be finite and positive")
            try:
                inference["temperature"] = float(temperature)
            except OverflowError as error:
                raise ValueError("inference.temperature must be finite and positive") from error

    def _resolve_seed(self) -> int:
        """Return the generator seed from the root and ``inference`` settings."""
        root = self.config.get("seed")
        nested = self.config["inference"].get("seed")
        seeds = {
            as_integer(value, label)
            for label, value in (("seed", root), ("inference.seed", nested))
            if value is not None
        }
        if len(seeds) > 1:
            raise ValueError(
                f"seed ({root!r}) and inference.seed ({nested!r}) disagree; set only one"
            )
        seed = seeds.pop() if seeds else 7
        if seed < 0:
            raise ValueError("seed must be a non-negative integer")
        return seed

    def _validate_section(self, name: str, allowed: set[str]) -> None:
        value = self.config.get(name)
        if not isinstance(value, dict):
            raise ValueError(f"{name} must be a mapping")
        unknown = set(value).difference(allowed)
        if unknown:
            raise ValueError(f"Unknown {name} fields: {sorted(unknown)}")

    def _initialize_matrix(self, name: str, expected_shape: tuple[int, ...]) -> np.ndarray:
        spec = self.config["matrices"][name]
        raw_shape = spec.get("shape")
        if not isinstance(raw_shape, (list, tuple)) or not raw_shape:
            raise ValueError(f"{name} must have a positive shape")
        shape = tuple(as_integer(value, f"{name}.shape") for value in raw_shape)
        if any(value < 1 for value in shape):
            raise ValueError(f"{name} must have a positive shape")
        if shape != expected_shape:
            reason = {
                "A_matrix": "A matrix shape must match observation and state spaces",
                "B_matrix": "B matrix shape must match state and action spaces",
                "C_matrix": "C matrix must define one preference per observation",
                "D_matrix": "D matrix must define one prior per state",
                "E_matrix": "E matrix must define one prior per action",
            }[name]
            raise ValueError(f"{reason}: expected {expected_shape}, got {shape}")
        init = spec.get("initialization", "uniform")
        params = spec.get("initialization_params", {})
        if not isinstance(init, str):
            raise ValueError(f"{name}.initialization must be a string")
        allowed = {"description"}
        if init == "identity_based":
            allowed.add("strength")
        elif init == "log_preferences":
            allowed.add("preferences")
        if not isinstance(params, dict) or set(params) - allowed:
            raise ValueError(f"{name}.initialization_params must use only {sorted(allowed)}")
        constraints = spec.get("constraints", [])
        if not isinstance(constraints, (list, tuple)):
            raise ValueError(f"{name}.constraints must be a list")

        if init in {"random", "random_stochastic"}:
            matrix = self.rng.random(shape)
        elif init == "identity_based":
            strength = params.get("strength", 0.8)
            if (
                isinstance(strength, bool)
                or not isinstance(strength, (int, float, np.integer, np.floating))
                or not 0 <= strength <= 1
            ):
                raise ValueError("identity strength must be in [0, 1]")
            matrix = self._identity_based(shape, float(strength))
        elif init == "log_preferences":
            try:
                preferences = (
                    np.asarray(params["preferences"], dtype=float)
                    if "preferences" in params
                    else np.zeros(shape)
                )
            except (TypeError, ValueError, OverflowError) as error:
                raise ValueError(f"{name} preferences must be numeric") from error
            if preferences.shape != shape:
                raise ValueError(f"{name} preferences must have shape {shape}")
            if not np.all(np.isfinite(preferences)):
                raise ValueError(f"{name} must contain finite preferences")
            matrix = preferences
        elif init == "uniform":
            matrix = np.ones(shape, dtype=float) / float(np.prod(shape))
        else:
            raise ValueError(f"Unsupported initialization for {name}: {init}")

        for constraint in constraints:
            matrix = self._apply_constraint(matrix, constraint)
        return np.asarray(matrix, dtype=float)

    def _identity_based(self, shape: tuple[int, ...], strength: float) -> np.ndarray:
        if not 0.0 <= strength <= 1.0:
            raise ValueError("identity strength must be in [0, 1]")
        if len(shape) == 2:
            n_rows, n_cols = shape
            if n_rows == 1:
                return np.ones(shape, dtype=float)
            matrix = np.full(shape, (1.0 - strength) / (n_rows - 1))
            columns = np.arange(n_cols)
            matrix[columns % n_rows, columns] = strength
            return self._column_normalize(matrix)

        if len(shape) == 3:
            states, previous_states, actions = shape
            if states == 1:
                return np.ones(shape, dtype=float)
            tensor = np.full(shape, (1.0 - strength) / (states - 1))
            previous = np.arange(previous_states)[:, None]
            action = np.arange(actions)
            tensor[(previous + action) % states, previous, action] = strength
            return self._normalize_transition_tensor(tensor)

        raise ValueError("identity_based initialization supports 2D or 3D shapes")

    def _apply_constraint(self, matrix: np.ndarray, constraint: str) -> np.ndarray:
        if constraint == "non_negative":
            return np.maximum(matrix, 0.0)
        if constraint == "column_stochastic":
            if matrix.ndim == 3:
                return self._normalize_transition_tensor(matrix)
            return self._column_normalize(matrix)
        if constraint == "row_stochastic":
            if matrix.ndim == 3:
                raise ValueError("B_matrix uses column_stochastic, not row_stochastic")
            if matrix.ndim != 2:
                raise ValueError("row_stochastic requires a 2-D matrix")
            return self._row_normalize(matrix)
        if constraint == "sum_to_one":
            with np.errstate(over="ignore"):  # an overflowing total is rescaled below
                total = float(matrix.sum())
            if not total > 0.0:
                raise ValueError("sum_to_one cannot normalize an all-zero matrix")
            return normalize_mass(matrix.reshape(-1)).reshape(matrix.shape)
        raise ValueError(f"Unsupported matrix constraint: {constraint}")

    @staticmethod
    def _column_normalize(matrix: np.ndarray) -> np.ndarray:
        return normalize_mass(np.maximum(matrix, 0.0), axis=0, empty="zeros")

    @staticmethod
    def _row_normalize(matrix: np.ndarray) -> np.ndarray:
        return normalize_mass(np.maximum(matrix, 0.0), axis=1, empty="zeros")

    @classmethod
    def _normalize_transition_tensor(cls, tensor: np.ndarray) -> np.ndarray:
        return cls._column_normalize(tensor)

    def _validate_matrices(self) -> None:
        num_states = self.config["state_space"]["num_states"]
        for name, matrix in (("A", self.A), ("B", self.B)):
            if (
                not np.all(np.isfinite(matrix))
                or not np.all(matrix >= 0)
                or not np.allclose(matrix.sum(axis=0), 1.0, rtol=0, atol=1e-8)
            ):
                raise ValueError(f"{name} matrix must be column stochastic")

        for name, prior in (("D", self.D), ("E", self.E)):
            if not np.all(np.isfinite(prior)) or np.any(prior < 0) or not np.any(prior > 0):
                raise ValueError(f"{name} prior must be finite, non-negative with positive mass")
        self.D = _normalize(self.D)
        self.E = _normalize(self.E)
        initial_state = as_integer(
            self.config["state_space"].get("initial_state", 0), "initial_state"
        )
        if not 0 <= initial_state < num_states:
            raise ValueError("initial_state is out of range")

    def _validated_action(self, action: int) -> int:
        action = as_integer(action, "Action")
        if not 0 <= action < self.B.shape[2]:
            raise ValueError(f"Action out of range: {action}")
        return action

    def step(self, action: int | None = None) -> tuple[int, float]:
        if action is None:
            action, _ = self._select_action()
        else:
            action = self._validated_action(action)

        transition_probs = self.B[:, self.state.current_state, action]
        next_state = int(self.rng.choice(len(transition_probs), p=_normalize(transition_probs)))
        observation = self._get_observation(next_state)
        free_energy = self._update_beliefs(observation, action)

        total, epistemic, pragmatic = self._expected_free_energy_components()
        self.state.current_state = next_state
        self.state.time_step += 1
        self.state.history["states"].append(next_state)
        self.state.history["observations"].append(observation)
        self.state.history["actions"].append(action)
        self.state.history["beliefs"].append(self.state.beliefs.copy())
        self.state.history["free_energy"].append(float(free_energy))
        self.state.history["efe_total"].append(total.copy())
        self.state.history["efe_epistemic"].append(epistemic.copy())
        self.state.history["efe_pragmatic"].append(pragmatic.copy())

        return observation, float(free_energy)

    def run(self, steps: int, actions: list[int] | None = None) -> list[tuple[int, float]]:
        """Run a deterministic-length simulation and return observations/free energies."""
        steps = as_integer(steps, "steps")
        if steps < 0:
            raise ValueError("steps must be non-negative")
        if actions is None:
            return [self.step() for _ in range(steps)]
        if len(actions) != steps:
            raise ValueError("actions must contain exactly one action per step")
        validated = [self._validated_action(action) for action in actions]
        return [self.step(action) for action in validated]

    def reset(self) -> None:
        """Reset beliefs, time, and history to the configured prior."""
        initial_state = as_integer(
            self.config["state_space"].get("initial_state", 0), "initial_state"
        )
        self.state = SimplePOMDPState(initial_state, self.D.copy())

    def save_state(self, path: str | Path) -> Path:
        """Persist model state, history and the random stream as versioned YAML."""
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": 2,
            "rng_state": self.rng.bit_generator.state,
            "current_state": self.state.current_state,
            "beliefs": self.state.beliefs.tolist(),
            "time_step": self.state.time_step,
            "history": {
                key: [
                    value.tolist() if isinstance(value, np.ndarray) else value for value in values
                ]
                for key, values in self.state.history.items()
            },
        }
        temporary = None
        try:
            with NamedTemporaryFile(
                "w", dir=destination.parent, encoding="utf-8", delete=False
            ) as state_file:
                temporary = Path(state_file.name)
                yaml.safe_dump(payload, state_file, sort_keys=True)
            temporary.replace(destination)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        return destination

    def load_state(self, path: str | Path) -> None:
        """Validate the complete saved state before replacing the current state."""
        with Path(path).open(encoding="utf-8") as state_file:
            try:
                payload = yaml.safe_load(state_file)
            except yaml.YAMLError as error:
                raise ValueError("Unsupported or malformed POMDP state") from error
        if (
            not isinstance(payload, dict)
            or type(payload.get("schema_version")) is not int
            or payload["schema_version"] not in (1, 2)
        ):
            raise ValueError("Unsupported or malformed POMDP state")
        from_v1 = payload["schema_version"] == 1
        required = {"current_state", "beliefs", "time_step", "history"}
        if not from_v1:
            required.add("rng_state")
        missing = required.difference(payload)
        if missing:
            raise ValueError(f"Saved state is missing required fields: {sorted(missing)}")

        current_state = self._saved_integer(payload["current_state"], "current_state")
        if not 0 <= current_state < self.B.shape[0]:
            raise ValueError("Saved state dimensions are incompatible with this model")
        beliefs = self._saved_vector(payload["beliefs"], self.D.size, "beliefs", probability=True)
        time_step = self._saved_integer(payload["time_step"], "time_step")
        if time_step < 0:
            raise ValueError("Saved time_step must be non-negative")
        history = payload["history"]
        history_fields = {*_STEP_HISTORY_FIELDS, "free_energy"}
        if not from_v1:
            history_fields.add(_LEGACY_V1_SCORES_KEY)
        if not isinstance(history, dict) or set(history) != history_fields:
            raise ValueError("Saved history fields are incompatible with this model")
        for key in _STEP_HISTORY_FIELDS:
            if not isinstance(history[key], list) or len(history[key]) != time_step:
                raise ValueError(f"Saved history.{key} must be a list of length time_step")

        validated_history: dict[str, list[Any]] = {}
        for key, size in (
            ("states", self.B.shape[0]),
            ("observations", self.A.shape[0]),
            ("actions", self.B.shape[2]),
        ):
            indices = [
                self._saved_integer(value, f"history.{key}[{index}]")
                for index, value in enumerate(history[key])
            ]
            if any(not 0 <= value < size for value in indices):
                raise ValueError(f"Saved history.{key} indices must be in [0, {size})")
            validated_history[key] = indices
        for key in ("beliefs", "efe_total", "efe_epistemic", "efe_pragmatic"):
            probability = key == "beliefs"
            size = self.D.size if probability else self.B.shape[2]
            validated_history[key] = [
                self._saved_vector(values, size, f"history.{key}[{index}]", probability=probability)
                for index, values in enumerate(history[key])
            ]
        if from_v1:
            # Version 1 used the same field for two distinct score definitions.
            validated_history[_LEGACY_V1_SCORES_KEY] = self._saved_vector(
                history["free_energy"], time_step, "history.free_energy"
            ).tolist()
            validated_history["free_energy"] = []
        else:
            legacy_scores = history[_LEGACY_V1_SCORES_KEY]
            if not isinstance(legacy_scores, list) or len(legacy_scores) > time_step:
                raise ValueError(
                    f"Saved history.{_LEGACY_V1_SCORES_KEY} must be a prefix of history"
                )
            validated_history[_LEGACY_V1_SCORES_KEY] = self._saved_vector(
                legacy_scores, len(legacy_scores), f"history.{_LEGACY_V1_SCORES_KEY}"
            ).tolist()
            validated_history["free_energy"] = self._saved_vector(
                history["free_energy"], time_step - len(legacy_scores), "history.free_energy"
            ).tolist()
        # Earlier v1 files have no random stream. Keep the live one in that case.
        if "rng_state" in payload:
            self.rng = self._saved_rng(payload["rng_state"])
        self.state = SimplePOMDPState(
            current_state=current_state,
            beliefs=beliefs,
            time_step=time_step,
            history=validated_history,
        )

    @staticmethod
    def _saved_rng(value: Any) -> np.random.Generator:
        """Check PCG64 widths and the odd increment before passing state to NumPy."""

        def unsigned(number: object, bits: int) -> bool:
            return type(number) is int and 0 <= number < 1 << bits

        if (
            not isinstance(value, dict)
            or set(value) != {"bit_generator", "state", "has_uint32", "uinteger"}
            or value.get("bit_generator") != "PCG64"
            or not isinstance(value.get("state"), dict)
            or set(value["state"]) != {"state", "inc"}
            or not unsigned(value["state"].get("state"), 128)
            or not unsigned(value["state"].get("inc"), 128)
            or value["state"]["inc"] % 2 == 0
            or not unsigned(value.get("has_uint32"), 1)
            or not unsigned(value.get("uinteger"), 32)
        ):
            raise ValueError("Saved rng_state must be a valid PCG64 state")
        generator = np.random.Generator(np.random.PCG64(0))
        generator.bit_generator.state = value
        return generator

    @staticmethod
    def _saved_integer(value: Any, name: str) -> int:
        if isinstance(value, bool):
            raise ValueError(f"Saved {name} must be an integer")
        return as_integer(value, f"Saved {name}")

    @staticmethod
    def _saved_vector(
        values: Any, size: int, name: str, *, probability: bool = False
    ) -> np.ndarray:
        if not isinstance(values, list) or len(values) != size:
            raise ValueError(f"Saved {name} dimensions are incompatible with this model")
        if any(isinstance(value, bool) or not isinstance(value, Real) for value in values):
            raise ValueError(f"Saved {name} must contain finite numbers")
        try:
            vector = np.asarray(values, dtype=float)
        except (ValueError, OverflowError) as error:
            raise ValueError(f"Saved {name} must contain finite numbers") from error
        if not np.all(np.isfinite(vector)):
            raise ValueError(f"Saved {name} must contain finite numbers")
        if probability:
            if np.any(vector < 0.0) or not np.any(vector > 0.0):
                raise ValueError(f"Saved {name} must be non-negative with positive mass")
            # Re-dividing by 1 plus roundoff can change a saved belief by one
            # ulp and alter an otherwise exact continuation of the episode.
            with np.errstate(over="ignore"):
                if abs(vector.sum() - 1.0) > 8 * np.finfo(float).eps:
                    vector = _normalize(vector)
        return vector

    def _get_observation(self, state: int) -> int:
        probabilities = _normalize(self.A[:, state])
        return int(self.rng.choice(len(probabilities), p=probabilities))

    def _update_beliefs(self, observation: int, action: int) -> float:
        """Update beliefs and return the variational free energy of the result.

        The predicted state distribution is ``B[:, :, action] @ beliefs``. The
        Bayesian posterior updates that prediction, then ``learning_rate``
        blends it into the previous belief. The returned value is
        ``KL(q || predicted) - E_q[log p(o | s)]`` for the updated belief ``q``.
        At ``learning_rate == 1`` that equals the exact negative log evidence;
        positive likelihoods keep their true logarithm, and an exact zero
        likelihood uses ``log(EPS)`` as a finite diagnostic. A zero predicted
        probability where the updated belief has positive mass (for example a
        deterministic transition with ``learning_rate < 1``) also uses
        ``log(EPS)`` in the complexity term instead of returning infinity.
        """
        predicted = _normalize(self.B[:, :, action] @ self.state.beliefs)
        likelihood = self.A[observation, :]
        predicted_support = predicted > 0.0
        likelihood_support = likelihood > 0.0
        log_predicted = np.log(np.where(predicted_support, predicted, EPS))
        log_likelihood = np.log(np.where(likelihood_support, likelihood, EPS))
        joint_support = predicted_support & likelihood_support
        if np.any(joint_support):
            # Shift before exponentiating so positive evidence survives even
            # when every unscaled joint probability would round to zero.
            log_joint = log_predicted[joint_support] + log_likelihood[joint_support]
            with np.errstate(under="ignore"):
                weights = np.exp(log_joint - log_joint.max())
            posterior = np.zeros_like(predicted)
            posterior[joint_support] = weights / weights.sum()
        else:
            posterior = np.full(predicted.shape, 1.0 / predicted.size)
        learning_rate = float(self.config["inference"].get("learning_rate", 1.0))
        updated = _normalize((1.0 - learning_rate) * self.state.beliefs + learning_rate * posterior)
        self.state.beliefs = updated
        support = updated > 0.0
        log_updated = np.log(updated[support])
        complexity = max(
            float(np.sum(updated[support] * (log_updated - log_predicted[support]))), 0.0
        )
        accuracy = float(np.sum(updated * log_likelihood))
        return complexity - accuracy

    def _select_action(self) -> tuple[int, np.ndarray]:
        total, _, _ = self._expected_free_energy_components()
        action_prior = _normalize(self.E)
        support = np.flatnonzero(action_prior)
        scores = total[support] - np.log(action_prior[support])
        temperature = self.config["inference"].get("temperature")
        if temperature is None:
            return int(support[np.argmin(scores)]), total
        probabilities = _softmax(-scores, float(temperature))
        return int(self.rng.choice(support, p=probabilities)), total

    def _expected_free_energy_components(
        self, beliefs: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        # Validate and copy the transition tensor once across all candidate actions.
        model = DiscreteGenerativeModel(self.A, self.B, self.C, self.D, self.E)
        prior = self.state.beliefs if beliefs is None else beliefs
        components = np.asarray(
            [model.expected_free_energy(prior, action) for action in range(model.num_actions)]
        )
        return components[:, 0], components[:, 3], components[:, 1]

    def visualize(self, plot_type: str, **kwargs: Any) -> plt.Figure:
        return self.plotter.visualize(plot_type, **kwargs)


class _SimplePOMDPPlotter:
    def __init__(self, model: SimplePOMDP):
        self.model = model
        visualization = model.config["visualization"]
        self.output_dir = Path(visualization["output_dir"])
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.formats = list(visualization.get("formats", ["png"]))
        self.dpi = visualization.get("dpi")
        style = visualization.get("style", {})
        self.cmap = style.get("colormap", "viridis")
        self.font_size = style.get("font_size")

    def visualize(self, plot_type: str, **_: Any) -> plt.Figure:
        handlers = {
            "belief_evolution": self._plot_belief_evolution,
            "free_energy_landscape": self._plot_free_energy_landscape,
            "policy_evaluation": self._plot_policy_evaluation,
            "state_transitions": self._plot_state_transitions,
            "observation_likelihood": self._plot_observation_likelihood,
            "efe_components_detailed": self._plot_efe_components_detailed,
        }
        if plot_type not in handlers:
            raise ValueError(f"Unsupported plot type: {plot_type}")
        font = {"font.size": self.font_size} if self.font_size else {}
        with plt.rc_context(font):
            fig = handlers[plot_type]()
            try:
                for extension in self.formats:
                    fig.savefig(
                        self.output_dir / f"{plot_type}.{extension}",
                        bbox_inches="tight",
                        dpi=self.dpi if self.dpi else "figure",
                    )
            finally:
                plt.close(fig)
        return fig

    def _belief_history(self) -> np.ndarray:
        if self.model.state.history["beliefs"]:
            return np.asarray(self.model.state.history["beliefs"])
        return self.model.state.beliefs.reshape(1, -1)

    def _plot_belief_evolution(self) -> plt.Figure:
        beliefs = self._belief_history()
        fig, ax = plt.subplots(figsize=(10, 6))
        labels = self.model.config["state_space"].get("state_labels", [])
        for state_idx in range(beliefs.shape[1]):
            label = labels[state_idx] if state_idx < len(labels) else f"State {state_idx}"
            ax.plot(np.arange(beliefs.shape[0]), beliefs[:, state_idx], label=label)
        ax.set_title("Belief Evolution")
        ax.set_xlabel("Time Step")
        ax.set_ylabel("Belief Probability")
        ax.legend()
        return fig

    def _plot_free_energy_landscape(self) -> plt.Figure:
        titles = ["Total Expected Free Energy", "Epistemic Value", "Pragmatic Value"]
        values = self._belief_grid_values()
        fig = plt.figure(figsize=(18, 5))
        for idx, title in enumerate(titles):
            if values["x"].ndim == 1:
                ax = fig.add_subplot(1, 3, idx + 1)
                ax.plot(values["x"], values[title], marker=".")
                ax.set(xlabel="Belief in State 0", ylabel="Value", title=title)
                continue
            ax = fig.add_subplot(1, 3, idx + 1, projection="3d")
            surface = ax.plot_surface(values["x"], values["y"], values[title], cmap=self.cmap)
            ax.set_title(title)
            ax.set_xlabel("Belief in State 0")
            ax.set_ylabel("Belief in State 1")
            ax.set_zlabel("Value")
            fig.colorbar(surface, ax=ax, shrink=0.65)
        fig.tight_layout()
        return fig

    def _belief_grid_values(self) -> dict[str, np.ndarray]:
        states = self.model.D.size
        # A two-state simplex is a line. A single state has just one belief.
        axis = np.linspace(0.0, 1.0, 24) if states > 1 else np.ones(1)
        X, Y = np.meshgrid(axis, axis) if states > 2 else (axis, 1 - axis)
        values = {
            "x": X,
            "y": Y,
            "Total Expected Free Energy": np.full_like(X, np.nan),
            "Epistemic Value": np.full_like(X, np.nan),
            "Pragmatic Value": np.full_like(X, np.nan),
        }
        for index in np.ndindex(X.shape):
            remainder = 1.0 - X[index] - Y[index]
            if remainder < -EPS:
                continue
            beliefs = np.empty(states)
            beliefs[0] = X[index]
            if states > 1:
                beliefs[1] = Y[index]
            if states > 2:
                beliefs[2:] = max(remainder, 0.0) / (states - 2)
            total, epistemic, pragmatic = self.model._expected_free_energy_components(beliefs)
            values["Total Expected Free Energy"][index] = float(np.min(total))
            values["Epistemic Value"][index] = float(np.mean(epistemic))
            values["Pragmatic Value"][index] = float(np.mean(pragmatic))
        return values

    def _plot_policy_evaluation(self) -> plt.Figure:
        total, epistemic, pragmatic = self.model._expected_free_energy_components()
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        series = [
            ("Total Expected Free Energy", total),
            ("Epistemic Value", epistemic),
            ("Pragmatic Value", pragmatic),
        ]
        for ax, (title, values) in zip(axes, series, strict=False):
            ax.bar(np.arange(values.size), values)
            ax.set_title(title)
            ax.set_xlabel("Policy Index")
            ax.set_ylabel("Value")
        fig.tight_layout()
        return fig

    def _plot_state_transitions(self) -> plt.Figure:
        n_actions = self.model.B.shape[2]
        fig, axes = plt.subplots(1, n_actions, figsize=(5 * n_actions, 4), squeeze=False)
        for action in range(n_actions):
            ax = axes[0, action]
            im = ax.imshow(self.model.B[:, :, action], cmap=self.cmap, vmin=0, vmax=1)
            ax.set_title(f"State Transitions - Action {action}")
            ax.set_xlabel("Previous State")
            ax.set_ylabel("Next State")
            fig.colorbar(im, ax=ax)
        fig.tight_layout()
        return fig

    def _plot_observation_likelihood(self) -> plt.Figure:
        fig, ax = plt.subplots(figsize=(6, 4))
        im = ax.imshow(self.model.A, cmap=self.cmap, vmin=0, vmax=1)
        ax.set_title("Observation Likelihood")
        ax.set_xlabel("State")
        ax.set_ylabel("Observation")
        fig.colorbar(im, ax=ax)
        return fig

    def _plot_efe_components_detailed(self) -> plt.Figure:
        total = np.asarray(
            self.model.state.history["efe_total"]
            or [self.model._expected_free_energy_components()[0]]
        )
        epistemic = np.asarray(
            self.model.state.history["efe_epistemic"]
            or [self.model._expected_free_energy_components()[1]]
        )
        pragmatic = np.asarray(
            self.model.state.history["efe_pragmatic"]
            or [self.model._expected_free_energy_components()[2]]
        )
        selected_total = np.min(total, axis=1)
        selected_epistemic = np.mean(epistemic, axis=1)
        selected_pragmatic = np.mean(pragmatic, axis=1)
        time = np.arange(selected_total.size)

        fig = plt.figure(figsize=(16, 12))
        axes = [fig.add_subplot(3, 2, idx + 1) for idx in range(5)]

        axes[0].plot(time, selected_total)
        axes[0].set_title("Total Expected Free Energy")
        axes[0].set_xlabel("Time Step")
        axes[0].set_ylabel("Value")

        axes[1].stackplot(
            time, selected_epistemic, selected_pragmatic, labels=["Epistemic", "Pragmatic"]
        )
        axes[1].set_title("EFE Components")
        axes[1].set_xlabel("Time Step")
        axes[1].set_ylabel("Value")
        axes[1].legend()

        ratio = selected_epistemic / (selected_pragmatic + EPS)
        axes[2].plot(time, ratio)
        axes[2].set_title("Component Ratio")
        axes[2].set_xlabel("Time Step")
        axes[2].set_ylabel("Ratio")

        scatter = axes[3].scatter(selected_epistemic, selected_pragmatic, c=time, cmap=self.cmap)
        axes[3].set_title("Epistemic vs Pragmatic Value")
        axes[3].set_xlabel("Epistemic Value")
        axes[3].set_ylabel("Pragmatic Value")

        window = min(5, selected_total.size)
        kernel = np.ones(window) / window
        running = np.convolve(selected_total, kernel, mode="same")
        axes[4].plot(time, running)
        axes[4].set_title("Running Averages")
        axes[4].set_xlabel("Time Step")
        axes[4].set_ylabel("Value")

        fig.colorbar(scatter, ax=axes[3])
        fig.tight_layout()
        return fig
