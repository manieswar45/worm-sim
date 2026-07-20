"""A simple circular worm agent with a 300-neuron recurrent brain."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import random
from typing import Iterable, Sequence


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _dense(weights: Sequence[Sequence[float]], values: Sequence[float]) -> list[float]:
    return [sum(weight * value for weight, value in zip(row, values)) for row in weights]


def _new_matrix(rng: random.Random, rows: int, columns: int, scale: float) -> list[list[float]]:
    return [[rng.gauss(0.0, scale) for _ in range(columns)] for _ in range(rows)]


@dataclass(frozen=True)
class WormConfig:
    radius: float = 0.16
    max_speed: float = 0.45
    energy_cost: float = 0.018
    max_burial_depth: float = 1.0
    burrow_speed: float = 0.65
    surface_speed: float = 0.8


@dataclass(frozen=True)
class EnvironmentSignals:
    """Normalized sensory signals supplied by an environment."""

    front_contact: float = 0.0
    left_contact: float = 0.0
    right_contact: float = 0.0
    back_contact: float = 0.0
    food_dx: float = 0.0
    food_dy: float = 0.0
    food_distance: float = 1.0
    threat: float = 0.0
    collision: float = 0.0
    last_reward: float = 0.0
    light_intensity: float = 0.0
    light_dx: float = 0.0
    light_dy: float = 0.0
    odor_strength: float = 0.0
    vibration: float = 0.0
    vibration_frequency: float = 0.0
    soil_density: float = 1.0
    burial_depth: float = 0.0

    def as_tuple(self) -> tuple[float, ...]:
        return (
            _clamp(self.front_contact, -1.0, 1.0),
            _clamp(self.left_contact, -1.0, 1.0),
            _clamp(self.right_contact, -1.0, 1.0),
            _clamp(self.back_contact, -1.0, 1.0),
            _clamp(self.food_dx, -1.0, 1.0),
            _clamp(self.food_dy, -1.0, 1.0),
            _clamp(self.food_distance, 0.0, 1.0),
            _clamp(self.threat, -1.0, 1.0),
            _clamp(self.collision, -1.0, 1.0),
            _clamp(self.last_reward, -1.0, 1.0),
            _clamp(self.light_intensity, 0.0, 1.0),
            _clamp(self.light_dx, -1.0, 1.0),
            _clamp(self.light_dy, -1.0, 1.0),
            _clamp(self.odor_strength, 0.0, 1.0),
            _clamp(self.vibration, 0.0, 1.0),
            _clamp(self.vibration_frequency, 0.0, 1.0),
            _clamp(self.soil_density, 0.0, 1.0),
            _clamp(self.burial_depth, 0.0, 1.0),
        )


@dataclass(frozen=True)
class WormObservation:
    """The fixed 26-dimensional input presented to the brain."""

    values: tuple[float, ...]
    SIZE = 26

    def __post_init__(self) -> None:
        if len(self.values) != self.SIZE:
            raise ValueError(f"WormObservation must contain {self.SIZE} values")

    def as_tuple(self) -> tuple[float, ...]:
        return self.values


@dataclass(frozen=True)
class WormAction:
    """Simple 2D movement, optionally combined with vertical burrowing."""

    move_x: float
    move_y: float
    burrow_drive: float = 0.0
    surface_drive: float = 0.0

    def __post_init__(self) -> None:
        if not -1.0 <= self.move_x <= 1.0 or not -1.0 <= self.move_y <= 1.0:
            raise ValueError("Movement values must be in [-1, 1]")
        if not 0.0 <= self.burrow_drive <= 1.0:
            raise ValueError("Burrow drive must be in [0, 1]")
        if not 0.0 <= self.surface_drive <= 1.0:
            raise ValueError("Surface drive must be in [0, 1]")


class WormBrain:
    """A 300-neuron recurrent neural controller."""

    INPUT_SIZE = WormObservation.SIZE
    HIDDEN_SIZES = (96, 128, 76)
    NEURON_COUNT = sum(HIDDEN_SIZES)

    def __init__(self, output_size: int = 2, seed: int = 0) -> None:
        if output_size < 1:
            raise ValueError("output_size must be positive")
        self.output_size = output_size
        self._rng = random.Random(seed)
        self._weights = []
        self._biases = []
        self._recurrent = []
        previous_size = self.INPUT_SIZE
        for layer_size in self.HIDDEN_SIZES:
            self._weights.append(_new_matrix(self._rng, layer_size, previous_size, 1.0 / math.sqrt(previous_size)))
            self._biases.append([0.0] * layer_size)
            self._recurrent.append(_new_matrix(self._rng, layer_size, layer_size, 0.35 / math.sqrt(layer_size)))
            previous_size = layer_size
        self._output_weights = _new_matrix(self._rng, output_size, previous_size, 1.0 / math.sqrt(previous_size))
        self._output_bias = [0.0] * output_size
        self._state = [[0.0] * layer_size for layer_size in self.HIDDEN_SIZES]

    @property
    def neuron_count(self) -> int:
        return self.NEURON_COUNT

    @property
    def parameter_count(self) -> int:
        matrices = self._weights + self._recurrent + [self._output_weights]
        vectors = self._biases + [self._output_bias]
        return sum(len(row) for matrix in matrices for row in matrix) + sum(len(vector) for vector in vectors)

    def reset(self) -> None:
        for state in self._state:
            for index in range(len(state)):
                state[index] = 0.0

    def forward(self, observation: WormObservation | Iterable[float]) -> tuple[float, ...]:
        values = tuple(observation.as_tuple() if isinstance(observation, WormObservation) else observation)
        if len(values) != self.INPUT_SIZE:
            raise ValueError(f"Brain expects {self.INPUT_SIZE} inputs")
        values = tuple(_clamp(float(value), -1.0, 1.0) for value in values)
        for layer_index, layer_size in enumerate(self.HIDDEN_SIZES):
            feedforward = _dense(self._weights[layer_index], values)
            recurrent = _dense(self._recurrent[layer_index], self._state[layer_index])
            next_state = [
                math.tanh(feedforward[i] + recurrent[i] + self._biases[layer_index][i])
                for i in range(layer_size)
            ]
            self._state[layer_index] = next_state
            values = tuple(next_state)
        logits = _dense(self._output_weights, values)
        return tuple(math.tanh(logit + bias) for logit, bias in zip(logits, self._output_bias))

    def mutate(self, rate: float = 0.02, scale: float = 0.1, seed: int | None = None) -> None:
        if not 0.0 <= rate <= 1.0 or scale < 0.0:
            raise ValueError("rate must be in [0, 1] and scale must be non-negative")
        rng = random.Random(seed) if seed is not None else self._rng
        matrices = self._weights + self._recurrent + [self._output_weights]
        vectors = self._biases + [self._output_bias]
        for matrix in matrices:
            for row in matrix:
                for index in range(len(row)):
                    if rng.random() < rate:
                        row[index] += rng.gauss(0.0, scale)
        for vector in vectors:
            for index in range(len(vector)):
                if rng.random() < rate:
                    vector[index] += rng.gauss(0.0, scale)


@dataclass
class Worm:
    """A single circular body driven by a 2D movement vector."""

    config: WormConfig = field(default_factory=WormConfig)
    brain_seed: int = 0
    x: float = 0.0
    y: float = 0.0
    heading: float = 0.0

    def __post_init__(self) -> None:
        from .instincts import BehaviorController

        self.brain = WormBrain(output_size=2, seed=self.brain_seed)
        self.behavior_controller = BehaviorController()
        self.energy = 1.0
        self.depth = 0.0
        self.speed = 0.0
        self.angular_velocity = 0.0
        self.last_action = WormAction(0.0, 0.0)
        self.last_brain_action = self.last_action
        self.reset()

    @property
    def neuron_count(self) -> int:
        return self.brain.neuron_count

    @property
    def position(self) -> tuple[float, float]:
        return self.x, self.y

    def reset(self, x: float = 0.0, y: float = 0.0, heading: float = 0.0) -> None:
        self.x, self.y, self.heading = x, y, heading
        self.energy = 1.0
        self.depth = 0.0
        self.speed = 0.0
        self.angular_velocity = 0.0
        self.brain.reset()
        self.behavior_controller.reset()
        self.last_action = WormAction(0.0, 0.0)
        self.last_brain_action = self.last_action

    def observe(self, signals: EnvironmentSignals = EnvironmentSignals()) -> WormObservation:
        internal = (
            self.energy,
            _clamp(self.speed / self.config.max_speed, -1.0, 1.0),
            math.sin(self.heading),
            math.cos(self.heading),
            self.last_action.move_x,
            self.last_action.move_y,
            _clamp(self.depth / self.config.max_burial_depth, 0.0, 1.0),
            _clamp(self.angular_velocity, -1.0, 1.0),
        )
        return WormObservation(internal + signals.as_tuple())

    def _decode_action(self, output: Sequence[float]) -> WormAction:
        if len(output) != 2:
            raise ValueError("Brain output must contain exactly 2 movement values")
        return WormAction(_clamp(float(output[0]), -1.0, 1.0), _clamp(float(output[1]), -1.0, 1.0))

    def constrain_to_bounds(self, x_min: float, x_max: float, y_min: float, y_max: float) -> bool:
        """Keep the circular body inside a rectangular world."""
        if not x_min < x_max or not y_min < y_max:
            raise ValueError("Bounds must have min values smaller than max values")
        bounded_x_min, bounded_x_max = x_min + self.config.radius, x_max - self.config.radius
        bounded_y_min, bounded_y_max = y_min + self.config.radius, y_max - self.config.radius
        new_x = _clamp(self.x, bounded_x_min, bounded_x_max)
        new_y = _clamp(self.y, bounded_y_min, bounded_y_max)
        collided = abs(new_x - self.x) > 1e-9 or abs(new_y - self.y) > 1e-9
        self.x, self.y = new_x, new_y
        return collided

    def _advance_from_output(
        self,
        output: Sequence[float],
        signals: EnvironmentSignals,
        dt: float,
        observation: WormObservation,
        controller_mode: str,
    ) -> WormObservation:
        brain_action = self._decode_action(output)
        self.last_brain_action = brain_action
        if controller_mode == "brain":
            action = self.behavior_controller.brain_only(brain_action)
        elif controller_mode == "instinct":
            action = self.behavior_controller.instinct_only(self, signals, dt)
        elif controller_mode == "hybrid":
            action = self.behavior_controller.step(self, signals, brain_action, dt, safety_only=False)
        elif controller_mode == "safety":
            action = self.behavior_controller.step(self, signals, brain_action, dt, safety_only=True)
        else:
            raise ValueError("controller_mode must be brain, instinct, hybrid, or safety")
        self.last_action = action

        previous_heading = self.heading
        movement_magnitude = math.hypot(action.move_x, action.move_y)
        if movement_magnitude > 1.0:
            move_x = action.move_x / movement_magnitude
            move_y = action.move_y / movement_magnitude
            movement_magnitude = 1.0
        else:
            move_x, move_y = action.move_x, action.move_y
        self.speed = movement_magnitude * self.config.max_speed
        self.x += move_x * self.speed * dt
        self.y += move_y * self.speed * dt
        if self.speed > 1e-8:
            self.heading = math.atan2(move_y, move_x)
        self.angular_velocity = self.heading - previous_heading

        soil_factor = max(0.25, signals.soil_density)
        self.depth += (
            action.burrow_drive * self.config.burrow_speed / soil_factor
            - action.surface_drive * self.config.surface_speed
        ) * dt
        self.depth = _clamp(self.depth, 0.0, self.config.max_burial_depth)
        effort = movement_magnitude
        self.energy = _clamp(
            self.energy - dt * self.config.energy_cost * (0.15 + effort + action.burrow_drive * 0.5),
            0.0,
            1.0,
        )
        return observation

    def step_with_action(
        self,
        output: Sequence[float],
        signals: EnvironmentSignals = EnvironmentSignals(),
        dt: float = 0.05,
        safety_only: bool = True,
        controller_mode: str | None = None,
    ) -> WormObservation:
        if dt <= 0.0:
            raise ValueError("dt must be positive")
        observation = self.observe(signals)
        if controller_mode is None:
            controller_mode = "safety" if safety_only else "hybrid"
        return self._advance_from_output(output, signals, dt, observation, controller_mode)

    def step(self, signals: EnvironmentSignals = EnvironmentSignals(), dt: float = 0.05) -> WormObservation:
        if dt <= 0.0:
            raise ValueError("dt must be positive")
        observation = self.observe(signals)
        output = self.brain.forward(observation)
        return self._advance_from_output(output, signals, dt, observation, "hybrid")
