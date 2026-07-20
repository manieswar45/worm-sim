"""Innate behaviors and arbitration for the circular worm."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
from typing import TYPE_CHECKING

from .worm import EnvironmentSignals, WormAction

if TYPE_CHECKING:
    from .worm import Worm


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


class BehaviorMode(str, Enum):
    CRUISE = "cruise"
    FORAGE = "forage"
    AVOID_LIGHT = "avoid light"
    SEEK_RAIN = "seek rain/light"
    BURROW = "burrow"


@dataclass(frozen=True)
class InstinctReport:
    mode: BehaviorMode
    action: WormAction
    priority: float
    danger: float
    light_avoidance: float
    food_seek: float
    rain_seek: float
    burrow_urgency: float


def _unit_vector(dx: float, dy: float) -> tuple[float, float]:
    magnitude = math.hypot(dx, dy)
    if magnitude < 1e-8:
        return 0.0, 0.0
    return _clamp(dx / magnitude, -1.0, 1.0), _clamp(dy / magnitude, -1.0, 1.0)


class InstinctSystem:
    """Produces hardcoded survival suggestions from normalized sensors."""

    def __init__(self) -> None:
        self.mode = BehaviorMode.CRUISE
        self.mode_time = 0.0

    def reset(self) -> None:
        self.mode = BehaviorMode.CRUISE
        self.mode_time = 0.0

    def evaluate(self, worm: Worm, signals: EnvironmentSignals, dt: float = 0.05) -> InstinctReport:
        self.mode_time += dt
        hunger = 1.0 - worm.energy
        danger = _clamp(max(signals.threat, signals.vibration * signals.vibration_frequency), 0.0, 1.0)
        rain = _clamp(signals.vibration * (1.0 - signals.vibration_frequency) * (1.0 - danger), 0.0, 1.0)
        light = _clamp(signals.light_intensity * (1.0 - rain), 0.0, 1.0)
        food = _clamp(signals.odor_strength * (0.35 + hunger * 0.65) * (1.0 - danger), 0.0, 1.0)

        if danger >= 0.42 or (self.mode == BehaviorMode.BURROW and danger >= 0.22 and self.mode_time < 1.0):
            mode = BehaviorMode.BURROW
        elif rain >= 0.35:
            mode = BehaviorMode.SEEK_RAIN
        elif light >= 0.35:
            mode = BehaviorMode.AVOID_LIGHT
        elif food >= 0.16:
            mode = BehaviorMode.FORAGE
        else:
            mode = BehaviorMode.CRUISE

        if mode != self.mode:
            self.mode = mode
            self.mode_time = 0.0

        move_x = 0.0
        move_y = 0.0
        priority = 0.0
        burrow_drive = 0.0
        surface_drive = 0.0
        if mode == BehaviorMode.BURROW:
            priority = max(0.92, danger)
            burrow_drive = 1.0
        elif mode == BehaviorMode.SEEK_RAIN:
            priority = 0.70 * rain
            move_x, move_y = _unit_vector(signals.light_dx, signals.light_dy)
            surface_drive = 0.75
        elif mode == BehaviorMode.AVOID_LIGHT:
            priority = 0.78 * light
            move_x, move_y = _unit_vector(-signals.light_dx, -signals.light_dy)
        elif mode == BehaviorMode.FORAGE:
            priority = 0.52 * food
            move_x, move_y = _unit_vector(signals.food_dx, signals.food_dy)

        return InstinctReport(
            mode=mode,
            action=WormAction(move_x, move_y, burrow_drive, surface_drive),
            priority=_clamp(priority, 0.0, 1.0),
            danger=danger,
            light_avoidance=light,
            food_seek=food,
            rain_seek=rain,
            burrow_urgency=danger,
        )


class BehaviorArbiter:
    """Blends learned movement with innate behavior while enforcing safety."""

    def combine(self, brain_action: WormAction, instinct: InstinctReport, safety_only: bool = False) -> WormAction:
        if safety_only and instinct.mode != BehaviorMode.BURROW:
            return brain_action
        weight = max(instinct.priority, 0.92) if instinct.mode == BehaviorMode.BURROW else instinct.priority
        move_x = _clamp((1.0 - weight) * brain_action.move_x + weight * instinct.action.move_x, -1.0, 1.0)
        move_y = _clamp((1.0 - weight) * brain_action.move_y + weight * instinct.action.move_y, -1.0, 1.0)
        burrow_drive = max(brain_action.burrow_drive, instinct.action.burrow_drive)
        surface_drive = max(brain_action.surface_drive, instinct.action.surface_drive)
        if instinct.mode == BehaviorMode.BURROW:
            burrow_drive = 1.0
            surface_drive = 0.0
        return WormAction(move_x, move_y, burrow_drive, surface_drive)


class BehaviorController:
    """Coordinates brain inference, instincts, and action arbitration."""

    def __init__(self) -> None:
        self.instincts = InstinctSystem()
        self.arbiter = BehaviorArbiter()
        self.last_report = InstinctReport(BehaviorMode.CRUISE, WormAction(0.0, 0.0), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    def reset(self) -> None:
        self.instincts.reset()
        self.last_report = InstinctReport(BehaviorMode.CRUISE, WormAction(0.0, 0.0), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    def brain_only(self, brain_action: WormAction) -> WormAction:
        """Return the learned action without applying innate motor rules."""
        self.last_report = InstinctReport(BehaviorMode.CRUISE, WormAction(0.0, 0.0), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        return brain_action

    def instinct_only(self, worm: Worm, signals: EnvironmentSignals, dt: float) -> WormAction:
        """Return only the hardcoded instinct suggestion."""
        report = self.instincts.evaluate(worm, signals, dt)
        self.last_report = report
        return report.action

    def step(
        self,
        worm: Worm,
        signals: EnvironmentSignals,
        brain_action: WormAction,
        dt: float,
        safety_only: bool = False,
    ) -> WormAction:
        report = self.instincts.evaluate(worm, signals, dt)
        self.last_report = report
        return self.arbiter.combine(brain_action, report, safety_only=safety_only)
