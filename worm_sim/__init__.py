"""A small, dependency-free worm agent for the evolution simulation."""

from .worm import (
    EnvironmentSignals,
    Worm,
    WormAction,
    WormBrain,
    WormConfig,
    WormObservation,
)
from .instincts import BehaviorArbiter, BehaviorController, BehaviorMode, InstinctReport, InstinctSystem
from .environment import FoodSeekingConfig, FoodSeekingEnvironment

__all__ = [
    "EnvironmentSignals",
    "Worm",
    "WormAction",
    "WormBrain",
    "WormConfig",
    "WormObservation",
    "BehaviorArbiter",
    "BehaviorController",
    "BehaviorMode",
    "InstinctReport",
    "InstinctSystem",
    "FoodSeekingConfig",
    "FoodSeekingEnvironment",
]
