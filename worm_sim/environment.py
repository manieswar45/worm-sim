"""Small food-seeking reinforcement-learning environment."""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import Sequence

from .worm import EnvironmentSignals, Worm, WormConfig, WormObservation


@dataclass(frozen=True)
class FoodSeekingConfig:
    world_width: float = 7.5
    world_height: float = 5.0
    wall_margin: float = 0.45
    dt: float = 0.10
    max_steps: int = 350
    food_radius: float = 0.16
    progress_reward_scale: float = 5.0
    food_reward: float = 10.0
    step_penalty: float = 0.01
    wall_penalty: float = 0.50
    effort_penalty: float = 0.003


class FoodSeekingEnvironment:
    """One-worm, one-food task with hard rectangular walls.

    The environment is intentionally independent of pygame.  It can be used
    for headless training and later plugged into the visualizer.
    """

    action_size = 2
    observation_size = WormObservation.SIZE

    def __init__(self, config: FoodSeekingConfig | None = None, seed: int = 0) -> None:
        self.config = config or FoodSeekingConfig()
        self.rng = random.Random(seed)
        self.worm = Worm(
            config=WormConfig(max_speed=0.45),
            brain_seed=seed,
        )
        self.food = (0.0, 0.0)
        self.steps = 0
        self.episode_reward = 0.0
        self.last_collision = False
        self.last_reward = 0.0

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        return (
            self.config.wall_margin,
            self.config.world_width - self.config.wall_margin,
            self.config.wall_margin,
            self.config.world_height - self.config.wall_margin,
        )

    def _random_point(self) -> tuple[float, float]:
        x_min, x_max, y_min, y_max = self.bounds
        return self.rng.uniform(x_min + 0.15, x_max - 0.15), self.rng.uniform(y_min + 0.15, y_max - 0.15)

    def _signals(self) -> EnvironmentSignals:
        dx = self.food[0] - self.worm.x
        dy = self.food[1] - self.worm.y
        distance = math.hypot(dx, dy)
        if distance > 1e-8:
            food_dx, food_dy = dx / distance, dy / distance
        else:
            food_dx, food_dy = 0.0, 0.0
        return EnvironmentSignals(
            food_dx=food_dx,
            food_dy=food_dy,
            food_distance=min(1.0, distance / math.hypot(self.config.world_width, self.config.world_height)),
            odor_strength=min(1.0, math.exp(-distance * 0.35)),
            collision=float(self.last_collision),
            last_reward=max(-1.0, min(1.0, self.last_reward)),
            soil_density=1.0,
            burial_depth=self.worm.depth / self.worm.config.max_burial_depth,
        )

    def reset(self, seed: int | None = None) -> tuple[float, ...]:
        if seed is not None:
            self.rng.seed(seed)
        self.steps = 0
        self.episode_reward = 0.0
        self.last_collision = False
        self.last_reward = 0.0
        self.worm.reset(
            x=self.config.world_width * 0.5,
            y=self.config.world_height * 0.5,
            heading=self.rng.uniform(-math.pi, math.pi),
        )
        self.worm.constrain_to_bounds(*self.bounds)
        self.food = self._random_point()
        return self.worm.observe(self._signals()).as_tuple()

    def step(self, action: Sequence[float]) -> tuple[tuple[float, ...], float, bool, dict[str, float | bool]]:
        if len(action) != self.action_size:
            raise ValueError(f"Expected {self.action_size} action values")
        previous_position = self.worm.position
        previous_distance = math.hypot(self.food[0] - self.worm.x, self.food[1] - self.worm.y)
        signals = self._signals()
        self.worm.step_with_action(action, signals, dt=self.config.dt, safety_only=True)
        collision = self.worm.constrain_to_bounds(*self.bounds)
        self.last_collision = collision
        self.steps += 1

        distance = math.hypot(self.food[0] - self.worm.x, self.food[1] - self.worm.y)
        progress = previous_distance - distance
        collision_radius = self.worm.config.radius + self.config.food_radius
        swept_distance = _distance_to_motion_segment(self.food, previous_position, self.worm.position)
        found_food = swept_distance <= collision_radius
        timed_out = self.steps >= self.config.max_steps
        exhausted = self.worm.energy <= 0.0
        done = found_food or timed_out or exhausted

        reward = self.config.progress_reward_scale * progress - self.config.step_penalty
        effort = math.hypot(self.worm.last_action.move_x, self.worm.last_action.move_y)
        reward -= self.config.effort_penalty * effort**2
        if collision:
            reward -= self.config.wall_penalty
        if found_food:
            reward += self.config.food_reward
        if timed_out and not found_food:
            reward -= 1.0
        self.last_reward = reward
        self.episode_reward += reward

        next_observation = self.worm.observe(self._signals()).as_tuple()
        info: dict[str, float | bool] = {
            "distance": distance,
            "progress": progress,
            "food_found": found_food,
            "wall_collision": collision,
            "steps": float(self.steps),
            "episode_reward": self.episode_reward,
        }
        return next_observation, reward, done, info


def _distance_to_motion_segment(
    point: tuple[float, float],
    start: tuple[float, float],
    end: tuple[float, float],
) -> float:
    """Shortest distance from a point to the worm's movement path this step."""
    segment_x = end[0] - start[0]
    segment_y = end[1] - start[1]
    length_squared = segment_x * segment_x + segment_y * segment_y
    if length_squared < 1e-12:
        return math.hypot(point[0] - start[0], point[1] - start[1])
    projection = ((point[0] - start[0]) * segment_x + (point[1] - start[1]) * segment_y) / length_squared
    projection = max(0.0, min(1.0, projection))
    closest_x = start[0] + projection * segment_x
    closest_y = start[1] + projection * segment_y
    return math.hypot(point[0] - closest_x, point[1] - closest_y)
