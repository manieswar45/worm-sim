"""Interactive pygame sandbox for observing the worm.

Install the optional UI dependency with ``python3 -m pip install pygame`` and
run this file with ``python3 pygame_app.py``.
"""

from __future__ import annotations

import argparse
import math
import random
import sys

from worm_sim import BehaviorMode, EnvironmentSignals, Worm, WormConfig


WORLD_WIDTH = 760
WORLD_HEIGHT = 650
PANEL_WIDTH = 340
WINDOW_WIDTH = WORLD_WIDTH + PANEL_WIDTH
WINDOW_HEIGHT = 720
SCALE = 100.0
GROUND_Y = 5.0
FOOD_RADIUS = 0.12


class WormSandbox:
    def __init__(self, checkpoint: str | None = None, controller_mode: str = "instinct") -> None:
        self.worm = Worm(config=WormConfig(max_speed=0.45), brain_seed=7)
        self.food = (5.8, 4.05)
        self.light = (1.2, 1.0)
        self.rain_enabled = False
        self.danger_enabled = False
        self.light_enabled = True
        self.paused = False
        self.score = 0
        self.speed_multiplier = 1.0
        self.last_food_eaten = False
        self.food_flash = 0.0
        self.elapsed = 0.0
        self.rng = random.Random(11)
        self.last_signals = EnvironmentSignals()
        self.policy_model = None
        self.policy_state = None
        self.policy_name = "built-in untrained brain"
        self.controller_mode = controller_mode
        if checkpoint is not None:
            self._load_checkpoint(checkpoint)
        self.reset()

    def _load_checkpoint(self, checkpoint: str) -> None:
        try:
            import torch
            from worm_sim.torch_brain import TorchWormBrain
        except ImportError as error:
            raise RuntimeError("PyTorch is required to load a training checkpoint") from error
        self.policy_model = TorchWormBrain(output_size=2)
        try:
            saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
        except TypeError:
            saved = torch.load(checkpoint, map_location="cpu")
        self.policy_model.load_state_dict(saved["model_state_dict"])
        self.policy_model.eval()
        self.policy_name = f"PPO checkpoint: {checkpoint}"

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        return (0.45, WORLD_WIDTH / SCALE - 0.45, 0.45, GROUND_Y - 0.45)

    def reset(self) -> None:
        self.worm.reset(x=3.7, y=4.05, heading=0.0)
        self.worm.constrain_to_bounds(*self.bounds)
        self.policy_state = None
        self.score = 0
        self.food = (5.8, 4.05)
        self.last_food_eaten = False
        self.food_flash = 0.0
        self.elapsed = 0.0

    def randomize_food(self) -> None:
        for _ in range(50):
            candidate = (self.rng.uniform(1.3, 6.8), self.rng.uniform(2.0, 4.45))
            if math.hypot(candidate[0] - self.worm.x, candidate[1] - self.worm.y) > 0.8:
                self.food = candidate
                return
        self.food = (self.rng.uniform(1.3, 6.8), self.rng.uniform(2.0, 4.45))

    def adjust_speed(self, delta: float) -> None:
        self.speed_multiplier = max(0.25, min(4.0, round(self.speed_multiplier + delta, 2)))

    def signals(self) -> EnvironmentSignals:
        food_dx = self.food[0] - self.worm.x
        food_dy = self.food[1] - self.worm.y
        food_distance = math.hypot(food_dx, food_dy)
        light_dx = self.light[0] - self.worm.x
        light_dy = self.light[1] - self.worm.y
        light_distance = math.hypot(light_dx, light_dy)

        def normalized(value: float, distance: float) -> float:
            return max(-1.0, min(1.0, value / max(1.0, distance)))

        x_min, x_max, y_min, y_max = self.bounds
        edge_collision = float(
            self.worm.x <= x_min + self.worm.config.radius
            or self.worm.x >= x_max - self.worm.config.radius
            or self.worm.y <= y_min + self.worm.config.radius
            or self.worm.y >= y_max - self.worm.config.radius
        )
        if self.danger_enabled:
            vibration, vibration_frequency, threat = 1.0, 0.95, 0.95
        elif self.rain_enabled:
            vibration, vibration_frequency, threat = 0.85, 0.12, 0.0
        else:
            vibration, vibration_frequency, threat = 0.0, 0.0, 0.0

        return EnvironmentSignals(
            food_dx=normalized(food_dx, food_distance),
            food_dy=normalized(food_dy, food_distance),
            food_distance=max(0.0, min(1.0, food_distance / 5.0)),
            odor_strength=max(0.0, min(1.0, math.exp(-food_distance * 0.30))),
            threat=threat,
            collision=edge_collision,
            light_intensity=(max(0.0, min(1.0, 1.0 - light_distance / 6.0)) if self.light_enabled else 0.0),
            light_dx=normalized(light_dx, light_distance),
            light_dy=normalized(light_dy, light_distance),
            vibration=vibration,
            vibration_frequency=vibration_frequency,
            soil_density=1.0,
            burial_depth=self.worm.depth / self.worm.config.max_burial_depth,
        )

    def step(self, dt: float) -> None:
        previous_position = self.worm.position
        simulation_dt = dt * self.speed_multiplier
        self.last_food_eaten = False
        self.last_signals = self.signals()
        if self.policy_model is None:
            observation = self.worm.observe(self.last_signals)
            output = self.worm.brain.forward(observation)
        else:
            import torch
            observation = torch.tensor(self.worm.observe(self.last_signals).as_tuple(), dtype=torch.float32)
            with torch.no_grad():
                mean, _, self.policy_state = self.policy_model.step(observation, self.policy_state)
                output = torch.tanh(mean).squeeze(0).tolist()
        self.worm.step_with_action(
            output,
            self.last_signals,
            simulation_dt,
            controller_mode=self.controller_mode,
        )
        self.worm.constrain_to_bounds(*self.bounds)
        if _distance_to_motion_segment(self.food, previous_position, self.worm.position) <= self.worm.config.radius + FOOD_RADIUS:
            self.score += 1
            self.last_food_eaten = True
            self.food_flash = 0.8
            self.randomize_food()
        self.food_flash = max(0.0, self.food_flash - dt)
        self.elapsed += simulation_dt


def _screen(position: tuple[float, float], depth: float = 0.0) -> tuple[int, int]:
    return int(position[0] * SCALE), int(position[1] * SCALE + depth * 58.0)


def _distance_to_motion_segment(
    point: tuple[float, float],
    start: tuple[float, float],
    end: tuple[float, float],
) -> float:
    segment_x = end[0] - start[0]
    segment_y = end[1] - start[1]
    length_squared = segment_x * segment_x + segment_y * segment_y
    if length_squared < 1e-12:
        return math.hypot(point[0] - start[0], point[1] - start[1])
    projection = ((point[0] - start[0]) * segment_x + (point[1] - start[1]) * segment_y) / length_squared
    projection = max(0.0, min(1.0, projection))
    closest = (start[0] + projection * segment_x, start[1] + projection * segment_y)
    return math.hypot(point[0] - closest[0], point[1] - closest[1])


def _draw_text(screen, font, text: str, x: int, y: int, color, size: int = 18):
    # The app uses one font size in most places; size is retained for readable
    # panel labels when pygame's font cache is available.
    rendered = font.render(text, True, color)
    screen.blit(rendered, (x, y))
    return rendered.get_height()


def _bar(screen, pygame, x: int, y: int, label: str, value: float, color, width: int = 220) -> None:
    value = max(0.0, min(1.0, value))
    pygame.draw.rect(screen, (35, 48, 52), (x, y, width, 14), border_radius=4)
    pygame.draw.rect(screen, color, (x, y, int(width * value), 14), border_radius=4)
    _draw_text(screen, pygame.font.Font(None, 18), f"{label:<16} {value:0.2f}", x, y - 20, (204, 220, 217))


def draw_world(screen, pygame, sandbox: WormSandbox, font) -> None:
    screen.fill((20, 45, 39), (0, 0, WORLD_WIDTH, WORLD_HEIGHT))
    pygame.draw.rect(screen, (55, 67, 43), (0, int(GROUND_Y * SCALE), WORLD_WIDTH, WORLD_HEIGHT - int(GROUND_Y * SCALE)))
    pygame.draw.line(screen, (143, 157, 104), (0, int(GROUND_Y * SCALE)), (WORLD_WIDTH, int(GROUND_Y * SCALE)), 3)

    if sandbox.light_enabled:
        light_screen = _screen(sandbox.light)
        for radius, alpha in ((180, 16), (130, 22), (85, 32)):
            glow = pygame.Surface((radius * 2, radius * 2), pygame.SRCALPHA)
            pygame.draw.circle(glow, (248, 224, 125, alpha), (radius, radius), radius)
            screen.blit(glow, (light_screen[0] - radius, light_screen[1] - radius))
        pygame.draw.circle(screen, (255, 231, 125), light_screen, 18)
        _draw_text(screen, font, "LIGHT", light_screen[0] - 27, light_screen[1] + 24, (255, 237, 158))

    food_screen = _screen(sandbox.food)
    for radius in (44, 30, 18):
        pygame.draw.circle(screen, (89, 137, 76), food_screen, radius, 1)
    pygame.draw.circle(screen, (126, 188, 101), food_screen, int((sandbox.worm.config.radius + FOOD_RADIUS) * SCALE), 1)
    pygame.draw.circle(screen, (166, 226, 89), food_screen, 12)
    if sandbox.food_flash > 0.0:
        pygame.draw.circle(screen, (238, 255, 182), food_screen, int(18 + sandbox.food_flash * 12), 3)
    _draw_text(screen, font, "FOOD ODOR", food_screen[0] - 38, food_screen[1] + 14, (174, 220, 126))

    if sandbox.rain_enabled:
        for x in range(25, WORLD_WIDTH, 42):
            pygame.draw.line(screen, (110, 165, 205), (x, 20), (x - 8, 62), 2)
        _draw_text(screen, font, "SUSTAINED VIBRATION / RAIN", 20, 76, (141, 194, 224))
    if sandbox.danger_enabled:
        warning = pygame.Surface((WORLD_WIDTH, WORLD_HEIGHT), pygame.SRCALPHA)
        warning.fill((170, 38, 45, 28))
        screen.blit(warning, (0, 0))
        _draw_text(screen, font, "SHARP VIBRATION / DANGER", 20, 106, (255, 142, 137))

    head = _screen(sandbox.worm.position, sandbox.worm.depth)
    body_radius = max(8, int(sandbox.worm.config.radius * SCALE))
    pygame.draw.circle(screen, (116, 76, 64), head, body_radius + 3)
    pygame.draw.circle(screen, (218, 113, 75), head, body_radius)
    heading_end = (
        head[0] + int(math.cos(sandbox.worm.heading) * 26),
        head[1] + int(math.sin(sandbox.worm.heading) * 26),
    )
    pygame.draw.line(screen, (255, 220, 137), head, heading_end, 3)
    if sandbox.worm.depth > 0.02:
        underground = _screen((sandbox.worm.x, sandbox.worm.y), sandbox.worm.depth)
        pygame.draw.line(screen, (222, 163, 94), head, underground, 2)

    # Compact vectors make the cause of motion visible during observation.
    if sandbox.last_signals.light_intensity > 0.05:
        light_arrow = (head[0] + int(sandbox.last_signals.light_dx * 80), head[1] + int(sandbox.last_signals.light_dy * 80))
        pygame.draw.line(screen, (248, 224, 125), head, light_arrow, 2)
    food_arrow = (head[0] + int(sandbox.last_signals.food_dx * 80), head[1] + int(sandbox.last_signals.food_dy * 80))
    pygame.draw.line(screen, (166, 226, 89), head, food_arrow, 2)


def draw_panel(screen, pygame, sandbox: WormSandbox, font) -> None:
    x = WORLD_WIDTH
    pygame.draw.rect(screen, (18, 27, 31), (x, 0, PANEL_WIDTH, WINDOW_HEIGHT))
    pygame.draw.line(screen, (62, 83, 82), (x, 0), (x, WINDOW_HEIGHT), 2)
    white = (229, 239, 233)
    muted = (166, 186, 182)
    mode = sandbox.worm.behavior_controller.last_report.mode
    mode_color = {
        BehaviorMode.BURROW: (255, 129, 116),
        BehaviorMode.SEEK_RAIN: (131, 194, 239),
        BehaviorMode.AVOID_LIGHT: (255, 224, 137),
        BehaviorMode.FORAGE: (166, 226, 89),
    }.get(mode, (201, 218, 211))

    y = 24
    _draw_text(screen, font, "WORM OBSERVATORY", x + 22, y, white)
    y += 34
    _draw_text(screen, font, f"mode: {mode.value.upper()}", x + 22, y, mode_color)
    y += 28
    _draw_text(screen, font, "brain: 300 recurrent neurons", x + 22, y, muted)
    y += 24
    _draw_text(screen, font, f"controller: {sandbox.controller_mode}", x + 22, y, muted)
    y += 24
    _draw_text(screen, font, sandbox.policy_name[:30], x + 22, y, muted)
    y += 24
    _draw_text(screen, font, "body: single circle", x + 22, y, muted)
    y += 34
    _draw_text(screen, font, f"energy       {sandbox.worm.energy:0.2f}", x + 22, y, white)
    y += 22
    _draw_text(screen, font, f"depth        {sandbox.worm.depth:0.2f}", x + 22, y, white)
    y += 22
    _draw_text(screen, font, f"speed        x{sandbox.speed_multiplier:0.2f}", x + 22, y, white)
    y += 22
    _draw_text(screen, font, f"food eaten   {sandbox.score}", x + 22, y, white)
    y += 36
    if sandbox.last_food_eaten or sandbox.food_flash > 0.0:
        _draw_text(screen, font, "FOOD CONSUMED - NEW PELLET", x + 22, y, (238, 255, 182))
        y += 24
    _draw_text(screen, font, "INNATE SIGNALS", x + 22, y, (118, 160, 154))
    y += 30
    report = sandbox.worm.behavior_controller.last_report
    _bar(screen, pygame, x + 22, y, "danger", report.danger, (230, 89, 84)); y += 42
    _bar(screen, pygame, x + 22, y, "avoid light", report.light_avoidance, (245, 195, 91)); y += 42
    _bar(screen, pygame, x + 22, y, "seek food", report.food_seek, (118, 193, 89)); y += 42
    _bar(screen, pygame, x + 22, y, "seek rain", report.rain_seek, (93, 158, 214)); y += 42
    _bar(screen, pygame, x + 22, y, "burrow", report.burrow_urgency, (194, 117, 79)); y += 44
    _draw_text(screen, font, "CONTROLS", x + 22, y, (118, 160, 154)); y += 28
    controls = (
        "SPACE  pause / resume",
        "R      toggle rain vibration",
        "D      toggle danger vibration",
        "L      toggle light source",
        "F      move food",
        "N      reset worm",
        "+/-    change speed",
        "0      normal speed",
        "ESC    quit",
    )
    for line in controls:
        _draw_text(screen, font, line, x + 22, y, muted)
        y += 22
    y += 10
    state = "PAUSED" if sandbox.paused else "RUNNING"
    _draw_text(screen, font, state, x + 22, y, (255, 224, 137) if sandbox.paused else (143, 220, 154))


def run() -> int:
    parser = argparse.ArgumentParser(description="Observe the worm in pygame")
    parser.add_argument("--checkpoint", help="optional PPO checkpoint to observe")
    parser.add_argument(
        "--controller",
        choices=("instinct", "hybrid", "brain"),
        help="instinct-only, brain plus instincts, or brain-only control",
    )
    args = parser.parse_args()
    try:
        import pygame
    except ImportError:
        print("pygame is required. Install it with: python3 -m pip install pygame", file=sys.stderr)
        return 1

    pygame.init()
    pygame.display.set_caption("Worm Observatory")
    screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
    clock = pygame.time.Clock()
    font = pygame.font.Font(None, 22)
    title_font = pygame.font.Font(None, 27)
    controller_mode = args.controller or ("hybrid" if args.checkpoint else "instinct")
    try:
        sandbox = WormSandbox(checkpoint=args.checkpoint, controller_mode=controller_mode)
    except (OSError, RuntimeError, KeyError) as error:
        print(f"Could not load checkpoint: {error}", file=sys.stderr)
        pygame.quit()
        return 1
    running = True

    while running:
        dt = min(clock.tick(60) / 1000.0, 0.08)
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_SPACE:
                    sandbox.paused = not sandbox.paused
                elif event.key == pygame.K_r:
                    sandbox.rain_enabled = not sandbox.rain_enabled
                    if sandbox.rain_enabled:
                        sandbox.danger_enabled = False
                elif event.key == pygame.K_d:
                    sandbox.danger_enabled = not sandbox.danger_enabled
                    if sandbox.danger_enabled:
                        sandbox.rain_enabled = False
                elif event.key == pygame.K_l:
                    sandbox.light_enabled = not sandbox.light_enabled
                elif event.key == pygame.K_f:
                    sandbox.randomize_food()
                elif event.key == pygame.K_n:
                    sandbox.reset()
                elif event.key in (pygame.K_EQUALS, pygame.K_KP_PLUS):
                    sandbox.adjust_speed(0.25)
                elif event.key in (pygame.K_MINUS, pygame.K_KP_MINUS):
                    sandbox.adjust_speed(-0.25)
                elif event.key == pygame.K_0:
                    sandbox.speed_multiplier = 1.0

            elif event.type == pygame.MOUSEBUTTONDOWN and event.pos[0] < WORLD_WIDTH:
                sandbox.food = (event.pos[0] / SCALE, event.pos[1] / SCALE)

        if not sandbox.paused:
            sandbox.step(dt)
        draw_world(screen, pygame, sandbox, font)
        draw_panel(screen, pygame, sandbox, font)
        pygame.display.flip()

    pygame.quit()
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
