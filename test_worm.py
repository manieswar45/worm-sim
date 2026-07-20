import math
import unittest

from worm_sim import BehaviorMode, EnvironmentSignals, FoodSeekingEnvironment, Worm, WormBrain, WormObservation


class WormDesignTests(unittest.TestCase):
    def test_brain_has_exactly_300_hidden_neurons(self) -> None:
        brain = WormBrain(output_size=14, seed=1)
        self.assertEqual(brain.neuron_count, 300)
        self.assertEqual(brain.HIDDEN_SIZES, (96, 128, 76))

    def test_observation_and_action_contract(self) -> None:
        worm = Worm(brain_seed=1)
        observation = worm.observe(EnvironmentSignals(food_dx=0.5))
        output = worm.brain.forward(observation)
        self.assertEqual(len(observation.as_tuple()), WormObservation.SIZE)
        self.assertEqual(len(output), 2)
        self.assertTrue(all(-1.0 <= value <= 1.0 for value in output))

    def test_step_moves_single_circle(self) -> None:
        worm = Worm(brain_seed=3)
        start = worm.position
        worm.step(EnvironmentSignals(food_dx=1.0, food_distance=0.2), dt=0.1)
        self.assertNotEqual(worm.position, start)
        self.assertEqual(worm.config.radius, 0.16)

    def test_reset_clears_recurrent_memory(self) -> None:
        worm = Worm(brain_seed=4)
        worm.step(EnvironmentSignals(threat=1.0), dt=0.1)
        worm.reset()
        fresh = Worm(brain_seed=4)
        self.assertEqual(worm.brain.forward(worm.observe()), fresh.brain.forward(fresh.observe()))

    def test_danger_forces_burrowing(self) -> None:
        worm = Worm(brain_seed=5)
        worm.step(EnvironmentSignals(threat=1.0, vibration=1.0, vibration_frequency=1.0), dt=0.1)
        self.assertEqual(worm.behavior_controller.last_report.mode, BehaviorMode.BURROW)
        self.assertEqual(worm.last_action.burrow_drive, 1.0)
        self.assertGreater(worm.depth, 0.0)

    def test_brain_only_disables_instinct_override(self) -> None:
        worm = Worm(brain_seed=5)
        worm.step_with_action(
            (1.0, 0.0),
            EnvironmentSignals(threat=1.0, vibration=1.0, vibration_frequency=1.0),
            dt=0.1,
            controller_mode="brain",
        )
        self.assertEqual(worm.last_action.move_x, 1.0)
        self.assertEqual(worm.last_action.move_y, 0.0)
        self.assertEqual(worm.depth, 0.0)

    def test_low_frequency_vibration_seeks_light(self) -> None:
        worm = Worm(brain_seed=6)
        worm.step(
            EnvironmentSignals(
                vibration=1.0,
                vibration_frequency=0.0,
                light_intensity=0.7,
                light_dx=-1.0,
                light_dy=0.0,
            ),
            dt=0.1,
        )
        self.assertEqual(worm.behavior_controller.last_report.mode, BehaviorMode.SEEK_RAIN)
        self.assertGreater(worm.last_action.surface_drive, 0.0)

    def test_food_environment_keeps_circle_inside_walls(self) -> None:
        environment = FoodSeekingEnvironment(seed=12)
        environment.reset()
        action = (0.0,) * environment.action_size
        for _ in range(150):
            _, _, done, _ = environment.step(action)
            if done:
                environment.reset()
        x_min, x_max, y_min, y_max = environment.bounds
        self.assertGreaterEqual(environment.worm.x - environment.worm.config.radius, x_min - 1e-7)
        self.assertLessEqual(environment.worm.x + environment.worm.config.radius, x_max + 1e-7)
        self.assertGreaterEqual(environment.worm.y - environment.worm.config.radius, y_min - 1e-7)
        self.assertLessEqual(environment.worm.y + environment.worm.config.radius, y_max + 1e-7)
        self.assertLessEqual(environment.worm.config.max_speed, 0.45)

    def test_food_is_eaten_when_circle_touches_food(self) -> None:
        from worm_sim import FoodSeekingConfig

        environment = FoodSeekingEnvironment(FoodSeekingConfig(dt=1.0, max_steps=5), seed=14)
        environment.reset()
        environment.food = (environment.worm.x + 0.25, environment.worm.y)
        _, _, done, info = environment.step((1.0, 0.0))
        self.assertTrue(done)
        self.assertTrue(info["food_found"])


if __name__ == "__main__":
    unittest.main()
