"""Run a tiny smoke demo: ``python3 demo_worm.py``."""

from worm_sim import EnvironmentSignals, Worm


def main() -> None:
    worm = Worm(brain_seed=7)
    print(f"worm: single circle, {worm.neuron_count} brain neurons")
    for tick in range(1, 11):
        worm.step(EnvironmentSignals(food_dx=1.0, food_distance=0.8), dt=0.05)
        print(
            f"step={tick:02d} position=({worm.x:+.3f}, {worm.y:+.3f}) "
            f"speed={worm.speed:.3f} energy={worm.energy:.3f}"
        )


if __name__ == "__main__":
    main()
