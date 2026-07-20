# Evolution simulation: first worm

This repository contains a simple worm agent. The body is a single circle,
and its controller is a recurrent
neural network with three hidden layers:

```text
26 sensors -> 96 recurrent neurons -> 128 recurrent neurons -> 76 recurrent neurons -> 2 outputs
                                                                                     move_x + move_y
```

The hidden layers total exactly 300 neurons. The brain has persistent state,
so the worm can react to sequences rather than isolated frames. The body uses
direct 2D movement; there are no simulated muscles or segment-chain physics.

## Run

```bash
python3 demo_worm.py
python3 -m unittest -v
```

The `InstinctSystem` adds hardcoded light avoidance, odor seeking, vibration
classification, rain/surface seeking, and danger-triggered burrowing. The
`BehaviorArbiter` blends those suggestions with the neural output while
keeping emergency burrowing non-vetoable.

## Observe the worm

Install the optional UI dependency and run the pygame sandbox:

```bash
python3 -m pip install -r requirements.txt
python3 pygame_app.py
```

Use `R` to simulate rain, `D` to simulate danger, `L` to toggle the light,
`F` to move the food, `N` to reset, `+/-` to change simulation speed, `0` to
restore normal speed, and `Space` to pause. When the circular worm touches a
pellet, the UI records the pickup and spawns the next pellet away from it.
The right panel shows the current behavior mode and the instinct strengths
driving it.

The environment calls `worm.step(signals, dt)` and can use the returned
pre-action observation together with `worm.last_action` and its own reward
calculation.

## Train the brain

The headless food-seeking environment keeps the worm inside rectangular walls,
limits its speed, and defines one episode as one food-seeking trial. The
training script uses recurrent PPO and updates the PyTorch actor-critic
weights. By default, one training epoch contains 100 trials.

```bash
python3 -m pip install -r requirements-train.txt
python3 train_worm.py --epochs 10
```

Or use the shared launcher:

```bash
./run.sh train --epochs 10
```

Training prints rollout progress while it runs. For a quick smoke run, use a
single short trial:

```bash
./run.sh train --epochs 1 --episodes-per-epoch 1 --max-steps 50 --update-epochs 1
```

The latest model is saved to `checkpoints/worm_latest.pt`. Use
`--episodes-per-epoch 100` to make the 100-trial definition explicit.

## Compare controllers

The pygame UI supports three explicit controller modes:

```bash
# Hardcoded instincts only
./run.sh

# Trained brain plus instincts
./run.sh --checkpoint checkpoints/worm_latest.pt

# Trained brain only
./run.sh --checkpoint checkpoints/worm_latest.pt --controller brain
```

The UI panel displays the active controller. Brain-only mode still keeps the
physical wall constraint, but it disables food, light, rain, and danger
instinct overrides. `./run.sh --controller brain` runs the untrained built-in
brain as a baseline.
