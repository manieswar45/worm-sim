"""Train the worm with recurrent PPO.

Example: ``python3 train_worm.py --epochs 10``
"""

from __future__ import annotations

import argparse
from pathlib import Path
import random
import sys


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the 300-neuron worm with recurrent PPO")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--episodes-per-epoch", type=int, default=100)
    parser.add_argument("--max-steps", type=int, default=350, help="maximum environment steps per food trial")
    parser.add_argument("--progress-every", type=int, default=10, help="print rollout progress every N trials")
    parser.add_argument("--update-epochs", type=int, default=4, help="PPO replay passes per epoch")
    parser.add_argument("--threads", type=int, default=1, help="PyTorch CPU threads; 1 is usually fastest here")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--checkpoint-dir", default="checkpoints")
    parser.add_argument("--device", default="cpu")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        import torch
    except ImportError:
        print("PyTorch is required. Install training dependencies with:", file=sys.stderr)
        print("  python3 -m pip install -r requirements-train.txt", file=sys.stderr)
        return 1

    from worm_sim.environment import FoodSeekingConfig, FoodSeekingEnvironment
    from worm_sim.torch_brain import TorchWormBrain
    from worm_sim.training import PPOTrainer

    if min(args.epochs, args.episodes_per_epoch, args.max_steps, args.progress_every, args.update_epochs, args.threads) < 1:
        raise SystemExit("training counts, max-steps, progress-every, update-epochs, and threads must be positive")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    try:
        torch.set_num_threads(args.threads)
        torch.set_num_interop_threads(args.threads)
    except RuntimeError:
        # Some embedding environments configure thread pools before main().
        # The training remains valid if those pools cannot be changed.
        pass
    environment = FoodSeekingEnvironment(FoodSeekingConfig(max_steps=args.max_steps), seed=args.seed)
    model = TorchWormBrain(output_size=environment.action_size)
    from worm_sim.training import PPOConfig
    trainer = PPOTrainer(model, config=PPOConfig(update_epochs=args.update_epochs), device=args.device)
    checkpoint_dir = Path(args.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    print(f"300-neuron recurrent PPO training on {args.device}", flush=True)
    print(f"{args.episodes_per_epoch} food-seeking trials per epoch", flush=True)
    print(f"maximum {args.max_steps} steps/trial; {args.threads} PyTorch thread(s)", flush=True)
    for epoch in range(1, args.epochs + 1):
        print(f"epoch={epoch:04d} collecting rollouts", flush=True)
        episodes = []
        for trial in range(1, args.episodes_per_epoch + 1):
            episode = trainer.collect_episode(environment)
            episodes.append(episode)
            if trial == 1 or trial % args.progress_every == 0 or trial == args.episodes_per_epoch:
                print(
                    f"  trial={trial:03d}/{args.episodes_per_epoch} "
                    f"steps={len(episode.rewards):03d} reward={sum(episode.rewards):+.2f}",
                    flush=True,
                )
        print(f"epoch={epoch:04d} updating PPO weights", flush=True)
        metrics = trainer.update(episodes)
        rewards = [sum(episode.rewards) for episode in episodes]
        successes = sum(1 for reward in rewards if reward > 5.0)
        mean_steps = sum(len(episode.rewards) for episode in episodes) / len(episodes)
        metrics.update(
            success_rate=successes / len(episodes),
            mean_reward=sum(rewards) / len(rewards),
            mean_steps=mean_steps,
        )
        trainer.save_checkpoint(str(checkpoint_dir / "worm_latest.pt"), epoch, metrics)
        print(
            f"epoch={epoch:04d} success={metrics['success_rate']:.1%} "
            f"reward={metrics['mean_reward']:.2f} steps={mean_steps:.1f} "
            f"loss={metrics['loss']:.4f}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
