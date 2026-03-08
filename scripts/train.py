import argparse
import os
import sys

import gymnasium as gym
import torch

# Add the project root to sys.path
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from src.agent import PPOAgent
from src.env_wrapper import make_env
from src.utils_experiment import ExperimentManager


def train(config_path, resume_path=None, weights_path=None, save_interval=10, enable_checkpoints=True):
    # 0. Define Project Root explicitly
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)

    # 1. Initialize Experiment Manager
    manager = ExperimentManager(config_path, resume_path, base_dir=project_root)

    print(f"Training started: {manager.run_name}")
    print(f"Version: v{manager.version}")
    if manager.parent_run_id:
        print(f"Parent Run: {manager.parent_run_id}")

    # 2. Environment Setup
    num_envs = manager.config['training'].get('n_envs', 4)
    print(f"Initializing {num_envs} parallel environments...")

    def make_env_thunk():
        return make_env(manager.config)

    envs = gym.vector.SyncVectorEnv([make_env_thunk for _ in range(num_envs)])

    # 3. Initialize Agent
    agent = PPOAgent(envs, manager.config, manager.run_name)

    # 4. Load Weights & Determine Start Step
    start_step = 0

    # CASE A: RESUME (Strict Mode for Crash Recovery)
    if manager.resume_path:
        print(f"RESUMING from checkpoint: {manager.resume_path}")

        checkpoint = torch.load(manager.resume_path, map_location=agent.device)

        # STRICT CHECK: Resume requires full state (Optimizer + Step)
        if not (isinstance(checkpoint,
                           dict) and "model_state_dict" in checkpoint and "optimizer_state_dict" in checkpoint):
            raise ValueError(
                f"Checkpoint {manager.resume_path} is missing optimizer state or step info.\n"
                "Cannot resume training safely. Use --weights for fine-tuning instead."
            )

        agent.network.load_state_dict(checkpoint["model_state_dict"])
        agent.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        start_step = checkpoint.get("step", 0)
        print(f"Restored Full Training State. Resuming exactly from Step: {start_step}")

    # CASE B: FINE-TUNING (Transfer Learning)
    elif weights_path:
        print(f"FINE-TUNING from pretrained weights: {weights_path}")
        if not os.path.exists(weights_path):
            raise FileNotFoundError(f"Weights file not found: {weights_path}")

        checkpoint = torch.load(weights_path, map_location=agent.device)

        # Handle both formats but ONLY load model weights
        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            agent.network.load_state_dict(checkpoint["model_state_dict"])
        else:
            agent.network.load_state_dict(checkpoint)

        # Force Step 0 and reset optimizer (already new in Agent init)
        start_step = 0
        print("Starting NEW training schedule from Step 0 (Fine-Tuning mode).")

    print(f"Device: {agent.device}")

    # 5. Training Loop
    try:
        agent.train(
            envs,
            manager.config['training']['total_timesteps'],
            manager.writer,
            model_dir=manager.models_dir,
            save_interval=save_interval,
            enable_checkpoints=enable_checkpoints,
            start_step=start_step
        )
        print("Training completed successfully.")

        # Save Final Model (Weights Only for portability)
        final_path = os.path.join(manager.models_dir, "model_final.pth")
        torch.save(agent.network.state_dict(), final_path)
        print(f"Final model saved to: {final_path}")

    except KeyboardInterrupt:
        print("\nTraining interrupted by user.")
        # Save Interrupted Model (FULL STATE for Resume)
        interrupted_path = os.path.join(manager.models_dir, "model_interrupted.pth")
        agent.save_checkpoint(interrupted_path)
        print(f"Interrupted state saved to: {interrupted_path}")

    except Exception as e:
        print(f"\nTraining CRASHED: {e}")
        raise e

    finally:
        envs.close()
        manager.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train PPO agent")

    # Config & Resume
    parser.add_argument("--config", type=str, default=None,
                        help="Path to config file (Required for new runs/fine-tuning)")
    parser.add_argument("--resume", type=str, default=None,
                        help="Path to checkpoint to RESUME (keeps step count & parent config)")
    parser.add_argument("--weights", type=str, default=None,
                        help="Path to weights to LOAD (resets step count to 0, requires --config)")

    # Checkpoint Controls
    parser.add_argument("--save-freq", type=int, default=10, help="Number of updates between checkpoints")
    parser.add_argument("--no-checkpoints", action="store_true", help="Disable intermediate checkpoints")

    args = parser.parse_args()

    # Validation Logic
    if args.resume and args.weights:
        print("ERROR: You cannot use --resume and --weights simultaneously.")
        sys.exit(1)

    if args.weights and not args.config:
        print("ERROR: When using --weights (Fine-Tuning), you MUST provide a --config file for the new experiment.")
        sys.exit(1)

    if not args.resume and not args.config:
        print("ERROR: You must provide either --config (for new run) or --resume (to continue).")
        sys.exit(1)

    train(
        args.config,
        resume_path=args.resume,
        weights_path=args.weights,
        save_interval=args.save_freq,
        enable_checkpoints=not args.no_checkpoints
    )
