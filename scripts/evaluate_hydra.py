import argparse
import logging
import os
import sys
import time
from datetime import datetime

import numpy as np
import pandas as pd
import torch
import yaml

# 1. Path Management
# Resolve the project root dynamically to allow running from any directory
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(project_root)

import gymnasium as gym
from src.agent import PPOAgent
from src.env_wrapper import make_env

# Setup standard logging
logging.basicConfig(level=logging.INFO, format="[%(asctime)s][%(levelname)s] - %(message)s")
log = logging.getLogger(__name__)


def resolve_run_config(model_path: str) -> str:
    """
    Locates the historical config.yaml used to train the specific model.
    Assumes the model is located inside a Hydra output directory.
    """
    run_dir = os.path.dirname(os.path.abspath(model_path))
    config_path = os.path.join(run_dir, "config.yaml")

    if not os.path.exists(config_path):
        raise FileNotFoundError(
            f"Could not find historical config.yaml in {run_dir}. "
            "Ensure you are pointing to a valid Hydra run directory."
        )
    return config_path


def evaluate(model_path: str, n_episodes: int = 5, record_video: bool = False,
             name: str = None, headless: bool = False, stochastic: bool = False):
    """
    Loads a trained model and evaluates it in the environment.
    """
    # 1. Load Historical Configuration (Strict Reproducibility)
    config_path = resolve_run_config(model_path)
    log.info(f"Loading historical configuration from: {config_path}")

    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    # 2. Setup Device & Output Directories
    device = torch.device(
        "cuda" if torch.cuda.is_available() and config['training'].get('device') != 'cpu' else "cpu")
    log.info(f"Evaluation Device: {device}")

    # The evaluation data belongs to the run. We save it INSIDE the run's folder.
    run_dir = os.path.dirname(os.path.abspath(model_path))
    eval_dir = os.path.join(run_dir, "evaluations")
    os.makedirs(eval_dir, exist_ok=True)

    # Meaningful suffix preventing overwrites of different evaluation types
    mode = "stoch" if stochastic else "det"
    suffix = f"_{mode}_{n_episodes}ep"

    # Use user-provided alias, or fallback to the run directory name
    run_id = name if name else os.path.basename(run_dir)

    output_csv = os.path.join(eval_dir, f"trace_{run_id}{suffix}.csv")

    # 3. Setup Environment
    render_mode = "rgb_array" if headless or record_video else "human"
    env = make_env(config, render_mode=render_mode)

    # --- Video Recording ---
    if record_video:
        from gymnasium.wrappers import RecordVideo
        video_folder = os.path.join(eval_dir, f"videos{suffix}")
        env = RecordVideo(env, video_folder, episode_trigger=lambda x: True)
        log.info(f"Recording video to: {video_folder}")

    # 4. Initialize Agent architecture
    def make_env_thunk():
        return make_env(config)

    dummy_env = gym.vector.SyncVectorEnv([make_env_thunk])
    agent = PPOAgent(dummy_env, config)

    # Load Weights
    try:
        agent.network.load_state_dict(torch.load(model_path, map_location=device))
        log.info("Weights loaded successfully.")
    except Exception as e:
        log.error(f"Failed to load model weights: {e}")
        return

    agent.network.eval()

    # 5. Evaluation Loop
    all_trace_data = []
    episode_metrics = []

    # Offset seed to ensure evaluation runs on unseen tracks
    EVAL_SEED_OFFSET = 1_000_000

    for episode in range(n_episodes):
        current_seed = config.get('seed', 42) + EVAL_SEED_OFFSET + episode
        obs, _ = env.reset(seed=current_seed)

        done = False
        step_count = 0
        real_return = 0.0

        while not done:
            step_count += 1
            obs_tensor = torch.Tensor(np.array(obs)).unsqueeze(0).to(device)

            # Get Action from Policy
            action = agent.get_action(obs_tensor, deterministic=not stochastic)
            action_np = action[0]

            obs, reward, terminated, truncated, info = env.step(action_np)
            done = terminated or truncated

            telemetry = info.get("telemetry", {})

            all_trace_data.append({
                "Episode": episode + 1,
                "Step": step_count,
                "Reward": reward,
                "Steering": telemetry.get("steering", 0.0),
                "Gas": telemetry.get("gas", 0.0),
                "Brake": telemetry.get("brake", 0.0),
                "Speed": telemetry.get("speed", 0.0),
                "Jerk": telemetry.get("steering_jerk", 0.0),
                "Seed": current_seed,
                "Source_Run": run_id
            })

            if done and "episode" in info and "r" in info["episode"]:
                val = info["episode"]["r"]
                real_return = val.item() if isinstance(val, np.ndarray) else val

            if render_mode == "human":
                time.sleep(0.01)

        log.info(f"Episode {episode + 1}/{n_episodes}: Return = {real_return:.2f}")
        episode_metrics.append({"return": real_return, "length": step_count})

    env.close()

    # 6. Save and Report
    if all_trace_data:
        df = pd.DataFrame(all_trace_data)
        df.to_csv(output_csv, index=False)
        log.info(f"Detailed telemetry trace saved to: {output_csv}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate a trained PPO agent.")
    parser.add_argument("--model", type=str, required=True, help="Path to the .pth model file")
    parser.add_argument("--episodes", type=int, default=3, help="Number of episodes to evaluate")
    parser.add_argument("--record", action="store_true", help="Record video of the evaluation")
    parser.add_argument("--name", type=str, default=None, help="Custom alias for the output files")
    parser.add_argument("--headless", action="store_true", help="Run without UI visualization")
    parser.add_argument("--stochastic", action="store_true", help="Use stochastic actions")

    args = parser.parse_args()

    evaluate(
        model_path=args.model,
        n_episodes=args.episodes,
        record_video=args.record,
        name=args.name,
        headless=args.headless,
        stochastic=args.stochastic
    )