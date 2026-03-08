import argparse
import os
import sys
import time
from datetime import datetime

import numpy as np
import pandas as pd
import torch
import yaml

# Add project root to sys.path
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from src.agent import PPOAgent
from src.env_wrapper import make_env


def resolve_config_path(model_path, user_config_path):
    """
    Determines the correct config file to use.
    Priority:
    1. CLI argument (--config)
    2. Same directory as model_path
    3. Parent directory of model_path
    """
    # 1. Explicitly provided by user
    if user_config_path:
        if not os.path.exists(user_config_path):
            raise FileNotFoundError(f"Provided config file not found: {user_config_path}")
        return user_config_path

    # 2. Auto-detection based on model location
    model_dir = os.path.dirname(os.path.abspath(model_path))

    # Check current dir (e.g., experiments/models/Run_ID/config.yaml)
    candidate_1 = os.path.join(model_dir, "config.yaml")
    if os.path.exists(candidate_1):
        print(f"Auto-detected configuration: {candidate_1}")
        return candidate_1

    # Check parent dir (e.g., if model is in a 'checkpoints' subfolder)
    candidate_2 = os.path.join(os.path.dirname(model_dir), "config.yaml")
    if os.path.exists(candidate_2):
        print(f"Auto-detected configuration in parent: {candidate_2}")
        return candidate_2

    # 3. Failure
    raise FileNotFoundError(
        f"Could not automatically locate config.yaml in {model_dir} or its parent.\n"
        "Please provide the path explicitly using --config."
    )


def evaluate(model_path, config_path=None, n_episodes=5, record_video=False, name=None, headless=False,
             stochastic=False):
    # 1. Resolve Configuration
    final_config_path = resolve_config_path(model_path, config_path)

    with open(final_config_path, "r") as f:
        config = yaml.safe_load(f)

    if not config:
        raise ValueError(f"The configuration file is empty or invalid: {final_config_path}")

    # 2. Setup Device & Directories
    device = torch.device(config['training']['device'] if torch.cuda.is_available() else "cpu")
    print(f"Evaluation Device: {device}")

    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    eval_dir = os.path.join(base_dir, "experiments", "evaluation")
    os.makedirs(eval_dir, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Extract Run ID from alias (priority), config, or path
    if name:
        run_id = name
    else:
        run_id = config.get('meta', {}).get('run_name')
        if not run_id:
            run_id = os.path.basename(os.path.dirname(model_path))

    output_csv = os.path.join(eval_dir, f"eval_trace_{run_id}_{timestamp}.csv")

    # 3. Setup Environment
    # logic: if headless or recording, we need rgb_array (pixels) but no window.
    # if human, we need "human" mode.
    if headless or record_video:
        render_mode = "rgb_array"
    else:
        render_mode = "human"

    env = make_env(config, render_mode=render_mode)

    if record_video:
        from gymnasium.wrappers import RecordVideo
        video_folder = os.path.join(eval_dir, "videos", f"{run_id}_{timestamp}")
        env = RecordVideo(env, video_folder, episode_trigger=lambda x: True)
        print(f"Recording video to: {video_folder}")

    # 4. Load Agent
    # We need a dummy vector env to initialize the agent structure correctly
    import gymnasium as gym
    def make_env_thunk():
        return make_env(config)

    dummy_env = gym.vector.SyncVectorEnv([make_env_thunk])
    agent = PPOAgent(dummy_env, config)

    # Load weights
    print(f"Loading model weights from {model_path}...")
    try:
        agent.network.load_state_dict(torch.load(model_path, map_location=device))
        print("Model loaded successfully.")
    except Exception as e:
        print(f"Error loading model: {e}")
        return

    agent.network.eval()

    # 5. Evaluation Loop
    all_trace_data = []
    episode_metrics = []

    print(f"Starting evaluation over {n_episodes} episodes...")
    print(f"Stochastic: {stochastic}" if stochastic else f"Deterministic: {not stochastic}")

    # --- CORRECTION: Seed Offset for Generalization ---
    # We add a large offset to ensure these tracks were NOT seen during training.
    EVAL_SEED_OFFSET = 1_000_000

    for episode in range(n_episodes):
        current_seed = config.get('seed', 42) + EVAL_SEED_OFFSET + episode
        obs, _ = env.reset(seed=current_seed)

        done = False
        step_count = 0

        # Note: We do NOT manually sum rewards here because scaling makes it misleading.
        # We rely on gym's RecordEpisodeStatistics wrapper in 'info' for the true return.

        real_return = 0.0  # Placeholder

        while not done:
            step_count += 1

            # Prepare observation: [C, H, W] -> [1, C, H, W]
            obs_tensor = torch.Tensor(np.array(obs)).unsqueeze(0).to(device)

            # Get Action (Deterministic or Sampled? Usually deterministic for eval, but PPO samples)
            # Here we use the standard sampling from the agent.
            action = agent.get_action(obs_tensor, deterministic=not stochastic)

            # Execute
            action_np = action[0]
            obs, reward, terminated, truncated, info = env.step(action_np)

            done = terminated or truncated

            # Extract Telemetry
            telemetry = info.get("telemetry", {})

            # Log Data Point
            trace_entry = {
                "Episode": episode + 1,
                "Step": step_count,
                "Reward": reward,
                # "Total_Return": removed to avoid confusion with scaled vs unscaled
                "Steering": telemetry.get("steering", 0.0),
                "Gas": telemetry.get("gas", 0.0),
                "Brake": telemetry.get("brake", 0.0),
                "Speed": telemetry.get("speed", 0.0),
                "Jerk": telemetry.get("steering_jerk", 0.0),
                "Seed": current_seed  # Log the seed for reproducibility
            }
            all_trace_data.append(trace_entry)

            # Capture the True Return from Gym Wrapper at the end of episode
            if done:
                if "episode" in info and "r" in info["episode"]:
                    val = info["episode"]["r"]
                    if isinstance(val, np.ndarray):
                        real_return = val.item()
                    else:
                        real_return = val

            # Speed optimization: Only sleep if human is watching
            if render_mode == "human":
                time.sleep(0.01)

        print(f"Episode {episode + 1} (Seed {current_seed}): Return = {real_return:.2f}, Length = {step_count}")
        episode_metrics.append({
            "return": real_return,
            "length": step_count
        })

    env.close()

    # 6. Save Data & Report
    df = pd.DataFrame(all_trace_data)
    df.to_csv(output_csv, index=False)
    print(f"\nDetailed telemetry saved to: {output_csv}")

    # Summary Statistics
    avg_return = np.mean([m['return'] for m in episode_metrics])
    std_return = np.std([m['return'] for m in episode_metrics])
    avg_speed = df["Speed"].mean() if not df.empty else 0.0

    print("-" * 30)
    print("EVALUATION SUMMARY")
    print("-" * 30)
    print(f"Run ID: {run_id}")
    print(f"Episodes: {n_episodes}")
    print(f"Average Return: {avg_return:.2f} +/- {std_return:.2f}")
    print(f"Average Speed:  {avg_speed:.2f}")
    print("-" * 30)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate PPO agent with Telemetry")
    parser.add_argument("--model", type=str, required=True, help="Path to .pth model file")
    parser.add_argument("--config", type=str, default=None, help="Path to config file (Optional if in model dir)")
    parser.add_argument("--episodes", type=int, default=3, help="Number of episodes to run")
    parser.add_argument("--record", action="store_true", help="Record video (headless mode)")
    parser.add_argument("--name", type=str, default=None, help="Custom name for the output file (Optional)")
    parser.add_argument("--headless", action="store_true", help="Run without visualization (Fast mode)")
    parser.add_argument("--stochastic", action="store_true",
                        help="Sample actions stochastically (Diagnostic mode for noise exploitation)")

    args = parser.parse_args()

    evaluate(args.model, args.config, args.episodes, args.record, args.name, args.headless, args.stochastic)
