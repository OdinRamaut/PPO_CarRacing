import logging
import os
import sys

# 1. Path Management (Must be done before imports)
# Resolve the project root dynamically using standard Python os.path.
# We cannot use hydra.utils here because Hydra initializes inside the main() function.
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(project_root)

import gymnasium as gym
import hydra
import torch
from omegaconf import DictConfig, OmegaConf

OmegaConf.register_new_resolver("calc_penalty", lambda target_sum, threshold: float(target_sum) - float(threshold))

# Now we can safely import our local modules
from src.agent import PPOAgent
from src.env_wrapper import make_env
from src.tracker_hydra import HydraTracker

# Hydra automatically configures standard Python logging
log = logging.getLogger(__name__)


@hydra.main(version_base=None, config_path="../conf", config_name="config")
def main(cfg: DictConfig):
    """
    Main training entry point powered by Hydra.
    The current working directory is automatically set to the unique run folder.
    """
    log.info(f"Output directory automatically set by Hydra: {os.getcwd()}")

    # Convert Hydra's DictConfig to a standard Python dictionary for backward compatibility
    # with the existing PPOAgent and env_wrapper.
    config_dict = OmegaConf.to_container(cfg, resolve=True)

    # 2. Initialize Lightweight Tracker (Replaces old ExperimentManager)
    # It will handle TensorBoard, Seeding, and tracking metrics.
    tracker = HydraTracker(config_dict)

    # 3. Environment Setup
    # Flattened config access since we restructured the YAMLs
    num_envs = config_dict['training'].get('n_envs', 4)
    log.info(f"Initializing {num_envs} parallel environments...")

    def make_env_thunk():
        return make_env(config_dict)

    envs = gym.vector.SyncVectorEnv([make_env_thunk for _ in range(num_envs)])

    # 4. Initialize Agent
    run_name = config_dict.get('experiment_name', 'default_experiment')
    agent = PPOAgent(envs, config_dict, run_name)

    # 5. Load Weights & Determine Start Step
    start_step = 0
    resume_path = config_dict['meta'].get('resume_path')
    fine_tune_path = config_dict['meta'].get('fine_tune_path')  # Replaces --weights

    # Handle paths relative to the original project root
    if resume_path:
        resume_path = hydra.utils.to_absolute_path(resume_path)
    if fine_tune_path:
        fine_tune_path = hydra.utils.to_absolute_path(fine_tune_path)

    # CASE A: RESUME (Strict Mode for Crash Recovery)
    if resume_path and os.path.exists(resume_path):
        log.info(f"RESUMING from checkpoint: {resume_path}")
        checkpoint = torch.load(resume_path, map_location=agent.device)

        if not (isinstance(checkpoint, dict) and "model_state_dict" in checkpoint):
            raise ValueError(f"Checkpoint {resume_path} is invalid for resuming.")

        agent.network.load_state_dict(checkpoint["model_state_dict"])
        agent.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        start_step = checkpoint.get("step", 0)
        log.info(f"Restored Full Training State. Resuming from Step: {start_step}")

    # CASE B: FINE-TUNING (Transfer Learning)
    elif fine_tune_path and os.path.exists(fine_tune_path):
        log.info(f"FINE-TUNING from pretrained weights: {fine_tune_path}")
        checkpoint = torch.load(fine_tune_path, map_location=agent.device)

        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            agent.network.load_state_dict(checkpoint["model_state_dict"])
        else:
            agent.network.load_state_dict(checkpoint)

        start_step = 0
        log.info("Starting NEW training schedule from Step 0 (Fine-Tuning mode).")

    log.info(f"Training Device: {agent.device}")

    # 6. Training Loop
    try:
        agent.train(
            envs=envs,
            total_timesteps=config_dict['training']['total_timesteps'],
            writer=tracker.writer,
            model_dir=os.getcwd(),  # Hydra already put us in the output directory!
            save_interval=config_dict['training'].get('save_interval', 10),
            enable_checkpoints=True,
            start_step=start_step
        )
        log.info("Training completed successfully.")

        # Save Final Model
        final_path = os.path.join(os.getcwd(), "model_final.pth")
        torch.save(agent.network.state_dict(), final_path)
        log.info(f"Final model saved to: {final_path}")

    except KeyboardInterrupt:
        log.warning("Training interrupted by user (Ctrl+C).")
        interrupted_path = os.path.join(os.getcwd(), "model_interrupted.pth")
        agent.save_checkpoint(interrupted_path)
        log.info(f"Interrupted state safely saved to: {interrupted_path}")

    except Exception as e:
        log.error(f"Training CRASHED: {e}")
        raise e

    finally:
        envs.close()
        tracker.close()


if __name__ == "__main__":
    main()
