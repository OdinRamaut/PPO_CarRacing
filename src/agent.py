import gc
import os
import sys
import time
from collections import defaultdict, deque

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

from src.network import ActorCritic


class PPOAgent:
    def __init__(self, envs, config, run_name=None):
        self.config = config
        self.device = torch.device(config['training']['device'] if torch.cuda.is_available() else "cpu")

        # 1. Initialize Neural Network
        # We pass the full config so the network can read 'hidden_size' and 'activation'
        self.network = ActorCritic(envs, config).to(self.device)

        # 2. Optimizer with Configurable Epsilon
        adam_eps = float(config['training'].get('adam_eps', 1e-5))
        self.optimizer = optim.Adam(
            self.network.parameters(),
            lr=config['training']['learning_rate'],
            eps=adam_eps
        )

        # Hyperparameters extraction for readability
        self.num_steps = config['training']['n_steps']
        self.gamma = config['training']['gamma']
        self.gae_lambda = config['training']['gae_lambda']
        self.clip_coef = config['training']['clip_range']
        self.ent_coef = config['training']['ent_coef']
        self.vf_coef = config['training']['vf_coef']
        self.max_grad_norm = config['training']['max_grad_norm']
        self.batch_size = config['training']['batch_size']
        self.num_epochs = config['training']['n_epochs']

        # Scheduler Flags
        self.anneal_lr = config.get('scheduler', {}).get('anneal_lr', True)
        self.anneal_ent = config.get('scheduler', {}).get('anneal_ent', True)

    def get_action(self, obs, deterministic=True):
        """
        Samples an action from the policy given an observation.
        Used during evaluation/inference.
        Includes clipping to ensure physics validity.
        """
        with torch.no_grad():
            obs = torch.Tensor(obs).to(self.device)
            # Get raw action (unbounded)
            action, _, _, _ = self.network.get_action_and_value(obs, deterministic=deterministic)

            # --- MODIFICATION: Clip for Inference ---
            raw_action = action.cpu().numpy()

            # Apply Physics Bounds
            # Steering [-1, 1], Gas [0, 1], Brake [0, 1]
            raw_action[0, 0] = np.clip(raw_action[0, 0], -1.0, 1.0)
            raw_action[0, 1] = np.clip(raw_action[0, 1], 0.0, 1.0)
            raw_action[0, 2] = np.clip(raw_action[0, 2], 0.0, 1.0)

        return raw_action

    def save_checkpoint(self, path):
        """
        Saves the full training state (Network, Optimizer, Step, Config).
        Essential for resuming training exactly where it left off.
        """
        checkpoint_data = {
            "step": self.global_step,
            "model_state_dict": self.network.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "config": self.config
        }
        torch.save(checkpoint_data, path)

    def train(self, envs, total_timesteps, writer=None, model_dir=None, save_interval=10, enable_checkpoints=True,
              start_step=0):
        """
        Main training loop with Configurable Scheduler.
        """
        # --- 1. Storage Setup ---
        obs_shape = envs.single_observation_space.shape
        action_shape = envs.single_action_space.shape

        obs_buffer = torch.zeros((self.num_steps, envs.num_envs) + obs_shape).to(self.device)
        actions_buffer = torch.zeros((self.num_steps, envs.num_envs) + action_shape).to(self.device)
        logprobs_buffer = torch.zeros((self.num_steps, envs.num_envs)).to(self.device)
        rewards_buffer = torch.zeros((self.num_steps, envs.num_envs)).to(self.device)
        dones_buffer = torch.zeros((self.num_steps, envs.num_envs)).to(self.device)
        values_buffer = torch.zeros((self.num_steps, envs.num_envs)).to(self.device)

        # --- 2. Environment Initialization ---
        # Promote global_step to instance variable for access during interrupts
        self.global_step = start_step
        start_time = time.time()

        # Tracking variables
        last_episodic_return = None
        best_mean_reward = -float('inf')
        reward_window = deque(maxlen=50)

        # Store Initial Hyperparameters for Annealing
        initial_lr = self.config['training']['learning_rate']
        initial_ent_coef = self.config['training']['ent_coef']

        next_obs, _ = envs.reset(seed=self.config['seed'])
        next_obs = torch.Tensor(next_obs).to(self.device)
        next_done = torch.zeros(envs.num_envs).to(self.device)

        # Calculate number of updates based on total budget
        batch_size = self.num_steps * envs.num_envs
        num_updates = total_timesteps // batch_size

        # Determine where we are in the timeline (for resume)
        start_update = self.global_step // batch_size

        progress_bar = tqdm(range(start_update + 1, num_updates + 1), file=sys.stdout, desc="Training PPO")

        # --- 3. Main Training Loop ---
        for update in progress_bar:
            # --- Scheduler Logic ---
            frac = 1.0 - (update - 1.0) / num_updates

            # A. Learning Rate Annealing
            if self.anneal_lr:
                lr_now = frac * initial_lr
                self.optimizer.param_groups[0]["lr"] = lr_now
            else:
                lr_now = initial_lr  # Constant LR

            # B. Entropy Coefficient Annealing
            if self.anneal_ent:
                self.ent_coef = frac * initial_ent_coef
            else:
                self.ent_coef = initial_ent_coef

            telemetry_buffer = defaultdict(list)

            # --- A. Rollout Phase ---
            for step in range(self.num_steps):
                self.global_step += 1 * envs.num_envs
                obs_buffer[step] = next_obs
                dones_buffer[step] = next_done

                with torch.no_grad():
                    action, logprob, _, value = self.network.get_action_and_value(next_obs)
                    values_buffer[step] = value.flatten()

                actions_buffer[step] = action
                logprobs_buffer[step] = logprob

                # EXECUTE STEP
                # --- MODIFICATION: Manual Clipping ---
                # The network returns raw unbounded actions. We must clip them
                # to the physical limits of the CarRacing environment.
                # Steering: [-1, 1], Gas: [0, 1], Brake: [0, 1]

                raw_action = action.cpu().numpy()
                clipped_action = raw_action.copy()

                # Clip Steering (-1 to 1)
                clipped_action[:, 0] = np.clip(clipped_action[:, 0], -1.0, 1.0)
                # Clip Gas (0 to 1)
                clipped_action[:, 1] = np.clip(clipped_action[:, 1], 0.0, 1.0)
                # Clip Brake (0 to 1)
                clipped_action[:, 2] = np.clip(clipped_action[:, 2], 0.0, 1.0)

                next_obs_np, reward, terminations, truncations, infos = envs.step(clipped_action)

                # Update next_done for the buffer (logical OR is correct for Resetting logic)
                next_done_np = np.logical_or(terminations, truncations)

                rewards_buffer[step] = torch.tensor(reward).to(self.device).view(-1)
                next_obs = torch.Tensor(next_obs_np).to(self.device)
                next_done = torch.Tensor(next_done_np).to(self.device)

                # --- CRITICAL FIX: Partial Episode Bootstrapping ---
                # Corrects the "Time Limit" bias. If truncated, we add the estimated future value
                # to the reward so that GAE treats it as non-terminal (infinite horizon).
                if "final_observation" in infos:
                    for i in range(envs.num_envs):
                        if truncations[i]:
                            final_obs = infos["final_observation"][i]
                            if final_obs is not None:
                                with torch.no_grad():
                                    # Convert to tensor [1, C, H, W]
                                    f_obs_t = torch.Tensor(final_obs).to(self.device).unsqueeze(0)
                                    terminal_value = self.network.get_value(f_obs_t).item()
                                    # Bootstrap: Reward += Gamma * Value
                                    # This ensures: V(s) = r + gamma * V(s')
                                    rewards_buffer[step, i] += self.gamma * terminal_value

                # Logging
                if "telemetry" in infos:
                    t_data = infos["telemetry"]
                    if isinstance(t_data, dict):
                        for key, val_array in t_data.items():
                            telemetry_buffer[key].append(np.mean(val_array))

                if "episode" in infos:
                    for i in range(envs.num_envs):
                        if infos["_episode"][i]:
                            ep_return = infos["episode"]["r"][i]
                            ep_length = infos["episode"]["l"][i]
                            last_episodic_return = ep_return
                            reward_window.append(ep_return)

                            if writer:
                                writer.add_scalar("charts/episodic_return", ep_return, self.global_step)
                                writer.add_scalar("charts/episodic_length", ep_length, self.global_step)

            if writer:
                writer.add_scalar("charts/learning_rate", lr_now, self.global_step)
                writer.add_scalar("charts/ent_coef", self.ent_coef, self.global_step)

                for key, values_list in telemetry_buffer.items():
                    if values_list:
                        writer.add_scalar(f"telemetry/{key}", np.mean(values_list), self.global_step)

            # --- B. Advantage Calculation ---
            with torch.no_grad():
                next_value = self.network.get_value(next_obs).reshape(1, -1)
                advantages = torch.zeros_like(rewards_buffer).to(self.device)
                lastgaelam = 0
                for t in reversed(range(self.num_steps)):
                    if t == self.num_steps - 1:
                        nextnonterminal = 1.0 - next_done
                        nextvalues = next_value
                    else:
                        nextnonterminal = 1.0 - dones_buffer[t + 1]
                        nextvalues = values_buffer[t + 1]

                    # Note: Since we added the bootstrap value to rewards_buffer[t] for truncated steps,
                    # the term 'nextnonterminal' (which is 0 for truncated steps) correctly cancels out
                    # the wrong 'nextvalues' (which comes from the reset state).
                    # The equation remains balanced: V(s) = (r + gamma*V_boot) + 0 - V(s)
                    delta = rewards_buffer[t] + self.gamma * nextvalues * nextnonterminal - values_buffer[t]
                    advantages[t] = lastgaelam = delta + self.gamma * self.gae_lambda * nextnonterminal * lastgaelam
                returns = advantages + values_buffer

            # --- C. Optimization Phase ---
            b_obs = obs_buffer.reshape((-1,) + obs_shape)
            b_logprobs = logprobs_buffer.reshape(-1)
            b_actions = actions_buffer.reshape((-1,) + action_shape)
            b_advantages = advantages.reshape(-1)
            b_returns = returns.reshape(-1)
            b_values = values_buffer.reshape(-1)

            # Batch Normalization of Advantages (Stable Baseline)
            b_advantages = (b_advantages - b_advantages.mean()) / (b_advantages.std() + 1e-8)

            b_inds = np.arange(self.num_steps * envs.num_envs)
            for epoch in range(self.num_epochs):
                np.random.shuffle(b_inds)
                for start in range(0, self.num_steps * envs.num_envs, self.batch_size):
                    end = start + self.batch_size
                    mb_inds = b_inds[start:end]

                    _, newlogprob, entropy, newvalue = self.network.get_action_and_value(b_obs[mb_inds],
                                                                                         b_actions[mb_inds])
                    logratio = newlogprob - b_logprobs[mb_inds]
                    ratio = logratio.exp()

                    mb_advantages = b_advantages[mb_inds]

                    pg_loss1 = -mb_advantages * ratio
                    pg_loss2 = -mb_advantages * torch.clamp(ratio, 1 - self.clip_coef, 1 + self.clip_coef)
                    pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                    newvalue = newvalue.view(-1)
                    v_loss = 0.5 * ((newvalue - b_returns[mb_inds]) ** 2).mean()

                    entropy_loss = entropy.mean()
                    loss = pg_loss - self.ent_coef * entropy_loss + self.vf_coef * v_loss

                    self.optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(self.network.parameters(), self.max_grad_norm)
                    self.optimizer.step()

            # --- D. Housekeeping ---
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            gc.collect()

            # 1. Best Model Logic (Weights Only - For Evaluation)
            if model_dir and len(reward_window) >= 20:
                current_mean_reward = np.mean(reward_window)
                if current_mean_reward > best_mean_reward:
                    best_mean_reward = current_mean_reward
                    best_model_path = os.path.join(model_dir, "best_model.pth")
                    torch.save(self.network.state_dict(), best_model_path)
                    progress_bar.set_description(f"Step: {self.global_step} | Mean: {current_mean_reward:.1f} (*)")

            # 2. Latest Checkpoint Logic (Full State - For Resume)
            if model_dir and enable_checkpoints and (update % save_interval == 0):
                latest_path = os.path.join(model_dir, "latest_checkpoint.pth")
                self.save_checkpoint(latest_path)

            # 3. Logging
            if writer:
                writer.add_scalar("losses/policy_loss", pg_loss.item(), self.global_step)
                writer.add_scalar("losses/value_loss", v_loss.item(), self.global_step)
                writer.add_scalar("charts/SPS", int(self.global_step / (time.time() - start_time)), self.global_step)
                writer.add_scalar("losses/entropy", entropy_loss.item(), self.global_step)

                if len(reward_window) > 0:
                    writer.add_scalar("charts/rolling_mean_reward", np.mean(reward_window), self.global_step)

            # Update Description
            if not (model_dir and len(reward_window) >= 20 and np.mean(reward_window) >= best_mean_reward):
                return_str = f"{last_episodic_return:.2f}" if last_episodic_return is not None else "Init"
                progress_bar.set_description(f"Step: {self.global_step} | Return: {return_str}")
