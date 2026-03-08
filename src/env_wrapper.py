import gymnasium as gym
import numpy as np
from gymnasium.spaces import Box
from gymnasium.wrappers import GrayscaleObservation, FrameStackObservation, TransformObservation, \
    RecordEpisodeStatistics


class RewardScaleWrapper(gym.RewardWrapper):
    """
    Statically scales the reward by a fixed factor.
    Essential for PPO stability in high-reward environments like CarRacing.
    """

    def __init__(self, env, scale=0.01):
        super().__init__(env)
        self.scale = scale

    def reward(self, reward):
        return reward * self.scale


class EarlyStopWrapper(gym.Wrapper):
    """
    Terminates the episode if the cumulative reward falls below a threshold.
    Applies a customizable penalty to discourage "suicide" strategies.
    This prevents the agent from getting stuck in local optima (e.g., spinning in grass).
    Includes telemetry to debug if the threshold is too aggressive.
    """

    def __init__(self, env, threshold: float, penalty: float):
        super().__init__(env)
        self.threshold = threshold
        self.penalty = penalty
        self.cumulative_reward = 0.0
        self.step_count = 0

    def reset(self, **kwargs):
        self.cumulative_reward = 0.0
        self.step_count = 0
        return self.env.reset(**kwargs)

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.step_count += 1
        self.cumulative_reward += reward

        # Ensure telemetry dict exists (Defensive coding)
        if "telemetry" not in info:
            info["telemetry"] = {}

        # Default state: No early stop triggered
        info["telemetry"]["early_stop_triggered"] = 0.0

        if self.cumulative_reward < self.threshold:
            reward += self.penalty
            truncated = True  # Treat as failure, not just time limit

            # Log the event for analysis
            info["telemetry"]["early_stop_triggered"] = 1.0
            info["telemetry"]["early_stop_step"] = float(self.step_count)

        return obs, reward, terminated, truncated, info


class TelemetryWrapper(gym.Wrapper):
    """
    Extracts physical telemetry from the CarRacing Box2D engine
    and injects it into the 'info' dictionary for logging.
    Does NOT affect observation or reward.
    """

    def __init__(self, env):
        super().__init__(env)
        self.prev_steering = 0.0

    def reset(self, **kwargs):
        self.prev_steering = 0.0
        return self.env.reset(**kwargs)

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)

        # 1. Extract Physics from Box2D (The underlying engine)
        car = self.env.unwrapped.car
        speed = 0.0

        if car is not None:
            # Linear Velocity Magnitude (m/s)
            vel = car.hull.linearVelocity
            speed = np.linalg.norm([vel.x, vel.y])

        # 2. Analyze Action Smoothness
        current_steering = float(action[0])
        steering_jerk = abs(current_steering - self.prev_steering)
        self.prev_steering = current_steering

        # 3. Inject into Info
        telemetry = {
            "speed": speed,
            "steering": current_steering,
            "gas": float(action[1]),
            "brake": float(action[2]),
            "steering_jerk": steering_jerk
        }

        info["telemetry"] = telemetry

        return obs, reward, terminated, truncated, info


class CustomRewardWrapper(gym.Wrapper):
    """
    Modifies the reward function based on engineering constraints (e.g., smoothness, speed limits).
    Uses a modular strategy pattern: each constraint is a separate method.
    """

    def __init__(self, env, reward_config: dict):
        super().__init__(env)
        self.config = reward_config
        self.last_steering = 0.0

        # Registry of available constraint functions
        # To add a new constraint, define _calc_X and add it here.
        self.constraint_registry = {
            'steering_smoothness': self._calc_steering_smoothness,
            'speed_limit': self._calc_speed_limit,
            'survival_bonus': self._calc_survival_bonus
        }

    def _calc_steering_smoothness(self, cfg, telemetry, action):
        """Penalizes high frequency steering changes (Jerk)."""
        coef = cfg.get('coef', 0.1)
        current_steering = float(action[0])
        jerk = abs(current_steering - self.last_steering)
        return -1.0 * (jerk * coef)  # Negative reward (Penalty)

    def _calc_speed_limit(self, cfg, telemetry, action):
        """
        Penalizes speed above a target threshold using Linear Hinge Loss.
        Ref: Standard practice in DeepRacer/Safety Gym to avoid gradient explosion.
        """
        limit = cfg.get('target', 20.0)
        coef = cfg.get('coef', 0.5)  # Default adjusted for Linear scale
        speed = telemetry.get('speed', 0.0)

        if speed > limit:
            excess = speed - limit
            # LINEAR PENALTY (Robust): -0.5 * 10m/s = -5.0
            # instead of QUADRATIC (Unstable): -0.05 * 100 = -5.0 but explodes if 20m/s
            return -1.0 * (excess * coef)

        return 0.0

    def _calc_survival_bonus(self, cfg, telemetry, action):
        """Rewards the agent simply for staying alive/on track."""
        return cfg.get('reward', 0.1)  # Positive Bonus

    def step(self, action):
        next_obs, reward, terminated, truncated, info = self.env.step(action)

        # Context
        telemetry = info.get("telemetry", {})

        # --- Modular Logic ---
        total_adjustment = 0.0
        active_constraints = self.config.get('constraints', {})

        for name, cfg in active_constraints.items():
            if cfg.get('enabled', False) and name in self.constraint_registry:
                # Call the specific calculation method
                adjustment = self.constraint_registry[name](cfg, telemetry, action)
                total_adjustment += adjustment

        # Apply changes
        custom_reward = reward + total_adjustment

        # Update State
        self.last_steering = float(action[0])

        # Log for Debugging
        if "telemetry" in info:
            info["telemetry"]["reward_adjustment"] = total_adjustment
            info["telemetry"]["raw_reward"] = reward

        return next_obs, custom_reward, terminated, truncated, info


def make_env(config: dict, render_mode: str = None):
    """
    Creates and wraps the CarRacing environment using parameters from config.
    """
    # Extract Configuration Sections
    env_conf = config['environment']
    reward_conf = env_conf.get('reward_shaping', {})
    early_stop_conf = env_conf.get('early_stop', {})

    env_id = env_conf['id']
    stack_frames = env_conf['stack_frames']

    # 1. Base Environment
    env = gym.make(env_id, render_mode=render_mode, continuous=True)

    # 2. Telemetry (Must be close to base env to access .car)
    env = TelemetryWrapper(env)

    # 2b. Early Stopping (Configurable)
    if early_stop_conf.get('enabled', False):
        env = EarlyStopWrapper(
            env,
            threshold=early_stop_conf.get('threshold', -50.0),
            penalty=early_stop_conf.get('penalty', -100.0)
        )

    # 3. Record Stats (Gym standard wrapper for Episode Returns)
    # We record stats HERE, before custom shaping, to track "Game Score".
    env = RecordEpisodeStatistics(env)

    # 4. Custom Reward (Auto-detected)
    # Automatically apply the wrapper if ANY constraint is explicitly enabled
    constraints = reward_conf.get('constraints', {})
    any_constraint_enabled = any(cfg.get('enabled', False) for cfg in constraints.values())

    if any_constraint_enabled:
        env = CustomRewardWrapper(
            env,
            reward_config=reward_conf
        )

    # 5. Reward Scaling (Static / 100)
    # Applied AFTER recording stats, so the agent sees small rewards, but humans see real scores.
    env = RewardScaleWrapper(env, scale=0.01)

    # 6. Image Processing (Grayscale + Normalization)
    env = GrayscaleObservation(env, keep_dim=True)

    new_space = Box(
        low=0.0,
        high=1.0,
        shape=env.observation_space.shape,
        dtype=np.float32
    )

    env = TransformObservation(
        env,
        lambda obs: (obs / 255.0).astype(np.float32),
        observation_space=new_space
    )

    # 7. Temporal Stacking
    if stack_frames > 1:
        env = FrameStackObservation(env, stack_size=stack_frames)

    return env
