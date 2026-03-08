import numpy as np
import torch
import torch.nn as nn
from torch.distributions.normal import Normal


def layer_init(layer, std=np.sqrt(2), bias_const=0.0):
    """
    Custom initialization for PPO layers.
    Orthogonal initialization helps maintain gradient stability in deep networks.
    """
    torch.nn.init.orthogonal_(layer.weight, std)
    torch.nn.init.constant_(layer.bias, bias_const)
    return layer


def get_activation(act_name: str):
    """
    Returns the PyTorch activation function class based on the string name.
    """
    if act_name.lower() == "tanh":
        return nn.Tanh
    elif act_name.lower() == "gelu":
        return nn.GELU
    else:
        return nn.ReLU


class ActorCritic(nn.Module):
    def __init__(self, envs, config):
        """
        Actor-Critic Network for PPO.
        Args:
            envs: The vectorized environment (used to determine action/obs shapes).
            config: The configuration dictionary containing 'network' settings.
        """
        super(ActorCritic, self).__init__()

        # Extract Network Hyperparameters
        net_conf = config.get('network', {})
        hidden_size = net_conf.get('hidden_size', 512)
        activation_type = net_conf.get('activation', 'relu')

        # Select Activation Function
        Activation = get_activation(activation_type)

        # --- DYNAMIC INPUT SHAPE HANDLING ---
        obs_shape = envs.single_observation_space.shape

        # Detect if we are using FrameStack (Stack, H, W, C) or Single Frame (H, W, C)
        if len(obs_shape) == 4:
            # Case: FrameStack enabled (e.g., 4, 96, 96, 1) -> Channels = Stack Size
            input_channels = obs_shape[0]
        elif len(obs_shape) == 3:
            # Case: No FrameStack (e.g., 96, 96, 1) -> Channels = Image Channels (1 for Gray)
            input_channels = obs_shape[-1]
        else:
            raise ValueError(f"Unsupported observation shape: {obs_shape}")

        # 1. CRITIC Network (Value Function V(s))
        self.critic = nn.Sequential(
            layer_init(nn.Conv2d(input_channels, 32, 8, stride=4)),
            Activation(),
            layer_init(nn.Conv2d(32, 64, 4, stride=2)),
            Activation(),
            layer_init(nn.Conv2d(64, 64, 3, stride=1)),
            Activation(),
            nn.Flatten(),
            layer_init(nn.Linear(64 * 8 * 8, hidden_size)),
            Activation(),
        )

        self.critic_head = layer_init(nn.Linear(hidden_size, 1), std=1.0)

        # 2. ACTOR Network (Policy \pi(a|s))
        self.actor = nn.Sequential(
            layer_init(nn.Conv2d(input_channels, 32, 8, stride=4)),
            Activation(),
            layer_init(nn.Conv2d(32, 64, 4, stride=2)),
            Activation(),
            layer_init(nn.Conv2d(64, 64, 3, stride=1)),
            Activation(),
            nn.Flatten(),
            layer_init(nn.Linear(64 * 8 * 8, hidden_size)),
            Activation(),
        )

        # Action Mean (mu)
        action_dim = np.prod(envs.single_action_space.shape)
        self.actor_mean = layer_init(nn.Linear(hidden_size, action_dim), std=0.01)

        # Action Log Standard Deviation (log_sigma)
        self.actor_logstd = nn.Parameter(torch.zeros(1, action_dim))

    def _format_input(self, x):
        """
        Preprocesses the input tensor to match PyTorch Conv2d requirements (NCHW).
        """
        # Case A: FrameStack Input [Batch, Stack, H, W, C=1] -> [Batch, Stack, H, W]
        # Here 'Stack' acts as the Channel dimension for Conv2d.
        if x.dim() == 5:
            return x.squeeze(-1)

        # Case B: Single Frame Input [Batch, H, W, C] -> [Batch, C, H, W]
        # Standard image format needs permutation for PyTorch.
        if x.dim() == 4:
            return x.permute(0, 3, 1, 2)

        return x

    def get_value(self, x):
        """Returns the Value V(s) estimate for the Critic loss."""
        x = self._format_input(x)
        return self.critic_head(self.critic(x))

    def get_action_and_value(self, x, action=None, deterministic=False):
        """
        Main method used during rollout and training.
        """
        x = self._format_input(x)

        # Forward pass through Actor
        hidden = self.actor(x)

        # --- MODIFICATION: Raw Logits (Standard PPO) ---
        # We removed torch.tanh and torch.sigmoid.
        # The network now outputs unbounded values (Raw mean).
        # This solves the 0.5 initialization bias (Sigmoid(0)=0.5).
        action_mean = self.actor_mean(hidden)

        # Expand log_std to match batch size
        action_logstd = self.actor_logstd.expand_as(action_mean)
        action_std = torch.exp(action_logstd)

        # Create Normal Distribution (Gaussian)
        probs = Normal(action_mean, action_std)

        if action is None:
            if deterministic:
                # Evaluation Mode: Use the mean
                action = action_mean
            else:
                # Training Mode: Sample from distribution
                action = probs.sample()

        # Return metrics needed for PPO Loss
        # We return the RAW action for proper log_prob calculation
        return action, probs.log_prob(action).sum(1), probs.entropy().sum(1), self.critic_head(self.critic(x))
