import matplotlib.pyplot as plt
import seaborn as sns

# --- Plotting Style Configuration ---
# Sets the visual theme for all generated plots (Publication Quality)
sns.set_theme(style="whitegrid", context="paper")
PALETTE = sns.color_palette("deep")

# Custom overrides for matplotlib to ensure readability in reports
PLOT_STYLE = {
    "figure.figsize": (14, 7),  # Wide format for side-by-side comparison
    "figure.dpi": 300,  # High resolution for print
    "axes.titlesize": 18,
    "axes.labelsize": 14,
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,
    "legend.fontsize": 14,
    "legend.title_fontsize": 14,
    "lines.linewidth": 2.5,
}

# Apply style globally upon import
plt.rcParams.update(PLOT_STYLE)

# Font size for specific annotations (like sidebar stats)
SIDEBAR_FONT_SIZE = 13

# --- Metrics Configuration ---
# Maps TensorBoard/Log tags to (Display Title, Output Filename)
# format: "log_tag": ("Human Readable Title", "filename.png")

METRICS_MAP = {
    # > Standard PPO Training Metrics
    "charts/episodic_return": ("Episodic Return", "return.png"),
    "charts/episodic_length": ("Episode Length", "length.png"),
    "losses/entropy": ("Entropy (Exploration)", "entropy.png"),
    "losses/value_loss": ("Value Loss", "value_loss.png"),
    "losses/policy_loss": ("Policy Loss", "policy_loss.png"),

    # > Telemetry & Safety Metrics (Engineering)
    "telemetry/speed": ("Average Speed", "telemetry_speed.png"),
    "telemetry/steering_jerk": ("Steering Instability (Jerk)", "telemetry_jerk.png"),
    "telemetry/steering": ("Average Steering Input", "telemetry_steering.png"),
    "telemetry/gas": ("Average Gas Input", "telemetry_gas.png"),
    "telemetry/brake": ("Average Brake Input", "telemetry_brake.png"),

    # > Reward Analysis (New Architecture)
    "telemetry/reward_adjustment": ("Reward Shaping (Bonus + Penalty)", "telemetry_adjustment.png"),

    # Legacy support (Old Architecture)
    "telemetry/reward_penalty": ("Safety Penalty Cost (Legacy)", "telemetry_penalty.png"),

    # Performance Monitoring
    "telemetry/raw_reward": ("Raw Reward (Performance Only)", "telemetry_raw_reward.png"),

    # > Early Stop Analysis (Monitoring)
    "telemetry/early_stop_triggered": ("Early Stop Rate (0=No, 1=Yes)", "early_stop_rate.png"),
    "telemetry/early_stop_step": ("Step at Early Stop (Duration)", "early_stop_step.png"),
}
