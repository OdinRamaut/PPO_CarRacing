import os
import warnings
from typing import List, Dict, Any

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

# Suppress specific seaborn warnings about palettes
warnings.filterwarnings("ignore", category=UserWarning, module="seaborn")
warnings.filterwarnings("ignore", message="The palette list has more values.*")
from src.analysis.constants import METRICS_MAP, PALETTE, SIDEBAR_FONT_SIZE


class Visualizer:
    """
    Generates publication-quality plots for both Training (TensorBoard)
    and Evaluation (Telemetry CSV) data.
    """

    def __init__(self, output_dir: str):
        self.base_output_dir = output_dir
        os.makedirs(self.base_output_dir, exist_ok=True)

    def _setup_folder(self, subfolder_type: str, folder_name: str) -> str:
        """Creates a structured output path (e.g., plots/comparisons/MyExp)."""
        path = os.path.join(self.base_output_dir, subfolder_type, folder_name)
        os.makedirs(path, exist_ok=True)
        return path

    def plot_training_comparison(self, combined_df: pd.DataFrame, comparison_name: str, info_text: str = "",
                                 smoothing_windows: List[int] = None, subfolder: str = "training_comparisons"):
        """
        Plots standard training curves (Reward, Loss, Entropy) comparing multiple runs.

        Args:
            combined_df: DataFrame containing merged data from multiple experiments.
            comparison_name: Name of the output folder.
            info_text: String detailing hyperparameter differences (for the sidebar).
            smoothing_window: The window size used for rolling average (k).
            subfolder: The parent directory for these plots (e.g., 'inspections' vs 'comparisons').
        """
        # Dynamic folder selection based on the 'subfolder' argument
        folder_path = self._setup_folder(subfolder, comparison_name)
        print(f"Generating training plots in: {folder_path}")

        # Iterate over defined metrics in constants.py
        for metric_tag, (title, filename) in METRICS_MAP.items():
            # Filter data for this specific metric
            subset = combined_df[combined_df["Metric"] == metric_tag].copy()

            if subset.empty:
                continue

            print(f"  -> Generating {filename}...")

            plt.figure()

            has_multi_smooth = "Smoothing" in subset.columns and subset["Smoothing"].nunique() > 1

            # Main Line Plot with Confidence Interval
            # Check if multiple smoothing windows exist
            has_multi_smooth = "Smoothing" in subset.columns and subset["Smoothing"].nunique() > 1

            if has_multi_smooth and smoothing_windows:
                # Sort from lowest k (background noise) to highest k (main trend)
                sorted_windows = sorted(smoothing_windows)

                for i, k in enumerate(sorted_windows):
                    # Calculate dynamic styling based on the position (ratio from 0.0 to 1.0)
                    ratio = i / (len(sorted_windows) - 1)

                    # Alpha: from 0.4 (transparent background) to 1.0 (solid foreground)
                    # Linewidth: from 1.0 (thin) to 2.5 (thick standard)
                    current_alpha = 0.6 + (0.4 * ratio)
                    current_lw = 1.0 + (1.5 * ratio)

                    k_subset = subset[subset["Smoothing"] == f"k={k}"]

                    # Plot layers iteratively
                    ax = sns.lineplot(
                        data=k_subset,
                        x="Step",
                        y="Value",
                        hue="Run",
                        palette=PALETTE,
                        alpha=current_alpha,
                        linewidth=current_lw,
                        # Apply standard deviation shading ONLY to the main trend to avoid visual clutter
                        errorbar='sd' if i == len(sorted_windows) - 1 else None,
                        # Add to legend ONLY once (for the main trend)
                        legend=True if i == len(sorted_windows) - 1 else False
                    )
            else:
                # Standard single-line plotting
                ax = sns.lineplot(
                    data=subset,
                    x="Step",
                    y="Value",
                    hue="Run",
                    palette=PALETTE,
                    errorbar='sd'
                )

            plt.title(f"{title} over Training")
            plt.xlabel("Total Environment Steps")
            plt.ylabel(title)

            # Move legend outside to keep plot clean
            plt.legend(title="Configuration", bbox_to_anchor=(1.02, 1), loc='upper left', borderaxespad=0.)

            # Construct Sidebar Info (Smoothing + Hyperparams)
            sidebar_content = []
            if smoothing_windows:
                windows_str = ", ".join(map(str, smoothing_windows)) if isinstance(smoothing_windows, list) else str(
                    smoothing_windows)
                sidebar_content.append(f"Smoothing: k=[{windows_str}]")

            if info_text:
                sidebar_content.append(info_text)

            full_text = "\n\n".join(sidebar_content)

            if full_text:
                plt.text(1.02, 0.5, full_text, transform=ax.transAxes,
                         fontsize=SIDEBAR_FONT_SIZE, verticalalignment='top', fontfamily='monospace',
                         bbox=dict(boxstyle="round,pad=0.5", fc="#f8f9fa", ec="#dee2e6", alpha=0.9))

            plt.tight_layout()
            plt.savefig(os.path.join(folder_path, filename), bbox_inches='tight')
            plt.close()

    def plot_evaluation_telemetry(self, trace_df: pd.DataFrame, run_name: str):
        """
        Plots physical telemetry distributions from evaluation CSVs.
        CRITICAL for the report: shows stability (Jerk) and behavior (Speed).
        """
        if trace_df.empty:
            print("Warning: No telemetry data found to plot.")
            return

        folder_path = self._setup_folder("evaluation_telemetry", run_name)
        print(f"Generating physical telemetry plots in: {folder_path}")

        # 1. Speed Distribution (Boxplot)
        plt.figure()
        sns.boxplot(data=trace_df, x="Episode", y="Speed", hue="Source_Run", palette=PALETTE)
        plt.title("Speed Distribution per Episode (Stability Check)")
        plt.ylabel("Speed (m/s)")
        plt.savefig(os.path.join(folder_path, "dist_speed_boxplot.png"))
        plt.close()

        # 2. Steering Jerk (Histogram/KDE) - Smoothness Metric
        plt.figure()
        sns.histplot(data=trace_df, x="Jerk", hue="Source_Run", kde=True, element="step", palette=PALETTE)
        plt.title("Steering Instability (Jerk) Distribution")
        plt.xlabel("Jerk Magnitude (lower is smoother)")
        plt.xlim(0, trace_df["Jerk"].quantile(0.95))  # Focus on the main body, ignore extreme outliers
        plt.savefig(os.path.join(folder_path, "dist_jerk_hist.png"))
        plt.close()

        # 3. Action Space Usage (Scatter: Speed vs Steering)
        # Shows if the agent slows down to turn (Physics awareness)
        plt.figure()
        # Sample points to avoid overplotting if dataset is huge
        sample_df = trace_df.sample(n=min(5000, len(trace_df)), random_state=42)
        sns.scatterplot(data=sample_df, x="Steering", y="Speed", hue="Source_Run", alpha=0.5, palette=PALETTE)
        plt.title("Phase Portrait: Speed vs Steering Input")
        plt.xlabel("Steering Angle (-1.0 Left, +1.0 Right)")
        plt.ylabel("Speed")
        plt.savefig(os.path.join(folder_path, "phase_speed_steering.png"))
        plt.close()

    def generate_train_report(self, experiments: List[Dict[str, Any]], filename: str = "Train_Report.md"):
        """Generates a Markdown summary table of all experiments focusing on convergence metrics."""
        folder = self._setup_folder("reports", "")
        path = os.path.join(folder, filename)

        with open(path, "w", encoding="utf-8") as f:
            f.write(f"# Training Convergence Report\n\n")
            f.write(
                "*Note: Metrics labeled 'Final' are averaged over the last 10% of the training steps to evaluate true convergence stability, avoiding variance from single episodes.*\n\n")
            f.write(
                "| Experiment ID | Final Return (Mean ± SD) | Max Return | Final Avg Speed | Final Avg Jerk | Final Ep Length | Steps | Resumes |\n")
            f.write("| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |\n")

            for exp in experiments:
                df = exp['df']
                if df.empty: continue

                # Extract key metrics
                ret = df[df["Metric"] == "charts/episodic_return"]
                speed = df[df["Metric"] == "telemetry/speed"]
                jerk = df[df["Metric"] == "telemetry/steering_jerk"]
                ep_len = df[df["Metric"] == "charts/episodic_length"]

                # Helper to get the last 10% of values for convergence evaluation
                def get_final_window(metric_df):
                    if metric_df.empty: return metric_df
                    window_size = max(1, int(len(metric_df) * 0.1))
                    return metric_df.tail(window_size)

                final_ret = get_final_window(ret)
                final_speed = get_final_window(speed)
                final_jerk = get_final_window(jerk)
                final_ep_len = get_final_window(ep_len)

                # Calculations
                max_r = ret["Value"].max() if not ret.empty else 0.0

                f_ret_mean = final_ret["Value"].mean() if not final_ret.empty else 0.0
                f_ret_std = final_ret["Value"].std() if len(final_ret) > 1 else 0.0

                f_speed = final_speed["Value"].mean() if not final_speed.empty else 0.0
                f_jerk = final_jerk["Value"].mean() if not final_jerk.empty else 0.0
                f_len = final_ep_len["Value"].mean() if not final_ep_len.empty else 0.0

                steps = df["Step"].max() if not df.empty else 0
                resumes = len(exp.get('interruptions', []))

                name = exp.get('alias') or exp['name']

                # Write row
                f.write(
                    f"| {name} | {f_ret_mean:.2f} ± {f_ret_std:.2f} | {max_r:.2f} | {f_speed:.2f} | {f_jerk:.4f} | {int(f_len)} | {int(steps):,} | {resumes} |\n")

        print(f"Report saved to: {path}")

    def generate_eval_report(self, trace_df: pd.DataFrame, filename: str = "Eval_Report.md"):
        """Generates a Markdown summary table evaluating the final policy behavior from CSV traces."""
        folder = self._setup_folder("reports", "")
        path = os.path.join(folder, filename)

        with open(path, "w", encoding="utf-8") as f:
            f.write(f"# Evaluation Report (Policy Behavior)\n\n")
            f.write("| Run ID | Eval Reward (Mean ± SD) | Avg Speed (m/s) | Avg Jerk | Gas % | Brake % | Episodes |\n")
            f.write("| :--- | :--- | :--- | :--- | :--- | :--- | :--- |\n")

            # Group by Source_Run to evaluate each model independently
            for run_id, group in trace_df.groupby("Source_Run"):
                # Calculate episodic sum of rewards
                ep_rewards = group.groupby("Episode")["Reward"].sum()
                ret_mean = ep_rewards.mean()
                ret_std = ep_rewards.std() if len(ep_rewards) > 1 else 0.0

                # Calculate physical metrics across all steps
                avg_speed = group["Speed"].mean()
                avg_jerk = group["Jerk"].mean()
                gas_pct = group["Gas"].mean() * 100
                brake_pct = group["Brake"].mean() * 100
                ep_count = group["Episode"].nunique()

                # Write row
                f.write(
                    f"| {run_id} | {ret_mean:.2f} ± {ret_std:.2f} | {avg_speed:.2f} | {avg_jerk:.4f} | {gas_pct:.1f}% | {brake_pct:.1f}% | {ep_count} |\n")

        print(f"Evaluation report saved to: {path}")
