# --- START OF FILE scripts/analyze_hydra.py ---

import argparse
import logging
import os
import sys

# 1. Path Management
# Dynamically add project root to sys.path to allow execution from anywhere
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(project_root)

# Import the new Hydra-compatible analysis modules
from src.analysis.loader_hydra import HydraLoader
from src.analysis.processor_hydra import HydraStitcher, HydraProcessor
from src.analysis.plotter import Visualizer
from src.analysis.utils import ConfigUtils

# Setup standard logging
logging.basicConfig(level=logging.INFO, format="[%(levelname)s] - %(message)s")
log = logging.getLogger(__name__)


def markdown_file(value: str) -> str:
    """Argparse type: Ensures the output file has a .md extension."""
    if value.endswith('.md'):
        return value
    elif '.' not in os.path.basename(value):
        return value + '.md'
    else:
        raise argparse.ArgumentTypeError(f"Expected a Markdown file (.md). Received: '{value}'")


def main():
    parser = argparse.ArgumentParser(description="Hydra-compatible Deep RL Experiment Analyzer.")
    subparsers = parser.add_subparsers(dest='command', required=True)

    # --- COMMAND: INSPECT (Single Experiment Training) ---
    p_insp = subparsers.add_parser('inspect', help='Plot training curves for a single experiment or run.')
    p_insp.add_argument('--target', type=str, required=True, help='Path to the Run or Experiment folder')
    p_insp.add_argument('--name', type=str, default=None, help='Custom name for the output folder')
    p_insp.add_argument('--smooth', type=int, nargs='+', default=[10], help='Smoothing window size(s)')

    # --- COMMAND: COMPARE (Multiple Experiments Training) ---
    p_comp = subparsers.add_parser('compare', help='Compare training curves of multiple experiments explicitly.')
    p_comp.add_argument('--targets', nargs='+', required=True,
                        help='List of paths to Run or Experiment folders to compare. '
                             'Child seeds sharing hyperparameters are grouped statistically.')
    p_comp.add_argument('--name', type=str, default="Comparison_Latest", help='Name of the output comparison folder')
    p_comp.add_argument('--smooth', type=int, nargs='+', default=[10], help='Smoothing window size(s)')

    # --- COMMAND: EVAL (Physical Telemetry) ---
    p_eval = subparsers.add_parser('eval', help='Analyze physical telemetry from evaluation CSVs.')
    p_eval.add_argument('--targets', nargs='+', required=True,
                        help='List of paths to Run folders containing evaluations.')
    p_eval.add_argument('--name', type=str, default="Eval_Analysis", help='Custom name for the output folder')

    # --- COMMAND: TRAIN-REPORT (Train Summary) ---
    p_rep = subparsers.add_parser('train-report', help='Generate a markdown summary table of training convergence.')
    p_rep.add_argument('--targets', nargs='+', required=True, help='List of paths to Run or Experiment folders.')
    p_rep.add_argument('--name', type=markdown_file, default="Train_Report.md", help='Output markdown filename')

    # --- COMMAND: EVAL-REPORT (Physical Telemetry Summary) ---
    p_eval_rep = subparsers.add_parser('eval-report', help='Generate a markdown summary table from evaluation CSVs.')
    p_eval_rep.add_argument('--targets', nargs='+', required=True, help='List of paths to Run folders.')
    p_eval_rep.add_argument('--name', type=markdown_file, default="Eval_Report.md", help='Output markdown filename')

    # Global Output Directory
    parser.add_argument('--out', type=str, default=os.path.join(project_root, 'outputs', 'analysis'),
                        help='Global output directory for all plots and reports')

    args = parser.parse_args()

    # 2. Initialize Visualizer (Reuses the existing robust Seaborn plotter)
    viz = Visualizer(args.out)

    # 3. Execution Logic
    if args.command in ['inspect', 'compare', 'train-report']:
        # Standardize targets to a list
        targets = [args.target] if args.command == 'inspect' else args.targets

        log.info("Scanning for run directories...")
        run_dirs = HydraLoader.discover_runs(targets)

        if not run_dirs:
            log.error("No valid Hydra run directories found in the provided targets.")
            return

        log.info("Extracting TensorBoard logs and configurations...")
        raw_data = HydraLoader.load_training_logs(run_dirs)

        # Stitch potential interrupted runs together
        stitched_data = HydraStitcher.stitch(raw_data)

        if not stitched_data:
            log.error("Failed to process training data. Ensure the TensorBoard files are not corrupted.")
            return

        if args.command == 'train-report':
            viz.generate_train_report(stitched_data, filename=args.name)
            return

        # Prepare for plotting (generates Smart Labels and applies Smoothing)
        log.info("Generating smart labels based on configuration differences...")
        df = HydraProcessor.prepare_comparison(stitched_data, smooth_windows=args.smooth)

        # Extract differing parameters for the Plot Sidebar
        configs = [exp['config'] for exp in stitched_data]
        diff_keys = ConfigUtils.get_diffs(configs)
        flat_configs = [ConfigUtils.flatten(c) for c in configs]

        info_text = ""
        if diff_keys and args.command == 'compare':
            lines = ["Distinguishing Params:"]
            for k in diff_keys:
                vals = sorted(list(set(str(fc.get(k, "?")) for fc in flat_configs)))
                short_k = k.split('.')[-1]
                val_str = ", ".join(vals)
                if len(val_str) > 30: val_str = val_str[:27] + "..."
                lines.append(f"• {short_k}: {val_str}")
            info_text = "\n".join(lines)

        # --- FIX: Logical Naming for the output folder ---
        # Instead of the technical folder name, we use the logical experiment name (e.g., 'cpu_quick_test')
        subfolder = "inspections" if args.command == 'inspect' else "comparisons"
        if args.name:
            out_name = args.name
        else:
            out_name = stitched_data[0].get('experiment',
                                            'Unknown_Experiment') if args.command == 'inspect' else "Comparison"

        viz.plot_training_comparison(
            combined_df=df,
            comparison_name=out_name,
            info_text=info_text,
            smoothing_windows=args.smooth,
            subfolder=subfolder
        )
        log.info(f"Analysis complete. Results saved in: {os.path.join(args.out, subfolder, out_name)}")

    elif args.command in ['eval', 'eval-report']:
        log.info("Scanning for evaluation traces...")
        run_dirs = HydraLoader.discover_runs(args.targets)

        if not run_dirs:
            log.error("No valid Hydra run directories found.")
            return

        trace_df = HydraLoader.load_evaluation_traces(run_dirs)

        if trace_df.empty:
            log.warning("No CSV trace data found. Did you run 'evaluate_hydra.py' first?")
            return

        if args.command == 'eval':
            viz.plot_evaluation_telemetry(trace_df, run_name=args.name)
        else:
            viz.generate_eval_report(trace_df, filename=args.name)


if __name__ == "__main__":
    main()

# --- END OF FILE scripts/analyze_hydra.py ---