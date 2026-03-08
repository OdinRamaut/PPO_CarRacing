import argparse
import os
import sys

import pandas as pd

# Add project root to sys.path to ensure imports work correctly
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from src.analysis.loader import LogLoader, TraceLoader
from src.analysis.processor import ExperimentStitcher, DataProcessor
from src.analysis.plotter import Visualizer
from src.analysis.utils import ConfigUtils


def markdown_file(value):
    """Argparse type: Ensures the output file has a .md extension."""
    if value.endswith('.md'):
        return value
    elif '.' not in os.path.basename(value):
        return value + '.md'
    else:
        raise argparse.ArgumentTypeError(
            f"Explicit failure: Expected a Markdown file (.md) or a name without extension. Received: '{value}'")


def clean_path_to_id(path_or_name):
    """Extracts the run ID from a path or returns the name as is."""
    if not path_or_name: return None
    return os.path.basename(os.path.normpath(path_or_name))


def parse_target(raw_target):
    """Parses 'folder:alias' string into (folder_id, alias)."""
    if ":" in raw_target:
        parts = raw_target.split(":", 1)
        return clean_path_to_id(parts[0]), parts[1]
    return clean_path_to_id(raw_target), None


def main():
    parser = argparse.ArgumentParser(description="Deep RL Experiment Analyzer & Visualizer.")
    subparsers = parser.add_subparsers(dest='command', required=True)

    # --- COMMAND: INSPECT (Single Run Training) ---
    p_insp = subparsers.add_parser('inspect', help='Plot training curves for a single run.')
    p_insp.add_argument('--target', type=str, required=True, help='Run ID or Folder Name')
    p_insp.add_argument('--name', type=str, default=None, help='Custom name for the output folder (Optional)')
    p_insp.add_argument('--smooth', type=int, nargs='+', default=[10], help='Smoothing window size(s) (e.g. 10 50)')

    # --- COMMAND: COMPARE (Multiple Runs Training) ---
    p_comp = subparsers.add_parser('compare', help='Compare training curves of multiple runs.')

    # Explicit help message for Statistical Aggregation
    p_comp.add_argument('--targets', nargs='+', required=True,
                        help='List of runs to compare. Format: "folder:alias". '
                             'TIP: To aggregate multiple seeds into a single curve with standard deviation (error bars), '
                             'assign them the SAME alias (e.g. "RunSeed42:MyModel RunSeed43:MyModel").')

    p_comp.add_argument('--name', type=str, default=None, help='Name of the output comparison folder')
    p_comp.add_argument('--smooth', type=int, nargs='+', default=[10], help='Smoothing window size(s) (e.g. 10 50)')

    # --- COMMAND: EVAL (Physical Telemetry) ---
    p_eval = subparsers.add_parser('eval', help='Analyze physical telemetry from evaluation CSVs.')
    p_eval.add_argument('--target', type=str, default=None,
                        help='Filter by Run ID or provide a direct path to a .csv file')

    # --- COMMAND: TRAIN-REPORT (Train Summary) ---
    p_rep = subparsers.add_parser('train-report', help='Generate a markdown summary table.')
    p_rep.add_argument('--targets', nargs='+', default=None,
                       help='List of runs to include. Format: "folder:alias". If not provided, all runs are used.')
    p_rep.add_argument('--name', type=markdown_file, default="Train_Report.md", help='Name of the output markdown file')

    # --- COMMAND: EVAL-REPORT (Physical Telemetry Summary) ---
    p_eval_rep = subparsers.add_parser('eval-report', help='Generate a markdown summary table from evaluation CSVs.')
    p_eval_rep.add_argument('--targets', nargs='+', default=None, help='List of specific Run IDs to include.')
    p_eval_rep.add_argument('--name', type=markdown_file, default="Eval_Report.md",
                            help='Name of the output markdown file')

    # Global Arguments
    parser.add_argument('--dir', type=str, default='experiments/runs', help='Path to TensorBoard logs')
    parser.add_argument('--eval-dir', type=str, default='experiments/evaluation', help='Path to Evaluation CSVs')
    parser.add_argument('--out', type=str, default='experiments/', help='Output directory for plots')

    args = parser.parse_args()

    # Initialize Components
    loader = LogLoader(args.dir)
    trace_loader = TraceLoader(args.eval_dir)
    viz = Visualizer(args.out)

    # Load Training Data (needed for inspect/compare/train-report)
    if args.command in ['inspect', 'compare', 'train-report']:
        all_raw_data = loader.load_all()
        if not all_raw_data:
            print("No training data found in experiments/runs.")
            return

    # --- EXECUTION LOGIC ---
    if args.command == 'inspect':
        target_id, alias = parse_target(args.target)
        stitched = ExperimentStitcher.stitch(all_raw_data, target_id=target_id)

        if stitched:
            if alias:
                stitched[0]['alias'] = alias

            display_name = stitched[0].get('alias', stitched[0]['name'])
            print(f"Inspecting Training: {display_name}")
            # Prepare single experiment as a comparison of 1 to reuse logic
            df = DataProcessor.prepare_comparison(stitched, smooth_windows=args.smooth)

            # Determine Output Name (Custom or Auto)
            output_name = args.name if args.name else stitched[0]['name']

            # Output to 'inspections' subfolder
            viz.plot_training_comparison(
                df,
                comparison_name=output_name,
                smoothing_windows=args.smooth,
                subfolder="inspections"
            )
        else:
            print(f"Target '{target_id}' not found.")

    elif args.command == 'compare':
        to_compare = []
        for raw_target in args.targets:
            target_id, alias = parse_target(raw_target)
            # Stitch lineage for each target
            res = ExperimentStitcher.stitch(all_raw_data, target_id=target_id)
            if res:
                # Attach manual alias if provided
                if alias:
                    res[0]['alias'] = alias
                to_compare.append(res[0])
            else:
                print(f"Warning: '{target_id}' not found.")

        if to_compare:
            print(f"Comparing {len(to_compare)} experiments...")

            # Generate Smart Labels & Smooth
            df = DataProcessor.prepare_comparison(to_compare, smooth_windows=args.smooth)

            # Determine Output Name
            comp_name = args.name if args.name else "Comparison_Latest"

            # Extract Diff Info for Sidebar
            configs = [exp['config'] for exp in to_compare]
            diff_keys = ConfigUtils.get_diffs(configs)
            flat_configs = [ConfigUtils.flatten(c) for c in configs]

            info_text = ""
            if diff_keys:
                lines = ["Distinguishing Params:"]
                for k in diff_keys:
                    vals = sorted(list(set(str(fc.get(k, "?")) for fc in flat_configs)))
                    short_k = k.split('.')[-1]
                    val_str = ", ".join(vals)
                    if len(val_str) > 30: val_str = val_str[:27] + "..."
                    lines.append(f"• {short_k}: {val_str}")
                info_text = "\n".join(lines)

            # Output to 'comparisons' subfolder
            viz.plot_training_comparison(
                df,
                comparison_name=comp_name,
                info_text=info_text,
                smoothing_windows=args.smooth,
                subfolder="comparisons"
            )
        else:
            print("No valid experiments found to compare.")

    elif args.command == 'eval':
        print(f"Loading evaluation traces...")
        # Pass the raw target (which could be a full path or just an ID)
        trace_df = trace_loader.load_traces(run_id_filter=args.target)
        if not trace_df.empty:
            if args.target:
                # Extract clean name for the output folder (handles full paths & extensions)
                run_name = os.path.basename(args.target).replace("eval_trace_", "").replace(".csv", "")
            else:
                run_name = "All_Evaluations"
            viz.plot_evaluation_telemetry(trace_df, run_name=run_name)
        else:
            print("No trace data found. Did you run 'python scripts/evaluate.py' first?")

    elif args.command == 'train-report':
        if args.targets:
            to_report = []
            for raw_target in args.targets:
                target_id, alias = parse_target(raw_target)
                res = ExperimentStitcher.stitch(all_raw_data, target_id=target_id)
                if res:
                    if alias:
                        res[0]['alias'] = alias
                    to_report.append(res[0])
                else:
                    print(f"Warning: '{target_id}' not found.")

            if to_report:
                viz.generate_train_report(to_report, filename=args.name)
            else:
                print("No valid experiments found to report.")
        else:
            all_stitched = ExperimentStitcher.stitch(all_raw_data)
            viz.generate_train_report(all_stitched, filename=args.name)


    elif args.command == 'eval-report':
        print("Loading evaluation traces for report...")
        if args.targets:
            dfs = []
            for target in args.targets:
                # We intentionally pass the raw target (without clean_path_to_id)
                # so the loader can detect if it's a valid full file path.
                df = trace_loader.load_traces(run_id_filter=target)
                if not df.empty:
                    dfs.append(df)
            # Combine all successfully loaded dataframes
            trace_df = pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()
        else:
            # Fallback: Load all traces if no specific targets are provided
            trace_df = trace_loader.load_traces()
        if not trace_df.empty:
            viz.generate_eval_report(trace_df, filename=args.name)
        else:
            if args.targets:
                print("No trace data matches the specified targets.")
            else:
                print("No trace data found. Did you run 'python scripts/evaluate.py' first?")


if __name__ == "__main__":
    main()
