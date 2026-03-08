# --- START OF FILE src/analysis/processor_hydra.py ---

import logging
from typing import List, Dict, Optional, Any

import numpy as np
import pandas as pd

from src.analysis.utils import ConfigUtils

log = logging.getLogger(__name__)


class HydraStitcher:
    """
    Reconstructs the full history of interrupted runs by following 'parent_run' links
    in the Hydra metadata. Ensures continuous step counting for resumed trainings.
    """

    @staticmethod
    def stitch(runs_data: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Connects run segments into complete experimental histories.
        """
        if not runs_data:
            return []

        # Map ID -> Run Data for O(1) lookup
        runs_map = {r['id']: r for r in runs_data}

        def get_lineage(run_id: str) -> List[Dict[str, Any]]:
            """Backtracks from a leaf run to its root parent."""
            chain = []
            current = run_id
            while current and current in runs_map:
                run_obj = runs_map[current]
                chain.append(run_obj)
                current = run_obj.get('parent')  # Move to parent using metadata
            return list(reversed(chain))  # Return chronological order: [Root -> ... -> Leaf]

        # Find all "leaf" runs (runs that are not parents of anyone else)
        parent_ids = set(r.get('parent') for r in runs_data if r.get('parent'))
        leaf_ids = [r['id'] for r in runs_data if r['id'] not in parent_ids]

        stitched_results = []

        for leaf in leaf_ids:
            chain = get_lineage(leaf)
            if not chain:
                continue

            full_dfs = []
            interruptions = []

            root_name = chain[0]['id']
            final_name = chain[-1]['id']
            final_config = chain[-1]['config']
            experiment_name = chain[-1]['experiment']

            for i, segment in enumerate(chain):
                if 'df' not in segment or segment['df'].empty:
                    continue

                df = segment['df'].copy()
                full_dfs.append(df)

                # Mark interruption points for potential vertical lines on plots
                if i < len(chain) - 1:
                    interruptions.append(df['Step'].max())

            if full_dfs:
                combined_df = pd.concat(full_dfs, ignore_index=True)

                # --- MINIMAL FIX: Absolute continuity ---
                # Since TensorBoard inherently tracks the absolute global_step,
                # we do NOT add any offset. We simply sort the timeline and
                # drop any overlapping steps caused by the checkpoint saving mechanism.
                combined_df.sort_values(by=['Metric', 'Step'], inplace=True)
                combined_df.drop_duplicates(subset=['Metric', 'Step'], keep='last', inplace=True)
                combined_df.reset_index(drop=True, inplace=True)

                stitched_results.append({
                    "name": final_name,
                    "root": root_name,
                    "experiment": experiment_name,
                    "df": combined_df,
                    "interruptions": interruptions,
                    "config": final_config
                })

        return stitched_results


class HydraProcessor:
    """
    Prepares data for visualization.
    Crucially handles the Smart Labeling logic that groups seeds together
    to trigger Seaborn's standard deviation shading.
    """

    @staticmethod
    def prepare_comparison(experiments: List[Dict[str, Any]], smooth_windows: List[int] = None) -> pd.DataFrame:
        """
        Merges multiple stitched experiments into a single DataFrame for Seaborn plotting.
        Applies rolling average smoothing and generates dynamic labels.
        """
        if not experiments:
            return pd.DataFrame()

        if smooth_windows is None:
            smooth_windows = [10]
        elif isinstance(smooth_windows, int):
            smooth_windows = [smooth_windows]

        # 1. Identify what makes these experiments different
        # ConfigUtils ignores 'seed', 'meta', and 'experiment_name' by default.
        configs = [exp['config'] for exp in experiments]
        diff_keys = ConfigUtils.get_diffs(configs)
        flat_configs = [ConfigUtils.flatten(c) for c in configs]

        processed_dfs = []

        # 2. Process each physical run (seed)
        for i, exp in enumerate(experiments):

            # --- THE ACADEMIC GROUPING SECRET ---
            # Generate the Smart Label. If the ONLY difference between two runs is the 'seed',
            # they will get the EXACT same label here.
            base_label = ConfigUtils.generate_smart_label(exp, diff_keys, flat_configs[i])

            # Fallback: if there are no diffs, use the logical experiment name (e.g., "baseline")
            if not diff_keys or base_label == "Unknown":
                base_label = exp.get('experiment', 'Experiment')

            for k in smooth_windows:
                df = exp['df'].copy()

                # Keep the Run name identical so Seaborn uses the same color (hue)
                df["Run"] = base_label

                # Add a dedicated column for line styling if multiple smoothings are requested
                if len(smooth_windows) > 1:
                    df["Smoothing"] = f"k={k}"

                # Apply Smoothing (Rolling Average) per Metric
                df["Value"] = df.groupby("Metric")["Value"].transform(
                    lambda x: x.rolling(window=k, min_periods=1, center=True).mean()
                )

                processed_dfs.append(df)

        # 3. Combine everything into one giant DataFrame for Seaborn
        return pd.concat(processed_dfs, ignore_index=True)

# --- END OF FILE src/analysis/processor_hydra.py ---