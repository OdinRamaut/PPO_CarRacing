from typing import List, Dict, Optional, Any

import numpy as np
import pandas as pd

from src.analysis.utils import ConfigUtils


class ExperimentStitcher:
    """
    Reconstructs the full history of interrupted runs by following 'parent_run' links.
    """

    @staticmethod
    def stitch(runs_data: List[Dict[str, Any]], target_id: Optional[str] = None) -> List[Dict[str, Any]]:
        """
        Connects run segments into complete experimental histories.

        Args:
            runs_data: List of raw run dictionaries loaded by LogLoader.
            target_id: If provided, only stitches the lineage ending with this ID.

        Returns:
            A list of 'stitched' experiment dictionaries containing full history DataFrames.
        """
        # Map ID -> Run Data for O(1) lookup
        runs_map = {r['id']: r for r in runs_data}

        def get_lineage(run_id: str) -> List[Dict[str, Any]]:
            """Backtracks from a leaf run to its root."""
            chain = []
            current = run_id
            while current and current in runs_map:
                run_obj = runs_map[current]
                chain.append(run_obj)
                current = run_obj.get('parent')  # Move to parent
            return list(reversed(chain))  # Return [Root -> ... -> Leaf]

        # Determine which chains to build
        chains_to_build = []
        if target_id:
            if target_id not in runs_map:
                print(f"Target {target_id} not found in loaded data.")
                return []
            chains_to_build.append(get_lineage(target_id))
        else:
            # Find all "leaf" runs (runs that are not parents of anyone else)
            # This is an approximation; strictly we just want unique lineages.
            parent_ids = set(r.get('parent') for r in runs_data if r.get('parent'))
            leaf_ids = [r['id'] for r in runs_data if r['id'] not in parent_ids]

            for leaf in leaf_ids:
                chains_to_build.append(get_lineage(leaf))

        stitched_results = []

        for chain in chains_to_build:
            if not chain: continue

            full_dfs = []
            interruptions = []

            # Root is the first element, Leaf is the last
            root_name = chain[0]['id']
            final_name = chain[-1]['id']
            final_config = chain[-1]['config']

            for i, segment in enumerate(chain):
                if 'df' not in segment or segment['df'].empty:
                    continue

                df = segment['df'].copy()
                full_dfs.append(df)

                # Mark interruption point for plotting vertical lines
                if i < len(chain) - 1:
                    interruptions.append(df['Step'].max())

            if full_dfs:
                combined_df = pd.concat(full_dfs, ignore_index=True)

                # --- CORRECTION: Continuity without artificial offsets ---
                # Sort chronologically and drop overlapping steps from checkpoints
                combined_df.sort_values(by=['Metric', 'Step'], inplace=True)
                combined_df.drop_duplicates(subset=['Metric', 'Step'], keep='last', inplace=True)
                combined_df.reset_index(drop=True, inplace=True)

                combined_df["Experiment"] = root_name  # Group by Root ID

                stitched_results.append({
                    "name": final_name,  # The ID of the latest segment
                    "root": root_name,  # The ID of the first segment
                    "df": combined_df,
                    "interruptions": interruptions,
                    "config": final_config,
                    "alias": segment.get('alias', None)  # Preserve manual alias if any
                })

        return stitched_results


class DataProcessor:
    """
    Prepares data for visualization: smoothing, labeling, and filtering.
    """

    @staticmethod
    def prepare_comparison(experiments: List[Dict[str, Any]], smooth_windows: List[int] = None) -> pd.DataFrame:
        """
        Merges multiple experiments into a single DataFrame for Seaborn plotting.
        Generates 'Smart Labels' based on config differences and smoothing values.
        """
        if not experiments:
            return pd.DataFrame()

        if smooth_windows is None:
            smooth_windows = [10]
        elif isinstance(smooth_windows, int):
            smooth_windows = [smooth_windows]

        # 1. Identify what makes these experiments different
        configs = [exp['config'] for exp in experiments]
        diff_keys = ConfigUtils.get_diffs(configs)
        flat_configs = [ConfigUtils.flatten(c) for c in configs]

        # 2. Process each experiment
        processed_dfs = []
        for i, exp in enumerate(experiments):
            # Generate Base Smart Label
            base_label = ConfigUtils.generate_smart_label(exp, diff_keys, flat_configs[i])

            # Apply each requested smoothing window
            for k in smooth_windows:
                df = exp['df'].copy()

                # Append smoothing info to label ONLY if multiple smoothings are requested
                if len(smooth_windows) > 1:
                    df["Run"] = f"{base_label} (k={k})"
                else:
                    df["Run"] = base_label

                # Apply Smoothing (Rolling Average) per Metric
                df["Value"] = df.groupby("Metric")["Value"].transform(
                    lambda x: x.rolling(window=k, min_periods=1).mean()
                )

                processed_dfs.append(df)

        # 3. Combine
        return pd.concat(processed_dfs, ignore_index=True)
