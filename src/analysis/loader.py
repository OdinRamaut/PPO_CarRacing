import glob
import os
from typing import List, Dict, Optional, Any

import pandas as pd
import yaml
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from src.analysis.constants import METRICS_MAP


class LogLoader:
    """
    Handles scanning directories and loading raw TensorBoard training data.
    """

    def __init__(self, runs_dir: str):
        self.runs_dir = runs_dir

    def load_run(self, run_folder_name: str) -> Optional[Dict[str, Any]]:
        """
        Loads configuration and scalar metrics from a specific run folder.
        """
        run_path = os.path.join(self.runs_dir, run_folder_name)
        if not os.path.exists(run_path):
            print(f"Error: Run folder not found: {run_path}")
            return None
        return self._extract_data(run_path)

    def load_all(self) -> List[Dict[str, Any]]:
        """
        Scans the runs directory and loads all valid experiments.
        """
        all_runs = []
        paths = glob.glob(os.path.join(self.runs_dir, "*"))

        print(f"Scanning {len(paths)} folders in {self.runs_dir}...")

        for p in paths:
            if os.path.isdir(p):
                data = self._extract_data(p)
                if data:
                    all_runs.append(data)

        return all_runs

    def _extract_data(self, run_path: str) -> Optional[Dict[str, Any]]:
        """
        Internal method to parse TensorBoard event files and YAML config.
        """
        run_id = os.path.basename(run_path)
        config_path = os.path.join(run_path, "config.yaml")

        # 1. Load Configuration
        config = {}
        parent_id = None
        if os.path.exists(config_path):
            with open(config_path, "r") as f:
                try:
                    config = yaml.safe_load(f)
                    if 'meta' in config:
                        parent_id = config['meta'].get('parent_run')
                except yaml.YAMLError as e:
                    print(f"Warning: Corrupted config in {run_id}: {e}")

        # 2. Find TensorBoard Event File
        event_files = glob.glob(os.path.join(run_path, "events.out.tfevents*"))
        if not event_files:
            return None

        # 3. Extract Scalars using EventAccumulator
        data = []

        try:
            # We only load scalars to keep memory usage low
            ea = EventAccumulator(event_files[0], size_guidance={'scalars': 0})
            ea.Reload()

            # Check if scalars exist
            if 'scalars' in ea.Tags():
                available_tags = ea.Tags()['scalars']

                # Only extract metrics defined in our constants map
                for tag in METRICS_MAP.keys():
                    if tag in available_tags:
                        for e in ea.Scalars(tag):
                            data.append({
                                "Step": e.step,
                                "Value": e.value,
                                "Metric": tag,
                                "Run_ID": run_id
                            })
        except Exception as e:
            print(f"Error reading TensorBoard file for {run_id}: {e}")
            return None

        if not data:
            # Silently ignore empty runs or runs without matching metrics
            return None

        return {
            "id": run_id,
            "df": pd.DataFrame(data),
            "config": config,
            "parent": parent_id
        }


class TraceLoader:
    """
    Handles loading of high-frequency evaluation traces (CSV files).
    Used for detailed physical analysis (Jerk, Speed distributions).
    """

    def __init__(self, eval_dir: str):
        self.eval_dir = eval_dir

    def load_traces(self, run_id_filter: str = None) -> pd.DataFrame:
        """
        Loads all evaluation CSVs. Optionally filters by a specific Run ID.
        """
        if run_id_filter and os.path.isfile(run_id_filter):
            files = [run_id_filter]
            run_id_filter = None
        else:
            pattern = os.path.join(self.eval_dir, "eval_trace_*.csv")
            files = glob.glob(pattern)

        dfs = []
        for f in files:
            filename = os.path.basename(f)

            if run_id_filter and (run_id_filter not in filename):
                continue

            try:
                df = pd.read_csv(f)
                # Extract metadata from filename if possible
                # Filename format: eval_trace_{RUN_ID}_{TIMESTAMP}.csv
                parts = filename.replace("eval_trace_", "").replace(".csv", "").split("_")

                # Heuristic: Last 2 parts are date/time, rest is ID
                if len(parts) >= 3:
                    extracted_id = "_".join(parts[:-2])
                    df["Source_Run"] = extracted_id
                else:
                    df["Source_Run"] = "unknown"

                dfs.append(df)
            except Exception as e:
                print(f"Error reading trace {filename}: {e}")

        if not dfs:
            return pd.DataFrame()

        return pd.concat(dfs, ignore_index=True)
