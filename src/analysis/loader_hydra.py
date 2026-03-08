# --- START OF FILE src/analysis/loader_hydra.py ---

import glob
import logging
import os
from typing import List, Dict, Optional, Any

import pandas as pd
import yaml
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from src.analysis.constants import METRICS_MAP

log = logging.getLogger(__name__)


class HydraLoader:
    """
    Handles scanning and loading data from Hydra-generated directory structures.
    Supports recursive searching for sweeps and nested run structures.
    """

    @staticmethod
    def _is_run_directory(path: str) -> bool:
        """
        Determines if a directory is a specific Run folder.
        A valid Hydra run folder must contain a config.yaml.
        """
        if not os.path.isdir(path):
            return False
        return os.path.isfile(os.path.join(path, "config.yaml"))

    @staticmethod
    def discover_runs(target_paths: List[str]) -> List[str]:
        """
        Recursively scans target paths to find all valid Hydra run directories.
        Robust enough to handle deeply nested Hydra 'sweeps' directories.
        """
        run_dirs = set()

        for target in target_paths:
            target = os.path.abspath(target)
            if not os.path.exists(target):
                log.warning(f"Target path does not exist: {target}")
                continue

            # If the user points directly to a specific run
            if HydraLoader._is_run_directory(target):
                run_dirs.add(target)
            else:
                # Deep recursive search using os.walk
                found_any = False
                for root, dirs, files in os.walk(target):
                    if HydraLoader._is_run_directory(root):
                        run_dirs.add(root)
                        found_any = True
                        # Do not traverse deeper inside a valid run folder
                        # to prevent picking up nested anomalies
                        dirs.clear()

                if not found_any:
                    log.warning(f"No valid run directories found inside: {target}")

        sorted_runs = sorted(list(run_dirs))
        log.info(f"Discovered {len(sorted_runs)} total run(s).")
        return sorted_runs

    @staticmethod
    def load_training_logs(run_dirs: List[str]) -> List[Dict[str, Any]]:
        """
        Parses TensorBoard event files and configurations from run directories.
        Extracts the logical 'Experiment' name directly from the YAML for accurate grouping.
        """
        loaded_runs = []

        for run_path in run_dirs:
            run_folder_name = os.path.basename(run_path)

            # 1. Load Configuration (Priority: Get true experiment name)
            config_path = os.path.join(run_path, "config.yaml")
            config = {}
            parent_id = None
            exp_name = "unknown_experiment"

            if os.path.exists(config_path):
                try:
                    with open(config_path, "r") as f:
                        config = yaml.safe_load(f)
                        if 'meta' in config and config['meta']:
                            parent_id = config['meta'].get('parent_run')

                        # Crucial for Seaborn grouping: Get the high-level logic name
                        exp_name = config.get('experiment_name', exp_name)
                except yaml.YAMLError as e:
                    log.error(f"Corrupted config in {run_path}: {e}")

            # Unique ID for stitching purposes (combines logical name + technical folder name)
            full_id = f"{exp_name}_{run_folder_name}"

            # 2. Find TensorBoard Event File
            event_files = glob.glob(os.path.join(run_path, "events.out.tfevents*"))
            if not event_files:
                log.debug(f"No TensorBoard logs found in {full_id}. Skipping.")
                continue

            # 3. Extract Scalars
            data = []
            try:
                # size_guidance={'scalars': 0} ensures we load all points, not just the last 1000
                ea = EventAccumulator(event_files[0], size_guidance={'scalars': 0})
                ea.Reload()

                if 'scalars' in ea.Tags():
                    available_tags = ea.Tags()['scalars']
                    for tag in METRICS_MAP.keys():
                        if tag in available_tags:
                            for e in ea.Scalars(tag):
                                data.append({
                                    "Step": e.step,
                                    "Value": e.value,
                                    "Metric": tag,
                                    "Run_ID": full_id,  # Unique string for this exact seed/run
                                    "Experiment": exp_name  # Shared string across identical seeds
                                })
            except Exception as e:
                log.error(f"Error reading TensorBoard file for {full_id}: {e}")
                continue

            if data:
                loaded_runs.append({
                    "id": full_id,  # Used by the Stitcher to rebuild timelines
                    "path": run_path,
                    "experiment": exp_name,  # Used by the Processor to group curves
                    "df": pd.DataFrame(data),
                    "config": config,
                    "parent": parent_id
                })

        return loaded_runs

    @staticmethod
    def load_evaluation_traces(run_dirs: List[str]) -> pd.DataFrame:
        """
        Loads all evaluation CSV traces from the 'evaluations/' subfolders.
        """
        dfs = []

        for run_path in run_dirs:
            eval_dir = os.path.join(run_path, "evaluations")
            if not os.path.exists(eval_dir):
                continue

            csv_files = glob.glob(os.path.join(eval_dir, "trace_*.csv"))
            for f in csv_files:
                try:
                    df = pd.read_csv(f)
                    dfs.append(df)
                except Exception as e:
                    log.error(f"Error reading trace {os.path.basename(f)}: {e}")

        if not dfs:
            return pd.DataFrame()

        return pd.concat(dfs, ignore_index=True)

# --- END OF FILE src/analysis/loader_hydra.py ---