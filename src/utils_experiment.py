import os
import random
import re
from datetime import datetime

import numpy as np
import torch
import yaml
from torch.utils.tensorboard import SummaryWriter


class ExperimentManager:
    """
    Handles the administrative side of the training:
    - Configuration loading
    - Versioning and Naming (v1 -> v2)
    - Directory setup (runs/RunName, models/RunName)
    - Seeding
    - Logging (TensorBoard)
    """

    def __init__(self, config_path, resume_path=None, base_dir=None):
        """
        Args:
            config_path (str): Path to the default YAML config file.
            resume_path (str): Path to the checkpoint .pth file if resuming.
            base_dir (str): Root directory of the project.
        """
        self.base_dir = base_dir if base_dir else os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.resume_path = resume_path
        self.config_path = config_path

        # 1. Load Configuration & Determine Lineage
        self.config, self.parent_run_id, self.version = self._load_and_resolve_config()

        # 2. Setup Naming
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.experiment_name = self.config['experiment_name']
        self.run_name = f"{self.experiment_name}_{timestamp}_v{self.version}"

        # 3. Setup Directories
        # We enforce a strict folder-per-run structure for clean organization
        self.log_dir = os.path.join(self.base_dir, "experiments", "runs", self.run_name)
        self.models_dir = os.path.join(self.base_dir, "experiments", "models", self.run_name)

        os.makedirs(self.log_dir, exist_ok=True)
        os.makedirs(self.models_dir, exist_ok=True)

        # 4. Initialize Logger
        self.writer = SummaryWriter(self.log_dir)

        # 5. Save Final Configuration
        self._save_metadata()

        # 6. Apply Seeding
        self._seed_everything()

    def _get_run_id_from_path(self, path):
        """
        Extracts the Run ID from a checkpoint path.
        Assumes strict structure: .../models/{RUN_ID}/{CHECKPOINT}.pth
        """
        return os.path.basename(os.path.dirname(path))

    def _get_version_from_name(self, run_name):
        """Extracts version number from the run name string."""
        matches = re.findall(r"_v(\d+)", run_name)
        if matches:
            return int(matches[-1])
        return 1

    def _load_and_resolve_config(self):
        """
        Loads the configuration.
        If resuming, it prioritizes the config found in the checkpoint's parent folder.
        If starting new, it uses the CLI provided config.
        """
        config = None
        parent_run_id = None
        version = 1

        # 1. Analyze Resume Path
        parent_config_path = None
        if self.resume_path:
            if not os.path.exists(self.resume_path):
                raise FileNotFoundError(f"Checkpoint not found at: {self.resume_path}")

            # Extract Parent ID & Version from the directory structure
            parent_run_id = self._get_run_id_from_path(self.resume_path)
            parent_version = self._get_version_from_name(parent_run_id)
            version = parent_version + 1

            # Locate the parent config file (strictly inside the model folder)
            parent_dir = os.path.dirname(self.resume_path)
            potential_config = os.path.join(parent_dir, "config.yaml")

            if os.path.exists(potential_config):
                parent_config_path = potential_config
            else:
                raise FileNotFoundError(f"Could not find config.yaml in parent directory: {parent_dir}")

        # 2. Load Configuration based on Priority
        if self.config_path:
            # Case A: User explicitly provided a config file (Override or New Run)
            print(f"Loading configuration from CLI argument: {self.config_path}")
            with open(self.config_path, "r") as f:
                config = yaml.safe_load(f)

        elif parent_config_path:
            # Case B: Resuming without explicit config -> Load Parent Config
            print(f"Resuming: Automatically loading configuration from parent run: {parent_config_path}")
            with open(parent_config_path, "r") as f:
                config = yaml.safe_load(f)
        else:
            # Case C: No config provided and no parent config found
            raise ValueError(
                "Configuration error: No config file provided via --config, "
                "and could not locate parent config from --resume path."
            )

        return config, parent_run_id, version

    def _save_metadata(self):
        """Injects metadata and saves the config to both run and model directories."""
        self.config['meta'] = {
            'run_name': self.run_name,
            'timestamp': datetime.now().strftime("%Y%m%d_%H%M%S"),
            'version': self.version,
            'parent_run': self.parent_run_id,
            'resume_path': self.resume_path if self.resume_path else "None"
        }

        # Save to Log Dir (For Tensorboard/Analysis)
        with open(os.path.join(self.log_dir, "config.yaml"), "w") as f:
            yaml.dump(self.config, f)

        # Save to Model Dir (For Portability/Resuming)
        with open(os.path.join(self.models_dir, "config.yaml"), "w") as f:
            yaml.dump(self.config, f)

    def _seed_everything(self):
        """Sets seeds for reproducibility."""
        seed = self.config.get("seed", 42)
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.backends.cudnn.deterministic = True

    def close(self):
        """Closes the TensorBoard writer."""
        self.writer.close()
