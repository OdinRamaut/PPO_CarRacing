import logging
import os
import random
from typing import Dict, Any

import numpy as np
import torch
import yaml
from torch.utils.tensorboard import SummaryWriter

log = logging.getLogger(__name__)


class HydraTracker:
    """
    Lightweight tracker designed to work alongside Hydra.
    Handles reproducibility (seeding) and logging (TensorBoard).
    Does NOT handle directory creation, as Hydra dynamically manages the
    Current Working Directory (CWD).
    """

    def __init__(self, config: Dict[str, Any]):
        """
        Initializes the tracker in the current working directory provided by Hydra.

        Args:
            config (Dict[str, Any]): The fully resolved configuration dictionary.
        """
        self.config = config
        self.seed = self.config.get("seed", 42)

        # 1. Ensure Reproducibility
        self._seed_everything()

        # 2. Setup TensorBoard
        # Hydra already changed our working directory to the specific run folder
        # (e.g., outputs/baseline/2026-02-23_10-15-30_s42/).
        # We simply tell TensorBoard to write logs *here*.
        self.log_dir = os.getcwd()
        self.writer = SummaryWriter(log_dir=self.log_dir)
        log.info(f"TensorBoard initialized at: {self.log_dir}")

        # 3. Save a flat config.yaml for backward compatibility
        # Hydra saves its config in `.hydra/config.yaml`. We duplicate it at the root
        # of the run folder so that the legacy LogLoader can easily parse it.
        self._save_flat_config()

    def _seed_everything(self):
        """
        Sets the seed for Python, NumPy, and PyTorch to ensure
        deterministic behavior across multiple runs.
        """
        log.info(f"Setting global seed to: {self.seed}")
        random.seed(self.seed)
        np.random.seed(self.seed)

        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(self.seed)
            torch.cuda.manual_seed_all(self.seed)

        # CuDNN backend deterministic flag (may slightly impact performance
        # but guarantees absolute reproducibility)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    def _save_flat_config(self):
        """
        Dumps the configuration dict to a standard config.yaml in the run directory.
        This acts as a bridge for legacy analysis scripts.
        """
        config_path = os.path.join(self.log_dir, "config.yaml")
        try:
            with open(config_path, "w") as f:
                yaml.dump(self.config, f, default_flow_style=False)
            log.debug("Backward-compatible config.yaml saved successfully.")
        except Exception as e:
            log.warning(f"Failed to save flat config.yaml: {e}")

    def close(self):
        """
        Safely flushes and closes the TensorBoard writer.
        Should be called at the end of training or during a graceful exit.
        """
        if self.writer:
            self.writer.close()
            log.info("TensorBoard writer closed.")
