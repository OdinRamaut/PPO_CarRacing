from typing import Dict, List, Any, Tuple


class ConfigUtils:
    """
    Utilities for handling, flattening, and comparing configuration dictionaries.
    Essential for distinguishing between different experimental runs.
    """

    @staticmethod
    def flatten(d: Dict[str, Any], parent_key: str = '', sep: str = '.') -> Dict[str, Any]:
        """
        Recursively flattens a nested dictionary.

        Args:
            d: The dictionary to flatten.
            parent_key: The prefix for the current key (used in recursion).
            sep: The separator between keys.

        Returns:
            A flat dictionary where keys are dot-separated paths.
        """
        items: List[Tuple[str, Any]] = []
        for k, v in d.items():
            new_key = parent_key + sep + k if parent_key else k
            if isinstance(v, dict):
                items.extend(ConfigUtils.flatten(v, new_key, sep=sep).items())
            else:
                items.append((new_key, v))
        return dict(items)

    @staticmethod
    def get_diffs(configs_list: List[Dict[str, Any]]) -> List[str]:
        """
        Identifies keys that have different values across a list of configurations.
        Ignores metadata keys like 'experiment_name' or 'seed'.

        Args:
            configs_list: A list of configuration dictionaries.

        Returns:
            A list of keys (strings) where values differ across configs.
        """
        if not configs_list:
            return []

        flat_configs = [ConfigUtils.flatten(c) for c in configs_list]
        all_keys = set().union(*flat_configs)

        diff_keys = []
        ignored_substrings = ['meta', 'experiment_name', 'seed']

        for k in all_keys:
            # Skip keys that contain ignored substrings
            if any(x in k for x in ignored_substrings):
                continue

            # Gather all values for this key across configs
            values = [str(fc.get(k, "MISSING")) for fc in flat_configs]

            # If there is more than one unique value, it's a diff
            if len(set(values)) > 1:
                diff_keys.append(k)

        return diff_keys

    @staticmethod
    def generate_smart_label(experiment: Dict[str, Any], diff_keys: List[str], flat_config: Dict[str, Any]) -> str:
        """
        Generates a concise label for plots based on what makes this run unique.
        Priority: Alias > Diff Params > Name.

        Args:
            experiment: The experiment dictionary containing metadata.
            diff_keys: List of keys that differ in this comparison set.
            flat_config: The flattened configuration of this specific run.

        Returns:
            A string label for legends/plots.
        """
        # 1. User-provided alias takes precedence
        if experiment.get('alias'):
            return experiment['alias']

        # 2. If we have diffs, construct a label like "lr=0.001, batch=64"
        if diff_keys:
            parts = []
            for k in diff_keys:
                val = flat_config.get(k, "N/A")
                # Use only the last part of the key for brevity (e.g., 'training.lr' -> 'lr')
                short_k = k.split('.')[-1]
                parts.append(f"{short_k}={val}")
            return ", ".join(parts)

        # 3. Fallback to the run name
        return experiment.get('name', 'Unknown')
