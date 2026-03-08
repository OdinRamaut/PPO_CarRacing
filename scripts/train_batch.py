import argparse
import glob
import os
import subprocess
import sys
from typing import List


def get_config_files(directory: str) -> List[str]:
    """
    Scans the given directory for YAML configuration files.
    Returns a sorted list of full paths to ensure deterministic execution order.
    """
    if not os.path.exists(directory):
        raise FileNotFoundError(f"Directory not found: {directory}")

    # Find all .yaml and .yml files
    patterns = [os.path.join(directory, "*.yaml"), os.path.join(directory, "*.yml")]
    files = []
    for p in patterns:
        files.extend(glob.glob(p))

    # Sort alphabetically to allow user control over execution order
    files.sort()
    return files


def main():
    parser = argparse.ArgumentParser(description="Batch Training Executor")
    parser.add_argument("--config-dir", type=str, required=True,
                        help="Path to the directory containing config .yaml files")

    args = parser.parse_args()

    try:
        config_files = get_config_files(args.config_dir)
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)

    if not config_files:
        print(f"No .yaml files found in {args.config_dir}")
        sys.exit(0)

    print(f"Found {len(config_files)} experiments to run in '{args.config_dir}'")
    print("-" * 50)

    # Main Execution Loop
    for i, config_path in enumerate(config_files):
        print(f"\n>>> [{i + 1}/{len(config_files)}] Starting Experiment: {os.path.basename(config_path)}")

        # Construct the command: python scripts/train.py --config path/to/config.yaml
        cmd = [sys.executable, "scripts/train.py", "--config", config_path]

        try:
            # check=True raises CalledProcessError if the script exits with a non-zero code
            subprocess.run(cmd, check=True)
            print(f">>> Success: {os.path.basename(config_path)}")

        except subprocess.CalledProcessError as e:
            print(f"\n!!! CRITICAL ERROR !!!")
            print(f"Experiment failed: {config_path}")
            print(f"Exit Code: {e.returncode}")
            print("Stopping batch execution to prevent cascading failures.")
            sys.exit(1)

        except KeyboardInterrupt:
            print("\nBatch execution interrupted by user.")
            sys.exit(0)

    print("-" * 50)
    print("Batch Execution Completed Successfully.")


if __name__ == "__main__":
    main()
