import argparse
import os
import sys

# Ensure project root is in python path
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

# Import the evaluation logic from the sibling script
try:
    from scripts.evaluate import evaluate
except ImportError:
    # Fallback if running from root without package structure
    from evaluate import evaluate


def find_models_in_dir(directory):
    """
    Recursively finds all .pth files in a directory.
    Prioritizes 'best_model.pth' or 'model_final.pth' if present.
    """
    if not os.path.exists(directory):
        print(f"Error: Directory not found: {directory}")
        return []

    model_files = []
    # Walk through directory
    for root, dirs, files in os.walk(directory):
        candidates = [f for f in files if f.endswith(".pth")]

        if not candidates:
            continue

        # Priority Strategy: Best > Final > Others
        if "best_model.pth" in candidates:
            model_files.append(os.path.join(root, "best_model.pth"))
        elif "model_final.pth" in candidates:
            model_files.append(os.path.join(root, "model_final.pth"))
        else:
            # If no standard name found, take all .pth files
            for c in candidates:
                model_files.append(os.path.join(root, c))

    return sorted(model_files)


def main():
    parser = argparse.ArgumentParser(description="Batch Evaluation Executor for RL Models")

    # Input Methods: List of files OR Directory
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--models", nargs='+', help="List of specific .pth model files to evaluate")
    group.add_argument("--dir", type=str, help="Directory to scan for models (recursive)")

    # Evaluation Settings
    parser.add_argument("--episodes", type=int, default=20,
                        help="Number of episodes per model (Default: 20 for statistical significance)")
    parser.add_argument("--record", action="store_true", help="Enable video recording")
    parser.add_argument("--headless", action="store_true", help="Run without visualization (Fast mode)")
    parser.add_argument("--stochastic", action="store_true", help="Evaluate models stochastically (Diagnostic mode)")

    args = parser.parse_args()

    # 1. Collect Models
    models_to_run = []
    if args.models:
        for m in args.models:
            if os.path.exists(m):
                models_to_run.append(m)
            else:
                print(f"Warning: File not found: {m}")
    elif args.dir:
        models_to_run = find_models_in_dir(args.dir)

    if not models_to_run:
        print("No models found. Exiting.")
        sys.exit(0)

    print(f"\n{'=' * 60}")
    print(f"BATCH EVALUATION STARTED")
    print(f"Found {len(models_to_run)} models to evaluate.")
    print(f"Episodes per model: {args.episodes}")
    print(f"Headless Mode: {args.headless}")
    print(f"{'=' * 60}\n")

    # 2. Execution Loop
    successful = 0
    failed = 0

    for i, model_path in enumerate(models_to_run):
        # Construct a robust alias: "ParentFolder_ModelFilename"
        # e.g., "PPO_Run_v1_best_model"
        parent_folder = os.path.basename(os.path.dirname(model_path))
        filename = os.path.basename(model_path).replace(".pth", "")
        run_alias = f"{parent_folder}_{filename}"

        print(f"\n>>> [{i + 1}/{len(models_to_run)}] Evaluating: {run_alias}")

        try:
            # We call the imported evaluate function directly
            evaluate(
                model_path=model_path,
                config_path=None,  # Auto-detect config
                n_episodes=args.episodes,
                record_video=args.record,
                name=run_alias,  # Pass the constructed alias
                headless=args.headless,
                stochastic=args.stochastic
            )
            print(f">>> Success.")
            successful += 1

        except Exception as e:
            print(f"\n!!! ERROR evaluating {model_path} !!!")
            print(f"Exception: {e}")
            print("Skipping to next model...")
            failed += 1

    # 3. Final Summary
    print(f"\n{'=' * 60}")
    print(f"BATCH EXECUTION COMPLETE")
    print(f"Successful: {successful}")
    print(f"Failed:     {failed}")
    print(f"Results saved in: experiments/evaluation/")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
