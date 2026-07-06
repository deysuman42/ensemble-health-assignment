"""
Pipeline orchestrator - runs every phase in dependency order.

Each phase is also runnable on its own (python <phase_file>.py) for
iterating on one step at a time; this just chains them for a full,
reproducible, one-command run.

Usage:
    python main.py                 # run every phase
    python main.py --from threshold  # resume from a given phase (inclusive)
    python main.py --only eda        # run a single phase
"""

import argparse
import sys

import config

PHASES = [
    ("audit", "data_audit"),
    ("eda", "eda"),
    ("baselines", "baselines"),
    ("train", "train_model"),
    ("threshold", "threshold"),
    ("evaluate", "evaluate"),
    ("score", "score_current_claims"),
    ("error_analysis", "error_analysis"),
    ("explanations", "llm_explanations"),
]

PHASE_NAMES = [name for name, _ in PHASES]


def run_phase(module_name: str):
    import importlib

    module = importlib.import_module(module_name)
    if module_name == "llm_explanations":
        module.generate_explanations()
    else:
        module.main()


def main():
    parser = argparse.ArgumentParser(description="Run the denial-prediction pipeline.")
    parser.add_argument(
        "--from",
        dest="from_phase",
        choices=PHASE_NAMES,
        help="Resume from this phase (inclusive) instead of running everything.",
    )
    parser.add_argument(
        "--only",
        dest="only_phase",
        choices=PHASE_NAMES,
        help="Run a single phase only.",
    )
    args = parser.parse_args()

    if args.only_phase:
        phases_to_run = [(n, m) for n, m in PHASES if n == args.only_phase]
    elif args.from_phase:
        start = PHASE_NAMES.index(args.from_phase)
        phases_to_run = PHASES[start:]
    else:
        phases_to_run = PHASES

    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for name, module_name in phases_to_run:
        print(f"\n{'=' * 60}\nPhase: {name} ({module_name}.py)\n{'=' * 60}")
        try:
            run_phase(module_name)
        except Exception as e:
            print(f"\nPhase '{name}' failed: {e}", file=sys.stderr)
            raise

    print("\nPipeline complete.")


if __name__ == "__main__":
    main()
