"""Public command line interface for the shared benchmark framework."""
import argparse
from pathlib import Path
from src.evaluation.runner import run_experiment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    benchmark = commands.add_parser('benchmark')
    benchmark.add_argument('--config', type=Path, required=True)
    benchmark.add_argument('--output-dir', type=Path)
    args = parser.parse_args()
    _, records = run_experiment(args.config, args.output_dir)
    return 1 if any(r['status'] == 'ERROR' for r in records) else 0


if __name__ == '__main__':
    raise SystemExit(main())
