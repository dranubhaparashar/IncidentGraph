from __future__ import annotations

import argparse
from pathlib import Path

from incidentgraph.benchmark import run_benchmark


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark IncidentGraph reconstruction methods.")
    parser.add_argument("--data", default="data/synthetic_demo")
    parser.add_argument("--output", default="outputs")
    args = parser.parse_args()
    summary, _ = run_benchmark(Path(args.data), Path(args.output))
    print(summary.to_string(index=False))
    print(f"\nSaved results to {Path(args.output).resolve()}")


if __name__ == "__main__":
    main()
