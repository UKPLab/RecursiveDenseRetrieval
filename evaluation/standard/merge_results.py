#!/usr/bin/env python3
"""Merge per-task files emitted by parallel workers."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from standard_eval import aggregate_results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--benchmark",
        choices=["nanobeir", "toolret", "coir", "bright"],
        required=True,
    )
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    root = Path(args.output_dir)
    task_results = [
        json.loads(path.read_text())
        for path in sorted(root.glob("*/metrics.json"))
    ]
    if not task_results:
        raise SystemExit(f"no per-task metrics below {root}")
    merged = aggregate_results(args.benchmark, task_results)
    merged["task_count"] = len(task_results)
    merged["source_files"] = [
        str(path.relative_to(root)) for path in sorted(root.glob("*/metrics.json"))
    ]
    (root / "summary.json").write_text(
        json.dumps(merged, indent=2, sort_keys=True) + "\n"
    )
    print(root / "summary.json")


if __name__ == "__main__":
    main()
