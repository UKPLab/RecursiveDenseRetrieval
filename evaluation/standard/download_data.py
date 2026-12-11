#!/usr/bin/env python3
"""Download public standard-retrieval datasets and validate their adapters."""

from __future__ import annotations

import argparse
import gc
import json

from standard_eval import load_bright, load_coir, load_nanobeir, load_toolret


LOADERS = {
    "bright": load_bright,
    "coir": load_coir,
    "nanobeir": load_nanobeir,
    "toolret": load_toolret,
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--benchmark",
        choices=("all", *LOADERS),
        default="all",
    )
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument(
        "--task-filter",
        default="",
        help="Comma-separated domains/tasks; valid only with one benchmark.",
    )
    args = parser.parse_args()
    if args.benchmark == "all" and args.task_filter:
        parser.error("--task-filter requires one benchmark, not 'all'")
    selected = {value for value in args.task_filter.split(",") if value} or None
    names = list(LOADERS) if args.benchmark == "all" else [args.benchmark]
    report = {}
    for name in names:
        tasks = LOADERS[name](args.cache_dir, selected)
        if not tasks:
            raise ValueError(f"task filter selected no {name} tasks: {selected}")
        report[name] = {
            "tasks": len(tasks),
            "corpus_rows": sum(len(task.corpus_ids) for task in tasks),
            "queries": sum(len(task.query_ids) for task in tasks),
            "task_names": [task.name for task in tasks],
        }
        del tasks
        gc.collect()
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
