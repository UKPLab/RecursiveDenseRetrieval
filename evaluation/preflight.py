#!/usr/bin/env python3
"""Fast dependency and hardware preflight for the evaluation package."""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path


REQUIRED = ("numpy", "torch", "transformers", "datasets", "tqdm", "safetensors", "faiss")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--base-model", default="Qwen/Qwen3-Embedding-8B")
    args = parser.parse_args()

    missing = []
    modules = {}
    for name in REQUIRED:
        try:
            modules[name] = importlib.import_module(name)
        except Exception as exc:  # report binary/ABI failures as well as missing wheels
            missing.append({"module": name, "error": f"{type(exc).__name__}: {exc}"})

    report: dict[str, object] = {
        "python": sys.version.split()[0],
        "python_supported": (3, 10) <= sys.version_info < (3, 13),
        "base_model": args.base_model,
        "missing_or_broken_dependencies": missing,
    }
    if "torch" in modules:
        torch = modules["torch"]
        report["cuda_available"] = bool(torch.cuda.is_available())
        report["cuda_device_count"] = int(torch.cuda.device_count())
    if "faiss" in modules:
        faiss = modules["faiss"]
        report["faiss_gpu_available"] = bool(
            hasattr(faiss, "StandardGpuResources")
            and getattr(faiss, "get_num_gpus", lambda: 0)() > 0
        )
    if args.model_path:
        report["model_path"] = str(args.model_path)
        report["model_path_exists"] = args.model_path.exists()
        if args.model_path.exists():
            report["weights_present"] = any(
                (args.model_path / name).is_file()
                for name in ("model.safetensors", "pytorch_model.bin")
            )
            report["tokenizer_present"] = any(
                (args.model_path / name).is_file()
                for name in ("tokenizer.json", "tokenizer_config.json")
            )

    print(json.dumps(report, indent=2, sort_keys=True))
    if not report["python_supported"] or missing:
        raise SystemExit(1)
    if args.model_path and (
        not report.get("model_path_exists") or not report.get("weights_present")
    ):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
