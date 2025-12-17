#!/usr/bin/env python
"""
Quick environment report: Python/OS, torch device, and core import checks.
"""
from __future__ import annotations

import argparse
import importlib
import platform
import sys
from typing import Iterable

import torch


def _print_header(title: str) -> None:
    print(f"\n=== {title} ===")


def _check_imports(pkgs: Iterable[str]) -> None:
    for name in pkgs:
        try:
            importlib.import_module(name)
            print(f"[OK] import {name}")
        except Exception as exc:  # pragma: no cover - informational
            print(f"[FAIL] import {name} -> {exc}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0, help="Seed used only for reproducibility sanity.")
    args = parser.parse_args()

    torch.manual_seed(args.seed)

    _print_header("Python / OS")
    print(f"python: {sys.version.split()[0]}")
    print(f"platform: {platform.platform()}")
    print(f"machine: {platform.machine()}")

    _print_header("Torch")
    print(f"torch: {torch.__version__}")
    print(f"cuda available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"cuda devices: {torch.cuda.device_count()}")
    has_mps = hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    print(f"mps available: {has_mps}")
    default_device = torch.device("cuda" if torch.cuda.is_available() else "mps" if has_mps else "cpu")
    print(f"default device: {default_device}")

    _print_header("Core imports")
    _check_imports(
        [
            "lerobot",
            "gymnasium",
            "metaworld",
            "datasets",
            "huggingface_hub",
            "diffusers",
        ]
    )
    print("\nAll checks finished.")


if __name__ == "__main__":
    main()
