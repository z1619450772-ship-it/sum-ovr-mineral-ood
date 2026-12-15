#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
from pathlib import Path

from mineral_ftof.manifest import build_manifests


def main():
    project = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=project.parent / "dataset_v22")
    parser.add_argument("--output-dir", type=Path, default=project / "manifests/dev_v22")
    args = parser.parse_args()
    lock = build_manifests(args.data_root, args.output_dir)
    print(json.dumps(lock, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

