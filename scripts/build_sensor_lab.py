#!/usr/bin/env python3
"""Build the deterministic offline MuJoCo sensor-lab preview dataset."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cec.sensor_lab import write_sensor_lab  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "assets/sensor_lab/scenarios.json",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--noise-sigma-m", type=float, default=0.02)
    parser.add_argument("--dropout-probability", type=float, default=0.02)
    args = parser.parse_args()
    dataset = write_sensor_lab(
        args.output,
        seed=args.seed,
        noise_sigma_m=args.noise_sigma_m,
        dropout_probability=args.dropout_probability,
    )
    print(
        f"wrote {args.output} | profiles={len(dataset['profiles'])} "
        f"scenarios={len(dataset['scenarios'])} bytes={args.output.stat().st_size}"
    )


if __name__ == "__main__":
    main()
