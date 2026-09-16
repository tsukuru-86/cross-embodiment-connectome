#!/usr/bin/env python3
"""Paired validation of legacy and DC-adaptive vertical DN readouts."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import numpy as np

from cec.brain import MaleCNSBrain
from cec.runner import run_episode


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_GRAPH = ROOT / "data" / "processed" / "malecns_v1.npz"
DEFAULT_OUTPUT = ROOT / "experiments" / "vertical-validation"


def _vertical_metrics(trace_path: Path, speed_threshold: float) -> dict[str, Any]:
    with np.load(trace_path, allow_pickle=False) as trace:
        time = np.asarray(trace["time"], dtype=float)
        position = np.asarray(trace["position"], dtype=float)
        action = np.asarray(trace["action"], dtype=float)

    if position.shape[0]:
        position_min = np.min(position, axis=0)
        position_max = np.max(position, axis=0)
    else:
        position_min = position_max = np.full(3, np.nan)
    dz = np.diff(position[:, 2]) if len(position) > 1 else np.empty(0)
    dt = np.diff(time) if len(time) > 1 else np.empty(0)
    vertical_speed = np.divide(dz, dt, out=np.zeros_like(dz), where=dt > 0)
    direction = np.sign(vertical_speed[np.abs(vertical_speed) >= speed_threshold])
    reversals = int(np.count_nonzero(direction[1:] != direction[:-1]))
    vertical_action = action[:, 2] if len(action) else np.empty(0)
    action_min = np.min(action, axis=0) if len(action) else np.full(5, np.nan)
    action_max = np.max(action, axis=0) if len(action) else np.full(5, np.nan)
    vertical_min = float(np.min(vertical_action)) if len(vertical_action) else float("nan")
    vertical_max = float(np.max(vertical_action)) if len(vertical_action) else float("nan")
    return {
        "position_min_m": position_min.tolist(),
        "position_max_m": position_max.tolist(),
        "altitude_min_m": float(position_min[2]),
        "altitude_max_m": float(position_max[2]),
        "total_up_m": float(np.clip(dz, 0.0, None).sum()),
        "total_down_m": float(-np.clip(dz, None, 0.0).sum()),
        "vertical_direction_reversals": reversals,
        "vertical_speed_threshold_m_s": float(speed_threshold),
        "vertical_action_min": vertical_min,
        "vertical_action_max": vertical_max,
        "vertical_action_range": float(vertical_max - vertical_min),
        "action_min": action_min.tolist(),
        "action_max": action_max.tolist(),
    }


def _aggregate(rows: list[dict[str, Any]], mode: str) -> dict[str, Any]:
    selected = [row for row in rows if row["vertical_mode"] == mode]
    names = (
        "altitude_min_m",
        "altitude_max_m",
        "total_up_m",
        "total_down_m",
        "vertical_direction_reversals",
        "vertical_action_min",
        "vertical_action_max",
        "vertical_action_range",
        "collision_count",
        "episode_duration_s",
    )
    return {
        "episodes": len(selected),
        "mean": {name: float(np.mean([row[name] for row in selected])) for name in names},
        "min": {name: float(np.min([row[name] for row in selected])) for name in names},
        "max": {name: float(np.max([row[name] for row in selected])) for name in names},
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 22, 33])
    parser.add_argument("--seconds", type=float, default=60.0)
    parser.add_argument("--control-dt", type=float, default=0.05)
    parser.add_argument("--physics-dt", type=float, default=0.005)
    parser.add_argument("--speed-threshold", type=float, default=0.03)
    parser.add_argument("--layout", choices=("mixed", "warehouse", "slalom"), default="mixed")
    parser.add_argument("--obstacles", type=int, default=24)
    parser.add_argument("--connectome", type=Path, default=DEFAULT_GRAPH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.seeds or args.seconds <= 0 or args.control_dt <= 0 or args.physics_dt <= 0:
        raise SystemExit("seeds must be nonempty and time values positive")
    if not np.isfinite([args.seconds, args.control_dt, args.physics_dt, args.speed_threshold]).all():
        raise SystemExit("time values and speed threshold must be finite")
    if args.speed_threshold < 0 or args.obstacles < 0:
        raise SystemExit("speed threshold and obstacle count must be nonnegative")

    output = args.output.resolve()
    try:
        output.relative_to(ROOT.resolve())
    except ValueError as error:
        raise SystemExit("output must be inside PROJECT_ROOT") from error
    output.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    for seed in args.seeds:
        for mode in ("legacy", "adaptive"):
            brain = MaleCNSBrain(
                path=args.connectome,
                seed=seed,
                plasticity=False,
                vertical_mode=mode,
            )
            result = run_episode(
                brain,
                controller_name=f"malecns-{mode}",
                brain_seed=seed,
                env_seed=seed,
                seconds=args.seconds,
                control_dt=args.control_dt,
                physics_dt=args.physics_dt,
                layout=args.layout,
                obstacle_count=args.obstacles,
                flight_profile="agile",
                learn=False,
                output_dir=output,
            )
            if result.trace_path is None:
                raise RuntimeError("run_episode did not persist its raw trace")
            vertical = _vertical_metrics(result.trace_path, args.speed_threshold)
            row = {
                "seed": int(seed),
                "brain_seed": int(seed),
                "environment_seed": int(seed),
                "vertical_mode": mode,
                "trace_path": str(result.trace_path.relative_to(ROOT)),
                "episode_metrics_path": str(result.metrics_path.relative_to(ROOT)),
                "collision_count": int(result.metrics["collision_count"]),
                "episode_duration_s": float(result.metrics["episode_duration_s"]),
                "termination": result.metrics["termination"],
                **vertical,
            }
            rows.append(row)
            print(
                f"{mode:8s} seed={seed:3d} duration={row['episode_duration_s']:6.2f}s "
                f"z=[{row['altitude_min_m']:.3f},{row['altitude_max_m']:.3f}] "
                f"up/down={row['total_up_m']:.3f}/{row['total_down_m']:.3f}m "
                f"reversals={row['vertical_direction_reversals']:3d} "
                f"vertical=[{row['vertical_action_min']:.3f},{row['vertical_action_max']:.3f}] "
                f"collisions={row['collision_count']}"
            )

    pairs = []
    for seed in args.seeds:
        legacy = next(row for row in rows if row["seed"] == seed and row["vertical_mode"] == "legacy")
        adaptive = next(row for row in rows if row["seed"] == seed and row["vertical_mode"] == "adaptive")
        pairs.append(
            {
                "seed": int(seed),
                "adaptive_minus_legacy": {
                    name: float(adaptive[name] - legacy[name])
                    for name in (
                        "altitude_min_m",
                        "altitude_max_m",
                        "total_up_m",
                        "total_down_m",
                        "vertical_direction_reversals",
                        "vertical_action_range",
                        "collision_count",
                        "episode_duration_s",
                    )
                },
            }
        )

    summary = {
        "schema": "cec-vertical-validation-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "paired_design": True,
        "no_cherry_picking": "All requested seeds and both modes are included.",
        "config": {
            "seeds": [int(seed) for seed in args.seeds],
            "seconds": float(args.seconds),
            "control_dt": float(args.control_dt),
            "physics_dt": float(args.physics_dt),
            "flight_profile": "agile",
            "layout": args.layout,
            "obstacle_count": int(args.obstacles),
            "vertical_speed_threshold_m_s": float(args.speed_threshold),
            "direction_method": "world-frame finite difference of recorded altitude; sub-threshold samples omitted",
            "total_motion_method": "positive and negative world-frame altitude increments over recorded samples",
            "connectome": str(args.connectome),
        },
        "episodes": rows,
        "aggregate": {mode: _aggregate(rows, mode) for mode in ("legacy", "adaptive")},
        "paired_differences": pairs,
    }
    summary_path = output / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"summary: {summary_path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
