#!/usr/bin/env python3
"""Run real-physics validation of the privileged navigation baseline."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cec.interfaces import ActionIntent  # noqa: E402
from cec.navigation import NavigationController  # noqa: E402
from cec.physics import DroneEnvironment  # noqa: E402


SEEDS = (11, 22, 33)
ROUTES = (
    [1, 2, 3, 4, 5],
    [1, 5, 3, 4],
    [5, 4, 2, 1],
)


def _route_trial(seed: int, route: list[int], *, interactive_obstacle: bool = False) -> dict:
    env = DroneEnvironment(
        seed=seed,
        flight_profile="agile",
        interactive_obstacle=interactive_obstacle,
    )
    controller = NavigationController(env)
    controller.start(route)
    frame = env.observe()
    start = env.position.copy()
    previous = start.copy()
    distance = 0.0
    cumulative_ascent = 0.0
    cumulative_descent = 0.0
    minimum_z = maximum_z = float(start[2])
    for _ in range(int(120.0 / 0.05)):
        frame = env.step(controller.step(frame, 0.05), 0.05)
        delta = env.position - previous
        distance += float(np.linalg.norm(delta))
        cumulative_ascent += max(0.0, float(delta[2]))
        cumulative_descent += max(0.0, -float(delta[2]))
        previous = env.position.copy()
        minimum_z = min(minimum_z, float(env.position[2]))
        maximum_z = max(maximum_z, float(env.position[2]))
        if controller.status()["completed"] or env.crashed:
            break
    status = controller.status()
    result = {
        "seed": seed,
        "route": route,
        "interactive_obstacle": interactive_obstacle,
        "waypoints": controller.waypoints,
        "completed": status["completed"],
        "reached": status["reached"],
        "duration_s": float(frame.time),
        "distance_m": distance,
        "position_error_m": status["position_error"],
        "altitude_min_m": minimum_z,
        "altitude_max_m": maximum_z,
        "vertical_span_m": maximum_z - minimum_z,
        "cumulative_ascent_m": cumulative_ascent,
        "cumulative_descent_m": cumulative_descent,
        "collision_count": env.collision_count,
        "crashed": bool(env.crashed),
    }
    env.close()
    return result


def _source_provenance() -> dict:
    files = ("src/cec/navigation.py", "src/cec/physics.py", "scripts/validate_navigation.py")
    hashes = {
        relative: hashlib.sha256((ROOT / relative).read_bytes()).hexdigest()
        for relative in files
    }
    try:
        revision = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        revision = None
    return {"git_revision": revision, "sha256": hashes}


def _move_sphere(env, target: np.ndarray, frame):
    env.set_obstacle_target(target)
    for _ in range(300):
        frame = env.step(ActionIntent(), 0.05)
        if np.linalg.norm(np.asarray(env.interactive_obstacle_state["position"]) - target) < 0.03:
            return frame
    raise RuntimeError("sphere preposition timed out")


def _avoidance_trial(label: str, preposition: list[float] | None) -> dict:
    env = DroneEnvironment(
        seed=70,
        obstacles=False,
        flight_profile="agile",
        interactive_obstacle=True,
    )
    frame = env.observe()
    if preposition is not None:
        frame = _move_sphere(env, np.asarray(preposition, dtype=float), frame)
    controller = NavigationController(env)
    controller.hold()
    env.set_obstacle_target([0.0, 0.0, 1.2])
    minimum_clearance = np.inf
    peak_speed = 0.0
    avoidance_seen = False
    start_time = float(frame.time)
    for _ in range(300):
        frame = env.step(controller.step(frame, 0.05), 0.05)
        sphere = np.asarray(env.interactive_obstacle_state["position"], dtype=float)
        minimum_clearance = min(
            minimum_clearance,
            float(np.linalg.norm(env.position - sphere) - env.interactive_obstacle_radius),
        )
        peak_speed = max(peak_speed, float(np.linalg.norm(env.velocity)))
        avoidance_seen |= controller.status()["avoidance_active"]
        if np.linalg.norm(sphere - np.array([0.0, 0.0, 1.2])) < 0.02 and frame.time - start_time > 5.0:
            break
    result = {
        "approach": label,
        "minimum_center_to_sphere_surface_m": minimum_clearance,
        "peak_drone_speed_m_s": peak_speed,
        "avoidance_activated": avoidance_seen,
        "collision_count": env.collision_count,
        "crashed": bool(env.crashed),
        "final_position": env.position.astype(float).tolist(),
    }
    env.close()
    return result


def _unprotected_trial(label: str, preposition: list[float] | None) -> dict:
    env = DroneEnvironment(
        seed=70,
        obstacles=False,
        flight_profile="agile",
        interactive_obstacle=True,
    )
    frame = env.observe()
    if preposition is not None:
        frame = _move_sphere(env, np.asarray(preposition, dtype=float), frame)
    env.set_obstacle_target([0.0, 0.0, 1.2])
    minimum_clearance = np.inf
    start_time = float(frame.time)
    for _ in range(300):
        env.step(ActionIntent(), 0.05)
        sphere = np.asarray(env.interactive_obstacle_state["position"], dtype=float)
        minimum_clearance = min(
            minimum_clearance,
            float(np.linalg.norm(env.position - sphere) - env.interactive_obstacle_radius),
        )
        if np.linalg.norm(sphere - np.array([0.0, 0.0, 1.2])) < 0.02 and env.data.time - start_time > 5.0:
            break
    result = {
        "approach": label,
        "controller": "zero_action_hover_without_navigation_safety",
        "minimum_center_to_sphere_surface_m": minimum_clearance,
        "collision_count": env.collision_count,
        "crashed": bool(env.crashed),
    }
    env.close()
    return result


def validate() -> dict:
    routes = []
    for seed in SEEDS:
        for route in ROUTES:
            trial = _route_trial(seed, route)
            routes.append(trial)
            print(
                f"route seed={seed} route={route} complete={trial['completed']} "
                f"t={trial['duration_s']:.2f}s collisions={trial['collision_count']}",
                flush=True,
            )
    approaches = [
        _avoidance_trial("front", None),
        _avoidance_trial("left", [0.0, 6.0, 1.2]),
        _avoidance_trial("above", [0.0, 0.0, 4.5]),
    ]
    unprotected = [
        _unprotected_trial("front", None),
        _unprotected_trial("left", [0.0, 6.0, 1.2]),
        _unprotected_trial("above", [0.0, 0.0, 4.5]),
    ]
    live_equivalent = _route_trial(11, [1, 2, 3, 4, 5], interactive_obstacle=True)
    return {
        "schema": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_provenance": _source_provenance(),
        "seeds": list(SEEDS),
        "controller": "privileged_oracle_engineering_baseline",
        "disclosure": (
            "Uses true MuJoCo world position, velocity, static obstacle geometry, and moving-sphere pose; "
            "it is not MaleCNS and is not a camera/ray-only autonomy result."
        ),
        "conditions": {
            "flight_profile": "agile",
            "speed_multiplier": 1.0,
            "physics_dt_s": 0.005,
            "control_dt_s": 0.05,
            "moving_obstacle_max_speed_m_s": 1.5,
            "route_timeout_s": 120.0,
            "reach_radius_m": NavigationController.reach_radius,
            "reach_speed_limit_m_s": 0.70,
            "reach_dwell_s": NavigationController.dwell_time,
            "cruise_speed_m_s": NavigationController.cruise_speed,
            "avoidance_clearance_acceptance_m": 0.75,
            "route_matrix": "3 seeds x 3 routes (fully crossed, 9 trials)",
        },
        "routes": routes,
        "live_equivalent_stationary_sphere": live_equivalent,
        "moving_obstacle": approaches,
        "unprotected_references": unprotected,
        "acceptance": {
            "routes_complete_without_collision": all(
                item["completed"] and item["collision_count"] == 0 and not item["crashed"]
                for item in routes
            ),
            "three_approaches_avoided": all(
                item["minimum_center_to_sphere_surface_m"] > 0.75
                and item["collision_count"] == 0
                and not item["crashed"]
                for item in approaches
            ),
            "matched_no_safety_controls_contact": all(
                item["collision_count"] >= 1 for item in unprotected
            ),
            "live_equivalent_route_complete": (
                live_equivalent["completed"]
                and live_equivalent["collision_count"] == 0
                and not live_equivalent["crashed"]
            ),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "experiments/navigation/summary.json",
    )
    args = parser.parse_args()
    output = args.output.resolve()
    try:
        output.relative_to(ROOT.resolve())
    except ValueError as error:
        parser.error(f"--output must remain inside project root: {error}")
    result = validate()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["acceptance"], sort_keys=True))
    print(f"wrote {output}")
    if not all(result["acceptance"].values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
