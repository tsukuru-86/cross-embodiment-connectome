#!/usr/bin/env python3
"""Controlled moving-object sensory/causal assay, not an avoidance-success claim."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from cec.brain import MaleCNSBrain
from cec.interfaces import ActionIntent, NeuralInput
from cec.physics import DroneEnvironment
from cec.runner import source_provenance
from cec.sensors import DistanceSensorAdapter, FEATURE_NAMES


def sensory_trial(moving: bool, seconds=5.0, dt=.05):
    """Hold the physical body with zero intent so only object motion differs."""
    env = DroneEnvironment(seed=11, obstacles=False, interactive_obstacle=True)
    adapter = DistanceSensorAdapter()
    rows = []
    try:
        if moving:
            env.set_obstacle_target([.9, 0., 1.2])
        for _ in range(round(seconds/dt)):
            frame = env.observe()
            encoded = adapter.encode(frame, dt)
            rows.append((frame.time, encoded.values.copy(), frame.distances.copy(),
                         env.interactive_obstacle_state["position"], env.position.copy()))
            env.step(ActionIntent(), dt)
        return {"time": np.array([r[0] for r in rows]),
                "input": np.array([r[1] for r in rows]),
                "distances": np.array([r[2] for r in rows]),
                "obstacle": np.array([r[3] for r in rows]),
                "position": np.array([r[4] for r in rows])}
    finally:
        env.close()


def neural_response(inputs, seed, *, lesion=False, remove_looming=False, dt=.05):
    brain = MaleCNSBrain(seed=seed)
    if lesion:
        brain.set_disabled(np.flatnonzero(brain.groups == "visual"), True)
    actions, descending = [], []
    for values in inputs:
        values = values.copy()
        if remove_looming:
            values[8:16] = 0
        actions.append(brain.step(NeuralInput(values, FEATURE_NAMES), dt).as_array())
        descending.append(brain.rates[brain.dn].copy())
    return np.array(actions), np.array(descending)


def free_flight(seed, moving, seconds=8., dt=.05):
    env = DroneEnvironment(seed=seed, obstacles=False, interactive_obstacle=True,
                           flight_profile="agile")
    brain = MaleCNSBrain(seed=seed)
    adapter = DistanceSensorAdapter()
    minimum = float("inf")
    total = 0.
    previous = env.position.copy()
    try:
        if moving:
            env.set_obstacle_target([.9, 0., 1.2])
        for _ in range(round(seconds/dt)):
            frame = env.observe()
            action = brain.step(adapter.encode(frame, dt), dt)
            env.step(action, dt)
            obstacle = np.array(env.interactive_obstacle_state["position"])
            # Centre-to-sphere surface, NOT exact hull/rotor clearance.
            minimum = min(minimum, float(np.linalg.norm(env.position-obstacle)-.45))
            total += float(np.linalg.norm(env.position-previous))
            previous = env.position.copy()
            if env.crashed:
                break
        return {"seed": seed, "moving": moving, "time": float(env.data.time),
                "collision_events": int(env.collision_count), "crashed": bool(env.crashed),
                "minimum_centre_to_sphere_surface_m": minimum,
                "distance_travelled_m": total, "final_position": env.position.tolist()}
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("experiments/moving-obstacle"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    stationary, approach = sensory_trial(False), sensory_trial(True)
    probes = []
    for seed in (11, 22, 33):
        rest_action, rest_dn = neural_response(stationary["input"], seed)
        action, dn = neural_response(approach["input"], seed)
        lesion_rest, _ = neural_response(stationary["input"], seed, lesion=True)
        lesion_action, _ = neural_response(approach["input"], seed, lesion=True)
        no_looming, _ = neural_response(approach["input"], seed, remove_looming=True)
        probes.append({"seed": seed,
                       "max_action_delta_norm": float(np.linalg.norm(action-rest_action, axis=1).max()),
                       "max_dn_delta_norm": float(np.linalg.norm(dn-rest_dn, axis=1).max()),
                       "visual_lesion_max_action_delta": float(np.abs(lesion_action-lesion_rest).max()),
                       "looming_ablation_max_action_delta": float(np.abs(action-no_looming).max())})
        np.savez_compressed(args.output/f"causal_seed{seed}.npz",
                            time=approach["time"], action=action, reference_action=rest_action,
                            dn=dn, reference_dn=rest_dn, **{k: v for k, v in approach.items() if k != "time"})
    result = {"provenance": source_provenance(),
              "assay": "Body held by zero intent; real moving MuJoCo sphere/raycast; offline paired neural responses",
              "interpretation": "Activity/output sensitivity does not prove learned or directed avoidance",
              "sphere_radius_m": .45, "target": [.9, 0., 1.2], "speed_limit_m_s": 1.5,
              "front_distance_start_m": float(approach["distances"][0, 0]),
              "front_distance_end_m": float(approach["distances"][-1, 0]),
              "peak_front_looming": float(approach["input"][:, 8].max()),
              "causal_probes": probes,
              "free_flight": [free_flight(seed, moving) for seed in (11, 22, 33) for moving in (False, True)]}
    (args.output/"summary.json").write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
