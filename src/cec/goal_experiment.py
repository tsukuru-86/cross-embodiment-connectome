"""Reproducible calibration and closed-loop tests, separate from live policy.

The teacher is an explicit sensor-matched engineering comparison. It is never
called by GoalConditionedBrain or the live neural-goal controller.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import psutil
from scipy import linalg

from .goal_brain import GoalConditionedBrain
from .goal_task import GoalSensorAdapter, GOAL_FEATURE_NAMES, WaypointTask, relative_goal
from .interfaces import ActionIntent, NeuralInput
from .navigation import NavigationController
from .physics import DroneEnvironment
from .runner import source_provenance, transition_reward

ROOT = Path(__file__).resolve().parents[2]
ROUTES = [[1, 2, 3, 4, 5], [1, 5, 3, 4]]
CONDITIONS = ["sensor_teacher", "uncalibrated", "calibrated", "goal_removed", "dn_silenced"]


def provenance():
    result = source_provenance()
    result["source_sha256"].update({name: hashlib.sha256((ROOT/"src/cec"/name).read_bytes()).hexdigest()
                                     for name in ("goal_brain.py", "goal_task.py", "goal_experiment.py")})
    return result


def sensor_teacher(values):
    """Supervised teaching signal with only the same 31 measured/cued inputs.

    Proportional goal attraction, velocity damping and local ray repulsion.
    No global geometry/path planner; this intentionally cannot solve every maze.
    """
    x = np.asarray(values, dtype=float)
    goal = x[[25, 27, 29]] - x[[26, 28, 30]]
    close = np.maximum(x[:8] - .60, 0.) / .40
    repulsion = np.array([close[7]-close[0]-.3*(close[1]+close[2]),
                          close[4]-close[3]+.3*(close[2]-close[1]), close[6]-close[5]])
    translation = np.array([.34, .34, .36])*goal - np.array([.28, .28, .30])*x[16:19]
    translation += .30*repulsion
    return ActionIntent.from_array(np.r_[np.clip(translation, -.45, .45), 0., .2])


def _sample_input(rng):
    x = np.zeros(31, dtype=np.float32)
    distances = rng.uniform(.7, 8, 8)
    distances[5:7] = rng.uniform(.6, 4, 2)
    x[:8] = np.exp(-distances/1.5)
    if rng.random() < .2:
        j = rng.integers(8)
        x[j] = np.exp(-rng.uniform(.3, 1.2)/1.5)
        x[8+j] = rng.uniform(0, .6)
    x[16:19] = np.clip(rng.normal(0, .24, 3), -.7, .7)
    x[19:22] = [rng.normal(0, .04), rng.uniform(0, .04), rng.normal(0, .025)]
    x[22] = rng.uniform(0, .35)
    error = rng.uniform(-6, 6, 3)
    if rng.random() < .5:
        error *= .25
    signed = np.tanh(error/2)
    x[25:] = np.ravel(np.stack([np.maximum(signed, 0), np.maximum(-signed, 0)], axis=1))
    return NeuralInput(x, GOAL_FEATURE_NAMES)


def calibrate(checkpoint, *, samples=500, seed=1702, regularization=.1):
    """Fit only DN→action weights on synthetic sensor states (no test routes)."""
    if samples < 20 or regularization <= 0:
        raise ValueError("calibration requires >=20 samples and positive ridge penalty")
    brain = GoalConditionedBrain(seed=seed)
    rng = np.random.default_rng(seed)
    features, targets = [], []
    start = time.perf_counter()
    for _ in range(samples):
        neural_input = _sample_input(rng)
        target = sensor_teacher(neural_input.values).as_array()
        latent = np.arctanh(np.clip(target/brain.action_scales, -.98, .98))
        for step in range(10):
            brain.step(neural_input, .05)
            if step >= 7:
                features.append(brain.last_features.copy())
                targets.append(latent.copy())
    x = np.asarray(features, dtype=np.float64)
    y = np.asarray(targets, dtype=np.float64)
    gram = x.T @ x
    gram.flat[::gram.shape[0]+1] += regularization
    weights = linalg.solve(gram, x.T @ y, assume_a="pos").T
    brain.readout[:] = weights
    predicted = np.tanh(x @ weights.T)*brain.action_scales
    expected = np.tanh(y)*brain.action_scales
    training_rmse = np.sqrt(np.mean((predicted-expected)**2, axis=0))
    # Separate held-out synthetic sensory draws, not in-sample training error.
    brain.reset(seed+10000)
    errors = []
    for _ in range(80):
        neural_input = _sample_input(rng)
        for _ in range(10):
            output = brain.step(neural_input, .05)
        errors.append(output.as_array()-sensor_teacher(neural_input.values).as_array())
    metadata = {"seed": seed, "synthetic_states": samples, "training_rows": len(x),
                "heldout_synthetic_states": 80, "ridge_penalty": regularization,
                "training_action_rmse": training_rmse.tolist(),
                "heldout_action_rmse": np.sqrt(np.mean(np.square(errors), axis=0)).tolist(),
                "wall_seconds": time.perf_counter()-start,
                "created_utc": datetime.now(timezone.utc).isoformat(),
                "source": provenance(),
                "disclosure": "Synthetic sensor teacher; supervised DN-only calibration, no reward learning; no evaluation trajectories used."}
    brain.save_goal(checkpoint, metadata)
    return brain.calibration_metadata


def trial(condition, seed, route, *, checkpoint, obstacles, seconds, output_dir):
    env = DroneEnvironment(seed=seed, flight_profile="agile", obstacles=obstacles)
    # Geometry is used ONLY to define legal task targets. These same coordinates
    # go to all conditions; no policy is given the map or the A* planner.
    waypoints = NavigationController(env).waypoints
    task = WaypointTask(waypoints, list(route))
    adapter = GoalSensorAdapter()
    brain = None if condition == "sensor_teacher" else GoalConditionedBrain(seed=seed)
    if brain is not None and condition != "uncalibrated":
        brain.load_goal(checkpoint)
    if condition == "dn_silenced":
        brain.set_disabled(brain.dn)
    frame = env.observe()
    visited = set()
    visited_xy = {tuple(np.floor(env.position[:2]+.5).astype(int))}
    previous = env.position.copy()
    distance = ascent = descent = 0.
    minimum_ray = float(np.min(frame.distances))
    minimum_horizontal_ray = float(np.min(frame.distances[[0,1,2,3,4,7]]))
    reward_sum = 0.
    previous_collisions = 0
    process = psutil.Process()
    peak_rss = process.memory_info().rss
    selected = np.array([], dtype=int) if brain is None else brain.dn[np.linspace(0,len(brain.dn)-1,64,dtype=int)]
    trace = {k: [] for k in ("timestamp", "position", "action", "goal_features", "target_id", "neural_mean", "dn_mean", "collision_count",
                             "orientation", "sensor_values", "selected_activity", "reward", "battery")}
    start = time.perf_counter()
    cpu_start = time.process_time()
    for _ in range(int(round(seconds/.05))):
        error = relative_goal(env.position, frame.orientation, task.target_position)
        inputs = adapter.encode(frame, .05, error if condition != "goal_removed" else None)
        action = sensor_teacher(inputs.values) if brain is None else brain.step(inputs, .05)
        decision_target = task.status(env.position)["target_id"] or 0
        frame = env.step(action, .05)
        delta = env.position-previous
        distance += float(np.linalg.norm(delta))
        ascent += max(0., float(delta[2])); descent += max(0., -float(delta[2]))
        previous = env.position.copy()
        visited.add(tuple(np.floor(env.position).astype(int)))
        cell = tuple(np.floor(env.position[:2]+.5).astype(int))
        reward = transition_reward(frame,.05,entered_new_cell=cell not in visited_xy,
                                   new_collisions=max(0,int(env.collision_count)-previous_collisions))
        previous_collisions = int(env.collision_count)
        visited_xy.add(cell)
        reward_sum += reward
        minimum_ray = min(minimum_ray,float(np.min(frame.distances)))
        minimum_horizontal_ray = min(minimum_horizontal_ray,float(np.min(frame.distances[[0,1,2,3,4,7]])))
        if len(trace["timestamp"]) % 20 == 0:
            peak_rss = max(peak_rss,process.memory_info().rss)
        task.update(env.position, env.velocity, .05)
        row = [frame.time, env.position.copy(), action.as_array(), inputs.values[25:].copy(), decision_target,
               0. if brain is None else float(brain.rates.mean()),
               0. if brain is None else float(brain.rates[brain.dn].mean()), env.collision_count,
               frame.orientation.copy(),inputs.values.copy(),
               np.empty(0,dtype=np.float32) if brain is None else brain.rates[selected].copy(),
               reward,frame.battery]
        for key, value in zip(trace, row):
            trace[key].append(value)
        if task.status(env.position)["completed"] or env.crashed:
            break
    status = task.status(env.position)
    wall_seconds = time.perf_counter()-start
    cpu_seconds = time.process_time()-cpu_start
    result = {"condition": condition, "seed": seed, "route": list(route), "obstacles": bool(obstacles),
              "waypoints": waypoints, "reached": status["reached"], "completed": status["completed"],
              "duration_s": frame.time, "position_error_m": status["position_error"],
              "collision_count": int(env.collision_count), "crashed": bool(env.crashed),
              "distance_m": distance, "ascent_m": ascent, "descent_m": descent,
              "explored_voxels_1m": len(visited), "battery_consumption": 1-frame.battery,
              "wall_seconds": wall_seconds,"realtime_factor":float(frame.time/wall_seconds),
              "cpu_seconds":cpu_seconds,"cpu_percent":100*cpu_seconds/wall_seconds,
              "sampled_peak_rss_mib":peak_rss/(1024*1024),
              "minimum_ray_distance_m":minimum_ray,"minimum_horizontal_ray_distance_m":minimum_horizontal_ray,
              "explored_area_m2":len(visited_xy),"reward_sum":reward_sum,
              "charging_success":False,"charging_task_evaluated":False,
              "neural_mean": float(np.mean(trace["neural_mean"])),
              "dn_mean": float(np.mean(trace["dn_mean"])),
              "mean_action_magnitude": float(np.mean(np.linalg.norm(trace["action"], axis=1)))}
    name = f'{condition}_seed{seed}_route{"-".join(map(str,route))}_{"clutter" if obstacles else "clear"}.npz'
    np.savez_compressed(output_dir/name, **{k: np.asarray(v) for k,v in trace.items()},
                        decision_time=np.asarray(trace["timestamp"])-.05,
                        selected_neuron_ids=np.empty(0,dtype=np.int64) if brain is None else brain.ids[selected])
    result["trace"] = name
    env.close()
    return result


def _run_job(job):
    condition, seed, route, checkpoint, obstacles, seconds, output_dir = job
    return trial(condition, seed, route, checkpoint=checkpoint, obstacles=obstacles,
                 seconds=seconds, output_dir=output_dir)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT/"experiments/neural-goal")
    parser.add_argument("--checkpoint", type=Path, default=ROOT/"data/processed/goal_readout.npz")
    parser.add_argument("--calibrate", action="store_true")
    parser.add_argument("--calibration-only", action="store_true")
    parser.add_argument("--samples", type=int, default=500)
    parser.add_argument("--seconds", type=float, default=120.)
    parser.add_argument("--seeds", type=int, nargs="+", default=[41,52,63])
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=CONDITIONS)
    parser.add_argument("--layouts", nargs="+", choices=["clear", "clutter"], default=["clear", "clutter"])
    args = parser.parse_args()
    for path in (args.output,args.checkpoint):
        if not path.resolve().is_relative_to(ROOT):
            parser.error("all output/checkpoint paths must remain inside PROJECT_ROOT")
    if not np.isfinite(args.seconds) or args.seconds <= 0:
        parser.error("seconds must be finite and positive")
    if not 1 <= args.jobs <= 4:
        parser.error("jobs must be between 1 and 4")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.calibrate or not args.checkpoint.is_file():
        meta = calibrate(args.checkpoint, samples=args.samples)
        (args.output/"calibration.json").write_text(json.dumps(meta, indent=2)+"\n")
        print(json.dumps({"calibration_rmse":meta["heldout_action_rmse"]}), flush=True)
    if args.calibration_only:
        return
    jobs = [(condition, seed, route, args.checkpoint, layout=="clutter", args.seconds, args.output)
            for layout in args.layouts for seed in args.seeds for route in ROUTES for condition in args.conditions]
    rows = []
    pool = ProcessPoolExecutor(max_workers=args.jobs) if args.jobs > 1 else None
    try:
        results = pool.map(_run_job, jobs) if pool else map(_run_job, jobs)
        for row in results:
            rows.append(row)
            print(f'{"clutter" if row["obstacles"] else "clear"} seed{row["seed"]} {row["route"]} {row["condition"]}: {len(row["reached"])}/{len(row["route"])}, collision={row["collision_count"]}', flush=True)
    finally:
        if pool:
            pool.shutdown()
    summary = {"schema":1,"created_utc":datetime.now(timezone.utc).isoformat(),"source":provenance(),
               "checkpoint_sha256":hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
               "disclosure":"One supervised calibration seed, paired evaluation environments; not independent training replicates or reward learning. All controllers get identical goal/31 sensor channels except explicit ablations. No oracle planner is used by any policy.",
               "config": {"seeds":args.seeds,"horizon_s":args.seconds,"layouts":args.layouts,"conditions":args.conditions,"physics_dt":.005,"control_dt":.05,"flight_profile":"agile","jobs":args.jobs,"reach_radius_m":.42,"dwell_s":.2,"speed_limit_m_s":.7,"calibration_seed":1702,"development_seed":11},
               "trials":rows}
    (args.output/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")


if __name__ == "__main__":
    main()
