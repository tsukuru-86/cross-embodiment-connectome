"""Episode execution, rewards, experiment comparison, and measurement.

This module is the integration boundary.  It only passes ``NeuralInput`` to a
brain and ``ActionIntent`` to an embodiment, so neither side learns about the
other's implementation details.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass
import csv
import cProfile
import hashlib
import json
from pathlib import Path
import platform
import pstats
import subprocess
import time
from typing import Any, Iterable

import mujoco
import numpy as np
import psutil

from .interfaces import ActionIntent, Brain, RAY_NAMES, SensorFrame
from .physics import DroneEnvironment
from .sensors import DistanceSensorAdapter


DEFAULT_CONNECTOME = Path("data/processed/malecns_v1.npz")
HORIZONTAL_RAYS = tuple(i for i, name in enumerate(RAY_NAMES) if name not in {"up", "down"})


def source_provenance() -> dict[str, Any]:
    root = Path(__file__).resolve().parents[2]
    result: dict[str, Any] = {"recorded_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    for name, args in (("commit", ["rev-parse", "HEAD"]), ("dirty", ["status", "--porcelain"])):
        try:
            value = subprocess.run(["git", *args], cwd=root, capture_output=True,
                                   text=True, check=True, timeout=3).stdout.strip()
            result[name] = bool(value) if name == "dirty" else value
        except (OSError, subprocess.SubprocessError):
            result[name] = None
    result["source_sha256"] = {
        name: hashlib.sha256((root / "src/cec" / name).read_bytes()).hexdigest()
        for name in ("brain.py", "physics.py", "sensors.py", "runner.py")
    }
    return result


@dataclass(frozen=True)
class RewardTerms:
    """Transparent reward components used for limited online plasticity."""

    stable_rate: float = 0.02
    new_cell: float = 0.10
    close_rate: float = 0.30
    close_distance: float = 0.75
    collision: float = 2.0


@dataclass
class EpisodeResult:
    metrics: dict[str, Any]
    trace_path: Path | None = None
    metrics_path: Path | None = None

    def __getitem__(self, key: str) -> Any:
        return self.metrics[key]


def _json_value(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): _json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(v) for v in value]
    return value


def _brain_statistics(brain: Brain) -> dict[str, float]:
    try:
        raw = brain.statistics()
    except (AttributeError, NotImplementedError):
        return {}
    return {
        str(name): float(value)
        for name, value in raw.items()
        if np.isscalar(value) and np.isfinite(float(value))
    }


def _horizontal_clearance(frame: SensorFrame) -> float:
    values = np.asarray(frame.distances, dtype=float)
    return float(np.min(values[list(HORIZONTAL_RAYS)]))


def _grid_cell(position: np.ndarray) -> tuple[int, int]:
    """Return a 1 m exploration cell with the spawn at a cell centre."""

    return tuple(np.floor(np.asarray(position[:2], dtype=float) + 0.5).astype(int))


def transition_reward(
    frame: SensorFrame,
    dt: float,
    *,
    entered_new_cell: bool,
    new_collisions: int,
    terms: RewardTerms = RewardTerms(),
) -> float:
    """Reward one completed transition using only body-neutral observations."""

    clearance = _horizontal_clearance(frame)
    quaternion = np.asarray(frame.orientation, dtype=float)
    upright = bool(quaternion.shape == (4,) and 1.0 - 2.0 * (quaternion[1] ** 2 + quaternion[2] ** 2) > 0.70)
    reward = terms.stable_rate * dt if upright and not frame.collision else 0.0
    if entered_new_cell:
        reward += terms.new_cell
    if clearance < terms.close_distance:
        closeness = (terms.close_distance - clearance) / terms.close_distance
        reward -= terms.close_rate * float(np.clip(closeness, 0.0, 1.0)) * dt
    reward -= terms.collision * max(0, int(new_collisions))
    return float(reward)


def _unique_stem(directory: Path, stem: str) -> Path:
    candidate = directory / stem
    suffix = 1
    while candidate.with_suffix(".npz").exists() or candidate.with_suffix(".json").exists():
        candidate = directory / f"{stem}_{suffix}"
        suffix += 1
    return candidate


def _save_episode(
    output_dir: Path,
    stem: str,
    metrics: dict[str, Any],
    trace: dict[str, Any],
) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    target = _unique_stem(output_dir, stem)
    trace_path = target.with_suffix(".npz")
    metrics_path = target.with_suffix(".json")
    np.savez_compressed(trace_path, **trace)
    metrics_path.write_text(json.dumps(_json_value(metrics), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return trace_path, metrics_path


def run_episode(
    brain: Brain,
    *,
    controller_name: str = "brain",
    brain_seed: int = 0,
    env_seed: int = 0,
    seconds: float = 60.0,
    control_dt: float = 0.05,
    physics_dt: float = 0.005,
    battery: float = 1.0,
    obstacles: bool = True,
    layout: str = "mixed",
    obstacle_count: int = 24,
    flight_profile: str = "standard",
    learn: bool = False,
    output_dir: str | Path | None = None,
    episode_index: int = 0,
    environment: DroneEnvironment | None = None,
    sensor_adapter: DistanceSensorAdapter | None = None,
    reward_terms: RewardTerms = RewardTerms(),
) -> EpisodeResult:
    """Run and optionally persist one headless episode.

    Brain and environment seeds are separate arguments by design.  Learning is
    invoked after the corresponding transition and reward have been observed.
    """

    timing = np.asarray([seconds, control_dt, physics_dt], dtype=float)
    if not np.all(np.isfinite(timing)) or np.any(timing <= 0):
        raise ValueError("seconds, control_dt, and physics_dt must be finite and positive")
    own_environment = environment is None
    env = environment or DroneEnvironment(
        seed=int(env_seed),
        obstacles=obstacles,
        physics_dt=physics_dt,
        battery=battery,
        layout=layout,
        obstacle_count=obstacle_count,
        flight_profile=flight_profile,
    )
    adapter = sensor_adapter or DistanceSensorAdapter()
    brain.reset(int(brain_seed))
    adapter.reset()

    frame = env.observe()
    start_time = float(frame.time)
    previous_position = np.asarray(env.position, dtype=float).copy()
    visited = {_grid_cell(previous_position)}
    previous_collisions = int(env.collision_count)
    distance_travelled = 0.0
    cumulative_reward = 0.0
    minimum_horizontal_distance = _horizontal_clearance(frame)
    minimum_all_ray_distance = float(np.min(np.asarray(frame.distances, dtype=float)))
    action_magnitudes: list[float] = []
    rss_samples: list[int] = []
    process = psutil.Process()
    wall_start = time.perf_counter()
    cpu_start = time.process_time()

    times: list[float] = []
    positions: list[np.ndarray] = []
    orientations: list[np.ndarray] = []
    velocities: list[np.ndarray] = []
    angular_velocities: list[np.ndarray] = []
    accelerations: list[np.ndarray] = []
    distances: list[np.ndarray] = []
    batteries: list[float] = []
    beacons: list[float] = []
    collisions: list[bool] = []
    actions: list[np.ndarray] = []
    neural_inputs: list[np.ndarray] = []
    rewards: list[float] = []
    cumulative_rewards: list[float] = []
    statistics_rows: list[dict[str, float]] = []
    input_names: tuple[str, ...] = ()

    try:
        while True:
            remaining = seconds - (float(frame.time) - start_time)
            if remaining <= max(1e-9, control_dt * 1e-9):
                break
            dt = min(control_dt, remaining)
            neural_input = adapter.encode(frame, dt)
            input_names = tuple(neural_input.names)
            action = brain.step(neural_input, dt)
            if not isinstance(action, ActionIntent):
                raise TypeError(f"brain.step returned {type(action).__name__}, expected ActionIntent")

            next_frame = env.step(action, dt)
            position = np.asarray(env.position, dtype=float).copy()
            distance_travelled += float(np.linalg.norm(position - previous_position))
            previous_position = position
            cell = _grid_cell(position)
            entered_new_cell = cell not in visited
            visited.add(cell)
            current_collisions = int(env.collision_count)
            new_collisions = max(0, current_collisions - previous_collisions)
            previous_collisions = current_collisions
            reward = transition_reward(
                next_frame,
                dt,
                entered_new_cell=entered_new_cell,
                new_collisions=new_collisions,
                terms=reward_terms,
            )
            if learn:
                brain.learn(reward, dt)
            cumulative_reward += reward
            minimum_horizontal_distance = min(minimum_horizontal_distance, _horizontal_clearance(next_frame))
            minimum_all_ray_distance = min(
                minimum_all_ray_distance,
                float(np.min(np.asarray(next_frame.distances, dtype=float))),
            )
            action_magnitudes.append(float(np.linalg.norm(action.as_array())))
            rss_samples.append(int(process.memory_info().rss))

            times.append(float(next_frame.time - start_time))
            positions.append(position)
            orientations.append(np.asarray(next_frame.orientation, dtype=float).copy())
            velocities.append(np.asarray(next_frame.velocity, dtype=float).copy())
            angular_velocities.append(np.asarray(next_frame.angular_velocity, dtype=float).copy())
            accelerations.append(np.asarray(next_frame.acceleration, dtype=float).copy())
            distances.append(np.asarray(next_frame.distances, dtype=float).copy())
            batteries.append(float(next_frame.battery))
            beacons.append(float(next_frame.beacon_strength))
            collisions.append(bool(next_frame.collision))
            actions.append(action.as_array())
            neural_inputs.append(np.asarray(neural_input.values, dtype=float).copy())
            rewards.append(reward)
            cumulative_rewards.append(cumulative_reward)
            statistics_rows.append(_brain_statistics(brain))
            frame = next_frame
            if env.crashed or float(env.battery) <= 0.0:
                break
    finally:
        wall_seconds = max(time.perf_counter() - wall_start, 1e-12)
        cpu_seconds = max(time.process_time() - cpu_start, 0.0)
        if own_environment:
            env.close()

    statistic_names = tuple(sorted({key for row in statistics_rows for key in row}))
    statistics_array = np.full((len(statistics_rows), len(statistic_names)), np.nan, dtype=float)
    for row_index, row in enumerate(statistics_rows):
        for column, name in enumerate(statistic_names):
            if name in row:
                statistics_array[row_index, column] = row[name]
    final_statistics = _brain_statistics(brain)
    duration = float(frame.time - start_time)
    peak_rss = max(rss_samples, default=process.memory_info().rss)
    mean_rss = float(np.mean(rss_samples)) if rss_samples else float(peak_rss)
    model_xml = str(getattr(env, "model_xml", ""))
    model_xml_sha256 = hashlib.sha256(model_xml.encode("utf-8")).hexdigest() if model_xml else None
    metrics: dict[str, Any] = {
        "controller": str(controller_name),
        "episode_index": int(episode_index),
        "brain_seed": int(brain_seed),
        "environment_seed": int(env_seed),
        "environment_layout": str(getattr(env, "layout", layout)),
        "configured_obstacle_count": int(getattr(env, "obstacle_count", obstacle_count)),
        "actual_obstacle_count": int(len(env.obstacles)),
        "flight_profile": str(getattr(env, "flight_profile", flight_profile)),
        "environment_model_sha256": model_xml_sha256,
        "requested_duration_s": float(seconds),
        "episode_duration_s": duration,
        "termination": "crash" if env.crashed else "battery_empty" if env.battery <= 0 else "time_limit",
        "distance_travelled_m": float(distance_travelled),
        "collision_count": int(env.collision_count),
        "minimum_obstacle_distance_m": float(minimum_all_ray_distance),
        "minimum_all_ray_distance_m": float(minimum_all_ray_distance),
        "minimum_horizontal_obstacle_distance_m": float(minimum_horizontal_distance),
        "explored_area_m2": int(len(visited)),
        "battery_consumption": float(env.battery_consumption),
        "final_battery": float(env.battery),
        "charging_success": int(env.charging_success),
        "mean_action_magnitude": float(np.mean(action_magnitudes)) if action_magnitudes else 0.0,
        "cumulative_reward": float(cumulative_reward),
        "mean_reward": float(np.mean(rewards)) if rewards else 0.0,
        "simulation_speed_rtf": float(duration / wall_seconds),
        "wall_seconds": float(wall_seconds),
        "cpu_seconds": float(cpu_seconds),
        "cpu_usage_percent": float(100.0 * cpu_seconds / wall_seconds),
        "peak_rss_mb": float(peak_rss / (1024.0 * 1024.0)),
        "mean_rss_mb": float(mean_rss / (1024.0 * 1024.0)),
        "steps": int(len(times)),
        "neural_statistics": final_statistics,
        "reproducibility": {
            **source_provenance(),
            "python": platform.python_version(),
            "python_implementation": platform.python_implementation(),
            "platform": platform.platform(),
            "machine": platform.machine(),
            "numpy": np.__version__,
            "mujoco": mujoco.__version__,
            "connectome_graph_sha256": getattr(brain, "graph_hash", None),
            "connectome_path": str(getattr(brain, "path", "")) or None,
            "vertical_readout_mode": getattr(brain, "vertical_mode", None),
            "reward_terms": asdict(reward_terms),
            "control_dt": float(control_dt),
            "physics_dt": float(physics_dt),
            "environment_layout": str(getattr(env, "layout", layout)),
            "configured_obstacle_count": int(getattr(env, "obstacle_count", obstacle_count)),
            "environment_model_sha256": model_xml_sha256,
            "flight_profile": str(getattr(env, "flight_profile", flight_profile)),
        },
    }

    trace = {
        "time": np.asarray(times, dtype=float),
        "position": np.asarray(positions, dtype=float).reshape((-1, 3)),
        "orientation": np.asarray(orientations, dtype=float).reshape((-1, 4)),
        "velocity": np.asarray(velocities, dtype=float).reshape((-1, 3)),
        "angular_velocity": np.asarray(angular_velocities, dtype=float).reshape((-1, 3)),
        "acceleration": np.asarray(accelerations, dtype=float).reshape((-1, 3)),
        "sensor_distances": np.asarray(distances, dtype=float).reshape((-1, len(RAY_NAMES))),
        "battery": np.asarray(batteries, dtype=float),
        "beacon_strength": np.asarray(beacons, dtype=float),
        "collision": np.asarray(collisions, dtype=bool),
        "action": np.asarray(actions, dtype=float).reshape((-1, 5)),
        "neural_input": np.asarray(neural_inputs, dtype=float),
        "neural_input_names": np.asarray(input_names, dtype=str),
        "neural_statistics": statistics_array,
        "neural_statistic_names": np.asarray(statistic_names, dtype=str),
        "reward": np.asarray(rewards, dtype=float),
        "cumulative_reward": np.asarray(cumulative_rewards, dtype=float),
        "controller": np.asarray(str(controller_name)),
        "brain_seed": np.asarray(int(brain_seed)),
        "environment_seed": np.asarray(int(env_seed)),
        "environment_layout": np.asarray(str(getattr(env, "layout", layout))),
        "configured_obstacle_count": np.asarray(int(getattr(env, "obstacle_count", obstacle_count))),
        "flight_profile": np.asarray(str(getattr(env, "flight_profile", flight_profile))),
        "dock_position": np.asarray(env.dock_position, dtype=float),
        "obstacles_json": np.asarray(json.dumps([asdict(item) for item in env.obstacles])),
        "model_xml": np.asarray(model_xml),
    }
    trace_path = metrics_path = None
    if output_dir is not None:
        safe_name = "".join(character if character.isalnum() or character in "-_" else "_" for character in controller_name)
        stem = f"{safe_name}_b{brain_seed}_e{env_seed}_ep{episode_index}"
        trace_path, metrics_path = _save_episode(Path(output_dir), stem, metrics, trace)
    return EpisodeResult(metrics=metrics, trace_path=trace_path, metrics_path=metrics_path)


def make_brain(
    controller: str,
    *,
    seed: int,
    connectome_path: str | Path = DEFAULT_CONNECTOME,
    plasticity: bool | None = None,
) -> Brain:
    """Construct any controller through the common Brain protocol."""

    normalized = controller.lower().replace("_", "-")
    if normalized == "random":
        from .baselines import RandomBrain

        return RandomBrain(seed=int(seed))
    if normalized == "heuristic":
        from .baselines import HeuristicBrain

        return HeuristicBrain(seed=int(seed))
    if normalized in {"malecns", "malecns-fixed", "fixed"}:
        from .brain import MaleCNSBrain

        return MaleCNSBrain(path=str(connectome_path), seed=int(seed), plasticity=False)
    if normalized in {"malecns-plastic", "plastic"}:
        from .brain import MaleCNSBrain

        enabled = True if plasticity is None else bool(plasticity)
        return MaleCNSBrain(path=str(connectome_path), seed=int(seed), plasticity=enabled)
    raise ValueError(f"unknown controller: {controller}")


@contextmanager
def _plasticity_mode(brain: Brain, enabled: bool):
    candidates = ("plasticity", "plasticity_enabled", "learning_enabled")
    name = next((candidate for candidate in candidates if hasattr(brain, candidate)), None)
    if name is None:
        yield
        return
    previous = getattr(brain, name)
    setattr(brain, name, bool(enabled))
    try:
        yield
    finally:
        setattr(brain, name, previous)


def _write_episode_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    scalar_rows = []
    for row in rows:
        scalar_rows.append({key: value for key, value in row.items() if not isinstance(value, (dict, list, tuple))})
    fieldnames = sorted({key for row in scalar_rows for key in row})
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(scalar_rows)


def _aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault(str(row["controller"]), []).append(row)
    summary: dict[str, Any] = {}
    ignored = {"brain_seed", "environment_seed", "episode_index", "steps"}
    for controller, items in groups.items():
        aggregate: dict[str, Any] = {"episodes": len(items)}
        numeric_names = sorted(
            {
                name
                for item in items
                for name, value in item.items()
                if name not in ignored and isinstance(value, (int, float)) and not isinstance(value, bool)
            }
        )
        for name in numeric_names:
            values = np.asarray([float(item[name]) for item in items if name in item], dtype=float)
            if values.size:
                aggregate[name] = {"mean": float(np.mean(values)), "std": float(np.std(values))}
        summary[controller] = aggregate
    return summary


def _heldout_seed(seed: int, episode: int) -> int:
    return 1_000_003 + int(seed) * 101 + int(episode)


def _training_seed(seed: int, episode: int) -> int:
    return 200_003 + int(seed) * 101 + int(episode)


def run_comparison(
    *,
    seeds: Iterable[int] = (11, 22, 33),
    train_episodes: int = 3,
    eval_episodes: int = 3,
    seconds: float = 60.0,
    control_dt: float = 0.05,
    physics_dt: float = 0.005,
    layout: str = "mixed",
    obstacle_count: int = 24,
    flight_profile: str = "standard",
    connectome_path: str | Path = DEFAULT_CONNECTOME,
    output_dir: str | Path = "experiments/comparison",
    plot: bool = True,
) -> dict[str, Any]:
    """Run paired baselines plus frozen pre/post plasticity evaluation."""

    seed_values = tuple(int(seed) for seed in seeds)
    if not seed_values:
        raise ValueError("at least one seed is required")
    timing = np.asarray([seconds, control_dt, physics_dt], dtype=float)
    if not np.all(np.isfinite(timing)) or np.any(timing <= 0):
        raise ValueError("seconds and timesteps must be finite and positive")
    if train_episodes < 0 or eval_episodes <= 0:
        raise ValueError("train_episodes must be nonnegative and eval_episodes positive")
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    evaluation_rows: list[dict[str, Any]] = []
    training_rows: list[dict[str, Any]] = []
    checkpoints: list[str] = []

    for seed_value in seed_values:
        random_brain = make_brain("random", seed=seed_value, connectome_path=connectome_path)
        heuristic_brain = make_brain("heuristic", seed=seed_value, connectome_path=connectome_path)
        fixed_brain = make_brain("malecns-fixed", seed=seed_value, connectome_path=connectome_path)
        plastic_brain = make_brain("malecns-plastic", seed=seed_value, connectome_path=connectome_path)

        for episode in range(eval_episodes):
            env_seed = _heldout_seed(seed_value, episode)
            for label, brain in (
                ("random", random_brain),
                ("heuristic", heuristic_brain),
                ("malecns-fixed", fixed_brain),
            ):
                result = run_episode(
                    brain,
                    controller_name=label,
                    brain_seed=seed_value,
                    env_seed=env_seed,
                    seconds=seconds,
                    control_dt=control_dt,
                    physics_dt=physics_dt,
                    layout=layout,
                    obstacle_count=obstacle_count,
                    flight_profile=flight_profile,
                    learn=False,
                    output_dir=destination / "traces",
                    episode_index=episode,
                )
                evaluation_rows.append(result.metrics)
            with _plasticity_mode(plastic_brain, False):
                result = run_episode(
                    plastic_brain,
                    controller_name="malecns-plastic-pre",
                    brain_seed=seed_value,
                    env_seed=env_seed,
                    seconds=seconds,
                    control_dt=control_dt,
                    physics_dt=physics_dt,
                    layout=layout,
                    obstacle_count=obstacle_count,
                    flight_profile=flight_profile,
                    learn=False,
                    output_dir=destination / "traces",
                    episode_index=episode,
                )
            evaluation_rows.append(result.metrics)

        for episode in range(train_episodes):
            env_seed = _training_seed(seed_value, episode)
            with _plasticity_mode(plastic_brain, True):
                result = run_episode(
                    plastic_brain,
                    controller_name="malecns-plastic-train",
                    brain_seed=seed_value + episode,
                    env_seed=env_seed,
                    seconds=seconds,
                    control_dt=control_dt,
                    physics_dt=physics_dt,
                    layout=layout,
                    obstacle_count=obstacle_count,
                    flight_profile=flight_profile,
                    learn=True,
                    output_dir=destination / "training_traces",
                    episode_index=episode,
                )
            training_rows.append(result.metrics)
            checkpoint = destination / f"plastic_seed{seed_value}_episode{episode + 1}.npz"
            plastic_brain.save(checkpoint)
            checkpoints.append(str(checkpoint))

        for episode in range(eval_episodes):
            env_seed = _heldout_seed(seed_value, episode)
            with _plasticity_mode(plastic_brain, False):
                result = run_episode(
                    plastic_brain,
                    controller_name="malecns-plastic",
                    brain_seed=seed_value,
                    env_seed=env_seed,
                    seconds=seconds,
                    control_dt=control_dt,
                    physics_dt=physics_dt,
                    layout=layout,
                    obstacle_count=obstacle_count,
                    flight_profile=flight_profile,
                    learn=False,
                    output_dir=destination / "traces",
                    episode_index=episode,
                )
            evaluation_rows.append(result.metrics)

    reproducibility = next(
        (
            row["reproducibility"]
            for row in evaluation_rows
            if row["reproducibility"].get("connectome_graph_sha256")
        ),
        evaluation_rows[0]["reproducibility"],
    )
    summary = {
        "settings": {
            "seeds": list(seed_values),
            "train_episodes": int(train_episodes),
            "eval_episodes": int(eval_episodes),
            "seconds": float(seconds),
            "control_dt": float(control_dt),
            "physics_dt": float(physics_dt),
            "environment_layout": str(layout),
            "obstacle_count": int(obstacle_count),
            "flight_profile": str(flight_profile),
            "connectome_path": str(connectome_path),
            "heldout_environment_seeds": sorted({int(row["environment_seed"]) for row in evaluation_rows}),
            "heldout_model_sha256s": sorted(
                {str(row["environment_model_sha256"]) for row in evaluation_rows}
            ),
            "reward_terms": asdict(RewardTerms()),
            "runtime": reproducibility,
        },
        "controllers": _aggregate(evaluation_rows),
        "training_curve": training_rows,
        "checkpoints": checkpoints,
    }
    (destination / "summary.json").write_text(
        json.dumps(_json_value(summary), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    _write_episode_csv(destination / "episodes.csv", evaluation_rows)
    _write_episode_csv(destination / "learning_curve.csv", training_rows)
    if plot:
        from .visualization import plot_comparison

        plot_comparison(evaluation_rows, training_rows, destination / "comparison.png")
    return summary


def run_benchmark(
    brain: Brain,
    *,
    output_dir: str | Path = "experiments/benchmark",
    profile: bool = False,
    **episode_kwargs: Any,
) -> EpisodeResult:
    """Run one measured episode and optionally emit a cProfile report."""

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    episode_kwargs.setdefault("output_dir", destination / "traces")
    if profile:
        profiler = cProfile.Profile()
        profiler.enable()
        result = run_episode(brain, **episode_kwargs)
        profiler.disable()
        profiler.dump_stats(destination / "profile.pstats")
        with (destination / "profile.txt").open("w", encoding="utf-8") as stream:
            pstats.Stats(profiler, stream=stream).strip_dirs().sort_stats("cumulative").print_stats(40)
    else:
        result = run_episode(brain, **episode_kwargs)
    (destination / "benchmark.json").write_text(
        json.dumps(_json_value(result.metrics), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return result


__all__ = [
    "DEFAULT_CONNECTOME",
    "EpisodeResult",
    "RewardTerms",
    "make_brain",
    "run_benchmark",
    "run_comparison",
    "run_episode",
    "transition_reward",
]
