"""Isolated MaleCNS simulation worker and localhost Brain Viewer server."""

from __future__ import annotations

import argparse
import asyncio
from contextlib import suppress
from dataclasses import asdict, dataclass, replace
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import queue
import signal
import subprocess
import time
from typing import Any, Mapping
import uuid

from aiohttp import WSMsgType, web
import numpy as np

from .brain import MaleCNSBrain
from .goal_task import GOAL_FEATURE_NAMES, GoalSensorAdapter, WaypointTask, relative_goal
from .navigation import NavigationController
from .physics import DroneEnvironment
from .runner import transition_reward
from .sensors import DistanceSensorAdapter, FEATURE_NAMES
from .telemetry import (
    MAX_CONNECTION_EDGES,
    RecordingWriter,
    TelemetryFrame,
    apply_command,
    list_recordings,
    make_recording_id,
    put_latest,
    read_recording_frame,
    validate_command,
)


ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class SimulationConfig:
    seed: int = 11
    seconds: float = 600.0
    control_dt: float = 0.05
    physics_dt: float = 0.005
    telemetry_hz: float = 10.0
    realtime_factor: float = 1.0
    layout: str = "mixed"
    obstacle_count: int = 24
    flight_profile: str = "agile"
    battery: float = 1.0
    connectome: str = "data/processed/malecns_v1.npz"
    plasticity: bool = False
    full_activity: bool = False
    interactive_obstacle: bool = True
    driver: str = "malecns"
    route: tuple[int, ...] = (1, 2, 3, 4, 5)
    goal_checkpoint: str = "data/processed/goal_readout.npz"
    recordings_dir: str = "recordings"
    repeat: int = 1
    episode_index: int = 0

    def validate(self) -> None:
        positive = np.asarray(
            [self.seconds, self.control_dt, self.physics_dt, self.telemetry_hz, self.realtime_factor],
            dtype=float,
        )
        if not np.all(np.isfinite(positive)) or np.any(positive <= 0):
            raise ValueError("simulation timing values must be finite and positive")
        if self.layout not in {"mixed", "warehouse", "slalom"}:
            raise ValueError("invalid layout")
        if self.flight_profile not in {"standard", "agile"}:
            raise ValueError("invalid flight profile")
        if self.obstacle_count < 0:
            raise ValueError("obstacle_count must be non-negative")
        if isinstance(self.repeat, bool) or self.repeat < 1:
            raise ValueError("repeat must be a positive integer")
        if not np.isfinite(self.battery) or not 0 <= self.battery <= 1:
            raise ValueError("battery must be in [0, 1]")
        if not isinstance(self.interactive_obstacle, bool):
            raise ValueError("interactive_obstacle must be boolean")
        if self.driver not in {"malecns", "neural_goal", "waypoint", "hold"}:
            raise ValueError("driver must be malecns, neural_goal, waypoint, or hold")
        if not isinstance(self.route, (tuple, list)) or not 1 <= len(self.route) <= 20:
            raise ValueError("route must contain 1 to 20 waypoint IDs")
        if any(isinstance(item, bool) or not isinstance(item, int) or not 1 <= item <= 5 for item in self.route):
            raise ValueError("route waypoint IDs must be integers in [1, 5]")


def _commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
            timeout=2,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _source_state() -> dict[str, Any]:
    try:
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain"],
                cwd=ROOT,
                check=True,
                capture_output=True,
                text=True,
                timeout=3,
            ).stdout.strip()
        )
    except (OSError, subprocess.SubprocessError):
        dirty = None
    files = (
        "src/cec/brain.py",
        "src/cec/physics.py",
        "src/cec/sensors.py",
        "src/cec/runner.py",
        "src/cec/telemetry.py",
        "src/cec/dashboard.py",
        "src/cec/goal_brain.py",
        "src/cec/goal_task.py",
    )
    return {
        "commit": _commit(),
        "dirty": dirty,
        "sha256": {name: _sha256(ROOT / name) for name in files},
    }


def _goal_checkpoint_metadata(path_value: str | Path) -> dict[str, Any]:
    path = Path(path_value)
    if not path.is_absolute():
        path = ROOT / path
    result: dict[str, Any] = {
        "path": str(path_value),
        "exists": path.is_file(),
        "sha256": _sha256(path),
        "training": "offline supervised DN-readout calibration; not reward learning",
    }
    if not path.is_file():
        return result
    metadata: dict[str, Any] = {}
    try:
        with np.load(path, allow_pickle=False) as source:
            for name in source.files:
                value = np.asarray(source[name])
                if value.ndim == 0:
                    item = value.item()
                    if name == "metadata" and isinstance(item, str):
                        try:
                            item = json.loads(item)
                        except json.JSONDecodeError:
                            pass
                    metadata[name] = item
                elif value.size <= 32 and value.dtype.kind in "biufUS":
                    metadata[name] = value.tolist()
    except (OSError, ValueError):
        metadata = {"error": "checkpoint metadata unreadable"}
    result["metadata"] = metadata
    return result


def _recording_directory(config: SimulationConfig) -> Path:
    root = Path(config.recordings_dir)
    if not root.is_absolute():
        root = ROOT / root
    for _ in range(20):
        candidate = root / make_recording_id(config.seed)
        if not candidate.exists():
            return candidate
    raise RuntimeError("could not allocate recording id")


def _selected_activity(brain: MaleCNSBrain) -> np.ndarray:
    selected = [np.asarray(brain.dn, dtype=np.int32)]
    for population in ("navigation", "visual", "intermediate"):
        indices = np.flatnonzero(np.asarray(brain.groups) == population)
        if len(indices) > 128:
            at = np.linspace(0, len(indices) - 1, 128, dtype=int)
            indices = indices[at]
        selected.append(indices.astype(np.int32))
    return np.unique(np.concatenate(selected))


def _queue_event(event_queue, value: Mapping[str, Any]) -> None:
    try:
        event_queue.put_nowait(dict(value))
    except queue.Full:
        # Acks are bounded like every other viewer channel. Audit events remain
        # durable in the recording even if the server has disappeared.
        pass


def _interactive_state(environment: DroneEnvironment) -> dict[str, Any]:
    state = environment.interactive_obstacle_state
    return {
        "enabled": bool(state["enabled"]),
        "position": np.asarray(state["position"], dtype=float).tolist(),
        "target": np.asarray(state["target"], dtype=float).tolist(),
        "radius": float(state["radius"]),
    }


def _waypoints(controller: NavigationController) -> list[dict[str, Any]]:
    return [
        {"id": int(item["id"]), "position": np.asarray(item["position"], dtype=float).tolist()}
        for item in controller.waypoints
    ]


def _navigation_state(
    controller: NavigationController,
    driver: str,
    environment: DroneEnvironment,
) -> tuple[dict[str, Any], np.ndarray]:
    if driver == "malecns":
        return (
            {
                "mode": "malecns",
                "route": [],
                "route_index": 0,
                "target_id": None,
                "completed": False,
                "avoidance_active": False,
                "reached": [],
                "position_error": 0.0,
            },
            np.zeros(3, dtype=float),
        )
    raw = controller.status()
    status = {
        "mode": str(raw["mode"]),
        "route": [int(value) for value in raw["route"]],
        "route_index": int(raw["route_index"]),
        "target_id": None if raw["target_id"] is None else int(raw["target_id"]),
        "completed": bool(raw["completed"]),
        "avoidance_active": bool(raw["avoidance_active"]),
        "reached": (
            [int(value) for value in raw["reached"]]
            if isinstance(raw["reached"], (list, tuple))
            else bool(raw["reached"])
        ),
        "position_error": np.asarray(raw["position_error"], dtype=float).tolist(),
    }
    if "target_position" in raw:
        target_position = np.asarray(raw["target_position"], dtype=float)
        if target_position.shape != (3,) or not np.all(np.isfinite(target_position)):
            raise ValueError("navigation target_position must be a finite 3-vector")
    elif status["target_id"] is not None:
        positions = {item["id"]: np.asarray(item["position"], dtype=float) for item in _waypoints(controller)}
        target_position = positions[status["target_id"]].copy()
    else:
        # Backward-compatible fallback until a controller exposes its exact
        # hold coordinate. Current NavigationController includes it explicitly.
        target_position = np.asarray(environment.position, dtype=float).copy()
    return status, target_position


def _goal_task_state(task: WaypointTask, environment: DroneEnvironment) -> tuple[dict[str, Any], np.ndarray]:
    raw = task.status(environment.position)
    status = {
        "mode": "neural_goal",
        "route": [int(value) for value in raw["route"]],
        "route_index": int(raw["route_index"]),
        "target_id": None if raw["target_id"] is None else int(raw["target_id"]),
        "completed": bool(raw["completed"]),
        "avoidance_active": False,
        "reached": [int(value) for value in raw["reached"]],
        "position_error": float(raw["position_error"]),
    }
    target = np.asarray(raw["target_position"], dtype=float)
    if target.shape != (3,) or not np.all(np.isfinite(target)):
        raise ValueError("goal task target_position must be a finite 3-vector")
    return status, target


def _load_goal_brain(config: SimulationConfig):
    from .goal_brain import GoalConditionedBrain

    checkpoint = Path(config.goal_checkpoint)
    if not checkpoint.is_absolute():
        checkpoint = ROOT / checkpoint
    if not checkpoint.is_file():
        raise FileNotFoundError(
            f"Goal checkpoint missing: {config.goal_checkpoint}. Run the offline goal calibration first."
        )
    goal_brain = GoalConditionedBrain(path=config.connectome, seed=config.seed)
    goal_brain.load_goal(checkpoint)
    goal_brain.reset(config.seed)
    adapter = GoalSensorAdapter()
    adapter.reset()
    return goal_brain, adapter


def _single_episode_worker(
    config: SimulationConfig,
    telemetry_queue,
    status_queue,
    command_queue,
    event_queue,
    stop_event,
) -> None:
    """Own all mutable simulation state; never block on viewer I/O."""

    config.validate()
    for producer_queue in (telemetry_queue, status_queue, event_queue):
        with suppress(AttributeError):
            producer_queue.cancel_join_thread()
    env = None
    writer = None
    dropped = 0
    sequence = 0
    try:
        brain = MaleCNSBrain(
            path=config.connectome,
            seed=config.seed,
            plasticity=config.plasticity,
        )
        env = DroneEnvironment(
            seed=config.seed,
            physics_dt=config.physics_dt,
            battery=config.battery,
            layout=config.layout,
            obstacle_count=config.obstacle_count,
            flight_profile=config.flight_profile,
            interactive_obstacle=config.interactive_obstacle,
        )
        adapter = DistanceSensorAdapter()
        adapter.reset()
        brain.reset(config.seed)
        navigation = NavigationController(env)
        goal_brain = None
        goal_adapter = None
        goal_task = None
        driver = config.driver
        if driver == "waypoint":
            navigation.start(list(config.route))
        else:
            navigation.hold()
        if driver == "neural_goal":
            goal_brain, goal_adapter = _load_goal_brain(config)
            goal_task = WaypointTask(navigation.waypoints, list(config.route))
        recording_directory = _recording_directory(config)
        goal_checkpoint = _goal_checkpoint_metadata(config.goal_checkpoint)
        if goal_brain is not None:
            goal_checkpoint["calibration_metadata"] = dict(goal_brain.calibration_metadata)
        hello = {
            "type": "hello",
            "telemetry_version": 4,
            "n": int(len(brain.ids)),
            "dt": float(config.control_dt),
            "telemetry_hz": float(config.telemetry_hz),
            "scene": {
                "layout": env.layout,
                "obstacle_count": len(env.obstacles),
                "obstacles": [asdict(obstacle) for obstacle in env.obstacles],
                "dock_position": env.dock_position.tolist(),
                "flight_profile": env.flight_profile,
                "model_xml": env.model_xml,
                "interactive_obstacle": _interactive_state(env),
                "waypoints": _waypoints(navigation),
            },
            "recording": recording_directory.name,
            "seed": int(config.seed),
            "episode_index": int(config.episode_index),
            "episode_count": int(config.repeat),
            "config": asdict(config),
            "vertical_readout_mode": brain.vertical_mode,
            "commit": _commit(),
            "source": _source_state(),
            "graph_sha256": brain.graph_hash,
            "active_ids": np.asarray(brain.ids, dtype=np.int64).tolist(),
            "feature_names": list(FEATURE_NAMES),
            "goal_feature_names": list(GOAL_FEATURE_NAMES[len(FEATURE_NAMES):]),
            "goal_checkpoint": goal_checkpoint,
            "metadata_sha256": _sha256(ROOT / "assets/brain/metadata.json"),
            "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        writer = RecordingWriter(
            recording_directory,
            hello,
            len(brain.ids),
            selected_indices=_selected_activity(brain),
            full_activity=config.full_activity,
        )
        _queue_event(event_queue, {"kind": "hello", "hello": hello})
        current = env.observe()
        initial_time = float(current.time)
        wall_start = time.perf_counter()
        visited = {tuple(np.floor(env.position[:2] + 0.5).astype(int))}
        previous_collisions = int(env.collision_count)
        telemetry_period = 1.0 / config.telemetry_hz
        next_telemetry = telemetry_period

        while not stop_event.is_set():
            elapsed = float(current.time) - initial_time
            remaining = config.seconds - elapsed
            if remaining <= max(1e-9, config.control_dt * 1e-9):
                break
            target_wall = wall_start + elapsed / config.realtime_factor
            delay = target_wall - time.perf_counter()
            if delay > 0 and stop_event.wait(delay):
                break

            for _ in range(16):
                try:
                    envelope = command_queue.get_nowait()
                except queue.Empty:
                    break
                try:
                    command = validate_command(envelope.get("command"), len(brain.ids))
                    if command["type"] == "navigation":
                        requested = command["mode"]
                        loaded_checkpoint_sha = None
                        loaded_calibration_method = None
                        if requested == "waypoint":
                            env.adapter.reset(float(env.position[2]))
                            navigation.start(command["route"])
                            driver = "waypoint"
                        elif requested == "neural_goal":
                            # Build and validate all goal-mode state before
                            # changing driver, so a missing/bad checkpoint
                            # leaves the previous controller untouched.
                            candidate_brain, candidate_adapter = _load_goal_brain(config)
                            candidate_task = WaypointTask(navigation.waypoints, command["route"])
                            loaded_checkpoint_sha = candidate_brain.calibration_metadata.get(
                                "checkpoint_sha256"
                            )
                            loaded_calibration_method = candidate_brain.calibration_metadata.get(
                                "method"
                            )
                            env.adapter.reset(float(env.position[2]))
                            goal_brain = candidate_brain
                            goal_adapter = candidate_adapter
                            goal_task = candidate_task
                            driver = "neural_goal"
                        elif requested == "hold":
                            env.adapter.reset(float(env.position[2]))
                            navigation.hold()
                            driver = "hold"
                        else:
                            driver = "malecns"
                            brain.reset(config.seed)
                            adapter.reset()
                            env.adapter.reset(float(env.position[2]))
                        applied = dict(command)
                        if loaded_checkpoint_sha is not None:
                            applied["goal_checkpoint_sha256"] = str(loaded_checkpoint_sha)
                        if loaded_calibration_method is not None:
                            applied["goal_calibration_method"] = str(loaded_calibration_method)
                    else:
                        if driver != "malecns" and command["type"] == "silence":
                            if driver != "neural_goal":
                                raise ValueError("neural silence is unavailable while a baseline driver is active")
                        active_brain = goal_brain if driver == "neural_goal" else brain
                        applied = apply_command(active_brain, env, command)
                    writer.audit(float(current.time), applied)
                    message = {
                        "type": "ack",
                        "id": envelope.get("id"),
                        "command": applied,
                        "timestamp": float(current.time),
                    }
                except Exception as error:
                    message = {"type": "error", "id": envelope.get("id"), "error": str(error)}
                _queue_event(
                    event_queue,
                    {"kind": "reply", "client_id": envelope.get("client_id"), "message": message},
                )

            dt = min(config.control_dt, remaining)
            decision_time = float(current.time)
            goal_values = np.zeros(6, dtype=np.float32)
            if driver == "malecns":
                neural_input = adapter.encode(current, dt)
                neural_values = np.asarray(neural_input.values, dtype=np.float32)
                action = brain.step(neural_input, dt)
            elif driver == "neural_goal":
                if goal_brain is None or goal_adapter is None or goal_task is None:
                    raise RuntimeError("neural_goal driver state is unavailable")
                goal_error = relative_goal(env.position, current.orientation, goal_task.target_position)
                neural_input = goal_adapter.encode(current, dt, goal_error)
                neural_values = np.asarray(neural_input.values[:25], dtype=np.float32)
                goal_values = np.asarray(neural_input.values[25:], dtype=np.float32)
                action = goal_brain.step(neural_input, dt)
            else:
                neural_input = adapter.encode(current, dt)
                neural_values = np.asarray(neural_input.values, dtype=np.float32)
                action = navigation.step(current, dt)
            outcome = env.step(action, dt)
            if driver == "neural_goal":
                goal_task.update(env.position, env.velocity, dt)
            cell = tuple(np.floor(env.position[:2] + 0.5).astype(int))
            entered_new_cell = cell not in visited
            visited.add(cell)
            new_collisions = max(0, int(env.collision_count) - previous_collisions)
            previous_collisions = int(env.collision_count)
            reward = transition_reward(
                outcome,
                dt,
                entered_new_cell=entered_new_cell,
                new_collisions=new_collisions,
            )
            if driver == "malecns":
                brain.learn(reward, dt)
            elapsed = float(outcome.time) - initial_time

            selected = writer.selected_indices
            if driver == "neural_goal":
                navigation_status, navigation_target = _goal_task_state(goal_task, env)
            else:
                navigation_status, navigation_target = _navigation_state(navigation, driver, env)
            driver_code = {"malecns": 0, "waypoint": 1, "hold": 2, "neural_goal": 3}[driver]
            active_brain = goal_brain if driver == "neural_goal" else brain
            reported_rates = (
                np.asarray(active_brain.rates, dtype=np.float32).copy()
                if driver in {"malecns", "neural_goal"}
                else np.zeros(len(brain.ids), dtype=np.float32)
            )
            active_statistics = active_brain.statistics() if driver in {"malecns", "neural_goal"} else {}
            writer.record_step(
                {
                    "decision_time": decision_time,
                    "outcome_time": float(outcome.time),
                    "position": env.position,
                    "orientation": outcome.orientation,
                    "action": action.as_array(),
                    "reward": reward,
                    "neural_input": neural_values,
                    "goal_features": goal_values,
                    "activity": reported_rates[selected],
                    "active_brain_neural_mean": float(active_statistics.get("neural_mean", 0.0)),
                    "active_brain_neural_std": float(active_statistics.get("neural_std", 0.0)),
                    "active_brain_neural_max": float(active_statistics.get("neural_max", 0.0)),
                    "active_brain_dn_mean": float(active_statistics.get("dn_mean", 0.0)),
                    "distances": outcome.distances,
                    "angular_velocity": outcome.angular_velocity,
                    "acceleration": outcome.acceleration,
                    "body_velocity": outcome.velocity,
                    "battery": outcome.battery,
                    "beacon_strength": outcome.beacon_strength,
                    "collision": outcome.collision,
                    "interactive_obstacle_position": _interactive_state(env)["position"],
                    "interactive_obstacle_target": _interactive_state(env)["target"],
                    "raw_ray_distances": outcome.distances,
                    "driver": driver_code,
                    "navigation_target_id": 0 if navigation_status["target_id"] is None else navigation_status["target_id"],
                    "navigation_target_position": navigation_target,
                    "navigation_route_index": navigation_status["route_index"],
                    "navigation_avoidance_active": navigation_status["avoidance_active"],
                }
            )

            if elapsed + 1e-9 >= next_telemetry:
                disabled = np.asarray(active_brain.disabled_neuron_mask, dtype=bool)
                interactive = _interactive_state(env)
                packet = TelemetryFrame(
                    sequence=sequence,
                    timestamp=float(outcome.time),
                    position=env.position,
                    orientation=outcome.orientation,
                    action=action.as_array(),
                    battery=outcome.battery,
                    reward=reward,
                    collisions=env.collision_count,
                    speed_multiplier=env.adapter.speed_multiplier,
                    velocity=env.velocity,
                    neural_mean=float(np.mean(reported_rates)),
                    rates=reported_rates,
                    disabled=disabled,
                    sensors=neural_values,
                    version=4,
                    obstacle_position=interactive["position"],
                    ray_distances=outcome.distances,
                    interactive_enabled=interactive["enabled"],
                    driver=driver_code,
                    target_id=0 if navigation_status["target_id"] is None else navigation_status["target_id"],
                    route_index=navigation_status["route_index"],
                    route_length=len(navigation_status["route"]),
                    navigation_completed=navigation_status["completed"],
                    avoidance_active=navigation_status["avoidance_active"],
                    target_position=navigation_target,
                    goal_features=goal_values,
                ).pack()
                dropped += put_latest(telemetry_queue, packet)
                writer.append(packet)
                status = {
                    "simulation_time": elapsed,
                    "sequence": sequence,
                    "alive": True,
                    "dropped": dropped,
                    "recording": recording_directory.name,
                    "episode_index": int(config.episode_index),
                    "battery": float(outcome.battery),
                    "collisions": int(env.collision_count),
                    "driver": driver,
                    "navigation": {**navigation_status, "timestamp": float(outcome.time)},
                }
                put_latest(status_queue, status)
                sequence += 1
                while next_telemetry <= elapsed + 1e-9:
                    next_telemetry += telemetry_period
            current = outcome
            if env.crashed or env.battery <= 0.0:
                break
    except BaseException as error:
        _queue_event(event_queue, {"kind": "worker_error", "error": repr(error)})
        put_latest(
            status_queue,
            {"simulation_time": 0.0, "sequence": sequence, "alive": False, "error": repr(error), "dropped": dropped},
        )
        raise
    finally:
        if writer is not None:
            if env is not None:
                writer.set_final_model_xml(env.model_xml)
            writer.close()
        if env is not None:
            final_time = float(env.data.time)
            env.close()
        else:
            final_time = 0.0
        put_latest(
            status_queue,
            {
                "simulation_time": final_time,
                "sequence": sequence,
                "alive": bool(
                    config.episode_index + 1 < config.repeat and not stop_event.is_set()
                ),
                "dropped": dropped,
                "episode_index": int(config.episode_index),
                "state": (
                    "resetting"
                    if config.episode_index + 1 < config.repeat and not stop_event.is_set()
                    else "finished"
                ),
            },
        )


def simulation_worker(
    config: SimulationConfig,
    telemetry_queue,
    status_queue,
    command_queue,
    event_queue,
    stop_event,
) -> None:
    """Run one or more independently labelled/reset research episodes."""

    config.validate()
    if mp.current_process().name != "MainProcess":
        # An explicit operator stop of this worker flushes its recording.
        # Closing a browser/server never sends either signal to the worker.
        signal.signal(signal.SIGTERM, lambda *_: stop_event.set())
        signal.signal(signal.SIGINT, lambda *_: stop_event.set())
    for episode_index in range(config.repeat):
        if stop_event.is_set():
            break
        episode = replace(
            config,
            seed=config.seed + episode_index,
            episode_index=episode_index,
        )
        _single_episode_worker(
            episode,
            telemetry_queue,
            status_queue,
            command_queue,
            event_queue,
            stop_event,
        )


class ConnectionGraph:
    def __init__(self, path: Path) -> None:
        with np.load(path, allow_pickle=False) as source:
            self.pre = np.asarray(source["pre"], dtype=np.int32)
            self.post = np.asarray(source["post"], dtype=np.int32)
            key = "counts" if "counts" in source else "weights"
            self.weight = np.asarray(source[key], dtype=np.float32)
        if not (self.pre.shape == self.post.shape == self.weight.shape):
            raise ValueError("connection arrays differ in shape")
        self.neuron_count = int(max(self.pre.max(initial=-1), self.post.max(initial=-1)) + 1)

    def query(self, index: int, hops: int, threshold: float) -> dict[str, Any]:
        if not 0 <= index < self.neuron_count:
            raise ValueError("index out of range")
        if hops not in (1, 2):
            raise ValueError("hops must be 1 or 2")
        if not np.isfinite(threshold) or threshold < 0:
            raise ValueError("threshold must be finite and non-negative")
        eligible = self.weight >= threshold
        frontier = np.array([index], dtype=np.int32)
        nodes = {int(index)}
        edge_ids: list[int] = []
        used: set[int] = set()
        truncated = False
        for _ in range(hops):
            visited_before = set(nodes)
            incident = eligible & (np.isin(self.pre, frontier) | np.isin(self.post, frontier))
            candidates = np.flatnonzero(incident)
            candidates = candidates[np.argsort(-self.weight[candidates], kind="stable")]
            new_frontier: set[int] = set()
            for edge_id in candidates:
                edge = int(edge_id)
                if edge in used:
                    continue
                if len(edge_ids) >= MAX_CONNECTION_EDGES:
                    truncated = True
                    break
                used.add(edge)
                edge_ids.append(edge)
                pre, post = int(self.pre[edge]), int(self.post[edge])
                nodes.update((pre, post))
                new_frontier.update((pre, post))
            frontier = np.asarray(sorted(new_frontier - visited_before), dtype=np.int32)
            if truncated or frontier.size == 0:
                break
        edges = [
            {"pre": int(self.pre[i]), "post": int(self.post[i]), "weight": float(self.weight[i])}
            for i in edge_ids
        ]
        return {"nodes": sorted(nodes), "edges": edges, "truncated": truncated}


@dataclass
class ClientPeer:
    socket: web.WebSocketResponse
    control: asyncio.Queue
    telemetry: asyncio.Queue
    sender: asyncio.Task | None = None


class DashboardState:
    def __init__(self, worker, telemetry_queue, status_queue, command_queue, event_queue, config) -> None:
        self.worker = worker
        self.telemetry_queue = telemetry_queue
        self.status_queue = status_queue
        self.command_queue = command_queue
        self.event_queue = event_queue
        self.config = config
        self.clients: dict[str, ClientPeer] = {}
        self.hello: dict[str, Any] | None = None
        self.hello_ready = asyncio.Event()
        self.status: dict[str, Any] = {"simulation_time": 0.0, "sequence": 0, "alive": True, "dropped": 0}
        self.ws_dropped = 0
        self.pump_task: asyncio.Task | None = None
        connection_path = ROOT / "assets/brain/connections.npz"
        self.connections = ConnectionGraph(connection_path) if connection_path.is_file() else None
        recordings = Path(config.recordings_dir)
        self.recordings_root = recordings if recordings.is_absolute() else ROOT / recordings

    def worker_alive(self) -> bool:
        try:
            return bool(self.worker.is_alive())
        except (AttributeError, AssertionError):
            return bool(self.status.get("alive", False))

    def enqueue(self, peer: ClientPeer, item: tuple[str, Any]) -> None:
        kind, value = item
        target = peer.telemetry if kind == "binary" else peer.control
        try:
            target.put_nowait(item)
        except asyncio.QueueFull:
            if kind == "binary":
                with suppress(asyncio.QueueEmpty):
                    target.get_nowait()
                    self.ws_dropped += 1
                with suppress(asyncio.QueueFull):
                    target.put_nowait(item)
            else:
                # Control replies are never displaced by telemetry. The queue
                # is larger than the bounded command channel, so this is only
                # reachable for a disconnected/non-reading client.
                self.ws_dropped += 1


STATE_KEY = web.AppKey("cec_dashboard_state", DashboardState)


async def _client_sender(peer: ClientPeer) -> None:
    while not peer.socket.closed:
        if not peer.control.empty():
            kind, value = peer.control.get_nowait()
        else:
            control_get = asyncio.create_task(peer.control.get())
            telemetry_get = asyncio.create_task(peer.telemetry.get())
            done, pending = await asyncio.wait(
                (control_get, telemetry_get), return_when=asyncio.FIRST_COMPLETED
            )
            if control_get in done:
                kind, value = control_get.result()
                if telemetry_get in done:
                    # Keep the newest telemetry for the following iteration.
                    with suppress(asyncio.QueueFull):
                        peer.telemetry.put_nowait(telemetry_get.result())
            else:
                kind, value = telemetry_get.result()
            for task in pending:
                task.cancel()
            for task in pending:
                with suppress(asyncio.CancelledError):
                    await task
        if kind == "binary":
            await peer.socket.send_bytes(value)
        else:
            await peer.socket.send_json(value)


async def _pump(state: DashboardState) -> None:
    while True:
        latest_packet = None
        while True:
            try:
                latest_packet = state.telemetry_queue.get_nowait()
            except queue.Empty:
                break
        if latest_packet is not None:
            for peer in tuple(state.clients.values()):
                state.enqueue(peer, ("binary", latest_packet))
        while True:
            try:
                state.status = dict(state.status_queue.get_nowait())
                status_message = {"type": "status", **state.status}
                for peer in tuple(state.clients.values()):
                    state.enqueue(peer, ("json", status_message))
            except queue.Empty:
                break
        while True:
            try:
                event = state.event_queue.get_nowait()
            except queue.Empty:
                break
            if event.get("kind") == "hello":
                state.hello = event["hello"]
                state.hello_ready.set()
                for peer in tuple(state.clients.values()):
                    state.enqueue(peer, ("json", state.hello))
            elif event.get("kind") == "reply":
                peer = state.clients.get(str(event.get("client_id")))
                if peer is not None:
                    state.enqueue(peer, ("json", event["message"]))
            elif event.get("kind") == "worker_error":
                state.status.update(alive=False, error=event.get("error"))
        await asyncio.sleep(0.01)


async def _index(request: web.Request) -> web.StreamResponse:
    index = ROOT / "viewer/index.html"
    if not index.is_file():
        return web.Response(status=503, text="Brain Viewer frontend is not installed yet.\n")
    return web.FileResponse(index)


async def _learn(request: web.Request) -> web.StreamResponse:
    """Stable entry point for the optional learning dashboard."""
    raise web.HTTPFound(location="/viewer/learn.html")


async def _status(request: web.Request) -> web.Response:
    state = request.app[STATE_KEY]
    payload = dict(state.status)
    payload.update(
        alive=state.worker_alive(),
        clients=len(state.clients),
        websocket_dropped=state.ws_dropped,
        worker_pid=getattr(state.worker, "pid", None),
        server_pid=os.getpid(),
    )
    return web.json_response(payload)


async def _connections(request: web.Request) -> web.Response:
    state = request.app[STATE_KEY]
    if state.connections is None:
        raise web.HTTPServiceUnavailable(text="connection data unavailable")
    try:
        index = int(request.query["index"])
        hops = int(request.query.get("hops", "1"))
        threshold = float(request.query.get("threshold", "1"))
        result = state.connections.query(index, hops, threshold)
    except (KeyError, TypeError, ValueError) as error:
        raise web.HTTPBadRequest(text=str(error)) from error
    return web.json_response(result)


def _safe_recording(state: DashboardState, recording_id: str) -> Path:
    if not recording_id or any(character not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for character in recording_id):
        raise web.HTTPBadRequest(text="invalid recording id")
    directory = state.recordings_root / recording_id
    if not (directory / "index.json").is_file():
        raise web.HTTPNotFound(text="recording not found")
    return directory


async def _recordings(request: web.Request) -> web.Response:
    state = request.app[STATE_KEY]
    summaries = []
    for recording in list_recordings(state.recordings_root):
        hello = recording.get("hello", {})
        summaries.append(
            {
                "id": recording.get("id"),
                "frames": recording.get("frames", 0),
                "duration": recording.get("duration", 0.0),
                "frame_bytes": recording.get("frame_bytes"),
                "frame_period_seconds": recording.get("frame_period_seconds"),
                "seed": hello.get("seed"),
                "episode_index": hello.get("episode_index", 0),
                "started_utc": hello.get("started_utc"),
            }
        )
    return web.json_response(summaries)


async def _recording_index(request: web.Request) -> web.Response:
    state = request.app[STATE_KEY]
    directory = _safe_recording(state, request.match_info["recording_id"])
    return web.FileResponse(directory / "index.json")


async def _recording_frame(request: web.Request) -> web.Response:
    state = request.app[STATE_KEY]
    directory = _safe_recording(state, request.match_info["recording_id"])
    try:
        packet = read_recording_frame(directory, int(request.match_info["frame_index"]))
    except (ValueError, IndexError) as error:
        raise web.HTTPBadRequest(text=str(error)) from error
    return web.Response(body=packet, content_type="application/octet-stream")


async def _websocket(request: web.Request) -> web.WebSocketResponse:
    state = request.app[STATE_KEY]
    socket = web.WebSocketResponse(heartbeat=20, max_msg_size=64 * 1024)
    await socket.prepare(request)
    client_id = uuid.uuid4().hex
    peer = ClientPeer(
        socket=socket,
        control=asyncio.Queue(maxsize=128),
        telemetry=asyncio.Queue(maxsize=1),
    )
    try:
        try:
            await asyncio.wait_for(state.hello_ready.wait(), timeout=15.0)
        except asyncio.TimeoutError:
            await socket.send_json({"type": "error", "error": "simulation hello timeout"})
        else:
            await socket.send_json(state.hello)
        # A client may arrive after the finite worker has already completed.
        # Sending current state during the handshake prevents a stale "Live"
        # label when there will be no subsequent status-queue update.
        await socket.send_json(
            {
                "type": "status",
                **state.status,
                "alive": state.worker_alive(),
                "worker_pid": getattr(state.worker, "pid", None),
                "server_pid": os.getpid(),
            }
        )
        state.clients[client_id] = peer
        peer.sender = asyncio.create_task(_client_sender(peer))
        async for message in socket:
            if message.type == WSMsgType.TEXT:
                payload = None
                command_id = None
                try:
                    if not state.worker_alive():
                        raise ValueError("simulation is finished; live controls are unavailable")
                    payload = json.loads(message.data)
                    if isinstance(payload, dict):
                        command_id = payload.get("id")
                    neuron_count = 0 if state.hello is None else int(state.hello["n"])
                    command = validate_command(payload, neuron_count)
                    command_id = command_id or uuid.uuid4().hex
                    state.command_queue.put_nowait(
                        {"client_id": client_id, "id": command_id, "command": command}
                    )
                except (ValueError, json.JSONDecodeError, queue.Full) as error:
                    response = {"type": "error", "error": str(error)}
                    if command_id is not None:
                        response["id"] = command_id
                    state.enqueue(peer, ("json", response))
            elif message.type in (WSMsgType.ERROR, WSMsgType.CLOSE, WSMsgType.CLOSED):
                break
    finally:
        state.clients.pop(client_id, None)
        if peer.sender is not None:
            peer.sender.cancel()
            with suppress(asyncio.CancelledError):
                await peer.sender
    return socket


async def _startup(app: web.Application) -> None:
    state = app[STATE_KEY]
    state.pump_task = asyncio.create_task(_pump(state))


async def _cleanup(app: web.Application) -> None:
    state = app[STATE_KEY]
    if state.pump_task is not None:
        state.pump_task.cancel()
        with suppress(asyncio.CancelledError):
            await state.pump_task
    for peer in tuple(state.clients.values()):
        await peer.socket.close(code=1001, message=b"server shutdown")
    # Deliberately do not stop the simulation worker. Its recording remains
    # authoritative even if the HTTP process or every browser disappears.


def create_app(worker, telemetry_queue, status_queue, command_queue, event_queue, config) -> web.Application:
    app = web.Application()
    app[STATE_KEY] = DashboardState(worker, telemetry_queue, status_queue, command_queue, event_queue, config)
    app.router.add_get("/", _index)
    app.router.add_get("/learn", _learn)
    app.router.add_get("/status", _status)
    app.router.add_get("/connections", _connections)
    app.router.add_get("/recordings", _recordings)
    app.router.add_get("/recording/{recording_id}/index", _recording_index)
    app.router.add_get("/recording/{recording_id}/frame/{frame_index}", _recording_frame)
    app.router.add_get("/ws", _websocket)
    viewer = ROOT / "viewer"
    brain = ROOT / "assets/brain"
    if viewer.is_dir():
        app.router.add_static("/viewer/", viewer, show_index=False)
    if brain.is_dir():
        app.router.add_static("/brain/", brain, show_index=False)
    sensor_lab = ROOT / "assets/sensor_lab"
    if sensor_lab.is_dir():
        app.router.add_static("/sensor-lab/", sensor_lab, show_index=False)
    app.on_startup.append(_startup)
    app.on_cleanup.append(_cleanup)
    return app


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Realtime MaleCNS Brain Viewer backend")
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--seconds", type=float, default=600.0)
    parser.add_argument("--dt", type=float, default=0.05)
    parser.add_argument("--physics-dt", type=float, default=0.005)
    parser.add_argument("--telemetry-hz", type=float, default=10.0)
    parser.add_argument("--realtime", type=float, default=1.0)
    parser.add_argument("--layout", choices=("mixed", "warehouse", "slalom"), default="mixed")
    parser.add_argument("--obstacles", type=int, default=24)
    parser.add_argument("--flight-profile", choices=("standard", "agile"), default="agile")
    parser.add_argument("--battery", type=float, default=1.0)
    parser.add_argument("--connectome", default="data/processed/malecns_v1.npz")
    parser.add_argument("--plasticity", action="store_true")
    parser.add_argument("--full-activity", action="store_true")
    parser.add_argument("--driver", choices=("malecns", "neural_goal", "waypoint", "hold"), default="malecns")
    parser.add_argument("--route", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    parser.add_argument("--goal-checkpoint", default="data/processed/goal_readout.npz")
    parser.add_argument("--recordings", default="recordings")
    parser.add_argument("--repeat", type=int, default=1, help="independent reset episodes")
    parser.add_argument("--port", type=int, default=8765)
    return parser


def main(argv: list[str] | None = None) -> int:
    arguments = build_parser().parse_args(argv)
    config = SimulationConfig(
        seed=arguments.seed,
        seconds=arguments.seconds,
        control_dt=arguments.dt,
        physics_dt=arguments.physics_dt,
        telemetry_hz=arguments.telemetry_hz,
        realtime_factor=arguments.realtime,
        layout=arguments.layout,
        obstacle_count=arguments.obstacles,
        flight_profile=arguments.flight_profile,
        battery=arguments.battery,
        connectome=arguments.connectome,
        plasticity=arguments.plasticity,
        full_activity=arguments.full_activity,
        driver=arguments.driver,
        route=tuple(arguments.route),
        goal_checkpoint=arguments.goal_checkpoint,
        recordings_dir=arguments.recordings,
        repeat=arguments.repeat,
    )
    config.validate()
    context = mp.get_context("spawn")
    telemetry_queue = context.Queue(maxsize=2)
    status_queue = context.Queue(maxsize=2)
    command_queue = context.Queue(maxsize=64)
    event_queue = context.Queue(maxsize=64)
    stop_event = context.Event()
    worker = context.Process(
        target=simulation_worker,
        args=(config, telemetry_queue, status_queue, command_queue, event_queue, stop_event),
        name="cec-brain-worker",
        daemon=False,
    )
    worker.start()
    app = create_app(worker, telemetry_queue, status_queue, command_queue, event_queue, config)
    web.run_app(app, host="127.0.0.1", port=arguments.port, print=lambda text: print(text, flush=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
