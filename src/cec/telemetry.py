"""Binary telemetry, safe commands, and append-only viewer recordings."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import queue
import struct
import time
from typing import Any, Mapping

import numpy as np


MAGIC = b"CEC1"
MAGIC_V2 = b"CEC2"
MAGIC_V3 = b"CEC3"
MAGIC_V4 = b"CEC4"
SCHEMA_VERSION = 1
HEADER_BYTES = 96
SENSOR_COUNT = 25
CEC2_EXTENSION_BYTES = 48
CEC3_EXTENSION_BYTES = 32
CEC4_EXTENSION_BYTES = 24
GOAL_FEATURE_COUNT = 6
POPULATIONS = frozenset({"navigation", "visual", "intermediate", "descending"})
MAX_CONNECTION_EDGES = 2000


def telemetry_frame_bytes(neuron_count: int, version: int = 1) -> int:
    if isinstance(neuron_count, bool) or int(neuron_count) != neuron_count or neuron_count < 0:
        raise ValueError("neuron_count must be a non-negative integer")
    if isinstance(version, bool) or version not in {1, 2, 3, 4}:
        raise ValueError("telemetry version must be 1, 2, 3, or 4")
    base = HEADER_BYTES + 2 * int(neuron_count) + 4 * SENSOR_COUNT
    if version >= 2:
        base += CEC2_EXTENSION_BYTES
    if version >= 3:
        base += CEC3_EXTENSION_BYTES
    if version >= 4:
        base += CEC4_EXTENSION_BYTES
    return base


def _vector(value: Any, length: int, name: str, dtype=np.float32) -> np.ndarray:
    array = np.asarray(value, dtype=dtype)
    if array.shape != (length,) or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be a finite vector of length {length}")
    return array


@dataclass(frozen=True)
class TelemetryFrame:
    sequence: int
    timestamp: float
    position: np.ndarray
    orientation: np.ndarray
    action: np.ndarray
    battery: float
    reward: float
    collisions: int
    speed_multiplier: float
    velocity: np.ndarray
    neural_mean: float
    rates: np.ndarray
    disabled: np.ndarray
    sensors: np.ndarray
    version: int = 1
    obstacle_position: np.ndarray | None = None
    ray_distances: np.ndarray | None = None
    interactive_enabled: bool = False
    driver: int = 0
    target_id: int = 0
    route_index: int = 0
    route_length: int = 0
    navigation_completed: bool = False
    avoidance_active: bool = False
    target_position: np.ndarray | None = None
    goal_features: np.ndarray | None = None

    @property
    def neuron_count(self) -> int:
        return int(np.asarray(self.rates).size)

    def pack(self) -> bytes:
        if not 0 <= int(self.sequence) <= 0xFFFFFFFF:
            raise ValueError("sequence must fit uint32")
        if not 0 <= int(self.collisions) <= 0xFFFFFFFF:
            raise ValueError("collisions must fit uint32")
        scalars = (self.timestamp, self.battery, self.reward, self.speed_multiplier, self.neural_mean)
        if not all(math.isfinite(float(value)) for value in scalars):
            raise ValueError("telemetry scalar fields must be finite")
        position = _vector(self.position, 3, "position")
        orientation = _vector(self.orientation, 4, "orientation")
        action = _vector(self.action, 5, "action")
        velocity = _vector(self.velocity, 3, "velocity")
        sensors = _vector(self.sensors, SENSOR_COUNT, "sensors")
        rates = np.asarray(self.rates, dtype=np.float32)
        disabled = np.asarray(self.disabled)
        if rates.ndim != 1 or not np.all(np.isfinite(rates)):
            raise ValueError("rates must be a finite vector")
        if disabled.shape != rates.shape:
            raise ValueError("disabled mask must match rates")
        if not np.all((rates >= 0.0) & (rates <= 1.0)):
            raise ValueError("rates must be in [0, 1]")

        if self.version not in {1, 2, 3, 4}:
            raise ValueError("telemetry version must be 1, 2, 3, or 4")
        result = bytearray(telemetry_frame_bytes(len(rates), self.version))
        magic = (MAGIC if self.version == 1 else MAGIC_V2 if self.version == 2
                 else MAGIC_V3 if self.version == 3 else MAGIC_V4)
        struct.pack_into("<4sI", result, 0, magic, int(self.sequence))
        struct.pack_into("<d", result, 8, float(self.timestamp))
        struct.pack_into("<3f", result, 16, *position)
        struct.pack_into("<4f", result, 28, *orientation)
        struct.pack_into("<5f", result, 44, *action)
        struct.pack_into("<ffI", result, 64, float(self.battery), float(self.reward), int(self.collisions))
        struct.pack_into("<f", result, 76, float(self.speed_multiplier))
        struct.pack_into("<3f", result, 80, *velocity)
        struct.pack_into("<f", result, 92, float(self.neural_mean))
        rate_bytes = np.rint(np.clip(rates, 0.0, 1.0) * 255.0).astype(np.uint8)
        disabled_bytes = np.asarray(disabled, dtype=np.uint8)
        n = len(rates)
        result[96 : 96 + n] = rate_bytes.tobytes()
        result[96 + n : 96 + 2 * n] = disabled_bytes.tobytes()
        base = telemetry_frame_bytes(n, 1)
        result[96 + 2 * n : base] = sensors.astype("<f4", copy=False).tobytes()
        if self.version >= 2:
            obstacle_position = _vector(self.obstacle_position, 3, "obstacle_position")
            ray_distances = _vector(self.ray_distances, 8, "ray_distances")
            if not isinstance(self.interactive_enabled, (bool, np.bool_)):
                raise ValueError("interactive_enabled must be boolean")
            struct.pack_into("<3f", result, base, *obstacle_position)
            struct.pack_into("<8f", result, base + 12, *ray_distances)
            struct.pack_into("<I", result, base + 44, int(self.interactive_enabled))
        if self.version >= 3:
            base_v2 = telemetry_frame_bytes(n, 2)
            integers = (self.driver, self.target_id, self.route_index, self.route_length)
            if any(isinstance(value, bool) or not 0 <= int(value) <= 0xFFFFFFFF for value in integers):
                raise ValueError("navigation integer fields must fit uint32")
            allowed_drivers = {0, 1, 2, 3} if self.version >= 4 else {0, 1, 2}
            if int(self.driver) not in allowed_drivers:
                raise ValueError("driver is invalid for telemetry version")
            if not isinstance(self.navigation_completed, (bool, np.bool_)) or not isinstance(
                self.avoidance_active, (bool, np.bool_)
            ):
                raise ValueError("navigation flags must be boolean")
            target_position = _vector(self.target_position, 3, "target_position")
            flags = int(self.navigation_completed) | (int(self.avoidance_active) << 1)
            struct.pack_into("<5I", result, base_v2, *(int(value) for value in integers), flags)
            struct.pack_into("<3f", result, base_v2 + 20, *target_position)
        if self.version >= 4:
            base_v3 = telemetry_frame_bytes(n, 3)
            goal_features = _vector(self.goal_features, GOAL_FEATURE_COUNT, "goal_features")
            if np.any(goal_features < 0.0) or np.any(goal_features > 1.0):
                raise ValueError("goal_features must be in [0, 1]")
            struct.pack_into("<6f", result, base_v3, *goal_features)
        return bytes(result)

    @classmethod
    def unpack(cls, packet: bytes | bytearray | memoryview, neuron_count: int) -> "TelemetryFrame":
        view = memoryview(packet)
        if len(view) < 4:
            raise ValueError("telemetry packet is too short")
        magic = bytes(view[:4])
        if magic == MAGIC:
            version = 1
        elif magic == MAGIC_V2:
            version = 2
        elif magic == MAGIC_V3:
            version = 3
        elif magic == MAGIC_V4:
            version = 4
        else:
            raise ValueError("invalid telemetry magic")
        expected = telemetry_frame_bytes(neuron_count, version)
        if len(view) != expected:
            raise ValueError(f"telemetry packet is {len(view)} bytes, expected {expected}")
        magic, sequence = struct.unpack_from("<4sI", view, 0)
        timestamp = struct.unpack_from("<d", view, 8)[0]
        position = np.array(struct.unpack_from("<3f", view, 16), dtype=np.float32)
        orientation = np.array(struct.unpack_from("<4f", view, 28), dtype=np.float32)
        action = np.array(struct.unpack_from("<5f", view, 44), dtype=np.float32)
        battery, reward, collisions = struct.unpack_from("<ffI", view, 64)
        speed_multiplier = struct.unpack_from("<f", view, 76)[0]
        velocity = np.array(struct.unpack_from("<3f", view, 80), dtype=np.float32)
        neural_mean = struct.unpack_from("<f", view, 92)[0]
        n = int(neuron_count)
        rate_bytes = np.frombuffer(view[96 : 96 + n], dtype=np.uint8).copy()
        disabled = np.frombuffer(view[96 + n : 96 + 2 * n], dtype=np.uint8).astype(bool)
        base = telemetry_frame_bytes(n, 1)
        sensors = np.frombuffer(view[96 + 2 * n : base], dtype="<f4").astype(np.float32, copy=True)
        obstacle_position = ray_distances = None
        interactive_enabled = False
        if version >= 2:
            obstacle_position = np.array(struct.unpack_from("<3f", view, base), dtype=np.float32)
            ray_distances = np.array(struct.unpack_from("<8f", view, base + 12), dtype=np.float32)
            enabled = struct.unpack_from("<I", view, base + 44)[0]
            if enabled not in {0, 1}:
                raise ValueError("invalid interactive obstacle enabled flag")
            interactive_enabled = bool(enabled)
        driver = target_id = route_index = route_length = 0
        navigation_completed = avoidance_active = False
        target_position = None
        if version >= 3:
            base_v2 = telemetry_frame_bytes(n, 2)
            driver, target_id, route_index, route_length, flags = struct.unpack_from(
                "<5I", view, base_v2
            )
            allowed_drivers = {0, 1, 2, 3} if version >= 4 else {0, 1, 2}
            if driver not in allowed_drivers or flags & ~0b11:
                raise ValueError("invalid navigation telemetry fields")
            navigation_completed = bool(flags & 1)
            avoidance_active = bool(flags & 2)
            target_position = np.array(
                struct.unpack_from("<3f", view, base_v2 + 20), dtype=np.float32
            )
        goal_features = None
        if version >= 4:
            base_v3 = telemetry_frame_bytes(n, 3)
            goal_features = np.array(
                struct.unpack_from("<6f", view, base_v3), dtype=np.float32
            )
            if not np.all(np.isfinite(goal_features)) or np.any(goal_features < 0.0) or np.any(goal_features > 1.0):
                raise ValueError("invalid goal feature telemetry")
        return cls(
            sequence=sequence,
            timestamp=timestamp,
            position=position,
            orientation=orientation,
            action=action,
            battery=battery,
            reward=reward,
            collisions=collisions,
            speed_multiplier=speed_multiplier,
            velocity=velocity,
            neural_mean=neural_mean,
            rates=rate_bytes.astype(np.float32) / 255.0,
            disabled=disabled,
            sensors=sensors,
            version=version,
            obstacle_position=obstacle_position,
            ray_distances=ray_distances,
            interactive_enabled=interactive_enabled,
            driver=driver,
            target_id=target_id,
            route_index=route_index,
            route_length=route_length,
            navigation_completed=navigation_completed,
            avoidance_active=avoidance_active,
            target_position=target_position,
            goal_features=goal_features,
        )


def put_latest(target_queue, item: Any) -> int:
    """Nonblocking latest-value delivery. Returns the number dropped."""

    dropped = 0
    for _ in range(4):
        try:
            target_queue.put_nowait(item)
            return dropped
        except queue.Full:
            try:
                target_queue.get_nowait()
                dropped += 1
            except queue.Empty:
                # multiprocessing.Queue can report Full just before its feeder
                # makes the oldest item readable. Dropping this new item still
                # keeps the simulation strictly nonblocking.
                return dropped + 1
    return dropped + 1


def validate_command(payload: Any, neuron_count: int) -> dict[str, Any]:
    """Validate and normalize the only commands accepted from a browser."""

    if not isinstance(payload, Mapping):
        raise ValueError("command must be a JSON object")
    command_type = payload.get("type")
    if command_type == "speed":
        value = payload.get("value")
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("speed value must be numeric")
        value = float(value)
        if not math.isfinite(value) or not 0.25 <= value <= 1.5:
            raise ValueError("speed value must be finite and in [0.25, 1.5]")
        return {"type": "speed", "value": value}
    if command_type == "obstacle_target":
        position = payload.get("position")
        if not isinstance(position, list) or len(position) != 3:
            raise ValueError("obstacle target position must be a JSON array of length 3")
        normalized = []
        bounds = ((-9.0, 9.0), (-9.0, 9.0), (0.5, 4.5))
        for value, (lower, upper) in zip(position, bounds):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError("obstacle target coordinates must be numeric")
            value = float(value)
            if not math.isfinite(value) or not lower <= value <= upper:
                raise ValueError("obstacle target position is outside arena bounds")
            normalized.append(value)
        return {"type": "obstacle_target", "position": normalized}
    if command_type == "navigation":
        mode = payload.get("mode")
        if mode not in {"malecns", "neural_goal", "waypoint", "hold"}:
            raise ValueError("navigation mode must be malecns, neural_goal, waypoint, or hold")
        if mode in {"waypoint", "neural_goal"}:
            route = payload.get("route")
            if not isinstance(route, list) or not 1 <= len(route) <= 20:
                raise ValueError("waypoint route must contain 1 to 20 waypoint IDs")
            normalized_route = []
            for waypoint_id in route:
                if isinstance(waypoint_id, bool) or not isinstance(waypoint_id, int):
                    raise ValueError("waypoint IDs must be integers")
                if not 1 <= waypoint_id <= 5:
                    raise ValueError("waypoint ID must be in [1, 5]")
                normalized_route.append(int(waypoint_id))
            return {"type": "navigation", "mode": mode, "route": normalized_route}
        if "route" in payload:
            raise ValueError("route is only valid in waypoint or neural_goal mode")
        return {"type": "navigation", "mode": mode}
    if command_type == "silence":
        disabled = payload.get("disabled")
        if not isinstance(disabled, bool):
            raise ValueError("silence disabled must be boolean")
        has_indices = "indices" in payload
        has_population = "population" in payload
        if has_indices == has_population:
            raise ValueError("silence requires exactly one of indices or population")
        if has_population:
            population = payload["population"]
            if population not in POPULATIONS:
                raise ValueError("unknown population")
            return {"type": "silence", "population": population, "disabled": disabled}
        indices = payload["indices"]
        if not isinstance(indices, list) or len(indices) > int(neuron_count):
            raise ValueError("indices must be a bounded JSON array")
        normalized: list[int] = []
        for index in indices:
            if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < neuron_count:
                raise ValueError("silence index out of range")
            normalized.append(int(index))
        return {"type": "silence", "indices": sorted(set(normalized)), "disabled": disabled}
    raise ValueError("unknown command type")


def apply_command(brain, environment, command: Mapping[str, Any]) -> dict[str, Any]:
    """Apply an already validated command at a simulation decision boundary."""

    if command["type"] == "speed":
        environment.adapter.speed_multiplier = float(command["value"])
    elif command["type"] == "obstacle_target":
        environment.set_obstacle_target(command["position"])
    elif "population" in command:
        indices = np.flatnonzero(np.asarray(brain.groups) == command["population"])
        brain.set_disabled(indices, bool(command["disabled"]))
    else:
        brain.set_disabled(command["indices"], bool(command["disabled"]))
    return dict(command)


class RecordingWriter:
    """Append fixed-size frames and aligned analysis values to one recording."""

    def __init__(
        self,
        directory: str | Path,
        hello: Mapping[str, Any],
        neuron_count: int,
        *,
        selected_indices: np.ndarray | None = None,
        full_activity: bool = False,
        flush_every: int = 50,
    ) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=False)
        self.recording_id = self.directory.name
        self.hello = json.loads(json.dumps(dict(hello)))
        self.neuron_count = int(neuron_count)
        self.telemetry_version = int(self.hello.get("telemetry_version", 1))
        self.frame_bytes = telemetry_frame_bytes(self.neuron_count, self.telemetry_version)
        self.full_activity = bool(full_activity)
        if self.full_activity:
            self.selected_indices = np.arange(self.neuron_count, dtype=np.int32)
        elif selected_indices is None:
            self.selected_indices = np.empty(0, dtype=np.int32)
        else:
            selected = np.asarray(selected_indices, dtype=np.int32)
            if selected.ndim != 1 or np.any(selected < 0) or np.any(selected >= self.neuron_count):
                raise ValueError("invalid selected activity indices")
            self.selected_indices = np.unique(selected)
        self.flush_every = max(1, int(flush_every))
        self._binary = (self.directory / "frames.bin").open("xb")
        self._events = (self.directory / "events.jsonl").open("x", encoding="utf-8")
        self.timestamps: list[float] = []
        self._trace: dict[str, list[np.ndarray | float | int]] = {}
        self._closed = False
        self.final_model_xml = self.hello.get("scene", {}).get("model_xml", "")
        self.write_index()

    def append(self, packet: bytes, trace: Mapping[str, Any] | None = None) -> None:
        if self._closed:
            raise RuntimeError("recording is closed")
        if len(packet) != self.frame_bytes:
            raise ValueError("recorded telemetry frame size mismatch")
        timestamp = struct.unpack_from("<d", packet, 8)[0]
        self._binary.write(packet)
        self.timestamps.append(float(timestamp))
        if trace is not None:
            self.record_step(trace)
        if len(self.timestamps) % self.flush_every == 0:
            self._binary.flush()
            self.write_index()

    def record_step(self, trace: Mapping[str, Any]) -> None:
        """Record one control decision independently of telemetry sampling."""

        if self._closed:
            raise RuntimeError("recording is closed")
        for name, value in trace.items():
            array = np.asarray(value)
            self._trace.setdefault(str(name), []).append(array.copy() if array.ndim else array.item())

    def set_final_model_xml(self, model_xml: str) -> None:
        self.final_model_xml = str(model_xml)

    def audit(self, timestamp: float, command: Mapping[str, Any]) -> None:
        event = {"timestamp": float(timestamp), "command": dict(command)}
        self._events.write(json.dumps(event, separators=(",", ":")) + "\n")
        self._events.flush()

    def index(self) -> dict[str, Any]:
        duration = 0.0 if len(self.timestamps) < 2 else self.timestamps[-1] - self.timestamps[0]
        telemetry_hz = float(self.hello.get("telemetry_hz", 0.0))
        return {
            "schema_version": SCHEMA_VERSION,
            "id": self.recording_id,
            "frames": len(self.timestamps),
            "duration": float(duration),
            "timestamps": self.timestamps,
            "frame_bytes": self.frame_bytes,
            "frame_period_seconds": None if telemetry_hz <= 0 else 1.0 / telemetry_hz,
            "hello": self.hello,
            "initial_model_xml": self.hello.get("scene", {}).get("model_xml", ""),
            "final_model_xml": self.final_model_xml,
        }

    def write_index(self) -> None:
        target = self.directory / "index.json"
        temporary = self.directory / "index.json.tmp"
        temporary.write_text(json.dumps(self.index(), separators=(",", ":")) + "\n", encoding="utf-8")
        temporary.replace(target)

    def close(self) -> None:
        if self._closed:
            return
        self._binary.flush()
        self._binary.close()
        self._events.close()
        self.write_index()
        arrays: dict[str, np.ndarray] = {"selected_indices": self.selected_indices}
        for name, values in self._trace.items():
            arrays[name] = np.asarray(values)
        np.savez_compressed(self.directory / "trace.npz", **arrays)
        self._closed = True

    def __enter__(self) -> "RecordingWriter":
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()


def read_recording_frame(directory: str | Path, index: int) -> bytes:
    directory = Path(directory)
    metadata = json.loads((directory / "index.json").read_text(encoding="utf-8"))
    frames = int(metadata["frames"])
    if isinstance(index, bool) or not 0 <= int(index) < frames:
        raise IndexError("recording frame out of range")
    size = int(metadata["frame_bytes"])
    with (directory / "frames.bin").open("rb") as stream:
        stream.seek(int(index) * size)
        packet = stream.read(size)
    if len(packet) != size:
        raise IOError("recording is truncated")
    return packet


def list_recordings(root: str | Path) -> list[dict[str, Any]]:
    result = []
    for index_path in sorted(Path(root).glob("*/index.json"), reverse=True):
        try:
            result.append(json.loads(index_path.read_text(encoding="utf-8")))
        except (OSError, ValueError, KeyError):
            continue
    return result


def make_recording_id(seed: int) -> str:
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    return f"{stamp}_seed{int(seed)}_{time.time_ns() % 1_000_000:06d}"


__all__ = [
    "HEADER_BYTES",
    "MAGIC",
    "MAGIC_V2",
    "MAGIC_V3",
    "MAGIC_V4",
    "CEC2_EXTENSION_BYTES",
    "CEC3_EXTENSION_BYTES",
    "CEC4_EXTENSION_BYTES",
    "GOAL_FEATURE_COUNT",
    "MAX_CONNECTION_EDGES",
    "POPULATIONS",
    "RecordingWriter",
    "SENSOR_COUNT",
    "TelemetryFrame",
    "apply_command",
    "list_recordings",
    "make_recording_id",
    "put_latest",
    "read_recording_frame",
    "telemetry_frame_bytes",
    "validate_command",
]
