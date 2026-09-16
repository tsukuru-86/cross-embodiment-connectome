"""Goal-conditioned sensor features and a small, physics-independent waypoint task."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from .interfaces import NeuralInput
from .sensors import DistanceSensorAdapter, FEATURE_NAMES


GOAL_FEATURE_NAMES = FEATURE_NAMES + (
    "goal_forward", "goal_backward", "goal_left", "goal_right", "goal_up", "goal_down",
)


def _vector(value: Any, name: str) -> np.ndarray:
    arr = np.asarray(value, dtype=float)
    if arr.shape != (3,) or not np.isfinite(arr).all():
        raise ValueError(f"{name} must be a finite vector of shape (3,)")
    return arr.copy()


def relative_goal(position, orientationwxyz, target) -> np.ndarray:
    """Return target minus position in a yaw-aligned egocentric frame.

    The quaternion is w,x,y,z.  Roll and pitch are intentionally discarded;
    the vertical component remains world/gravity aligned.
    """
    pos = _vector(position, "position")
    goal = _vector(target, "target")
    quat = np.asarray(orientationwxyz, dtype=float)
    if quat.shape != (4,) or not np.isfinite(quat).all():
        raise ValueError("orientationwxyz must be a finite vector of shape (4,)")
    norm = float(np.linalg.norm(quat))
    if norm <= 1e-12:
        raise ValueError("orientation quaternion must be nonzero")
    w, x, y, z = quat / norm
    yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    delta = goal - pos
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array((c * delta[0] + s * delta[1],
                     -s * delta[0] + c * delta[1], delta[2]), dtype=float)


class GoalSensorAdapter(DistanceSensorAdapter):
    """Distance sensor adapter extended with six signed goal-direction inputs."""

    def encode(self, sensors, dt: float, goal_error=None) -> NeuralInput:
        if isinstance(dt, (bool, np.bool_)) or not np.isscalar(dt) or not np.isfinite(dt) or float(dt) <= 0:
            raise ValueError("dt must be finite and positive")
        if goal_error is None:
            error = np.zeros(3, dtype=float)
        else:
            error = _vector(goal_error, "goal_error")
        # Validate goal input before advancing the adapter's temporal state.
        base = super().encode(sensors, float(dt))
        scaled = np.tanh(error / 2.0)
        channels = np.array((max(scaled[0], 0.0), max(-scaled[0], 0.0),
                             max(scaled[1], 0.0), max(-scaled[1], 0.0),
                             max(scaled[2], 0.0), max(-scaled[2], 0.0)), dtype=np.float32)
        values = np.concatenate((np.asarray(base.values, dtype=np.float32).copy(), channels))
        if values.shape != (31,) or not np.isfinite(values).all():
            raise ValueError("invalid goal sensor frame")
        return NeuralInput(values, GOAL_FEATURE_NAMES)


class WaypointTask:
    """Route progression state; it does not plan motion or emit actions."""

    reach_radius = 0.42
    speed_limit = 0.70
    dwell_time = 0.20

    def __init__(self, waypoints: list[dict], route: list[int] | None = None):
        if not isinstance(waypoints, list) or len(waypoints) != 5:
            raise ValueError("waypoints must be a list of five waypoints")
        parsed: dict[int, np.ndarray] = {}
        for waypoint in waypoints:
            if not isinstance(waypoint, dict) or set(("id", "position")) - waypoint.keys():
                raise ValueError("each waypoint needs id and position")
            ident = waypoint["id"]
            if isinstance(ident, (bool, np.bool_)) or not isinstance(ident, (int, np.integer)) or not 1 <= int(ident) <= 5:
                raise ValueError("waypoint IDs must be integers in [1,5]")
            ident = int(ident)
            if ident in parsed:
                raise ValueError("waypoint IDs must be unique")
            parsed[ident] = _vector(waypoint["position"], "waypoint position")
        if set(parsed) != set(range(1, 6)):
            raise ValueError("waypoint IDs must be exactly 1 through 5")
        self._waypoints = parsed
        self._route: list[int] = []
        self._route_index = 0
        self._reached: list[int] = []
        self._completed = False
        self._dwell = 0.0
        self._started = False
        if route is not None:
            self.start(route)

    @staticmethod
    def _clean_route(route) -> list[int]:
        if not isinstance(route, list) or not 1 <= len(route) <= 20:
            raise ValueError("route must be a list containing 1 to 20 waypoint IDs")
        clean = []
        for ident in route:
            if isinstance(ident, (bool, np.bool_)) or not isinstance(ident, (int, np.integer)) or not 1 <= int(ident) <= 5:
                raise ValueError("waypoint IDs must be integers in [1,5]")
            clean.append(int(ident))
        return clean

    def start(self, route: list[int]) -> None:
        self._route = self._clean_route(route)
        self._route_index = 0
        self._reached = []
        self._completed = False
        self._dwell = 0.0
        self._started = True

    @property
    def target_position(self) -> list[float]:
        if not self._route:
            raise ValueError("task has not been started")
        ident = self._route[min(self._route_index, len(self._route) - 1)]
        return self._waypoints[ident].astype(float).tolist()

    def update(self, position, velocity, dt: float) -> None:
        if not np.isfinite(dt) or isinstance(dt, (bool, np.bool_)) or float(dt) <= 0:
            raise ValueError("dt must be finite and positive")
        pos = _vector(position, "position")
        vel = _vector(velocity, "velocity")
        if not self._started or self._completed:
            return None
        target = self._waypoints[self._route[self._route_index]]
        if np.linalg.norm(pos - target) <= self.reach_radius and np.linalg.norm(vel) < self.speed_limit:
            self._dwell += float(dt)
        else:
            self._dwell = 0.0
        if self._dwell + 1e-12 >= self.dwell_time:
            self._reached.append(self._route[self._route_index])
            self._route_index += 1
            self._dwell = 0.0
            if self._route_index >= len(self._route):
                self._completed = True

    def status(self, position) -> dict:
        pos = _vector(position, "position")
        target = np.asarray(self.target_position, dtype=float)
        return {"mode": "neural_goal", "route": list(self._route),
                "route_index": int(self._route_index),
                "target_id": None if self._completed else self._route[self._route_index],
                "completed": bool(self._completed), "reached": list(self._reached),
                "position_error": float(np.linalg.norm(pos - target)),
                "target_position": target.tolist(), "avoidance_active": False}
