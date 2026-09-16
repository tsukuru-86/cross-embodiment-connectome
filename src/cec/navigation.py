"""Privileged waypoint/avoidance engineering baseline.

This controller is deliberately *not* a Brain Core.  It reads world position,
static MuJoCo geometry metadata, and the interactive obstacle's true pose.  It
exists as an oracle-style controls baseline and emits only the same
``ActionIntent`` accepted by every other controller.
"""

from __future__ import annotations

from dataclasses import dataclass
import heapq
import math
from typing import Iterable

import numpy as np

from .interfaces import ActionIntent, SensorFrame


_ANCHORS = (
    (-5.0, -5.0, 1.0),
    (-5.0, 5.0, 2.2),
    (5.0, 5.0, 3.4),
    (5.0, -5.0, 1.5),
    (0.0, 0.0, 2.8),
)


@dataclass(frozen=True)
class _Grid:
    xy_min: float = -8.5
    xy_step: float = 0.5
    xy_count: int = 35
    z_min: float = 0.55
    z_step: float = 0.45
    z_count: int = 9

    def point(self, node: tuple[int, int, int]) -> np.ndarray:
        return np.array(
            [
                self.xy_min + node[0] * self.xy_step,
                self.xy_min + node[1] * self.xy_step,
                self.z_min + node[2] * self.z_step,
            ],
            dtype=float,
        )

    def nearest(self, point: np.ndarray) -> tuple[int, int, int]:
        values = np.rint(
            [
                (point[0] - self.xy_min) / self.xy_step,
                (point[1] - self.xy_min) / self.xy_step,
                (point[2] - self.z_min) / self.z_step,
            ]
        ).astype(int)
        values = np.clip(values, (0, 0, 0), (self.xy_count - 1, self.xy_count - 1, self.z_count - 1))
        return tuple(int(value) for value in values)

    def contains(self, node: tuple[int, int, int]) -> bool:
        return (
            0 <= node[0] < self.xy_count
            and 0 <= node[1] < self.xy_count
            and 0 <= node[2] < self.z_count
        )


class NavigationController:
    """Privileged 3-D A* waypoint controller with dynamic-sphere avoidance."""

    cruise_speed = 1.28
    reach_radius = 0.42
    dwell_time = 0.20
    _grid = _Grid()
    _horizontal_clearance = 0.48
    _vertical_clearance = 0.26
    _max_astar_expansions = 18_000

    def __init__(self, env) -> None:
        self.env = env
        self._obstacles = tuple(env.obstacles)
        self._waypoint_positions = tuple(self._closest_clear(np.asarray(anchor, dtype=float)) for anchor in _ANCHORS)
        self.waypoints = [
            {"id": index + 1, "position": position.astype(float).tolist()}
            for index, position in enumerate(self._waypoint_positions)
        ]
        self._mode = "hold"
        self._route: list[int] = []
        self._route_index = 0
        self._reached: list[int] = []
        self._completed = False
        self._avoidance_active = False
        self._hold_position = np.asarray(env.position, dtype=float).copy()
        self._path: list[np.ndarray] = [self._hold_position.copy()]
        self._path_index = 0
        self._dwell = 0.0
        self._replan_cooldown = 0.0
        self._last_obstacle_position: np.ndarray | None = None
        self._obstacle_velocity = np.zeros(3, dtype=float)

    def start(self, route: list[int]) -> None:
        """Start a numbered route; IDs may repeat and route length is bounded."""

        if not isinstance(route, list) or not 1 <= len(route) <= 20:
            raise ValueError("route must be a list containing 1 to 20 waypoint IDs")
        clean: list[int] = []
        for identifier in route:
            if isinstance(identifier, (bool, np.bool_)) or not isinstance(identifier, (int, np.integer)):
                raise ValueError("waypoint IDs must be integers in [1,5]")
            if not 1 <= int(identifier) <= len(self._waypoint_positions):
                raise ValueError("waypoint IDs must be integers in [1,5]")
            clean.append(int(identifier))
        # Plan first so a bounded-planner failure cannot partially corrupt a
        # currently executing route/hold command.
        self._plan_to(self._waypoint_positions[clean[0] - 1])
        self._mode = "waypoint"
        self._route = clean
        self._route_index = 0
        self._reached = []
        self._completed = False
        self._avoidance_active = False
        self._dwell = 0.0
        self._replan_cooldown = 0.0

    def hold(self) -> None:
        """Hold the current world position, while retaining collision avoidance."""

        self._mode = "hold"
        self._route = []
        self._route_index = 0
        self._reached = []
        self._completed = False
        self._avoidance_active = False
        self._dwell = 0.0
        self._replan_cooldown = 0.0
        self._hold_position = np.asarray(self.env.position, dtype=float).copy()
        self._path = [self._hold_position.copy()]
        self._path_index = 0

    def status(self) -> dict:
        target_id = None
        if self._mode == "waypoint" and not self._completed:
            target_id = self._route[self._route_index]
        target = self._target_position()
        return {
            "mode": self._mode,
            "route": list(self._route),
            "route_index": int(self._route_index),
            "target_id": target_id,
            "completed": bool(self._completed),
            "avoidance_active": bool(self._avoidance_active),
            "reached": list(self._reached),
            "position_error": float(np.linalg.norm(np.asarray(self.env.position) - target)),
            "target_position": target.astype(float).tolist(),
        }

    @property
    def target_position(self) -> list[float]:
        """Current exact oracle target, including a captured hold position."""

        return self._target_position().astype(float).tolist()

    def step(self, sensorframe: SensorFrame, dt: float) -> ActionIntent:
        if not isinstance(sensorframe, SensorFrame):
            raise TypeError("sensorframe must be a SensorFrame")
        if not np.isfinite(dt) or dt <= 0.0:
            raise ValueError("dt must be finite and positive")
        dt = float(dt)
        self._replan_cooldown = max(0.0, self._replan_cooldown - dt)
        position = np.asarray(self.env.position, dtype=float)
        velocity = np.asarray(self.env.velocity, dtype=float)
        target = self._target_position()

        if self._mode == "waypoint" and not self._completed:
            error = float(np.linalg.norm(position - target))
            if error <= self.reach_radius and float(np.linalg.norm(velocity)) < 0.70:
                self._dwell += dt
            else:
                self._dwell = 0.0
            if self._dwell + 1e-12 >= self.dwell_time:
                reached_id = self._route[self._route_index]
                self._reached.append(reached_id)
                self._route_index += 1
                self._dwell = 0.0
                if self._route_index >= len(self._route):
                    self._completed = True
                    self._hold_position = target.copy()
                    self._path = [target.copy()]
                    self._path_index = 0
                else:
                    target = self._target_position()
                    self._plan_to(target)

        target = self._target_position()
        desired_velocity = self._path_velocity(position, velocity, target)
        desired_velocity = self._dynamic_avoidance(position, velocity, desired_velocity, dt)
        return self._intent_from_world_velocity(desired_velocity, position, sensorframe)

    def _target_position(self) -> np.ndarray:
        if self._mode == "waypoint" and not self._completed:
            return self._waypoint_positions[self._route[self._route_index] - 1]
        return self._hold_position

    def _occupied(self, point: np.ndarray) -> bool:
        if not (-9.25 <= point[0] <= 9.25 and -9.25 <= point[1] <= 9.25):
            return True
        if not (0.38 <= point[2] <= 4.62):
            return True
        for obstacle in self._obstacles:
            centre = np.asarray(obstacle.position, dtype=float)
            size = np.asarray(obstacle.size, dtype=float)
            if obstacle.kind == "cylinder":
                if (
                    np.linalg.norm(point[:2] - centre[:2]) <= size[0] + self._horizontal_clearance
                    and abs(point[2] - centre[2]) <= size[1] + self._vertical_clearance
                ):
                    return True
            elif obstacle.kind == "sphere":
                if np.linalg.norm(point - centre) <= size[0] + self._horizontal_clearance:
                    return True
            else:
                padding = np.array(
                    [self._horizontal_clearance, self._horizontal_clearance, self._vertical_clearance]
                )
                if np.all(np.abs(point - centre) <= size[:3] + padding):
                    return True
        return False

    def _closest_clear(self, anchor: np.ndarray) -> np.ndarray:
        if not self._occupied(anchor):
            return anchor.copy()
        origin = self._grid.nearest(anchor)
        candidates: list[tuple[float, tuple[int, int, int]]] = []
        for dz in range(-4, 5):
            for dy in range(-6, 7):
                for dx in range(-6, 7):
                    node = (origin[0] + dx, origin[1] + dy, origin[2] + dz)
                    if self._grid.contains(node):
                        point = self._grid.point(node)
                        heapq.heappush(candidates, (float(np.linalg.norm(point - anchor)), node))
        while candidates:
            _, node = heapq.heappop(candidates)
            point = self._grid.point(node)
            if not self._occupied(point):
                return point
        raise RuntimeError("no collision-free waypoint found near anchor")

    def _segment_clear(self, start: np.ndarray, end: np.ndarray) -> bool:
        distance = float(np.linalg.norm(end - start))
        samples = max(1, int(math.ceil(distance / 0.16)))
        # Physical control can drift inside the conservative *inflated*
        # planning envelope without touching a geom. Permit a segment to exit
        # that envelope, but never to enter or re-enter occupied space.
        leaving_inflation = self._occupied(start)
        reached_clear_space = False
        for index in range(1, samples + 1):
            occupied = self._occupied(start + (end - start) * (index / samples))
            if occupied and (not leaving_inflation or reached_clear_space):
                return False
            if not occupied:
                reached_clear_space = True
        return True

    def _nearest_clear_node(self, point: np.ndarray) -> tuple[int, int, int]:
        origin = self._grid.nearest(point)
        if not self._occupied(self._grid.point(origin)):
            return origin
        for radius in range(1, 8):
            candidates = []
            for dz in range(-radius, radius + 1):
                for dy in range(-radius, radius + 1):
                    for dx in range(-radius, radius + 1):
                        if max(abs(dx), abs(dy), abs(dz)) != radius:
                            continue
                        node = (origin[0] + dx, origin[1] + dy, origin[2] + dz)
                        if self._grid.contains(node) and not self._occupied(self._grid.point(node)):
                            candidates.append(node)
            if candidates:
                return min(candidates, key=lambda node: (np.linalg.norm(self._grid.point(node) - point), node))
        raise RuntimeError("no clear A* node near vehicle or goal")

    def _plan_to(self, goal: np.ndarray) -> None:
        start = np.asarray(self.env.position, dtype=float)
        if self._segment_clear(start, goal):
            self._path = [goal.copy()]
            self._path_index = 0
            return
        start_node = self._nearest_clear_node(start)
        goal_node = self._nearest_clear_node(goal)
        open_heap: list[tuple[float, int, tuple[int, int, int]]] = []
        counter = 0
        heapq.heappush(open_heap, (0.0, counter, start_node))
        came_from: dict[tuple[int, int, int], tuple[int, int, int]] = {}
        cost = {start_node: 0.0}
        closed: set[tuple[int, int, int]] = set()
        # Six-connected motion avoids diagonal corner cutting.  Since every
        # inflated obstacle is wider than one grid interval, clear endpoints
        # make these short axis-aligned edges clear as well.
        offsets = [(-1, 0, 0), (1, 0, 0), (0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1)]
        occupied_cache: dict[tuple[int, int, int], bool] = {}
        expansions = 0
        while open_heap and expansions < self._max_astar_expansions:
            _, _, current = heapq.heappop(open_heap)
            if current in closed:
                continue
            closed.add(current)
            expansions += 1
            if current == goal_node:
                break
            current_point = self._grid.point(current)
            for offset in offsets:
                neighbor = tuple(current[index] + offset[index] for index in range(3))
                if not self._grid.contains(neighbor) or neighbor in closed:
                    continue
                neighbor_point = self._grid.point(neighbor)
                occupied = occupied_cache.get(neighbor)
                if occupied is None:
                    occupied = self._occupied(neighbor_point)
                    occupied_cache[neighbor] = occupied
                if occupied:
                    continue
                next_cost = cost[current] + float(np.linalg.norm(neighbor_point - current_point))
                if next_cost + 1e-12 >= cost.get(neighbor, math.inf):
                    continue
                cost[neighbor] = next_cost
                came_from[neighbor] = current
                heuristic = float(np.linalg.norm(neighbor_point - self._grid.point(goal_node)))
                counter += 1
                heapq.heappush(open_heap, (next_cost + heuristic, counter, neighbor))
        if goal_node not in closed:
            raise RuntimeError("bounded A* could not find a collision-free waypoint path")
        nodes = [goal_node]
        while nodes[-1] != start_node:
            nodes.append(came_from[nodes[-1]])
        nodes.reverse()
        raw = [start.copy()] + [self._grid.point(node) for node in nodes[1:]] + [goal.copy()]
        # Greedy line-of-sight pruning retains inflated-geometry guarantees.
        smoothed = [raw[0]]
        index = 0
        while index < len(raw) - 1:
            next_index = len(raw) - 1
            while next_index > index + 1 and not self._segment_clear(raw[index], raw[next_index]):
                next_index -= 1
            smoothed.append(raw[next_index])
            index = next_index
        self._path = [point.copy() for point in smoothed[1:]]
        self._path_index = 0

    def _path_velocity(self, position: np.ndarray, velocity: np.ndarray, goal: np.ndarray) -> np.ndarray:
        if self._completed or self._mode == "hold":
            error = goal - position
            return np.clip(1.25 * error - 0.35 * velocity, -1.1, 1.1)
        if not self._path:
            self._plan_to(goal)
        while self._path_index < len(self._path) - 1:
            node = self._path[self._path_index]
            if np.linalg.norm(position - node) > 0.52:
                break
            self._path_index += 1
        node = self._path[min(self._path_index, len(self._path) - 1)]
        if not self._segment_clear(position, node) and self._replan_cooldown <= 0.0:
            self._plan_to(goal)
            self._replan_cooldown = 1.5
            node = self._path[0]
        error = node - position
        distance = float(np.linalg.norm(error))
        if distance < 1e-9:
            return -0.4 * velocity
        goal_distance = float(np.linalg.norm(goal - position))
        speed = min(self.cruise_speed, 0.38 + 0.95 * goal_distance, 0.38 + 1.15 * distance)
        desired = error * (speed / distance)
        # Leave attitude/thrust margin for simultaneous horizontal tracking.
        desired[2] = float(np.clip(1.15 * error[2], -0.72, 0.72))
        return desired

    def _dynamic_avoidance(
        self,
        position: np.ndarray,
        velocity: np.ndarray,
        goal_velocity: np.ndarray,
        dt: float,
    ) -> np.ndarray:
        state = self.env.interactive_obstacle_state
        if not bool(state["enabled"]):
            self._avoidance_active = False
            self._last_obstacle_position = None
            self._obstacle_velocity[:] = 0.0
            return goal_velocity
        obstacle = np.asarray(state["position"], dtype=float)
        if self._last_obstacle_position is not None:
            measured = (obstacle - self._last_obstacle_position) / dt
            self._obstacle_velocity = 0.55 * self._obstacle_velocity + 0.45 * measured
        self._last_obstacle_position = obstacle.copy()
        relative = position - obstacle
        distance = float(np.linalg.norm(relative))
        if distance < 1e-8:
            relative = np.array([1.0, 0.0, 0.0])
            distance = 1e-8
        away = relative / distance
        relative_velocity = velocity - self._obstacle_velocity
        time_to_closest = float(np.clip(-np.dot(relative, relative_velocity) / max(np.dot(relative_velocity, relative_velocity), 1e-8), 0.0, 2.2))
        closest = relative + relative_velocity * time_to_closest
        closest_distance = float(np.linalg.norm(closest))
        trigger = 2.45
        predictive = time_to_closest > 0.05 and closest_distance < 1.35
        self._avoidance_active = bool(distance < trigger or predictive)
        if not self._avoidance_active:
            return goal_velocity

        predicted_away = closest / max(closest_distance, 1e-8) if predictive else away
        vertical_threat = abs(predicted_away[2]) > 0.72
        if vertical_threat:
            tangent = np.array([1.0, 0.0, 0.0])
        else:
            tangent = np.array([-predicted_away[1], predicted_away[0], 0.0])
            tangent /= max(float(np.linalg.norm(tangent)), 1e-8)
            if np.dot(tangent, goal_velocity) < 0.0:
                tangent *= -1.0
        proximity = float(np.clip((trigger - distance) / (trigger - 0.78), 0.0, 1.0))
        if predictive:
            proximity = max(proximity, float(np.clip((1.35 - closest_distance) / 1.0, 0.0, 1.0)))
        escape_speed = 1.55 + 0.55 * proximity
        if vertical_threat:
            # The vehicle's vertical envelope barely exceeds the sphere's
            # maximum speed.  Escape laterally instead of racing it toward the
            # floor or ceiling.
            escape = predicted_away * 0.30 + tangent * (1.72 + 0.30 * proximity)
        else:
            escape = predicted_away * escape_speed + tangent * (0.55 + 0.35 * proximity)
        # Keep a weak route/hold term so avoidance rejoins rather than latching.
        desired = escape + 0.18 * goal_velocity
        horizontal = float(np.linalg.norm(desired[:2]))
        if horizontal > 2.15:
            desired[:2] *= 2.15 / horizontal
        desired[2] = float(np.clip(desired[2], -0.72, 0.72))
        if self._segment_clear(position, position + desired * 0.70):
            return desired
        # A dynamic avoidance vector is not allowed to tunnel into privileged
        # static geometry.  Select a clear tangent/vertical alternative.
        candidates = [
            tangent * 1.85 + predicted_away * 0.35,
            -tangent * 1.85 + predicted_away * 0.35,
            predicted_away * 1.7,
            np.array([0.0, 0.0, 0.72]),
            np.array([0.0, 0.0, -0.72]),
            goal_velocity,
        ]
        clear = [candidate for candidate in candidates if self._segment_clear(position, position + candidate * 0.70)]
        if not clear:
            return np.zeros(3, dtype=float)
        return max(clear, key=lambda candidate: float(np.dot(candidate, desired)))

    def _intent_from_world_velocity(
        self, desired: np.ndarray, position: np.ndarray, sensors: SensorFrame
    ) -> ActionIntent:
        quat = np.asarray(sensors.orientation, dtype=float)
        # MuJoCo quaternion is w,x,y,z.  Only heading is needed for the adapter's
        # egocentric ActionIntent boundary.
        yaw = math.atan2(
            2.0 * (quat[0] * quat[3] + quat[1] * quat[2]),
            1.0 - 2.0 * (quat[2] ** 2 + quat[3] ** 2),
        )
        c, s = math.cos(yaw), math.sin(yaw)
        body_x = c * desired[0] + s * desired[1]
        body_y = -s * desired[0] + c * desired[1]
        urgency = 0.85 if self._avoidance_active else 0.55
        scale = 0.65 + 0.35 * urgency
        adapter = self.env.adapter
        horizontal_denominator = adapter.max_horizontal_speed * adapter.speed_multiplier * scale
        vertical_denominator = adapter.max_climb_speed * min(adapter.speed_multiplier, 1.0) * scale
        horizontal = np.array([body_x, body_y], dtype=float) / max(horizontal_denominator, 1e-8)
        norm = float(np.linalg.norm(horizontal))
        if norm > 1.0:
            horizontal /= norm
        vertical = float(np.clip(desired[2] / max(vertical_denominator, 1e-8), -1.0, 1.0))
        # Translation is already transformed through the current body heading.
        # Keeping yaw neutral leaves maximum attitude authority for fast sphere
        # escape and avoids coupling route direction to vehicle nose direction.
        yaw_intent = 0.0
        return ActionIntent(
            forward=float(horizontal[0]),
            lateral=float(horizontal[1]),
            vertical=vertical,
            yaw=yaw_intent,
            urgency=urgency,
        )


__all__ = ["NavigationController"]
