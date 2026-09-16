"""MuJoCo quadrotor embodiment for Experiment 01.

The public boundary of this module is deliberately body independent:
``ActionIntent`` enters and ``SensorFrame`` leaves.  Drone-specific command
conversion and motor control live behind that boundary and are exposed as
separate classes so another embodiment can replace them.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable

import mujoco
import numpy as np

from .interfaces import ActionIntent, RAY_NAMES, SensorFrame


_UP = np.array([0.0, 0.0, 1.0])
_RAY_BODY = np.array(
    [
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [1.0, -1.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
        [-1.0, 0.0, 0.0],
    ],
    dtype=float,
)
_RAY_BODY /= np.linalg.norm(_RAY_BODY, axis=1, keepdims=True)


def _clip_norm(vector: np.ndarray, maximum: float) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    return vector if norm <= maximum or norm == 0.0 else vector * (maximum / norm)


def _yaw_from_rotation(rotation: np.ndarray) -> float:
    return math.atan2(float(rotation[1, 0]), float(rotation[0, 0]))


def _vee(skew: np.ndarray) -> np.ndarray:
    return np.array([skew[2, 1], skew[0, 2], skew[1, 0]])


@dataclass(frozen=True)
class Obstacle:
    """Serializable obstacle metadata, expressed in world coordinates."""

    name: str
    kind: str
    position: tuple[float, float, float]
    size: tuple[float, ...]
    category: str = "generic"


@dataclass(frozen=True)
class DroneCommand:
    """Drone-side interpretation of a morphology-neutral action."""

    desired_velocity_world: np.ndarray
    desired_altitude: float
    desired_yaw_rate: float
    urgency: float


class DroneAdapter:
    """Convert egocentric action intent to metric drone commands.

    Horizontal intent is interpreted in the current heading frame.  Vertical
    intent changes an altitude reference as well as requesting vertical
    velocity; neither motor layout nor MuJoCo state leaks through this class.
    """

    def __init__(
        self,
        max_horizontal_speed: float = 2.0,
        max_climb_speed: float = 1.1,
        max_yaw_rate: float = 1.5,
        altitude_limits: tuple[float, float] = (0.11, 4.65),
    ) -> None:
        self.max_horizontal_speed = float(max_horizontal_speed)
        self.max_climb_speed = float(max_climb_speed)
        self.max_yaw_rate = float(max_yaw_rate)
        self.altitude_limits = altitude_limits
        self._speed_multiplier = 1.0
        self.altitude_reference = 1.2

    @property
    def speed_multiplier(self) -> float:
        """Manual physical speed envelope, independent of neural intent."""

        return self._speed_multiplier

    @speed_multiplier.setter
    def speed_multiplier(self, value: float) -> None:
        if isinstance(value, (bool, np.bool_)):
            raise ValueError("speed_multiplier must be finite and in [0.25, 1.5]")
        try:
            multiplier = float(value)
        except (TypeError, ValueError) as error:
            raise ValueError("speed_multiplier must be finite and in [0.25, 1.5]") from error
        if not np.isfinite(multiplier) or not 0.25 <= multiplier <= 1.5:
            raise ValueError("speed_multiplier must be finite and in [0.25, 1.5]")
        self._speed_multiplier = multiplier

    def reset(self, altitude: float = 1.2) -> None:
        self.altitude_reference = float(np.clip(altitude, *self.altitude_limits))

    def command(self, action: ActionIntent, sensors: SensorFrame, dt: float) -> DroneCommand:
        quat = np.asarray(sensors.orientation, dtype=float)
        rotation = np.empty(9, dtype=float)
        mujoco.mju_quat2Mat(rotation, quat)
        rotation = rotation.reshape(3, 3)
        yaw = _yaw_from_rotation(rotation)
        speed_scale = 0.65 + 0.35 * max(0.0, float(action.urgency))
        c, s = math.cos(yaw), math.sin(yaw)
        body_xy = np.array([action.forward, action.lateral], dtype=float)
        world_xy = np.array([c * body_xy[0] - s * body_xy[1], s * body_xy[0] + c * body_xy[1]])
        world_xy = (
            _clip_norm(world_xy, 1.0)
            * self.max_horizontal_speed
            * speed_scale
            * self.speed_multiplier
        )
        # Low multipliers slow all motion.  Values above one do not accelerate
        # climb/descent, preserving the tested altitude and landing envelope.
        vertical_multiplier = min(self.speed_multiplier, 1.0)
        desired_vz = float(action.vertical) * self.max_climb_speed * speed_scale * vertical_multiplier
        self.altitude_reference = float(
            np.clip(self.altitude_reference + desired_vz * dt, *self.altitude_limits)
        )
        return DroneCommand(
            desired_velocity_world=np.array([world_xy[0], world_xy[1], desired_vz]),
            desired_altitude=self.altitude_reference,
            desired_yaw_rate=(
                float(action.yaw) * self.max_yaw_rate * speed_scale * self.speed_multiplier
            ),
            urgency=float(action.urgency),
        )


class QuadrotorController:
    """Cascaded velocity/altitude and geometric attitude controller."""

    def __init__(
        self,
        mass: float = 1.0,
        inertia: Iterable[float] = (0.018, 0.018, 0.032),
        arm: float = 0.23,
        yaw_moment_ratio: float = 0.018,
        max_rotor_thrust: float = 8.0,
    ) -> None:
        self.mass = float(mass)
        self.inertia = np.asarray(tuple(inertia), dtype=float)
        self.max_rotor_thrust = float(max_rotor_thrust)
        # Rotor order: front-left, front-right, rear-right, rear-left.
        x = np.array([arm, arm, -arm, -arm])
        y = np.array([arm, -arm, -arm, arm])
        spin = np.array([1.0, -1.0, 1.0, -1.0])
        self._allocation = np.vstack((np.ones(4), y, -x, spin * yaw_moment_ratio))
        self._allocation_inverse = np.linalg.inv(self._allocation)
        self.yaw_reference = 0.0
        self.k_velocity = np.array([2.2, 2.2, 3.0])
        self.k_altitude = 4.5
        self.k_rotation = np.array([5.2, 5.2, 1.7])
        self.k_angular = np.array([0.32, 0.32, 0.22])
        self.max_horizontal_acceleration = 5.0

    def reset(self, rotation: np.ndarray | None = None) -> None:
        self.yaw_reference = 0.0 if rotation is None else _yaw_from_rotation(rotation)

    def motor_thrusts(
        self,
        command: DroneCommand,
        position: np.ndarray,
        velocity_world: np.ndarray,
        rotation: np.ndarray,
        angular_velocity_body: np.ndarray,
        dt: float,
    ) -> np.ndarray:
        self.yaw_reference += float(command.desired_yaw_rate) * dt

        velocity_error = np.asarray(command.desired_velocity_world) - velocity_world
        acceleration = self.k_velocity * velocity_error
        acceleration[2] += self.k_altitude * (command.desired_altitude - position[2])
        acceleration[:2] = _clip_norm(acceleration[:2], self.max_horizontal_acceleration)
        acceleration[2] = float(np.clip(acceleration[2], -7.0, 7.0))
        desired_force = self.mass * (acceleration + 9.81 * _UP)

        desired_up = desired_force / max(float(np.linalg.norm(desired_force)), 1e-9)
        heading = np.array([math.cos(self.yaw_reference), math.sin(self.yaw_reference), 0.0])
        desired_left = np.cross(desired_up, heading)
        if np.linalg.norm(desired_left) < 1e-6:
            desired_left = np.array([-math.sin(self.yaw_reference), math.cos(self.yaw_reference), 0.0])
        desired_left /= np.linalg.norm(desired_left)
        desired_forward = np.cross(desired_left, desired_up)
        desired_rotation = np.column_stack((desired_forward, desired_left, desired_up))

        rotation_error = 0.5 * _vee(desired_rotation.T @ rotation - rotation.T @ desired_rotation)
        desired_omega = np.array([0.0, 0.0, command.desired_yaw_rate])
        angular_error = angular_velocity_body - rotation.T @ desired_rotation @ desired_omega
        moment = -self.k_rotation * rotation_error - self.k_angular * angular_error
        moment += np.cross(angular_velocity_body, self.inertia * angular_velocity_body)

        collective = max(0.0, float(np.dot(desired_force, rotation[:, 2])))
        wrench = np.array([collective, moment[0], moment[1], moment[2]])
        thrusts = self._allocation_inverse @ wrench
        return np.clip(thrusts, 0.0, self.max_rotor_thrust)


class DroneEnvironment:
    """Headless MuJoCo room containing one controlled quadrotor."""

    room_size = (20.0, 20.0, 5.0)
    ray_range = 8.0
    collision_separation_debounce = 0.25
    interactive_obstacle_radius = 0.45
    interactive_obstacle_speed = 1.5
    interactive_obstacle_initial = np.array([6.0, 0.0, 1.2])
    start_position = np.array([0.0, 0.0, 1.2])
    dock_position = np.array([-7.2, -7.2, 0.035])

    def __init__(
        self,
        seed: int = 0,
        obstacles: bool = True,
        physics_dt: float = 0.005,
        battery: float = 1.0,
        layout: str = "mixed",
        obstacle_count: int = 24,
        flight_profile: str = "standard",
        interactive_obstacle: bool = False,
    ) -> None:
        if physics_dt <= 0 or not np.isfinite(physics_dt):
            raise ValueError("physics_dt must be finite and positive")
        if not 0.0 <= battery <= 1.0:
            raise ValueError("battery must be in [0, 1]")
        if layout not in {"mixed", "warehouse", "slalom"}:
            raise ValueError("layout must be 'mixed', 'warehouse', or 'slalom'")
        if flight_profile not in {"standard", "agile"}:
            raise ValueError("flight_profile must be 'standard' or 'agile'")
        if isinstance(obstacle_count, bool) or int(obstacle_count) != obstacle_count or obstacle_count < 0:
            raise ValueError("obstacle_count must be a non-negative integer")
        self.physics_dt = float(physics_dt)
        self._obstacles_enabled = bool(obstacles)
        self.layout = str(layout)
        self.obstacle_count = int(obstacle_count)
        self.flight_profile = str(flight_profile)
        self.interactive_obstacle = bool(interactive_obstacle)
        self._interactive_obstacle_target = (
            self.interactive_obstacle_initial.astype(float, copy=True)
            if self.interactive_obstacle else np.zeros(3, dtype=float)
        )
        self._interactive_mocap_id = -1
        self._initial_battery = float(battery)
        self._seed = int(seed)
        self._rng = np.random.default_rng(self._seed)
        if self.flight_profile == "agile":
            self.adapter = DroneAdapter(
                max_horizontal_speed=4.0,
                max_climb_speed=1.6,
                max_yaw_rate=2.5,
            )
        else:
            self.adapter = DroneAdapter()
        self.controller = QuadrotorController()
        if self.flight_profile == "agile":
            self.controller.k_velocity[:2] = 3.2
            self.controller.max_horizontal_acceleration = 7.0
        self.model: mujoco.MjModel
        self.data: mujoco.MjData
        self.model_xml = ""
        self.obstacles: tuple[Obstacle, ...] = ()
        self.collision_count = 0
        self.crashed = False
        self.charging = False
        self.charging_success = 0
        self.battery_consumption = 0.0
        self.battery = self._initial_battery
        self._was_charging = False
        self._contact_active = False
        self._contact_geom_ids: set[int] = set()
        self._contact_free_time = self.collision_separation_debounce
        self._closed = False
        self.reset(seed=seed)

    @property
    def position(self) -> np.ndarray:
        return self.data.qpos[:3].copy()

    @property
    def velocity(self) -> np.ndarray:
        return self.data.qvel[:3].copy()

    @property
    def interactive_obstacle_state(self) -> dict[str, object]:
        if not self.interactive_obstacle:
            return {
                "enabled": False,
                "position": [0.0, 0.0, 0.0],
                "target": [0.0, 0.0, 0.0],
                "radius": self.interactive_obstacle_radius,
            }
        return {
            "enabled": True,
            "position": self.data.mocap_pos[self._interactive_mocap_id].astype(float).tolist(),
            "target": self._interactive_obstacle_target.astype(float).tolist(),
            "radius": self.interactive_obstacle_radius,
        }

    def set_obstacle_target(self, position) -> None:
        raw = np.asarray(position, dtype=object)
        if raw.shape != (3,) or any(
            isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, float, np.integer, np.floating))
            for value in raw
        ):
            raise ValueError("obstacle target must contain three non-boolean finite numbers")
        try:
            target = raw.astype(float)
        except (TypeError, ValueError) as error:
            raise ValueError("obstacle target must contain three non-boolean finite numbers") from error
        if not np.all(np.isfinite(target)):
            raise ValueError("obstacle target must contain three non-boolean finite numbers")
        if not (-9.0 <= target[0] <= 9.0 and -9.0 <= target[1] <= 9.0 and 0.5 <= target[2] <= 4.5):
            raise ValueError("obstacle target must be within x/y [-9,9] and z [0.5,4.5]")
        if not self.interactive_obstacle:
            raise RuntimeError("interactive obstacle is disabled")
        self._interactive_obstacle_target = target.copy()

    def _sample_obstacles(self) -> tuple[Obstacle, ...]:
        if not self._obstacles_enabled:
            return ()
        target = self.obstacle_count
        if target == 0:
            return ()

        result: list[Obstacle] = []
        occupied: list[tuple[np.ndarray, float]] = []
        warehouse_slots = [
            np.array([x, y], dtype=float)
            for x in (-7.2, -4.6, -2.6, 2.6, 4.6, 7.2)
            for y in (-5.8, -3.0, 3.0, 5.8)
        ]
        slalom_slots = [
            np.array([x, (2.5 if index % 2 else -2.5)], dtype=float)
            for index, x in enumerate(np.linspace(-7.4, 7.4, 10))
        ] + [
            np.array([(2.5 if index % 2 else -2.5), y], dtype=float)
            for index, y in enumerate(np.linspace(-7.2, 7.2, 9))
        ]
        if self.layout == "warehouse":
            self._rng.shuffle(warehouse_slots)
            slots = warehouse_slots
        elif self.layout == "slalom":
            jitter = self._rng.uniform(-0.22, 0.22, size=(len(slalom_slots), 2))
            slots = [point + delta for point, delta in zip(slalom_slots, jitter)]
        else:
            slots = []

        def clear(point: np.ndarray, radius: float) -> bool:
            if np.linalg.norm(point - self.start_position[:2]) < 2.2 + radius:
                return False
            if np.linalg.norm(point - self.dock_position[:2]) < 1.5 + radius:
                return False
            if np.any(np.abs(point) + radius > 8.7):
                return False
            return all(np.linalg.norm(point - other) >= radius + other_radius + 0.38
                       for other, other_radius in occupied)

        def place(radius: float) -> np.ndarray:
            while slots:
                candidate = slots.pop()
                if clear(candidate, radius):
                    occupied.append((candidate.copy(), radius))
                    return candidate
            for _ in range(5000):
                candidate = self._rng.uniform(-8.0, 8.0, size=2)
                if clear(candidate, radius):
                    occupied.append((candidate.copy(), radius))
                    return candidate
            raise RuntimeError("could not place requested obstacles without blocking protected zones")

        # Each gate is three real collision geoms.  The opening is about 1.9 m
        # wide and 2.35-2.7 m high, ample for the 0.32 m hull.
        gate_count = min(3, target // 3)
        non_gate_count = target - 3 * gate_count
        if self.layout == "mixed":
            categories = (
                ["pillar_thin"] * 3 + ["pillar_thick"] * 2 + ["low_box"] * 3
                + ["tall_box"] * 2 + ["partition_wall"] * 2 + ["overhead_beam"] * 3
            )
        elif self.layout == "warehouse":
            categories = (
                ["low_box"] * 4 + ["tall_box"] * 3 + ["partition_wall"] * 4
                + ["overhead_beam"] * 3 + ["pillar_thick"]
            )
        else:
            categories = (
                ["pillar_thin"] * 5 + ["pillar_thick"] * 3 + ["low_box"] * 2
                + ["partition_wall"] * 2 + ["overhead_beam"] * 3
            )
        category_cycle = categories or ["pillar_thin"]

        for index in range(non_gate_count):
            category = category_cycle[index % len(category_cycle)]
            if category == "pillar_thin":
                radius = float(self._rng.uniform(0.16, 0.26))
                half_height = float(self._rng.uniform(0.65, 1.65))
                point = place(radius)
                result.append(Obstacle(
                    f"pillar_thin_{index}", "cylinder",
                    (float(point[0]), float(point[1]), half_height),
                    (radius, half_height), category,
                ))
            elif category == "pillar_thick":
                radius = float(self._rng.uniform(0.38, 0.62))
                half_height = float(self._rng.uniform(0.8, 1.9))
                point = place(radius)
                result.append(Obstacle(
                    f"pillar_thick_{index}", "cylinder",
                    (float(point[0]), float(point[1]), half_height),
                    (radius, half_height), category,
                ))
            elif category == "low_box":
                sx, sy = self._rng.uniform(0.35, 0.75, size=2)
                sz = float(self._rng.uniform(0.18, 0.42))
                point = place(float(np.hypot(sx, sy)))
                result.append(Obstacle(
                    f"low_box_{index}", "box", (float(point[0]), float(point[1]), sz),
                    (float(sx), float(sy), sz), category,
                ))
            elif category == "tall_box":
                sx, sy = self._rng.uniform(0.35, 0.7, size=2)
                sz = float(self._rng.uniform(0.9, 1.8))
                point = place(float(np.hypot(sx, sy)))
                result.append(Obstacle(
                    f"tall_box_{index}", "box", (float(point[0]), float(point[1]), sz),
                    (float(sx), float(sy), sz), category,
                ))
            elif category == "partition_wall":
                long = float(self._rng.uniform(0.9, 1.45))
                vertical = bool(self._rng.integers(0, 2))
                sx, sy = ((0.13, long) if vertical else (long, 0.13))
                sz = float(self._rng.uniform(0.65, 1.15))
                point = place(float(np.hypot(sx, sy)))
                result.append(Obstacle(
                    f"partition_wall_{index}", "box", (float(point[0]), float(point[1]), sz),
                    (sx, sy, sz), category,
                ))
            else:  # overhead_beam: a real under/over decision without a roof.
                long = float(self._rng.uniform(0.8, 1.25))
                vertical = bool(self._rng.integers(0, 2))
                sx, sy = ((0.16, long) if vertical else (long, 0.16))
                sz = float(self._rng.uniform(0.14, 0.22))
                z = float(self._rng.uniform(2.35, 3.45))
                point = place(float(np.hypot(sx, sy)))
                result.append(Obstacle(
                    f"overhead_beam_{index}", "box", (float(point[0]), float(point[1]), z),
                    (sx, sy, sz), category,
                ))

        for gate_index in range(gate_count):
            point = place(1.5)
            span_y = bool((gate_index + (0 if self.layout == "warehouse" else int(self._rng.integers(0, 2)))) % 2)
            half_opening = float(self._rng.uniform(1.08, 1.24))
            post_half = 0.16
            post_height = float(self._rng.uniform(1.18, 1.36))
            beam_half_height = 0.16
            beam_z = 2.0 * post_height + beam_half_height
            for side_index, sign in enumerate((-1.0, 1.0)):
                offset = np.array([0.0, sign * half_opening]) if span_y else np.array([sign * half_opening, 0.0])
                post_point = point + offset
                result.append(Obstacle(
                    f"gate_{gate_index}_post_{side_index}", "box",
                    (float(post_point[0]), float(post_point[1]), post_height),
                    (post_half, post_half, post_height), "gate_post",
                ))
            sx, sy = ((0.18, half_opening + post_half) if span_y else (half_opening + post_half, 0.18))
            result.append(Obstacle(
                f"gate_{gate_index}_beam", "box",
                (float(point[0]), float(point[1]), beam_z),
                (sx, sy, beam_half_height), "gate_beam",
            ))

        return tuple(result[:target])

    def _xml(self) -> str:
        obstacle_xml = []
        palette = {
            "pillar_thin": "0.18 0.78 0.88 1", "pillar_thick": "0.24 0.50 0.92 1",
            "low_box": "1.00 0.70 0.18 1", "tall_box": "0.94 0.34 0.24 1",
            "partition_wall": "0.68 0.40 0.88 1", "overhead_beam": "0.24 0.82 0.46 1",
            "gate_post": "0.12 0.72 0.68 1", "gate_beam": "0.20 0.90 0.82 1",
        }
        for obstacle in self.obstacles:
            size = " ".join(f"{value:.8g}" for value in obstacle.size)
            pos = " ".join(f"{value:.8g}" for value in obstacle.position)
            rgba = palette.get(obstacle.category, "0.31 0.37 0.43 1")
            obstacle_xml.append(
                f'<geom name="{obstacle.name}" type="{obstacle.kind}" pos="{pos}" size="{size}" '
                f'rgba="{rgba}" friction="0.8 0.02 0.002"/>'
            )
        obstacles = "\n".join(obstacle_xml)
        interactive_obstacle = ""
        if self.interactive_obstacle:
            initial = " ".join(f"{value:.8g}" for value in self.interactive_obstacle_initial)
            interactive_obstacle = f"""
    <body name="interactive_obstacle" mocap="true" pos="{initial}">
      <geom name="interactive_obstacle_geom" type="sphere" size="{self.interactive_obstacle_radius:.8g}"
            rgba="1.0 0.30 0.62 1" friction="0.8 0.02 0.002"/>
    </body>"""
        return f"""
<mujoco model="cross_embodiment_quadrotor">
  <compiler angle="radian" inertiafromgeom="false"/>
  <option timestep="{self.physics_dt:.12g}" gravity="0 0 -9.81" integrator="RK4" cone="elliptic"/>
  <visual>
    <headlight ambient="0.45 0.45 0.45" diffuse="0.7 0.7 0.7" specular="0.2 0.2 0.2"/>
    <rgba haze="0.18 0.22 0.28 1"/>
  </visual>
  <default>
    <geom solref="0.01 1" solimp="0.95 0.99 0.001" friction="0.8 0.02 0.002"/>
  </default>
  <worldbody>
    <light directional="true" castshadow="false" pos="0 0 4.8" dir="0 0 -1" diffuse="0.95 0.95 0.92"/>
    <light directional="true" castshadow="false" pos="-7 -6 4" dir="0.7 0.6 -1" diffuse="0.55 0.62 0.78"/>
    <light directional="true" castshadow="false" pos="7 6 3.5" dir="-0.7 -0.6 -0.8" diffuse="0.70 0.58 0.48"/>
    <geom name="floor" type="plane" pos="0 0 0" size="10 10 0.1" rgba="0.78 0.81 0.85 1"/>
    <geom name="ceiling" type="box" pos="0 0 5.05" size="10 10 0.05" group="3" rgba="0.8 0.82 0.85 0.05"/>
    <geom name="wall_east" type="box" pos="10.05 0 2.5" size="0.05 10 2.5" rgba="0.72 0.76 0.82 1"/>
    <geom name="wall_west" type="box" pos="-10.05 0 2.5" size="0.05 10 2.5" rgba="0.72 0.76 0.82 1"/>
    <geom name="wall_north" type="box" pos="0 10.05 2.5" size="10 0.05 2.5" rgba="0.72 0.76 0.82 1"/>
    <geom name="wall_south" type="box" pos="0 -10.05 2.5" size="10 0.05 2.5" rgba="0.72 0.76 0.82 1"/>
    <geom name="dock" type="cylinder" pos="{self.dock_position[0]} {self.dock_position[1]} 0.025"
          size="0.72 0.025" rgba="0.15 0.65 0.35 1" friction="1.0 0.02 0.002"/>
    {obstacles}{interactive_obstacle}
    <body name="drone" pos="0 0 1.2">
      <freejoint name="drone_free"/>
      <inertial pos="0 0 0" mass="1" diaginertia="0.018 0.018 0.032"/>
      <geom name="drone_collision" type="box" size="0.16 0.16 0.055" rgba="0.18 0.24 0.34 1"/>
      <geom type="capsule" fromto="-0.28 -0.28 0 0.28 0.28 0" size="0.012" mass="0"
            contype="0" conaffinity="0" rgba="0.2 0.25 0.3 1"/>
      <geom type="capsule" fromto="-0.28 0.28 0 0.28 -0.28 0" size="0.012" mass="0"
            contype="0" conaffinity="0" rgba="0.2 0.25 0.3 1"/>
      <site name="imu" pos="0 0 0" size="0.01" rgba="0 0 0 0"/>
      <site name="rotor_fl" pos="0.23 0.23 0" size="0.055 0.006" type="cylinder" rgba="0.1 0.4 0.9 1"/>
      <site name="rotor_fr" pos="0.23 -0.23 0" size="0.055 0.006" type="cylinder" rgba="0.9 0.3 0.1 1"/>
      <site name="rotor_rr" pos="-0.23 -0.23 0" size="0.055 0.006" type="cylinder" rgba="0.1 0.4 0.9 1"/>
      <site name="rotor_rl" pos="-0.23 0.23 0" size="0.055 0.006" type="cylinder" rgba="0.9 0.3 0.1 1"/>
    </body>
  </worldbody>
  <actuator>
    <general name="motor_fl" site="rotor_fl" gear="0 0 1 0 0 0.018" ctrlrange="0 8"/>
    <general name="motor_fr" site="rotor_fr" gear="0 0 1 0 0 -0.018" ctrlrange="0 8"/>
    <general name="motor_rr" site="rotor_rr" gear="0 0 1 0 0 0.018" ctrlrange="0 8"/>
    <general name="motor_rl" site="rotor_rl" gear="0 0 1 0 0 -0.018" ctrlrange="0 8"/>
  </actuator>
  <sensor>
    <framequat name="orientation" objtype="body" objname="drone"/>
    <gyro name="gyro" site="imu"/>
    <accelerometer name="accelerometer" site="imu"/>
  </sensor>
</mujoco>
"""

    def reset(self, seed: int | None = None) -> SensorFrame:
        if seed is not None:
            self._seed = int(seed)
            self._rng = np.random.default_rng(self._seed)
        self.obstacles = self._sample_obstacles()
        self.model_xml = self._xml()
        self.model = mujoco.MjModel.from_xml_string(self.model_xml)
        self.data = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, self.data)
        self._interactive_obstacle_target = (
            self.interactive_obstacle_initial.astype(float, copy=True)
            if self.interactive_obstacle else np.zeros(3, dtype=float)
        )
        if self.interactive_obstacle:
            obstacle_body_id = mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_BODY, "interactive_obstacle"
            )
            self._interactive_mocap_id = int(self.model.body_mocapid[obstacle_body_id])
            self.data.mocap_pos[self._interactive_mocap_id] = self.interactive_obstacle_initial
        else:
            self._interactive_mocap_id = -1
        self._drone_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "drone")
        self._drone_geom_ids = {
            geom_id for geom_id in range(self.model.ngeom) if int(self.model.geom_bodyid[geom_id]) == self._drone_body_id
        }
        self._floor_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        self._ceiling_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "ceiling")
        self._dock_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "dock")
        self.adapter.reset(self.start_position[2])
        self.controller.reset(np.eye(3))
        self.collision_count = 0
        self.crashed = False
        self.charging = False
        self.charging_success = 0
        self.battery_consumption = 0.0
        self.battery = self._initial_battery
        self._was_charging = False
        self._contact_active = False
        self._contact_geom_ids = set()
        self._contact_free_time = self.collision_separation_debounce
        self._closed = False
        return self.observe()

    def _rotation(self) -> np.ndarray:
        return self.data.xmat[self._drone_body_id].reshape(3, 3).copy()

    def _sensor(self, name: str) -> np.ndarray:
        sensor_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, name)
        address = int(self.model.sensor_adr[sensor_id])
        dimension = int(self.model.sensor_dim[sensor_id])
        return self.data.sensordata[address : address + dimension].copy()

    def _ray_distances(self) -> np.ndarray:
        origin = self.position
        rotation = self._rotation()
        distances = np.full(len(RAY_NAMES), self.ray_range, dtype=float)
        geomgroup = np.ones(6, dtype=np.uint8)
        geom_id = np.empty(1, dtype=np.int32)
        for index, direction_body in enumerate(_RAY_BODY):
            direction_world = rotation @ direction_body
            distance = mujoco.mj_ray(
                self.model,
                self.data,
                origin,
                direction_world,
                geomgroup,
                1,
                self._drone_body_id,
                geom_id,
            )
            if distance >= 0.0:
                distances[index] = min(float(distance), self.ray_range)
        return distances

    def _drone_touches(self, target_geom_id: int) -> bool:
        for index in range(self.data.ncon):
            contact = self.data.contact[index]
            geom1, geom2 = int(contact.geom1), int(contact.geom2)
            if target_geom_id == geom1 and geom2 in self._drone_geom_ids:
                return True
            if target_geom_id == geom2 and geom1 in self._drone_geom_ids:
                return True
        return False

    def _at_dock(self) -> bool:
        horizontal = float(np.linalg.norm(self.position[:2] - self.dock_position[:2]))
        slow = float(np.linalg.norm(self.velocity)) < 0.30
        upright = self._rotation()[2, 2] > 0.9
        # The collision hull bottom is 5.5 cm below the centre and the pad top
        # is at 5 cm.  This tolerance permits contact settling but rejects a
        # vehicle merely hovering over the beacon.
        landed = self.position[2] < 0.135 and self._drone_touches(self._dock_geom_id)
        return horizontal < 0.68 and slow and upright and landed

    def _update_contacts(self, elapsed: float = 0.0) -> bool:
        collision = False
        contact_geom_ids: set[int] = set()
        intentional_landing = self._at_dock()
        for index in range(self.data.ncon):
            contact = self.data.contact[index]
            geom1, geom2 = int(contact.geom1), int(contact.geom2)
            if geom1 not in self._drone_geom_ids and geom2 not in self._drone_geom_ids:
                continue
            other = geom2 if geom1 in self._drone_geom_ids else geom1
            if intentional_landing and other in (self._floor_geom_id, self._dock_geom_id):
                continue
            collision = True
            contact_geom_ids.add(other)
        if collision:
            if not self._contact_active:
                self.collision_count += 1
                self._contact_active = True
            self._contact_free_time = 0.0
        else:
            self._contact_free_time = min(
                self.collision_separation_debounce,
                self._contact_free_time + max(0.0, float(elapsed)),
            )
            if self._contact_free_time >= self.collision_separation_debounce:
                self._contact_active = False
        self._contact_geom_ids = contact_geom_ids
        return collision

    def observe(self) -> SensorFrame:
        rotation = self._rotation()
        velocity_body = rotation.T @ self.velocity
        displacement = self.position - self.dock_position
        beacon = 1.0 / (1.0 + (float(np.linalg.norm(displacement)) / 3.5) ** 2)
        collision = self._update_contacts()
        return SensorFrame(
            time=float(self.data.time),
            orientation=self._sensor("orientation"),
            angular_velocity=self._sensor("gyro"),
            acceleration=self._sensor("accelerometer"),
            velocity=velocity_body,
            distances=self._ray_distances(),
            battery=float(self.battery),
            beacon_strength=float(beacon),
            collision=collision,
        )

    def _physics_step(self, command: DroneCommand, dt: float) -> None:
        if self.interactive_obstacle:
            current = self.data.mocap_pos[self._interactive_mocap_id]
            displacement = self._interactive_obstacle_target - current
            distance = float(np.linalg.norm(displacement))
            maximum_step = self.interactive_obstacle_speed * dt
            if distance > 0.0:
                current += displacement * (min(distance, maximum_step) / distance)
                # Synchronize mocap geometry before ray/contact/controller state
                # is consumed; mj_step then applies its real contact forces.
                mujoco.mj_forward(self.model, self.data)
        rotation = self._rotation()
        if self.battery > 0.0:
            thrusts = self.controller.motor_thrusts(
                command,
                self.position,
                self.velocity,
                rotation,
                self._sensor("gyro"),
                dt,
            )
        else:
            thrusts = np.zeros(4)
        self.data.ctrl[:] = thrusts
        original_timestep = float(self.model.opt.timestep)
        if abs(dt - original_timestep) > 1e-12:
            self.model.opt.timestep = dt
        mujoco.mj_step(self.model, self.data)
        self.model.opt.timestep = original_timestep

        power_fraction = float(np.sum(thrusts)) / (4.0 * self.controller.max_rotor_thrust)
        consumed = dt * (0.00055 + 0.00145 * power_fraction)
        consumed = min(consumed, self.battery)
        self.battery -= consumed
        self.battery_consumption += consumed

        self.charging = self._at_dock()
        if self.charging:
            self.battery = min(1.0, self.battery + 0.22 * dt)
        if self.charging and not self._was_charging:
            self.charging_success += 1
        self._was_charging = self.charging

        speed = float(np.linalg.norm(self.velocity))
        severe_contact = self._update_contacts(dt) and speed > 3.0
        room_surface_crash = bool(
            self._contact_geom_ids.intersection((self._floor_geom_id, self._ceiling_geom_id))
        )
        tilted = self._rotation()[2, 2] < 0.15
        below_floor = self.position[2] < 0.035
        self.crashed = self.crashed or severe_contact or room_surface_crash or tilted or below_floor

    def step(self, action: ActionIntent, dt: float = 0.05) -> SensorFrame:
        if self._closed:
            raise RuntimeError("environment is closed")
        if dt <= 0.0 or not np.isfinite(dt):
            raise ValueError("dt must be finite and positive")
        sensors = self.observe()
        command = self.adapter.command(action, sensors, float(dt))
        remaining = float(dt)
        while remaining > 1e-12:
            substep = min(self.physics_dt, remaining)
            self._physics_step(command, substep)
            remaining -= substep
        # Eliminate accumulated binary rounding from the externally visible clock.
        expected = sensors.time + float(dt)
        if abs(self.data.time - expected) < 1e-9:
            self.data.time = expected
        return self.observe()

    def close(self) -> None:
        self._closed = True


# Descriptive alias used by architecture diagrams and downstream experiments.
LowLevelController = QuadrotorController


__all__ = [
    "DroneAdapter",
    "DroneCommand",
    "DroneEnvironment",
    "LowLevelController",
    "Obstacle",
    "QuadrotorController",
]
