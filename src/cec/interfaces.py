"""Contracts shared by brains, sensors and replaceable embodiments.

All spatial sensor axes are egocentric: x forward, y left, z up.
No brain consumes position, motor state or a MuJoCo object.
"""
from dataclasses import dataclass, field
from typing import Protocol
import numpy as np

RAY_NAMES = ("front", "front_left", "front_right", "left", "right", "up", "down", "back")

@dataclass(frozen=True)
class ActionIntent:
    forward: float = 0.0
    lateral: float = 0.0
    vertical: float = 0.0
    yaw: float = 0.0
    urgency: float = 0.0

    def __post_init__(self):
        values = self.as_array()
        if not np.all(np.isfinite(values)) or np.any(np.abs(values) > 1.000001):
            raise ValueError("ActionIntent fields must be finite and in [-1, 1]")

    def as_array(self):
        return np.array([self.forward, self.lateral, self.vertical, self.yaw, self.urgency], dtype=float)

    @classmethod
    def from_array(cls, values):
        return cls(*np.clip(np.asarray(values, dtype=float), -1, 1))

@dataclass
class SensorFrame:
    time: float
    orientation: np.ndarray  # quaternion w,x,y,z
    angular_velocity: np.ndarray
    acceleration: np.ndarray  # body-frame specific force
    velocity: np.ndarray  # body-frame velocity (ideal proprioceptive estimate)
    distances: np.ndarray  # RAY_NAMES order, meters, clipped to range
    battery: float
    beacon_strength: float = 0.0  # scalar only; no dock coordinates
    collision: bool = False

@dataclass
class NeuralInput:
    values: np.ndarray
    names: tuple[str, ...]

class Brain(Protocol):
    def reset(self, seed: int) -> None: ...
    def step(self, sensors: NeuralInput, dt: float) -> ActionIntent: ...
    def learn(self, reward: float, dt: float) -> None: ...
    def statistics(self) -> dict[str, float]: ...

class SensorAdapter(Protocol):
    def reset(self) -> None: ...
    def encode(self, sensors: SensorFrame, dt: float) -> NeuralInput: ...

class BodyAdapter(Protocol):
    def reset(self) -> None: ...
    def command(self, action: ActionIntent, sensors: SensorFrame, dt: float): ...
