"""Artificial sensory encoding, never a final action policy."""
import numpy as np
from .interfaces import NeuralInput, SensorFrame, RAY_NAMES

FEATURE_NAMES = (tuple("proximity_" + n for n in RAY_NAMES)
                 + tuple("looming_" + n for n in RAY_NAMES)
                 + ("velocity_forward", "velocity_left", "velocity_up", "yaw_rate",
                    "tilt", "acceleration", "energy_need", "beacon", "beacon_change"))

class DistanceSensorAdapter:
    def __init__(self):
        self.reset()

    def reset(self):
        self.previous = None
        self.beacon = None

    def encode(self, sensors: SensorFrame, dt: float) -> NeuralInput:
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be positive")
        distances = np.clip(np.asarray(sensors.distances), 0, 12)
        proximity = np.exp(-distances / 1.5)
        looming = np.zeros(8) if self.previous is None else np.clip(
            (self.previous - distances) / dt / (distances + .5), 0, 1)
        change = 0.0 if self.beacon is None else np.clip((sensors.beacon_strength - self.beacon) / dt * 5, -1, 1)
        self.previous = distances.copy()
        self.beacon = sensors.beacon_strength
        w, x, y, z = sensors.orientation
        tilt = np.clip(2 * (x*x+y*y), 0, 1)
        values = np.r_[proximity, looming, np.clip(sensors.velocity/2, -1, 1),
                       np.clip(sensors.angular_velocity[2]/2, -1, 1), tilt,
                       np.clip((np.linalg.norm(sensors.acceleration)-9.81)/9.81, -1, 1),
                       1-sensors.battery, sensors.beacon_strength, change].astype(np.float32)
        if values.shape != (len(FEATURE_NAMES),) or not np.isfinite(values).all():
            raise ValueError("invalid sensor frame")
        return NeuralInput(values, FEATURE_NAMES)
