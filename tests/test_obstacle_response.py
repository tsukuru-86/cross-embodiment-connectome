import numpy as np

from cec.brain import MaleCNSBrain
from cec.interfaces import ActionIntent
from cec.physics import DroneEnvironment
from cec.sensors import DistanceSensorAdapter


def test_actual_object_motion_drives_looming_and_connectome_response():
    """Stationary body control separates object motion from self-motion."""
    still = DroneEnvironment(obstacles=False, interactive_obstacle=True)
    moved = DroneEnvironment(obstacles=False, interactive_obstacle=True)
    try:
        moved.set_obstacle_target([.9, 0., 1.2])
        adapters = [DistanceSensorAdapter(), DistanceSensorAdapter()]
        brains = [MaleCNSBrain(seed=13), MaleCNSBrain(seed=13)]
        signals, differences = [], []
        for _ in range(40):
            inputs = [adapters[i].encode(env.observe(), .05) for i, env in enumerate((still, moved))]
            actions = [brain.step(inp, .05).as_array() for brain, inp in zip(brains, inputs)]
            signals.append(inputs[1].values[8])
            differences.append(np.linalg.norm(actions[1]-actions[0]))
            still.step(ActionIntent(), .05)
            moved.step(ActionIntent(), .05)
        assert max(signals) > .1
        assert max(differences) > 1e-4
        assert moved.observe().distances[0] < still.observe().distances[0]-2
    finally:
        still.close()
        moved.close()
