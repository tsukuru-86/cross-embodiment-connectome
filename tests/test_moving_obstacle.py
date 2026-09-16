import numpy as np
import pytest

from cec.interfaces import ActionIntent, RAY_NAMES
from cec.physics import DroneEnvironment


def run(env, seconds, dt=0.05):
    frame = env.observe()
    positions = [np.asarray(env.interactive_obstacle_state["position"], dtype=float)]
    for _ in range(round(seconds / dt)):
        frame = env.step(ActionIntent(), dt)
        positions.append(np.asarray(env.interactive_obstacle_state["position"], dtype=float))
    return frame, np.asarray(positions)


def test_interactive_obstacle_is_opt_in_and_not_static_obstacle_metadata():
    default = DroneEnvironment(seed=50, obstacles=True)
    enabled = DroneEnvironment(seed=50, obstacles=True, interactive_obstacle=True)
    assert default.interactive_obstacle_state == {
        "enabled": False,
        "position": [0.0, 0.0, 0.0],
        "target": [0.0, 0.0, 0.0],
        "radius": 0.45,
    }
    assert len(default.obstacles) == len(enabled.obstacles) == 24
    assert default.obstacles == enabled.obstacles
    assert enabled.interactive_obstacle_state == {
        "enabled": True,
        "position": [6.0, 0.0, 1.2],
        "target": [6.0, 0.0, 1.2],
        "radius": 0.45,
    }
    assert enabled.model.nmocap == 1


def test_mocap_sphere_is_seen_by_real_ray_and_moves_smoothly():
    env = DroneEnvironment(seed=51, obstacles=False, interactive_obstacle=True)
    front = RAY_NAMES.index("front")
    assert env.observe().distances[front] == pytest.approx(6.0 - 0.45, abs=1e-8)

    env.set_obstacle_target([4.0, 0.0, 1.2])
    _, positions = run(env, 1.0)
    step_distances = np.linalg.norm(np.diff(positions, axis=0), axis=1)
    assert np.all(step_distances <= 1.5 * 0.05 + 1e-10)
    assert positions[-1] == pytest.approx([4.5, 0.0, 1.2], abs=1e-9)
    assert env.observe().distances[front] == pytest.approx(4.5 - 0.45, abs=1e-8)
    assert env.interactive_obstacle_state["target"] == [4.0, 0.0, 1.2]


@pytest.mark.parametrize(
    "target",
    [
        None,
        1.0,
        [1.0, 2.0],
        [1.0, 2.0, 3.0, 4.0],
        [[1.0, 2.0, 3.0]],
        [True, 0.0, 1.0],
        np.array([False, False, True]),
        [np.nan, 0.0, 1.0],
        [np.inf, 0.0, 1.0],
        [-9.01, 0.0, 1.0],
        [9.01, 0.0, 1.0],
        [0.0, -9.01, 1.0],
        [0.0, 9.01, 1.0],
        [0.0, 0.0, 0.49],
        [0.0, 0.0, 4.51],
        ["1", 0.0, 1.0],
    ],
)
def test_interactive_obstacle_target_validation(target):
    env = DroneEnvironment(seed=52, obstacles=False, interactive_obstacle=True)
    with pytest.raises(ValueError):
        env.set_obstacle_target(target)
    assert env.interactive_obstacle_state["target"] == [6.0, 0.0, 1.2]


def test_disabled_target_rejected_and_bounds_are_inclusive():
    disabled = DroneEnvironment(seed=53, obstacles=False)
    with pytest.raises(RuntimeError):
        disabled.set_obstacle_target([0.0, 0.0, 1.2])

    env = DroneEnvironment(seed=53, obstacles=False, interactive_obstacle=True)
    env.set_obstacle_target([-9.0, 9.0, 0.5])
    assert env.interactive_obstacle_state["target"] == [-9.0, 9.0, 0.5]
    env.set_obstacle_target([9.0, -9.0, 4.5])
    assert env.interactive_obstacle_state["target"] == [9.0, -9.0, 4.5]


def test_reset_restores_initial_position_and_target():
    env = DroneEnvironment(seed=54, obstacles=False, interactive_obstacle=True)
    env.set_obstacle_target([2.0, 2.0, 2.0])
    run(env, 0.5)
    assert env.interactive_obstacle_state["position"] != [6.0, 0.0, 1.2]
    env.reset()
    assert env.interactive_obstacle_state == {
        "enabled": True,
        "position": [6.0, 0.0, 1.2],
        "target": [6.0, 0.0, 1.2],
        "radius": 0.45,
    }


def test_moving_sphere_contact_is_physical_and_deterministic():
    outcomes = []
    for _ in range(2):
        env = DroneEnvironment(seed=55, obstacles=False, interactive_obstacle=True)
        env.set_obstacle_target([0.0, 0.0, 1.2])
        first_contact = None
        for step in range(120):
            frame = env.step(ActionIntent(), 0.05)
            if frame.collision and first_contact is None:
                first_contact = (step + 1) * 0.05
        outcomes.append((first_contact, env.collision_count, env.position.copy()))
    assert outcomes[0][0] == pytest.approx(3.6)
    assert outcomes[0][1] == 1
    assert outcomes[1][0] == outcomes[0][0]
    assert outcomes[1][1] == outcomes[0][1]
    assert outcomes[1][2] == pytest.approx(outcomes[0][2], abs=1e-12)
    assert outcomes[0][2][0] < -0.5  # the real contact force displaced the drone


def test_stationary_interactive_obstacle_preserves_sixty_second_hover():
    env = DroneEnvironment(seed=56, obstacles=False, interactive_obstacle=True)
    frame, _ = run(env, 60.0)
    assert frame.time == pytest.approx(60.0)
    assert not env.crashed
    assert env.collision_count == 0
    assert env.position == pytest.approx([0.0, 0.0, 1.2], abs=0.12)
    assert np.linalg.norm(env.velocity) < 0.15
    assert env.interactive_obstacle_state["position"] == [6.0, 0.0, 1.2]
