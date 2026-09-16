import numpy as np
import pytest

from cec.interfaces import ActionIntent
from cec.navigation import NavigationController
from cec.physics import DroneEnvironment


ROUTES = (
    (11, [1, 2, 3, 4, 5]),
    (22, [1, 5, 3, 4]),
    (33, [5, 4, 2, 1]),
)


def test_waypoint_contract_adjustment_and_route_validation():
    first_env = DroneEnvironment(seed=22, flight_profile="agile")
    second_env = DroneEnvironment(seed=22, flight_profile="agile")
    first = NavigationController(first_env)
    second = NavigationController(second_env)
    assert first.waypoints == second.waypoints
    assert [item["id"] for item in first.waypoints] == [1, 2, 3, 4, 5]
    assert first.waypoints[1]["position"] != [-5.0, 5.0, 2.2]
    for item in first.waypoints:
        assert not first._occupied(np.asarray(item["position"]))

    expected_keys = {
        "mode", "route", "route_index", "target_id", "completed",
        "avoidance_active", "reached", "position_error",
        "target_position",
    }
    assert set(first.status()) == expected_keys
    first.start([1, 5, 1])
    assert first.status()["target_id"] == 1
    first.hold()
    assert first.status()["mode"] == "hold"
    assert first.status()["target_id"] is None
    assert first.status()["target_position"] == pytest.approx(first_env.position)
    assert first.target_position == pytest.approx(first_env.position)
    for invalid in ([], [1] * 21, [0], [6], [True], [1.0], (1, 2), "1"):
        with pytest.raises(ValueError):
            first.start(invalid)
    first_env.close()
    second_env.close()


def test_failed_start_is_transactional(monkeypatch):
    env = DroneEnvironment(seed=9, obstacles=False, flight_profile="agile")
    controller = NavigationController(env)
    controller.start([1, 2])
    before = controller.status()

    def fail(_goal):
        raise RuntimeError("forced bounded planner failure")

    monkeypatch.setattr(controller, "_plan_to", fail)
    with pytest.raises(RuntimeError, match="forced"):
        controller.start([5, 4])
    assert controller.status() == before
    env.close()


@pytest.mark.parametrize("seed,route", ROUTES)
def test_real_physics_routes_reach_all_waypoints_without_collision(seed, route):
    env = DroneEnvironment(seed=seed, flight_profile="agile")
    controller = NavigationController(env)
    controller.start(route)
    frame = env.observe()
    minimum_z = maximum_z = float(env.position[2])
    for _ in range(int(120.0 / 0.05)):
        frame = env.step(controller.step(frame, 0.05), 0.05)
        minimum_z = min(minimum_z, float(env.position[2]))
        maximum_z = max(maximum_z, float(env.position[2]))
        if controller.status()["completed"] or env.crashed:
            break
    status = controller.status()
    assert status["completed"]
    assert status["reached"] == route
    assert status["position_error"] <= 0.45
    assert frame.time < 120.0
    assert maximum_z - minimum_z > 1.35
    assert env.collision_count == 0
    assert not env.crashed
    env.close()


def _preposition_obstacle(env, target):
    target = np.asarray(target, dtype=float)
    env.set_obstacle_target(target)
    frame = env.observe()
    for _ in range(300):
        frame = env.step(ActionIntent(), 0.05)
        position = np.asarray(env.interactive_obstacle_state["position"])
        if np.linalg.norm(position - target) < 0.03:
            return frame
    raise AssertionError("interactive obstacle did not reach preposition target")


@pytest.mark.parametrize(
    "preposition",
    [
        None,               # approach along +x: in front of the identity-heading drone
        [0.0, 6.0, 1.2],   # approach from the left
        [0.0, 0.0, 4.5],   # approach from above; controller must escape laterally
    ],
    ids=("front", "left", "above"),
)
def test_hold_avoids_real_moving_sphere_from_three_directions(preposition):
    env = DroneEnvironment(
        seed=70,
        obstacles=False,
        flight_profile="agile",
        interactive_obstacle=True,
    )
    frame = env.observe()
    if preposition is not None:
        frame = _preposition_obstacle(env, preposition)
    controller = NavigationController(env)
    controller.hold()
    env.set_obstacle_target([0.0, 0.0, 1.2])
    minimum_surface_clearance = np.inf
    peak_escape_speed = 0.0
    avoidance_seen = False
    for _ in range(300):
        action = controller.step(frame, 0.05)
        frame = env.step(action, 0.05)
        sphere = np.asarray(env.interactive_obstacle_state["position"])
        clearance = np.linalg.norm(env.position - sphere) - env.interactive_obstacle_radius
        minimum_surface_clearance = min(minimum_surface_clearance, clearance)
        peak_escape_speed = max(peak_escape_speed, float(np.linalg.norm(env.velocity)))
        avoidance_seen |= controller.status()["avoidance_active"]
        if np.linalg.norm(sphere - np.array([0.0, 0.0, 1.2])) < 0.02 and frame.time > 8.0:
            break
    assert avoidance_seen
    assert peak_escape_speed > 1.5
    assert minimum_surface_clearance > 0.75
    assert env.collision_count == 0
    assert not env.crashed
    env.close()


def test_direct_hover_without_safety_is_hit_by_same_moving_sphere():
    env = DroneEnvironment(
        seed=80,
        obstacles=False,
        flight_profile="agile",
        interactive_obstacle=True,
    )
    env.set_obstacle_target([0.0, 0.0, 1.2])
    for _ in range(120):
        env.step(ActionIntent(), 0.05)
    assert env.collision_count >= 1
    env.close()
