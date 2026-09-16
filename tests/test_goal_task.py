import numpy as np
import pytest

from cec.goal_task import (GOAL_FEATURE_NAMES, GoalSensorAdapter, WaypointTask,
                           relative_goal)
from cec.interfaces import RAY_NAMES, SensorFrame


def frame():
    return SensorFrame(0.0, np.array([1., 0, 0, 0]), np.zeros(3),
                        np.array([0., 0, 9.81]), np.zeros(3),
                        np.full(len(RAY_NAMES), 8.), .75)


def waypoints():
    return [{"id": i, "position": [float(i), 0., 0.]} for i in range(1, 6)]


def test_relative_goal_yaw_and_validation():
    q = [np.cos(np.pi / 4), 0, 0, np.sin(np.pi / 4)]
    np.testing.assert_allclose(relative_goal([0, 0, 0], q, [1, 0, 3]), [0, -1, 3], atol=1e-12)
    with pytest.raises(ValueError):
        relative_goal([0, 0, 0], [0, 0, 0, 0], [1, 0, 0])


def test_goal_channels_and_none():
    adapter = GoalSensorAdapter()
    zero = adapter.encode(frame(), .1)
    assert zero.names == GOAL_FEATURE_NAMES and zero.values.shape == (31,)
    assert np.all(zero.values[25:] == 0)
    encoded = adapter.encode(frame(), .1, [2, -2, .5])
    np.testing.assert_allclose(encoded.values[25:],
                               [np.tanh(1), 0, 0, np.tanh(1), np.tanh(.25), 0], atol=1e-6)


def test_goal_error_failure_does_not_mutate_temporal_state():
    adapter = GoalSensorAdapter()
    adapter.encode(frame(), .1)
    previous = adapter.previous.copy()
    with pytest.raises(ValueError):
        adapter.encode(frame(), .1, [np.nan, 0, 0])
    np.testing.assert_array_equal(adapter.previous, previous)


def test_waypoint_repeated_ids_require_fresh_dwell_and_complete_index():
    task = WaypointTask(waypoints(), [1, 1])
    task.update([1, 0, 0], [0, 0, 0], .2)
    assert task.status([1, 0, 0])["route_index"] == 1
    task.update([1, 0, 0], [0, 0, 0], .1)
    assert task.status([1, 0, 0])["route_index"] == 1
    task.update([1, 0, 0], [0, 0, 0], .1)
    status = task.status([1, 0, 0])
    assert status["completed"] and status["target_id"] is None
    assert status["route_index"] == 2 and status["reached"] == [1, 1]
    assert task.target_position == [1., 0., 0.]


@pytest.mark.parametrize("route", [[], [6], [True], list(range(1, 22))])
def test_route_validation(route):
    with pytest.raises(ValueError):
        WaypointTask(waypoints(), route)
