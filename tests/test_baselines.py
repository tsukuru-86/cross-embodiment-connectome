import numpy as np
import pytest

from cec.baselines import HeuristicBrain, RandomBrain, StubBrain
from cec.interfaces import ActionIntent, NeuralInput
from cec.sensors import FEATURE_NAMES


def neural_input(**overrides):
    values = np.zeros(len(FEATURE_NAMES), dtype=np.float32)
    for name, value in overrides.items():
        values[FEATURE_NAMES.index(name)] = value
    return NeuralInput(values, FEATURE_NAMES)


def test_random_brain_is_reproducible_after_seeded_reset():
    sensors = neural_input()
    first = RandomBrain(seed=17)
    second = RandomBrain(seed=17)
    first_actions = [first.step(sensors, 0.05).as_array() for _ in range(80)]
    second_actions = [second.step(sensors, 0.05).as_array() for _ in range(80)]
    np.testing.assert_allclose(first_actions, second_actions)

    first.reset(99)
    second.reset(99)
    np.testing.assert_allclose(
        first.step(sensors, 0.05).as_array(), second.step(sensors, 0.05).as_array()
    )


def test_random_brain_is_bounded_and_vertical_is_conservative():
    brain = RandomBrain(seed=3)
    actions = [brain.step(neural_input(), 0.02) for _ in range(300)]
    matrix = np.array([action.as_array() for action in actions])
    assert np.isfinite(matrix).all()
    assert np.abs(matrix).max() <= 1.0
    assert np.abs(matrix[:, 2]).max() <= 0.16
    assert np.all(matrix[:, 4] == pytest.approx(0.20))


def test_heuristic_turns_away_from_left_or_right_obstacle():
    left = HeuristicBrain().step(neural_input(proximity_left=0.95), 0.05)
    right = HeuristicBrain().step(neural_input(proximity_right=0.95), 0.05)

    # Positive lateral/yaw are left; the action should push and turn away.
    assert left.lateral < 0.0 and left.yaw < 0.0
    assert right.lateral > 0.0 and right.yaw > 0.0
    assert left.lateral == pytest.approx(-right.lateral)
    assert left.yaw == pytest.approx(-right.yaw)


def test_heuristic_brakes_front_and_balances_vertical_rays():
    clear = HeuristicBrain().step(neural_input(), 0.05)
    front = HeuristicBrain().step(neural_input(proximity_front=0.95, looming_front=0.8), 0.05)
    up = HeuristicBrain().step(neural_input(proximity_up=0.9), 0.05)
    down = HeuristicBrain().step(neural_input(proximity_down=0.9), 0.05)

    assert clear.vertical == pytest.approx(0.0)
    assert front.forward < clear.forward
    assert front.urgency > clear.urgency
    assert up.vertical < 0.0
    assert down.vertical > 0.0


def test_stub_returns_fixed_action_and_tracks_statistics():
    expected = ActionIntent(forward=0.25, lateral=-0.1, urgency=0.2)
    brain = StubBrain(expected)
    sensors = neural_input()
    assert brain.step(sensors, 0.05) == expected
    brain.learn(1.5, 0.05)
    stats = brain.statistics()
    assert stats["steps"] == 1.0
    assert stats["reward_total"] == pytest.approx(1.5)
    assert stats["mean_action_magnitude"] > 0.0


@pytest.mark.parametrize("brain", [RandomBrain(), HeuristicBrain(), StubBrain()])
def test_baselines_reject_invalid_timestep(brain):
    with pytest.raises(ValueError):
        brain.step(neural_input(), 0.0)
