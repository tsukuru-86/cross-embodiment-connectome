from __future__ import annotations

import json

import numpy as np
import pytest

from cec.interfaces import ActionIntent, NeuralInput, RAY_NAMES, SensorFrame
from cec.runner import RewardTerms, run_episode, transition_reward


def frame(time=0.0, *, collision=False, distances=None, battery=1.0):
    return SensorFrame(
        time=float(time),
        orientation=np.array([1.0, 0.0, 0.0, 0.0]),
        angular_velocity=np.zeros(3),
        acceleration=np.array([0.0, 0.0, 9.81]),
        velocity=np.zeros(3),
        distances=np.full(len(RAY_NAMES), 4.0) if distances is None else np.asarray(distances, dtype=float),
        battery=float(battery),
        beacon_strength=0.2,
        collision=collision,
    )


class FakeEnvironment:
    def __init__(self, events):
        self.events = events
        self._frame = frame()
        self.position = np.array([0.1, 0.1, 1.2])
        self.velocity = np.zeros(3)
        self.collision_count = 0
        self.crashed = False
        self.charging = False
        self.charging_success = 0
        self.battery_consumption = 0.0
        self.battery = 1.0
        self.dock_position = np.array([-7.2, -7.2, 0.0])
        self.obstacles = ()
        self.layout = "warehouse"
        self.obstacle_count = 0
        self.model_xml = "<mujoco model='fake'/>"

    def observe(self):
        return self._frame

    def step(self, action, dt=0.05):
        self.events.append("transition")
        self.position = self.position + np.array([1.1 * dt, 0.0, 0.0])
        self.battery -= 0.001 * dt
        self.battery_consumption += 0.001 * dt
        self._frame = frame(self._frame.time + dt, battery=self.battery)
        return self._frame

    def close(self):
        self.events.append("close")


class RecordingBrain:
    def __init__(self, events):
        self.events = events
        self.learned = []
        self.steps = 0

    def reset(self, seed):
        self.events.append(("reset", seed))

    def step(self, sensors: NeuralInput, dt):
        self.events.append("brain")
        self.steps += 1
        return ActionIntent(forward=0.25, yaw=-0.1)

    def learn(self, reward, dt):
        self.events.append("learn")
        self.learned.append((reward, dt))

    def statistics(self):
        return {"mean_rate": float(self.steps)}


def test_reward_has_survival_exploration_proximity_and_collision_terms():
    distances = np.full(len(RAY_NAMES), 4.0)
    distances[RAY_NAMES.index("front")] = 0.375
    reward = transition_reward(
        frame(0.1, distances=distances),
        0.1,
        entered_new_cell=True,
        new_collisions=1,
        terms=RewardTerms(),
    )
    expected = 0.02 * 0.1 + 0.10 - 0.30 * 0.5 * 0.1 - 2.0
    assert reward == pytest.approx(expected)


def test_episode_records_metrics_trace_and_learns_after_transition(tmp_path):
    events = []
    environment = FakeEnvironment(events)
    brain = RecordingBrain(events)
    result = run_episode(
        brain,
        controller_name="recording",
        brain_seed=7,
        env_seed=99,
        seconds=0.25,
        control_dt=0.1,
        environment=environment,
        learn=True,
        output_dir=tmp_path,
    )

    assert events[0] == ("reset", 7)
    assert events[1:] == [
        "brain", "transition", "learn",
        "brain", "transition", "learn",
        "brain", "transition", "learn",
    ]
    assert [dt for _, dt in brain.learned] == pytest.approx([0.1, 0.1, 0.05])
    assert result.metrics["environment_seed"] == 99
    assert result.metrics["environment_layout"] == "warehouse"
    assert result.metrics["configured_obstacle_count"] == 0
    assert result.metrics["episode_duration_s"] == pytest.approx(0.25)
    assert result.metrics["steps"] == 3
    assert result.metrics["explored_area_m2"] >= 1
    assert result.metrics["simulation_speed_rtf"] > 0
    assert result.metrics["peak_rss_mb"] > 0
    assert result.metrics["neural_statistics"]["mean_rate"] == 3.0
    assert result.trace_path is not None and result.trace_path.exists()
    assert result.metrics_path is not None and result.metrics_path.exists()

    with np.load(result.trace_path, allow_pickle=False) as trace:
        assert trace["position"].shape == (3, 3)
        assert trace["action"].shape == (3, 5)
        assert trace["sensor_distances"].shape == (3, len(RAY_NAMES))
        assert trace["neural_input"].shape[0] == 3
        assert trace["reward"].shape == (3,)
        assert int(trace["brain_seed"]) == 7
        assert int(trace["environment_seed"]) == 99
        assert str(trace["environment_layout"]) == "warehouse"
        assert str(trace["model_xml"]) == "<mujoco model='fake'/>"
    saved_metrics = json.loads(result.metrics_path.read_text(encoding="utf-8"))
    assert saved_metrics["controller"] == "recording"


def test_external_environment_is_not_closed():
    events = []
    run_episode(
        RecordingBrain(events),
        seconds=0.05,
        control_dt=0.05,
        environment=FakeEnvironment(events),
    )
    assert "close" not in events


def test_exact_step_count_has_no_floating_point_tail():
    result = run_episode(
        RecordingBrain([]),
        seconds=1.0,
        control_dt=0.05,
        environment=FakeEnvironment([]),
    )
    assert result.metrics["steps"] == 20
    assert result.metrics["episode_duration_s"] == pytest.approx(1.0)


@pytest.mark.parametrize("value", [0.0, -1.0, np.inf, np.nan])
def test_episode_rejects_invalid_duration(value):
    with pytest.raises(ValueError, match="finite and positive"):
        run_episode(RecordingBrain([]), seconds=value, environment=FakeEnvironment([]))
