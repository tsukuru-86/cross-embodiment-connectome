import json
from pathlib import Path

import numpy as np
import pytest

import cec.goal_experiment as experiment
from cec.goal_experiment import sensor_teacher, trial
from cec.goal_brain import GoalConditionedBrain
from cec.goal_task import GOAL_FEATURE_NAMES


ROOT = Path(__file__).resolve().parents[1]
GRAPH = ROOT / "data" / "processed" / "malecns_v1.npz"


def test_sensor_teacher_accepts_31_features_and_bounded_finite_actions():
    rng = np.random.default_rng(4)
    for _ in range(20):
        values = rng.random(31).astype(np.float32)
        values[16:19] = rng.uniform(-1, 1, 3)
        action = sensor_teacher(values).as_array()
        assert action.shape == (5,)
        assert np.isfinite(action).all() and np.abs(action).max() <= 1.000001


def test_sensor_teacher_responds_to_paired_goal_directions():
    base = np.zeros(31, dtype=np.float32)
    forward, backward = base.copy(), base.copy()
    forward[25], backward[26] = 1, 1
    left, right = base.copy(), base.copy()
    left[27], right[28] = 1, 1
    assert sensor_teacher(forward).forward > sensor_teacher(backward).forward
    assert sensor_teacher(left).lateral > sensor_teacher(right).lateral


def test_sensor_teacher_has_no_world_path_or_brain_dependency(monkeypatch, tmp_path):
    def forbidden(*args, **kwargs):
        raise AssertionError("teacher must not construct a brain")
    monkeypatch.setattr(experiment, "GoalConditionedBrain", forbidden)
    out = trial("sensor_teacher", 77, [1], checkpoint=Path("unused.npz"),
                obstacles=False, seconds=.1, output_dir=tmp_path)
    assert out["condition"] == "sensor_teacher"


def test_dn_silenced_trial_is_serializable_and_has_zero_dn_actions(tmp_path):
    if not GRAPH.is_file():
        pytest.skip("official graph unavailable")
    checkpoint = tmp_path / "checkpoint.npz"
    GoalConditionedBrain(path=GRAPH, seed=77, noise_scale=0).save_goal(checkpoint, {"test": True})
    result = trial("dn_silenced", 77, [1], checkpoint=checkpoint, obstacles=False,
                   seconds=.2, output_dir=tmp_path)
    json.dumps(result)
    trace = np.load(tmp_path / result["trace"], allow_pickle=False)
    np.testing.assert_array_equal(trace["action"], np.zeros_like(trace["action"]))
    np.testing.assert_array_equal(trace["dn_mean"], np.zeros_like(trace["dn_mean"]))
    assert np.any(np.abs(trace["goal_features"]) > 0)
    assert result["reached"] == []


def test_trial_result_uses_plain_serializable_types(tmp_path):
    if not GRAPH.is_file():
        pytest.skip("official graph unavailable")
    checkpoint = tmp_path / "checkpoint.npz"
    GoalConditionedBrain(path=GRAPH, seed=78, noise_scale=0).save_goal(checkpoint, {})
    result = trial("uncalibrated", 78, [1], checkpoint=checkpoint, obstacles=False,
                   seconds=.05, output_dir=tmp_path)
    encoded = json.dumps(result)
    assert isinstance(encoded, str)
