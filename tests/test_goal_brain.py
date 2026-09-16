import json
from pathlib import Path

import numpy as np
import pytest
from scipy import sparse

from cec.goal_brain import GoalConditionedBrain
from cec.goal_task import GOAL_FEATURE_NAMES
from cec.interfaces import NeuralInput


ROOT = Path(__file__).resolve().parents[1]
GRAPH = ROOT / "data" / "processed" / "malecns_v1.npz"


def make_brain(**kwargs):
    if not GRAPH.is_file():
        pytest.skip("official MaleCNS graph unavailable")
    return GoalConditionedBrain(path=GRAPH, **kwargs)


def goal_input(*values):
    x = np.zeros(31, dtype=np.float32)
    x[25:] = values or (0, 0, 0, 0, 0, 0)
    return NeuralInput(x, GOAL_FEATURE_NAMES)


def test_goal_feature_width_and_finite_bounded_output():
    brain = make_brain(seed=1, noise_scale=0)
    action = brain.step(goal_input(1, 0, 0, 0, 0, 0), .05)
    assert action.as_array().shape == (5,)
    assert np.isfinite(action.as_array()).all()


def test_seed_reproducibility_with_deterministic_noise():
    a, b = make_brain(seed=7, noise_scale=0), make_brain(seed=7, noise_scale=0)
    inputs = [goal_input(), goal_input(0, 0, 1, 0, 0, 0), goal_input(0, 0, 0, 0, 1, 0)]
    for item in inputs:
        np.testing.assert_array_equal(a.step(item, .05).as_array(), b.step(item, .05).as_array())


def test_goal_input_changes_neural_dn_features():
    a, b = make_brain(seed=8, noise_scale=0), make_brain(seed=8, noise_scale=0)
    a.step(goal_input(), .05)
    b.step(goal_input(1, 0, 0, 0, 0, 0), .05)
    assert np.linalg.norm(a.last_features - b.last_features) > 1e-7


def test_goal_map_targets_navigation_cells_only():
    brain = make_brain(seed=9, noise_scale=0)
    rows = np.unique(brain.goal_map.nonzero()[0])
    assert len(rows) > 0
    assert all(brain.groups[i] == "navigation" for i in rows)
    assert not np.intersect1d(rows, brain.dn).size


def test_silencing_all_dn_produces_exact_zero_intent():
    brain = make_brain(seed=10, noise_scale=0)
    assert np.linalg.norm(brain.step(goal_input(1, 0, 0, 0, 0, 0), .05).as_array()) > 0
    brain.set_disabled(brain.dn)
    np.testing.assert_array_equal(brain.step(goal_input(1, 0, 0, 0, 0, 0), .05).as_array(), np.zeros(5))


def test_steps_do_not_change_recurrent_weights_or_dynamics():
    brain = make_brain(seed=11, noise_scale=0)
    before = (brain.weights.data.copy(), brain.recurrent_gain, brain.noise_scale)
    for _ in range(4):
        brain.step(goal_input(0, 0, 0, 0, 0, 1), .05)
    np.testing.assert_array_equal(brain.weights.data, before[0])
    assert brain.recurrent_gain == before[1] and brain.noise_scale == before[2]


def test_goal_checkpoint_roundtrip_metadata_and_readout(tmp_path):
    source = make_brain(seed=12, noise_scale=0)
    source.readout[0, 0] = .123
    checkpoint = tmp_path / "goal.npz"
    source.save_goal(checkpoint, {"experiment": "test"})
    target = make_brain(seed=12, noise_scale=0)
    target.load_goal(checkpoint)
    np.testing.assert_array_equal(target.readout, source.readout)
    assert target.calibration_metadata["calibrated"] is True
    assert target.calibration_metadata["experiment"] == "test"
    assert len(target.calibration_metadata["checkpoint_sha256"]) == 64


@pytest.mark.parametrize("field,value", [("graph_hash", "bad"), ("feature_names", np.array(["bad"]))])
def test_goal_checkpoint_rejects_graph_or_feature_mismatch(tmp_path, field, value):
    checkpoint = tmp_path / "goal.npz"
    make_brain(seed=13, noise_scale=0).save_goal(checkpoint, {})
    with np.load(checkpoint, allow_pickle=False) as data:
        payload = {name: data[name] for name in data.files}
    payload[field] = np.array(value)
    bad = tmp_path / (field + ".npz")
    np.savez_compressed(bad, **payload)
    with pytest.raises(ValueError, match="mismatch"):
        make_brain(seed=13, noise_scale=0).load_goal(bad)


def test_goal_checkpoint_rejects_mapping_metadata_mismatch(tmp_path):
    checkpoint = tmp_path / "goal.npz"
    make_brain(seed=14, noise_scale=0).save_goal(checkpoint, {})
    with np.load(checkpoint, allow_pickle=False) as data:
        payload = {name: data[name] for name in data.files}
    meta = json.loads(str(payload["metadata"]))
    meta["mapping_seed"] += 1
    payload["metadata"] = np.array(json.dumps(meta))
    bad = tmp_path / "mapping.npz"
    np.savez_compressed(bad, **payload)
    with pytest.raises(ValueError, match="mismatch"):
        make_brain(seed=14, noise_scale=0).load_goal(bad)
