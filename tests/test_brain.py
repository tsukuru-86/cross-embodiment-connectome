from pathlib import Path

import numpy as np
import pytest
from scipy import sparse

from cec.brain import MaleCNSBrain
from cec.interfaces import NeuralInput
from cec.sensors import FEATURE_NAMES


ROOT = Path(__file__).resolve().parents[1]
CONNECTOME = ROOT / "data" / "processed" / "malecns_v1.npz"


def make_brain(**kwargs):
    if not CONNECTOME.is_file():
        pytest.skip("official MaleCNS graph is unavailable: data/processed/malecns_v1.npz")
    return MaleCNSBrain(path=CONNECTOME, **kwargs)


def neural_input(**features):
    values = np.zeros(len(FEATURE_NAMES), dtype=np.float32)
    for name, value in features.items():
        values[FEATURE_NAMES.index(name)] = value
    return NeuralInput(values, FEATURE_NAMES)


def sparse_snapshot(matrix):
    assert sparse.isspmatrix_csr(matrix)
    return matrix.data.copy(), matrix.indices.copy(), matrix.indptr.copy()


def test_connectome_has_versioned_official_graph():
    if not CONNECTOME.is_file():
        pytest.skip("official MaleCNS graph is unavailable: data/processed/malecns_v1.npz")
    with np.load(CONNECTOME, allow_pickle=False) as data:
        assert str(data["dataset"]) == "male-cns:v1.0"
        assert len(data["ids"]) > 0
        assert len(data["pre"]) == len(data["post"]) == len(data["counts"])


def test_brain_outputs_are_finite_and_bounded():
    brain = make_brain(seed=4, noise_scale=0.08)
    outputs = np.array([brain.step(neural_input(), 0.05).as_array() for _ in range(20)])

    assert np.isfinite(outputs).all()
    assert np.abs(outputs).max() <= 1.0


def test_brain_seed_reproducibility_and_reset_replay():
    first = make_brain(seed=21, noise_scale=0.08)
    second = make_brain(seed=21, noise_scale=0.08)
    inputs = [neural_input(), neural_input(proximity_front=0.8), neural_input(energy_need=0.6)]
    first_outputs = np.array([first.step(item, 0.05).as_array() for item in inputs])
    second_outputs = np.array([second.step(item, 0.05).as_array() for item in inputs])
    np.testing.assert_allclose(first_outputs, second_outputs, rtol=0.0, atol=0.0)

    first.reset(21)
    replay = np.array([first.step(item, 0.05).as_array() for item in inputs])
    np.testing.assert_allclose(first_outputs, replay, rtol=0.0, atol=0.0)


def test_zero_input_produces_spontaneous_nonzero_temporally_varying_activity():
    brain = make_brain(seed=8, noise_scale=0.08)
    outputs = np.array([brain.step(neural_input(), 0.05).as_array() for _ in range(30)])

    assert np.linalg.norm(outputs, axis=1).max() > 1e-5
    assert np.std(outputs, axis=0).max() > 1e-6


def test_sensory_perturbation_changes_output_with_same_seed():
    baseline = make_brain(seed=9, noise_scale=0.08)
    perturbed = make_brain(seed=9, noise_scale=0.08)
    baseline_action = baseline.step(neural_input(), 0.05).as_array()
    perturbed_action = perturbed.step(
        neural_input(proximity_front=1.0, looming_front=1.0), 0.05
    ).as_array()

    assert np.linalg.norm(perturbed_action - baseline_action) > 1e-6


def test_fixed_brain_learning_does_not_mutate_readout_or_connectome_weights():
    brain = make_brain(seed=10, plasticity=False, noise_scale=0.08)
    readout = brain.readout.copy()
    weights = sparse_snapshot(brain.weights)
    for reward in (0.5, -0.25, 1.0):
        brain.step(neural_input(), 0.05)
        brain.learn(reward, 0.05)

    np.testing.assert_array_equal(brain.readout, readout)
    for actual, expected in zip(sparse_snapshot(brain.weights), weights):
        np.testing.assert_array_equal(actual, expected)


def test_plasticity_changes_only_readout_and_preserves_csr_connectome():
    brain = make_brain(seed=11, plasticity=True, noise_scale=0.08)
    readout = brain.readout.copy()
    weights = sparse_snapshot(brain.weights)
    for reward in (1.0, -0.2, 0.8, 0.4, -0.1, 1.0):
        brain.step(neural_input(), 0.05)
        brain.learn(reward, 0.05)

    assert not np.array_equal(brain.readout, readout)
    assert sparse.isspmatrix_csr(brain.weights)
    for actual, expected in zip(sparse_snapshot(brain.weights), weights):
        np.testing.assert_array_equal(actual, expected)


def test_save_load_preserves_predictions_and_rejects_mismatched_checkpoint(tmp_path):
    source = make_brain(seed=12, noise_scale=0.08)
    target = make_brain(seed=12, noise_scale=0.08)
    input_frame = neural_input(proximity_front=0.7, looming_front=0.4)
    source.step(input_frame, 0.05)
    target.step(input_frame, 0.05)

    checkpoint = tmp_path / "nested" / "brain.npz"
    source.save(checkpoint)
    target.load(checkpoint)
    np.testing.assert_allclose(
        source.step(neural_input(energy_need=0.4), 0.05).as_array(),
        target.step(neural_input(energy_need=0.4), 0.05).as_array(),
        rtol=0.0,
        atol=0.0,
    )

    with np.load(checkpoint, allow_pickle=False) as data:
        payload = {name: data[name] for name in data.files}
    payload["graph_hash"] = np.array("wrong-graph")
    mismatched = tmp_path / "mismatched.npz"
    np.savez_compressed(mismatched, **payload)
    with pytest.raises(ValueError, match="Checkpoint graph"):
        target.load(mismatched)


@pytest.mark.parametrize("dt", [0.0, -0.01, np.nan])
def test_brain_rejects_invalid_dt(dt):
    brain = make_brain(seed=13, noise_scale=0.08)
    with pytest.raises(ValueError):
        brain.step(neural_input(), dt)
    with pytest.raises(ValueError):
        brain.learn(0.0, dt)
