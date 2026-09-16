from pathlib import Path

import numpy as np
import pytest

from cec.brain import MaleCNSBrain
from cec.interfaces import NeuralInput
from cec.sensors import FEATURE_NAMES


ROOT = Path(__file__).resolve().parents[1]
GRAPH = ROOT / "data/processed/malecns_v1.npz"


def neural_input(**features):
    values = np.zeros(len(FEATURE_NAMES), dtype=np.float32)
    for name, value in features.items():
        values[FEATURE_NAMES.index(name)] = value
    return NeuralInput(values, FEATURE_NAMES)


def trajectory(brain, input_frame, steps=16, dt=0.02):
    return np.asarray([brain.step(input_frame, dt).as_array() for _ in range(steps)])


def test_silencing_all_descending_neurons_makes_action_exactly_zero():
    brain = MaleCNSBrain(GRAPH, seed=81, noise_scale=0.12)
    brain.set_disabled(brain.dn, True)
    assert np.all(brain.disabled_neuron_mask[brain.dn])
    stimulus = neural_input(
        proximity_left=1.0,
        looming_front=1.0,
        velocity_forward=0.8,
        energy_need=0.9,
        beacon=0.7,
    )
    actions = trajectory(brain, stimulus, steps=12)
    assert np.array_equal(actions, np.zeros_like(actions))
    assert np.array_equal(brain.rates[brain.dn], np.zeros(len(brain.dn), dtype=np.float32))


def test_visual_lesion_removes_causal_input_response_and_is_reversible():
    seed = 82
    blank = neural_input()
    visual_stimulus = neural_input(proximity_left=1.0, looming_left=0.8)

    normal_blank = MaleCNSBrain(GRAPH, seed=seed, noise_scale=0.08)
    normal_stimulated = MaleCNSBrain(GRAPH, seed=seed, noise_scale=0.08)
    normal_blank_actions = trajectory(normal_blank, blank)
    normal_stimulated_actions = trajectory(normal_stimulated, visual_stimulus)
    assert np.linalg.norm(normal_stimulated_actions - normal_blank_actions) > 1e-3

    lesioned_blank = MaleCNSBrain(GRAPH, seed=seed, noise_scale=0.08)
    lesioned_stimulated = MaleCNSBrain(GRAPH, seed=seed, noise_scale=0.08)
    visual = np.flatnonzero(lesioned_blank.groups == "visual")
    original_indptr = lesioned_stimulated.weights.indptr.copy()
    original_indices = lesioned_stimulated.weights.indices.copy()
    original_data = lesioned_stimulated.weights.data.copy()
    lesioned_blank.set_disabled(visual, True)
    lesioned_stimulated.set_disabled(visual, True)

    # Interventions persist across episodes and do not alter graph topology.
    lesioned_blank.reset(seed)
    lesioned_stimulated.reset(seed)
    assert np.all(lesioned_stimulated.disabled_neuron_mask[visual])
    lesion_blank_actions = trajectory(lesioned_blank, blank)
    lesion_stimulated_actions = trajectory(lesioned_stimulated, visual_stimulus)
    assert np.array_equal(lesion_stimulated_actions, lesion_blank_actions)
    assert np.array_equal(lesioned_stimulated.weights.indptr, original_indptr)
    assert np.array_equal(lesioned_stimulated.weights.indices, original_indices)
    assert np.array_equal(lesioned_stimulated.weights.data, original_data)

    # Re-enabling and replaying the same seed restores the unlesioned response.
    lesioned_stimulated.set_disabled(visual, False)
    lesioned_stimulated.reset(seed)
    assert not np.any(lesioned_stimulated.disabled_neuron_mask[visual])
    restored_actions = trajectory(lesioned_stimulated, visual_stimulus)
    assert np.array_equal(restored_actions, normal_stimulated_actions)
    assert np.linalg.norm(restored_actions - normal_blank_actions) > 1e-3


@pytest.mark.parametrize(
    "indices",
    [
        -1,
        1.5,
        [0.0, 1.0],
        [[0, 1]],
        np.array([[-1]], dtype=np.int64),
    ],
)
def test_lesion_rejects_invalid_index_shape_or_type(indices):
    brain = MaleCNSBrain(GRAPH, seed=83)
    with pytest.raises(ValueError):
        brain.set_disabled(indices, True)


def test_lesion_rejects_out_of_range_index_and_non_boolean_state():
    brain = MaleCNSBrain(GRAPH, seed=84)
    with pytest.raises(ValueError):
        brain.set_disabled(np.array([len(brain.ids)], dtype=np.int64), True)
    with pytest.raises(ValueError):
        brain.set_disabled(np.array([0], dtype=np.int64), 1)
    assert not np.any(brain.disabled_neuron_mask)
