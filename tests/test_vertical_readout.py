from pathlib import Path

import numpy as np
import pytest

from cec.brain import MaleCNSBrain
from cec.interfaces import NeuralInput
from cec.sensors import FEATURE_NAMES


ROOT = Path(__file__).resolve().parents[1]
GRAPH = ROOT / "data" / "processed" / "malecns_v1.npz"
DT = 0.05


def neural_input(**features: float) -> NeuralInput:
    values = np.zeros(len(FEATURE_NAMES), dtype=np.float32)
    for name, value in features.items():
        values[FEATURE_NAMES.index(name)] = value
    return NeuralInput(values=values, names=FEATURE_NAMES)


def actions(brain: MaleCNSBrain, stimulus: NeuralInput, steps: int) -> np.ndarray:
    return np.asarray([brain.step(stimulus, DT).as_array() for _ in range(steps)])


def test_adaptive_vertical_state_reset_replays_same_seed_exactly():
    seed = 731
    stimulus = neural_input(
        proximity_front=0.35,
        looming_front=0.2,
        velocity_up=0.3,
        energy_need=0.15,
    )
    brain = MaleCNSBrain(GRAPH, seed=seed, vertical_mode="adaptive")
    expected = actions(brain, stimulus, 40)
    actions(brain, stimulus, 200)
    assert abs(brain.vertical_tonic_drive) > 1e-5

    brain.reset(seed)
    assert brain.vertical_tonic_drive == 0.0
    replay = actions(brain, stimulus, 40)
    np.testing.assert_array_equal(replay, expected)


def test_all_descending_silence_after_adaptation_warmup_zeroes_actions():
    brain = MaleCNSBrain(GRAPH, seed=732, vertical_mode="adaptive")
    stimulus = neural_input(
        proximity_left=0.8,
        looming_front=0.6,
        velocity_forward=0.5,
        velocity_up=-0.25,
        energy_need=0.4,
        beacon=0.3,
    )
    warmup = actions(brain, stimulus, 200)
    assert np.max(np.abs(warmup)) > 1e-5
    assert abs(brain.vertical_tonic_drive) > 1e-5

    brain.set_disabled(brain.dn, True)
    post_lesion = actions(brain, stimulus, 20)
    assert np.array_equal(post_lesion, np.zeros_like(post_lesion))
    assert brain.vertical_tonic_drive == 0.0


@pytest.mark.parametrize(
    ("saved_mode", "loaded_mode"),
    [("legacy", "adaptive"), ("adaptive", "legacy")],
)
def test_checkpoint_rejects_vertical_mode_mismatch(tmp_path, saved_mode, loaded_mode):
    checkpoint = tmp_path / f"{saved_mode}.npz"
    MaleCNSBrain(GRAPH, seed=733, vertical_mode=saved_mode).save(checkpoint)
    target = MaleCNSBrain(GRAPH, seed=733, vertical_mode=loaded_mode)
    with pytest.raises(ValueError, match="vertical readout mode mismatch"):
        target.load(checkpoint)
