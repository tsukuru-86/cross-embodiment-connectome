from pathlib import Path

import numpy as np
import pytest

from cec.interfaces import NeuralInput
from cec.visual_circuit import FEATURES, ROOT, VisualCircuitProbeBrain, graph_audit, paired_trial, run

GRAPH = Path(__file__).resolve().parents[1] / "data/processed/malecns_v1.npz"


@pytest.fixture
def brain():
    if not GRAPH.is_file():
        pytest.skip("official subset unavailable")
    return VisualCircuitProbeBrain(GRAPH)


def test_electrodes_are_exact_visual_types_not_dn(brain):
    for column, name in enumerate(("LC4", "LPLC2")):
        np.testing.assert_array_equal(brain.electrodes[:, column] > 0, brain.types == name)
    assert not brain.electrodes[brain.dn].any()
    assert brain.noise_scale == 0 and not brain.plasticity


def test_side_filter():
    brain = VisualCircuitProbeBrain(GRAPH, side="L")
    assert (brain.sides[np.any(brain.electrodes > 0, axis=1)] == "L").all()
    with pytest.raises(ValueError):
        VisualCircuitProbeBrain(GRAPH, side="unknown")


@pytest.mark.parametrize("values", [[-1, 0], [1.1, 0], [np.nan, 0], [np.inf, 0], [0]])
def test_input_validation(brain, values):
    with pytest.raises(ValueError):
        brain.step(NeuralInput(np.array(values), FEATURES), .01)


@pytest.mark.parametrize("condition", ["inputs_silenced", "gf_silenced", "graph_disconnected"])
def test_interventions_remove_evoked_gf_response(brain, condition):
    result, trace = paired_trial(brain, condition, .8)
    assert result["gf_peak_absolute_evoked"] == 0
    if condition == "gf_silenced":
        assert result["gf_stimulated_max_rate"] == 0
    assert trace["inputs"].shape == (200, 2)
    assert trace["time_s"][-1] == 2


def test_real_graph_response_and_paired_timing(brain):
    weights = brain.weights.data.copy()
    result, trace = paired_trial(brain, "both", .4)
    assert result["gf_peak_absolute_evoked"] > 0
    np.testing.assert_array_equal(trace["control_rates"][:100], trace["stimulated_rates"][:100])
    _, repeat = paired_trial(brain, "both", .4)
    np.testing.assert_array_equal(trace["stimulated_rates"], repeat["stimulated_rates"])
    np.testing.assert_array_equal(brain.weights.data, weights)


def test_audit_keeps_pairs_distinct_from_synapses():
    audit = graph_audit(GRAPH)
    assert audit["populations"]["DNp01"]["count"] == 2
    assert audit["populations"]["T4_prefix"]["count"] == 0
    assert audit["direct_edges"]["LPLC2_to_DNp01"] == {"directed_pairs": 185, "annotated_synapses": 4862}
    assert audit["direct_edges"]["LC4_to_DNp01"] == {"directed_pairs": 126, "annotated_synapses": 6362}


def test_output_never_overwrites_or_escapes_project(tmp_path):
    with pytest.raises(FileExistsError):
        run(tmp_path, GRAPH)
    with pytest.raises(ValueError, match="PROJECT_ROOT"):
        run(ROOT.parent / "forbidden-probe-output", GRAPH)


def test_condition_owns_gain_and_restores_normal_model(brain):
    paired_trial(brain, "graph_disconnected", .4)
    assert brain.recurrent_gain == 0
    result, _ = paired_trial(brain, "both", .4)
    assert brain.recurrent_gain == 1.35
    assert result["gf_peak_absolute_evoked"] > 0
