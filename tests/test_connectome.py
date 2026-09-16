import importlib.util
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/validate_connectome.py"
GRAPH = ROOT / "data/processed/malecns_v1.npz"
MANIFEST = ROOT / "data/processed/malecns_v1.json"


def load_validation_module():
    spec = importlib.util.spec_from_file_location("validate_connectome", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_official_graph_integrity_reachability_and_examples():
    validation = load_validation_module()
    audit = validation.validate_graph(GRAPH, MANIFEST)
    assert audit["checksum_matches_manifest"]
    assert audit["neurons"] == 6033
    assert audit["edges"] == 704549
    assert all(audit["integrity"].values())
    assert sum(audit["groups"].values()) == audit["neurons"]
    directed_edges = sum(
        values["edge_count"]
        for targets in audit["directed_group_connections"].values()
        for values in targets.values()
    )
    assert directed_edges == audit["edges"]
    reachability = audit["visual_to_descending_reachability"]
    assert reachability["reachable_descending_neurons"] > 0
    assert reachability["reachable_descending_neurons"] <= reachability["descending_neurons"]
    assert reachability["shortest_hops_min"] >= 1
    assert set(audit["examples"]) == {"DNp01", "DNa02", "PFL", "EPG", "LC4", "LPLC2"}
    assert all(audit["examples"][name] for name in audit["examples"])


def test_causal_probes_show_noise_directionality_and_no_bypass():
    validation = load_validation_module()
    probes = validation.neural_probes(GRAPH, seed=1701, steps=80, dt=0.02)
    blank = probes["blank_input"]
    assert blank["noise_temporal_std_l2"] > blank["no_noise_temporal_std_l2"] + 1e-4
    assert probes["left_vs_right_proximity"]["trajectory_l2_difference"] > 1e-3
    ablation = probes["recurrent_transmission_ablation"]
    assert ablation["recurrent_gain_0"]["action_trajectory_l2_delta"] < 1e-7
    assert ablation["recurrent_gain_0"]["descending_rate_l2_delta"] < 1e-7
    assert ablation["recurrent_gain_0"]["navigation_action_trajectory_l2_delta"] < 1e-7
    assert ablation["recurrent_gain_0"]["navigation_descending_rate_l2_delta"] < 1e-7
    assert ablation["recurrent_gain_normal"]["action_trajectory_l2_delta"] > 1e-3
    assert ablation["recurrent_gain_normal"]["descending_rate_l2_delta"] > 1e-3
    assert ablation["recurrent_gain_normal"]["navigation_action_trajectory_l2_delta"] > 1e-3
    assert ablation["recurrent_gain_normal"]["navigation_descending_rate_l2_delta"] > 1e-3


def test_root_script_execution_writes_json(tmp_path):
    output = tmp_path / "neural_validation.json"
    completed = subprocess.run(
        [sys.executable, str(SCRIPT), "--output", str(output)],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    assert output.is_file()
    assert '"reachable_descending_neurons"' in completed.stdout
