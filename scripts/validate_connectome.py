#!/usr/bin/env python3
"""Audit the processed MaleCNS graph and run causal neural sensitivity probes.

The probes measure whether inputs perturb connectome-constrained activity and
actions.  They do not constitute evidence of successful obstacle avoidance.
"""

from __future__ import annotations

import argparse
from collections import deque
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy import sparse


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from cec.brain import MaleCNSBrain  # noqa: E402
from cec.interfaces import NeuralInput  # noqa: E402
from cec.sensors import FEATURE_NAMES  # noqa: E402


EXAMPLE_PREFIXES = ("DNp01", "DNa02", "PFL", "EPG", "LC4", "LPLC2")
GROUP_ORDER = ("visual", "navigation", "intermediate", "descending")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _python_number(value: np.generic | float | int) -> float | int:
    value = value.item() if isinstance(value, np.generic) else value
    return int(value) if float(value).is_integer() else float(value)


def _multi_source_distances(pre: np.ndarray, post: np.ndarray, sources: np.ndarray, n: int) -> np.ndarray:
    adjacency = sparse.csr_matrix(
        (np.ones(len(pre), dtype=np.uint8), (pre, post)), shape=(n, n)
    )
    adjacency.sum_duplicates()
    distances = np.full(n, -1, dtype=np.int32)
    distances[sources] = 0
    queue = deque(int(index) for index in sources)
    while queue:
        source = queue.popleft()
        start, stop = adjacency.indptr[source : source + 2]
        for target in adjacency.indices[start:stop]:
            if distances[target] < 0:
                distances[target] = distances[source] + 1
                queue.append(int(target))
    return distances


def validate_graph(graph_path: Path, manifest_path: Path) -> dict:
    manifest = json.loads(manifest_path.read_text())
    actual_hash = sha256(graph_path)
    if actual_hash != manifest["graph_sha256"]:
        raise ValueError("processed graph checksum does not match its manifest")

    with np.load(graph_path, allow_pickle=False) as graph:
        required = {
            "ids", "pre", "post", "counts", "types", "sides",
            "groups", "neurotransmitters", "dataset",
        }
        missing = required.difference(graph.files)
        if missing:
            raise ValueError(f"processed graph is missing arrays: {sorted(missing)}")
        ids = graph["ids"].copy()
        pre = graph["pre"].copy()
        post = graph["post"].copy()
        counts = graph["counts"].copy()
        types = graph["types"].astype(str)
        sides = graph["sides"].astype(str)
        groups = graph["groups"].astype(str)
        neurotransmitters = graph["neurotransmitters"].astype(str)
        dataset = str(graph["dataset"])

    n, edge_count = len(ids), len(pre)
    if dataset != manifest["dataset"] or dataset != "male-cns:v1.0":
        raise ValueError("dataset version mismatch")
    if manifest["neurons"] != n or manifest["edges"] != edge_count:
        raise ValueError("manifest neuron/edge count mismatch")
    if not (len(post) == len(counts) == edge_count):
        raise ValueError("edge arrays differ in length")
    if not all(len(array) == n for array in (types, sides, groups, neurotransmitters)):
        raise ValueError("neuron metadata arrays differ in length")
    if not np.issubdtype(ids.dtype, np.integer) or len(np.unique(ids)) != n or np.any(ids <= 0):
        raise ValueError("body IDs must be unique positive integers")
    if not np.issubdtype(pre.dtype, np.integer) or not np.issubdtype(post.dtype, np.integer):
        raise ValueError("edge endpoints must be integer indices")
    if np.any(pre < 0) or np.any(post < 0) or np.any(pre >= n) or np.any(post >= n):
        raise ValueError("edge endpoint outside neuron array")
    if not np.all(np.isfinite(counts)) or np.any(counts <= 0) or not np.all(counts == np.floor(counts)):
        raise ValueError("synapse counts must be finite positive integers")
    edge_keys = pre.astype(np.int64) * n + post
    if len(np.unique(edge_keys)) != edge_count:
        raise ValueError("duplicate directed edges in processed graph")
    observed_groups = {name: int(np.count_nonzero(groups == name)) for name in np.unique(groups)}
    if observed_groups != manifest["groups"]:
        raise ValueError("manifest group counts differ from graph")

    directed_counts: dict[str, dict[str, dict[str, float | int]]] = {}
    for source_group in GROUP_ORDER:
        directed_counts[source_group] = {}
        source_mask = groups[pre] == source_group
        for target_group in GROUP_ORDER:
            mask = source_mask & (groups[post] == target_group)
            directed_counts[source_group][target_group] = {
                "edge_count": int(np.count_nonzero(mask)),
                "synapse_count": _python_number(np.sum(counts[mask], dtype=np.float64)),
            }

    visual = np.flatnonzero(groups == "visual")
    descending = np.flatnonzero(groups == "descending")
    distances = _multi_source_distances(pre, post, visual, n)
    dn_distances = distances[descending]
    reachable = dn_distances >= 0
    reachable_hops = dn_distances[reachable]
    reachability = {
        "visual_source_neurons": int(len(visual)),
        "descending_neurons": int(len(descending)),
        "reachable_descending_neurons": int(np.count_nonzero(reachable)),
        "reachable_fraction": float(np.mean(reachable)),
        "direct_visual_to_descending": int(np.count_nonzero(dn_distances == 1)),
        "shortest_hops_min": int(reachable_hops.min()) if len(reachable_hops) else None,
        "shortest_hops_mean": float(reachable_hops.mean()) if len(reachable_hops) else None,
        "shortest_hops_max": int(reachable_hops.max()) if len(reachable_hops) else None,
    }

    examples = {}
    for prefix in EXAMPLE_PREFIXES:
        matches = np.flatnonzero(np.char.startswith(types, prefix))
        if len(matches) == 0:
            raise ValueError(f"expected cell type prefix absent: {prefix}")
        examples[prefix] = [
            {
                "body_id": int(ids[index]),
                "type": str(types[index]),
                "group": str(groups[index]),
                "side": str(sides[index]),
            }
            for index in matches[:8]
        ]

    return {
        "dataset": dataset,
        "graph_sha256": actual_hash,
        "checksum_matches_manifest": True,
        "neurons": n,
        "edges": edge_count,
        "synapse_count": _python_number(np.sum(counts, dtype=np.float64)),
        "groups": observed_groups,
        "directed_group_connections": directed_counts,
        "visual_to_descending_reachability": reachability,
        "examples": examples,
        "integrity": {
            "all_body_ids_unique_positive": True,
            "all_edge_indices_in_bounds": True,
            "all_synapse_counts_positive_integral": True,
            "all_directed_edges_unique": True,
        },
    }


def _input(**features: float) -> NeuralInput:
    values = np.zeros(len(FEATURE_NAMES), dtype=np.float32)
    for name, value in features.items():
        values[FEATURE_NAMES.index(name)] = value
    return NeuralInput(values, FEATURE_NAMES)


def _trajectory(brain: MaleCNSBrain, neural_input: NeuralInput, steps: int, dt: float) -> np.ndarray:
    return np.asarray([brain.step(neural_input, dt).as_array() for _ in range(steps)])


def neural_probes(graph_path: Path, seed: int = 1701, steps: int = 100, dt: float = 0.02) -> dict:
    blank = _input()
    left = _input(proximity_left=1.0)
    right = _input(proximity_right=1.0)
    navigation = _input(velocity_forward=1.0)

    quiet_brain = MaleCNSBrain(graph_path, seed=seed, noise_scale=0.0)
    noisy_brain = MaleCNSBrain(graph_path, seed=seed, noise_scale=0.08)
    quiet = _trajectory(quiet_brain, blank, steps, dt)
    noisy = _trajectory(noisy_brain, blank, steps, dt)
    quiet_std = np.std(quiet, axis=0)
    noisy_std = np.std(noisy, axis=0)

    left_brain = MaleCNSBrain(graph_path, seed=seed, noise_scale=0.0)
    right_brain = MaleCNSBrain(graph_path, seed=seed, noise_scale=0.0)
    left_actions = _trajectory(left_brain, left, steps, dt)
    right_actions = _trajectory(right_brain, right, steps, dt)

    ablations = {}
    for label, gain in (("recurrent_gain_0", 0.0), ("recurrent_gain_normal", 1.35)):
        baseline_brain = MaleCNSBrain(graph_path, seed=seed, noise_scale=0.0, recurrent_gain=gain)
        stimulated_brain = MaleCNSBrain(graph_path, seed=seed, noise_scale=0.0, recurrent_gain=gain)
        navigation_brain = MaleCNSBrain(graph_path, seed=seed, noise_scale=0.0, recurrent_gain=gain)
        baseline_actions = _trajectory(baseline_brain, blank, steps, dt)
        stimulated_actions = _trajectory(stimulated_brain, left, steps, dt)
        navigation_actions = _trajectory(navigation_brain, navigation, steps, dt)
        dn_rate_delta = stimulated_brain.rates[stimulated_brain.dn] - baseline_brain.rates[baseline_brain.dn]
        navigation_dn_delta = navigation_brain.rates[navigation_brain.dn] - baseline_brain.rates[baseline_brain.dn]
        ablations[label] = {
            "gain": gain,
            "action_trajectory_l2_delta": float(np.linalg.norm(stimulated_actions - baseline_actions)),
            "action_final_l2_delta": float(np.linalg.norm(stimulated_actions[-1] - baseline_actions[-1])),
            "descending_rate_l2_delta": float(np.linalg.norm(dn_rate_delta)),
            "navigation_action_trajectory_l2_delta": float(np.linalg.norm(navigation_actions - baseline_actions)),
            "navigation_descending_rate_l2_delta": float(np.linalg.norm(navigation_dn_delta)),
        }

    if not float(np.linalg.norm(noisy_std)) > float(np.linalg.norm(quiet_std)) + 1e-4:
        raise AssertionError("neural noise did not increase spontaneous action variation")
    if not float(np.linalg.norm(left_actions - right_actions)) > 1e-3:
        raise AssertionError("left and right sensory probes did not produce distinguishable actions")
    if ablations["recurrent_gain_0"]["action_trajectory_l2_delta"] > 1e-7:
        raise AssertionError("visual input reached actions with recurrent transmission ablated")
    if ablations["recurrent_gain_0"]["descending_rate_l2_delta"] > 1e-7:
        raise AssertionError("visual input reached descending neurons with recurrent transmission ablated")
    if ablations["recurrent_gain_0"]["navigation_action_trajectory_l2_delta"] > 1e-7:
        raise AssertionError("navigation input reached actions with recurrent transmission ablated")
    if ablations["recurrent_gain_0"]["navigation_descending_rate_l2_delta"] > 1e-7:
        raise AssertionError("navigation input reached descending neurons with recurrent transmission ablated")
    if ablations["recurrent_gain_normal"]["action_trajectory_l2_delta"] <= 1e-3:
        raise AssertionError("normal recurrent graph did not transmit visual perturbation")
    if ablations["recurrent_gain_normal"]["navigation_action_trajectory_l2_delta"] <= 1e-3:
        raise AssertionError("normal recurrent graph did not transmit navigation perturbation")

    return {
        "seed": seed,
        "steps": steps,
        "dt_seconds": dt,
        "blank_input": {
            "no_noise_action_temporal_std": quiet_std.tolist(),
            "noise_action_temporal_std": noisy_std.tolist(),
            "no_noise_temporal_std_l2": float(np.linalg.norm(quiet_std)),
            "noise_temporal_std_l2": float(np.linalg.norm(noisy_std)),
            "temporal_std_l2_increase": float(np.linalg.norm(noisy_std) - np.linalg.norm(quiet_std)),
        },
        "left_vs_right_proximity": {
            "left_final_action": left_actions[-1].tolist(),
            "right_final_action": right_actions[-1].tolist(),
            "final_action_l2_difference": float(np.linalg.norm(left_actions[-1] - right_actions[-1])),
            "trajectory_l2_difference": float(np.linalg.norm(left_actions - right_actions)),
        },
        "recurrent_transmission_ablation": ablations,
        "interpretation": (
            "These controlled probes measure action sensitivity to neural noise and artificial sensory electrodes. "
            "The zero-gain result tests that visual input has no direct sensor-to-action bypass; it does not "
            "demonstrate obstacle avoidance or biological retinotopy."
        ),
    }


def build_report(graph_path: Path, manifest_path: Path) -> dict:
    return {
        "graph_audit": validate_graph(graph_path, manifest_path),
        "neural_probes": neural_probes(graph_path),
        "claim_scope": (
            "Graph provenance, directed reachability, and causal sensitivity are validated. "
            "Closed-loop obstacle-avoidance performance requires separate multi-episode experiments."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph", type=Path, default=ROOT / "data/processed/malecns_v1.npz")
    parser.add_argument("--manifest", type=Path, default=ROOT / "data/processed/malecns_v1.json")
    parser.add_argument("--output", type=Path, default=ROOT / "experiments/neural_validation.json")
    args = parser.parse_args()
    report = build_report(args.graph, args.manifest)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    reachability = report["graph_audit"]["visual_to_descending_reachability"]
    ablation = report["neural_probes"]["recurrent_transmission_ablation"]
    print(json.dumps({
        "output": str(args.output),
        "neurons": report["graph_audit"]["neurons"],
        "edges": report["graph_audit"]["edges"],
        "reachable_descending_neurons": reachability["reachable_descending_neurons"],
        "descending_neurons": reachability["descending_neurons"],
        "normal_visual_action_l2": ablation["recurrent_gain_normal"]["action_trajectory_l2_delta"],
        "ablated_visual_action_l2": ablation["recurrent_gain_0"]["action_trajectory_l2_delta"],
        "normal_navigation_action_l2": ablation["recurrent_gain_normal"]["navigation_action_trajectory_l2_delta"],
        "ablated_navigation_action_l2": ablation["recurrent_gain_0"]["navigation_action_trajectory_l2_delta"],
    }, indent=2))


if __name__ == "__main__":
    main()
