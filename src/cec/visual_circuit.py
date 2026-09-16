"""Offline, artificial LC4/LPLC2 stimulation assay; never commands a body.

Not an optical looming encoder, a spiking GF model, or a flight controller.
The existing sparse rate dynamics and official subset topology are unchanged.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import time

import numpy as np

from .brain import MaleCNSBrain
from .interfaces import NeuralInput

ROOT = Path(__file__).resolve().parents[2]
FEATURES = ("lc4_drive", "lplc2_drive")
CONDITIONS = {
    "lc4": ((1, 0), ()),
    "lplc2": ((0, 1), ()),
    "both": ((1, 1), ()),
    "lc4_silenced": ((1, 1), ("LC4",)),
    "lplc2_silenced": ((1, 1), ("LPLC2",)),
    "inputs_silenced": ((1, 1), ("LC4", "LPLC2")),
    "gf_silenced": ((1, 1), ("DNp01",)),
    "graph_disconnected": ((1, 1), ()),
}


class VisualCircuitProbeBrain(MaleCNSBrain):
    """Dimensionless current electrodes targeted by exact annotation and side."""

    def __init__(self, path=ROOT / "data/processed/malecns_v1.npz", seed=11,
                 side="both", recurrent_gain=1.35):
        if side not in {"both", "L", "R"}:
            raise ValueError("side must be both, L, or R")
        super().__init__(path=path, seed=seed, noise_scale=0, plasticity=False,
                         recurrent_gain=recurrent_gain)
        self.electrodes = np.zeros((len(self.ids), 2), dtype=np.float32)
        for column, cell_type in enumerate(("LC4", "LPLC2")):
            mask = self.types == cell_type
            if side != "both":
                mask &= self.sides == side
            if not np.any(mask):
                raise ValueError(f"No annotated {cell_type} cells for side {side}")
            self.electrodes[mask, column] = 1
        if not np.any(self.types == "DNp01"):
            raise ValueError("No annotated DNp01 output cells")

    def _external_drive(self, sensors):
        x = np.asarray(sensors.values)
        if sensors.names != FEATURES or x.shape != (2,):
            raise ValueError("Expected lc4_drive, lplc2_drive")
        if not np.isfinite(x).all() or np.any((x < 0) | (x > 1)):
            raise ValueError("Artificial drive must be finite in [0, 1]")
        return self.electrodes @ x


def graph_audit(path):
    with np.load(path, allow_pickle=False) as data:
        types, ids = data["types"], data["ids"]
        pre, post, counts = data["pre"], data["post"], data["counts"]
        populations = {}
        for name in ("LC4", "LPLC2", "DNp01", "DNa02", "LLPC1"):
            mask = types == name
            populations[name] = {"count": int(mask.sum()), "ids": ids[mask].tolist()}
        for name in ("T4", "T5", "HS", "VS", "LC10"):
            populations[name + "_prefix"] = {"count": int(np.char.startswith(types, name).sum())}
        edges = {}
        for name in ("LC4", "LPLC2"):
            mask = (types[pre] == name) & (types[post] == "DNp01")
            pairs = np.column_stack((pre[mask], post[mask]))
            edges[name + "_to_DNp01"] = {
                "directed_pairs": len(np.unique(pairs, axis=0)),
                "annotated_synapses": int(counts[mask].sum()),
            }
        return {"dataset": str(data["dataset"]), "neurons": len(ids),
                "edges": len(pre), "populations": populations, "direct_edges": edges}


def paired_trial(brain, condition, level, seed=11, dt=.01):
    """Two seconds: baseline [0,1), stimulus [1,1.4), recovery [1.4,2).

    Each stimulus is compared with zero input under the SAME intervention,
    initial state and seed. Post-step samples carry interval-end timestamps.
    """
    if condition not in CONDITIONS:
        raise ValueError("Unknown condition")
    if not np.isfinite(level) or not 0 < level <= 1:
        raise ValueError("level must be in (0, 1]")
    if not np.isfinite(dt) or dt <= 0 or dt > .02 or not np.isclose(1 / dt, round(1 / dt)):
        raise ValueError("dt must divide 1 second and be in (0, .02]")
    drive, disabled_types = CONDITIONS[condition]
    brain.recurrent_gain = 0 if condition == "graph_disconnected" else 1.35
    brain.set_disabled(np.arange(len(brain.ids)), False)
    brain.set_disabled(np.flatnonzero(np.isin(brain.types, disabled_types)), True)
    selected = np.flatnonzero(np.isin(brain.types, ["DNp01", "DNa02"]))
    starts = np.arange(round(2 / dt)) * dt
    pulse = (starts >= 1) & (starts < 1.4)
    inputs = pulse[:, None] * np.asarray(drive)[None, :] * level
    traces = []
    for stimulated in (False, True):
        brain.reset(seed)
        rates = np.empty((len(starts), len(selected)), dtype=np.float32)
        for i, values in enumerate(inputs):
            brain.step(NeuralInput(values if stimulated else np.zeros(2), FEATURES), dt)
            rates[i] = brain.rates[selected]
        traces.append(rates)
    gf = brain.types[selected] == "DNp01"
    evoked = traces[1] - traces[0]
    response = evoked[pulse][:, gf].mean(axis=0)
    result = {"condition": condition, "level": float(level),
              "disabled_types": list(disabled_types), "gf_ids": brain.ids[selected][gf].tolist(),
              "gf_mean_evoked_during_stimulus": response.tolist(),
              "gf_peak_absolute_evoked": float(np.abs(evoked[:, gf]).max()),
              "gf_stimulated_max_rate": float(traces[1][:, gf].max())}
    return result, {"time_s": starts + dt, "inputs": inputs, "ids": brain.ids[selected],
                    "types": brain.types[selected], "sides": brain.sides[selected],
                    "control_rates": traces[0], "stimulated_rates": traces[1]}


def run(output, graph, seed=11, side="both", levels=(.1, .4, .8)):
    output, graph = Path(output).resolve(), Path(graph).resolve()
    if not output.is_relative_to(ROOT) or not graph.is_relative_to(ROOT):
        raise ValueError("Graph and output must be inside PROJECT_ROOT")
    # No silent overwrites of an earlier experiment.
    output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    brain = VisualCircuitProbeBrain(graph, seed, side)
    rows = []
    for condition in CONDITIONS:
        for index, level in enumerate(levels):
            result, trace = paired_trial(brain, condition, level, seed)
            filename = f"{condition}-{index}.npz"
            np.savez_compressed(output / filename, **trace)
            rows.append({**result, "trace": filename})
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    sources = (Path(__file__), ROOT / "src/cec/brain.py", ROOT / "src/cec/interfaces.py")
    report = {
        "schema": "cec.visual-circuit-probe.v1", "created_utc": datetime.now(timezone.utc).isoformat(),
        "commit": commit, "source_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        "graph_sha256": brain.graph_hash, "graph": str(graph.relative_to(ROOT)),
        "seed": seed, "side": side, "dt_s": .01, "noise_scale": 0, "plasticity": False,
        "normal_recurrent_gain": 1.35, "levels": list(levels),
        "stimulus_interval_s": [1., 1.4], "trial_duration_s": 2.,
        "units": "dimensionless artificial input and rate; NOT Hz, spikes, or measured optic flow",
        "scope": "offline neural response only; ActionIntent discarded; no drone actuation",
        "control": "same-mask, same-gain, same-seed zero-input trial for every stimulated trial",
        "audit": graph_audit(graph), "trials": rows, "wall_seconds": time.perf_counter() - started,
    }
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "experiments/visual-circuit")
    parser.add_argument("--graph", type=Path, default=ROOT / "data/processed/malecns_v1.npz")
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--side", choices=("both", "L", "R"), default="both")
    args = parser.parse_args()
    report = run(args.output, args.graph, args.seed, args.side)
    print(json.dumps({"output": str(args.output), "trials": len(report["trials"]),
                      "wall_seconds": report["wall_seconds"]}))


if __name__ == "__main__":
    main()
