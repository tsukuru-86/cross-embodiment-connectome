"""Build an auditable induced MaleCNS v1.0 graph from public Feather files.

No authentication, invented neurons or synthetic edge fallback. Large edge
tables are read in Arrow record batches rather than as a dense graph.
"""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time
import urllib.request
import numpy as np
import pyarrow as pa
import pyarrow.feather as feather

ROOT = Path(__file__).resolve().parents[2]
BASE = "https://storage.googleapis.com/flyem-male-cns/v1.0/connectome-data/flat-connectome/"
FILES = {
    "annotations": "body-annotations-male-cns-v1.0-minconf-0.5.feather",
    "edges": "connectome-weights-male-cns-v1.0-minconf-0.5.feather",
    "nt": "body-neurotransmitters-male-cns-v1.0.feather",
}
VISUAL_TYPES = ("LC4", "LPLC2", "LC6", "LPLC1", "LC22", "MeTu1", "MeTu2a", "MeTu3a", "MeTu3b", "MeTu3c")

def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

def download(raw: Path):
    raw.mkdir(parents=True, exist_ok=True)
    for name in FILES.values():
        target = raw / name
        if target.exists():
            # Arrow footer validation rejects interrupted downloads.
            with pa.memory_map(str(target), "r") as source:
                pa.ipc.open_file(source)
            continue
        partial = target.with_suffix(".partial")
        print(f"Downloading {BASE + name}", flush=True)
        request = urllib.request.Request(BASE + name, headers={"User-Agent": "CEC-Experiment01/0.1"})
        with urllib.request.urlopen(request, timeout=120) as response, open(partial, "wb") as out:
            while block := response.read(8 * 1024 * 1024):
                out.write(block)
        with pa.memory_map(str(partial), "r") as source:
            pa.ipc.open_file(source)
        partial.replace(target)

def edge_batches(path):
    with pa.memory_map(str(path), "r") as source:
        reader = pa.ipc.open_file(source)
        for i in range(reader.num_record_batches):
            batch = reader.get_batch(i)
            yield tuple(batch.column(batch.schema.get_field_index(k)).to_numpy() for k in ("body_pre", "body_post", "weight"))

def build(raw: Path, output: Path, intermediate_count=512):
    start = time.perf_counter()
    records = feather.read_table(raw / FILES["annotations"]).to_pylist()
    annotated = {int(r["bodyId"]): r for r in records}
    selected = {i for i, r in annotated.items() if r["superclass"] == "descending_neuron"
                or r["class"] == "CX" or r["type"] in VISUAL_TYPES}
    # Include the strongest central-brain bridge neurons touching the seed set.
    # ID lookup is bounded by observed IDs, not by potentially huge raw body IDs.
    candidate_ids = np.array(sorted(i for i, r in annotated.items() if r["superclass"] == "cb_intrinsic" and i not in selected))
    seed_ids = np.array(sorted(selected), dtype=np.int64)
    scores = np.zeros(len(candidate_ids), dtype=np.float64)
    def contains(sorted_ids, values):
        at = np.searchsorted(sorted_ids, values)
        return (at < len(sorted_ids)) & (sorted_ids[np.minimum(at, len(sorted_ids)-1)] == values)
    for pre, post, weight in edge_batches(raw / FILES["edges"]):
        for source, destination in ((pre, post), (post, pre)):
            mask = contains(seed_ids, source) & contains(candidate_ids, destination)
            np.add.at(scores, np.searchsorted(candidate_ids, destination[mask]), weight[mask])
    best = np.lexsort((candidate_ids, -scores))[:intermediate_count]
    selected.update(candidate_ids[best[scores[best] > 0]].tolist())
    ids = np.array(sorted(selected), dtype=np.int64)
    pres, posts, weights = [], [], []
    total_edges = 0
    for pre, post, weight in edge_batches(raw / FILES["edges"]):
        total_edges += len(weight)
        mask = contains(ids, pre) & contains(ids, post) & (weight > 0)
        pres.append(np.searchsorted(ids, pre[mask]).astype(np.int32))
        posts.append(np.searchsorted(ids, post[mask]).astype(np.int32))
        weights.append(weight[mask].astype(np.float32))
    nt_table = feather.read_table(raw / FILES["nt"], columns=["body", "consensus_nt"])
    bodies = nt_table["body"].to_numpy()
    nt_mask = contains(ids, bodies)
    nt_rows = nt_table.filter(pa.array(nt_mask)).to_pylist()
    nts = {int(r["body"]): r["consensus_nt"] for r in nt_rows}
    rows = [annotated[int(i)] for i in ids]
    labels = np.array([r["type"] or "untyped" for r in rows])
    classes = np.array([r["superclass"] or "unknown" for r in rows])
    regions = np.array([r["class"] or "unknown" for r in rows])
    sides = np.array([r["somaSide"] or r["rootSide"] or "U" for r in rows])
    transmitters = np.array([nts.get(int(i), "unclear") for i in ids])
    groups = np.where(classes == "descending_neuron", "descending", np.where(
        regions == "CX", "navigation", np.where(np.isin(labels, VISUAL_TYPES), "visual", "intermediate")))
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, ids=ids, pre=np.concatenate(pres), post=np.concatenate(posts),
                        counts=np.concatenate(weights), types=labels, sides=sides,
                        groups=groups, neurotransmitters=transmitters,
                        dataset=np.array("male-cns:v1.0"))
    manifest = {
        "dataset": "male-cns:v1.0", "license": "CC-BY-4.0",
        "attribution": "MaleCNS collaboration: FlyEM/HHMI Janelia, University of Cambridge, MRC LMB, Google Research; Berg et al.",
        "official_docs": "https://male-cns.janelia.org/download/",
        "retrieved_date": time.strftime("%Y-%m-%d"),
        "source_files": {k: {"url": BASE+v, "sha256": sha256(raw/v), "bytes": (raw/v).stat().st_size} for k,v in FILES.items()},
        "selection": {"all_descending_neurons": True, "all_class_CX": True,
                      "visual_types": VISUAL_TYPES, "strongest_cb_bridges": intermediate_count},
        "neurons": len(ids), "edges": sum(len(w) for w in weights),
        "source_edges": total_edges, "groups": dict(Counter(groups.tolist())),
        "neurotransmitters": dict(Counter(transmitters.tolist())),
        "graph_sha256": sha256(output), "build_seconds": time.perf_counter()-start,
        "transformations": ["induced subgraph; retain all positive synapse-count edges between selected neurons",
                            "no rewiring; no fitted biological parameters; no neuromuscular edges",
                            "runtime incoming L1 normalization; GABA/glutamate/histamine negative (model assumption), others positive"],
    }
    output.with_suffix(".json").write_text(json.dumps(manifest, indent=2)+"\n")
    print(json.dumps({k: manifest[k] for k in ("neurons", "edges", "groups", "build_seconds")}, indent=2))
    return manifest

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args()
    raw, out = ROOT/"data/raw", ROOT/"data/processed/malecns_v1.npz"
    if out.exists() and not args.rebuild:
        manifest = json.loads(out.with_suffix(".json").read_text())
        if sha256(out) != manifest["graph_sha256"]:
            raise ValueError("Processed graph checksum mismatch; inspect files before rebuilding")
        print(f"Verified cached graph: {out}")
        return
    if args.download:
        download(raw)
    build(raw, out)

if __name__ == "__main__":
    main()
