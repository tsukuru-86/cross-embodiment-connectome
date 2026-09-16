"""Export measured anatomical soma points; never fabricate missing coordinates."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pyarrow.feather as feather
from .connectome import ROOT, FILES

def export():
    output = ROOT / "assets/brain"
    output.mkdir(parents=True, exist_ok=True)
    graph_path = ROOT / "data/processed/malecns_v1.npz"
    with np.load(graph_path, allow_pickle=False) as g:
        graph = {key: g[key] for key in g.files}
    raw = ROOT / "data/raw" / FILES["annotations"]
    if not raw.exists():
        raise FileNotFoundError("Anatomical export requires official annotation Feather (14 MB), not a synthetic layout")
    records = feather.read_table(raw).to_pylist()
    annotation = {int(r["bodyId"]): r for r in records}
    records = sorted((r for r in records if r["superclass"] is not None and r["somaLocation"] is not None
                      and np.isfinite(r["somaLocation"]).all()), key=lambda r:r["bodyId"])
    positions = np.array([r["somaLocation"] for r in records], dtype="<f4")*.008
    positions.tofile(output/"positions.f32")
    lookup = {int(r["bodyId"]): i for i,r in enumerate(records)}
    active = {int(body):i for i,body in enumerate(graph["ids"])}
    active_indices = [lookup.get(int(body), -1) for body in graph["ids"]]
    region = lambda r: r["class"] or r["superclass"] or "unknown"
    metadata = {
        "schema_version":1, "dataset":"male-cns:v1.0", "coordinate_units":"micrometers",
        "coordinate_source":"somaLocation (8nm voxel coordinates)",
        "ids":[int(r["bodyId"]) for r in records],
        "types":[r["type"] or "untyped" for r in records],
        "regions":[region(r) for r in records],
        "sides":[r["somaSide"] or r["rootSide"] or "U" for r in records],
        "groups":[str(graph["groups"][active[r["bodyId"]]]) if r["bodyId"] in active else "unmodelled" for r in records],
        "active_indices": active_indices, "active_ids":graph["ids"].tolist(),
        "active_groups":graph["groups"].tolist(),
        "active_metadata": {"ids":graph["ids"].tolist(), "types":graph["types"].tolist(),
                            "groups":graph["groups"].tolist(), "sides":graph["sides"].tolist(),
                            "regions":[region(annotation[int(i)]) for i in graph["ids"]]},
        "missing_active_coordinates": int(sum(i<0 for i in active_indices)),
        "missing_context_coordinates": sum(r["superclass"] is not None and r["somaLocation"] is None for r in annotation.values()),
        "context_count":len(records), "simulated_count":len(graph["ids"]),
        "graph_sha256":hashlib.sha256(graph_path.read_bytes()).hexdigest(),
        "license":"CC-BY-4.0", "attribution":"MaleCNS collaboration / Berg et al., official v1.0 release",
        "source":"https://male-cns.janelia.org/download/",
        "region_note":"Annotation class/superclass labels, not measured per-neuron neuropil occupancy",
    }
    (output/"metadata.json").write_text(json.dumps(metadata,separators=(",",":")))
    np.savez_compressed(output/"connections.npz", pre=graph["pre"],post=graph["post"],counts=graph["counts"])
    print({k:metadata[k] for k in ("context_count","simulated_count","missing_active_coordinates","missing_context_coordinates")})

if __name__ == "__main__":
    export()
