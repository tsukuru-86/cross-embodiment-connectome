import json
from pathlib import Path

import numpy as np

from cec.telemetry import telemetry_frame_bytes


ROOT = Path(__file__).resolve().parents[1]


def test_viewer_entrypoints_and_local_assets_exist():
    required = (
        "viewer/index.html",
        "viewer/app.js",
        "viewer/styles.css",
        "viewer/learn.html",
        "viewer/learn.css",
        "viewer/modules/protocol.js",
        "viewer/vendor/three.module.js",
        "viewer/vendor/OrbitControls.js",
    )
    for relative in required:
        path = ROOT / relative
        assert path.is_file(), relative
        assert path.stat().st_size > 0, relative


def test_brain_assets_match_active_telemetry_contract():
    metadata = json.loads((ROOT / "assets/brain/metadata.json").read_text(encoding="utf-8"))
    active_ids = metadata["active_ids"]
    active_groups = metadata["active_groups"]
    assert len(active_ids) == len(active_groups) == 6033
    assert set(active_groups) == {"navigation", "visual", "intermediate", "descending"}
    assert len(set(active_ids)) == len(active_ids)
    assert telemetry_frame_bytes(len(active_ids)) == 12_262

    positions = np.fromfile(ROOT / "assets/brain/positions.f32", dtype="<f4")
    assert positions.size == 3 * len(metadata["ids"])
    assert np.isfinite(positions).all()

    with np.load(ROOT / "assets/brain/connections.npz", allow_pickle=False) as graph:
        assert graph["pre"].shape == graph["post"].shape == graph["counts"].shape
        assert graph["pre"].size > 0
        assert int(graph["pre"].min()) >= 0
        assert int(graph["post"].min()) >= 0
        assert int(graph["pre"].max()) < len(active_ids)
        assert int(graph["post"].max()) < len(active_ids)


def test_api_smoke_script_is_present_and_does_not_use_browser_automation():
    source = (ROOT / "scripts/smoke_viewer.py").read_text(encoding="utf-8")
    assert "ClientSession" in source
    assert "ws_connect" in source
    assert "playwright" not in source.lower()
    assert "selenium" not in source.lower()
