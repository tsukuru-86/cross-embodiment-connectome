import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from cec.sensor_lab import PROFILES, SCENARIOS, build_sensor_lab


ROOT = Path(__file__).resolve().parents[1]
ASSET = ROOT / "assets/sensor_lab/scenarios.json"


@pytest.fixture(scope="module")
def noiseless():
    return build_sensor_lab(seed=42, noise_sigma_m=0.0, dropout_probability=0.0)


def scenario(dataset, identifier):
    return next(item for item in dataset["scenarios"] if item["id"] == identifier)


def test_profile_metadata_is_immutable_normalized_and_matches_fov_assumptions():
    assert isinstance(PROFILES, tuple)
    assert {profile.id for profile in PROFILES} == {"legacy8", "front_tof", "surround6"}
    for profile in PROFILES:
        assert all(np.linalg.norm(direction) == pytest.approx(1.0) for direction in profile.directions)
        with pytest.raises(Exception):
            profile.range_m = 99.0
    tof = next(profile for profile in PROFILES if profile.id == "front_tof")
    assert (tof.rows, tof.cols, len(tof.directions)) == (8, 8, 64)
    horizontal_angles = [np.degrees(np.arctan2(direction[1], direction[0])) for direction in tof.directions]
    vertical_angles = [np.degrees(np.arctan2(direction[2], direction[0])) for direction in tof.directions]
    assert min(horizontal_angles) == pytest.approx(-22.5)
    assert max(horizontal_angles) == pytest.approx(22.5)
    assert min(vertical_angles) == pytest.approx(-22.5)
    assert max(vertical_angles) == pytest.approx(22.5)


def test_dataset_schema_frames_bounds_and_real_frontal_raycast(noiseless):
    assert list(noiseless) == ["schema", "assumptions", "profiles", "scenarios"]
    assert noiseless["schema"] == 1
    assert len(noiseless["profiles"]) == 3
    assert len(noiseless["scenarios"]) == len(SCENARIOS) == 5
    frontal = scenario(noiseless, "frontal_approach")
    assert len(frontal["frames"]) == 81
    assert frontal["frames"][0]["t"] == 0.0
    assert frontal["frames"][-1]["t"] == 4.0
    assert frontal["frames"][0]["object_position"] == [4.5, 0.0, 1.2]
    assert frontal["frames"][-1]["object_position"] == pytest.approx([0.6, 0.0, 1.2])
    legacy = frontal["frames"][0]["measurements"]["legacy8"]
    assert legacy["valid"] and legacy["target_hits"][0]
    assert legacy["range_valid"][0]
    assert legacy["ranges"][0] == pytest.approx(4.5 - 0.25, abs=1e-9)

    lengths = {profile.id: len(profile.directions) for profile in PROFILES}
    for scene in noiseless["scenarios"]:
        for frame in scene["frames"]:
            for profile_id, measurement in frame["measurements"].items():
                assert len(measurement["ranges"]) == lengths[profile_id]
                assert len(measurement["range_valid"]) == lengths[profile_id]
                assert len(measurement["target_hits"]) == lengths[profile_id]
                assert measurement["valid"] == any(measurement["range_valid"])
                for value, ray_valid, target_hit in zip(
                    measurement["ranges"], measurement["range_valid"], measurement["target_hits"]
                ):
                    if ray_valid:
                        assert np.isfinite(value)
                        assert 0.0 <= value <= measurement["max_range_m"]
                    else:
                        assert value is None
                        assert not target_hit
                if not measurement["valid"]:
                    assert not measurement["detected"]


def test_latency_is_delivered_without_future_samples(noiseless):
    profiles = {profile["id"]: profile for profile in noiseless["profiles"]}
    frontal = scenario(noiseless, "frontal_approach")
    first = frontal["frames"][0]["measurements"]
    assert first["legacy8"]["valid"]
    assert not first["front_tof"]["valid"] and first["front_tof"]["age_s"] is None
    assert not first["surround6"]["valid"] and first["surround6"]["age_s"] is None
    assert frontal["frames"][1]["measurements"]["surround6"]["age_s"] == pytest.approx(0.05)
    assert frontal["frames"][2]["measurements"]["front_tof"]["age_s"] == pytest.approx(0.10)
    for scene in noiseless["scenarios"]:
        for frame in scene["frames"]:
            for profile_id, measurement in frame["measurements"].items():
                if measurement["age_s"] is not None:
                    assert measurement["age_s"] + 1e-12 >= profiles[profile_id]["latency_s"]
                    sample_time = frame["t"] - measurement["age_s"]
                    assert sample_time + profiles[profile_id]["latency_s"] <= frame["t"] + 1e-12


def test_front_grid_advantage_blind_spot_and_occlusion_are_deterministic(noiseless):
    overhead = scenario(noiseless, "overhead_descent")["metrics"]
    assert overhead["front_tof"]["detection_fraction"] > overhead["legacy8"]["detection_fraction"]
    blindside = scenario(noiseless, "blindside_crossing")["metrics"]
    assert blindside["front_tof"]["detection_fraction"] == 0.0
    assert blindside["surround6"]["detection_fraction"] > 0.0
    occluded = scenario(noiseless, "occluded_behind_wall")
    assert all(values["detection_fraction"] == 0.0 for values in occluded["metrics"].values())
    front_ranges = [
        frame["measurements"]["legacy8"]["ranges"][0] for frame in occluded["frames"]
    ]
    assert all(value == pytest.approx(1.85) for value in front_ranges)


def test_physical_profiles_distinguish_no_echo_from_in_range_occluder(noiseless):
    frontal = scenario(noiseless, "frontal_approach")
    # The initial target surface is 4.25 m away: outside both physical profiles'
    # 4 m range. Delivered rays are unknown, not artificial clear-at-max readings.
    tof_out_of_range = frontal["frames"][2]["measurements"]["front_tof"]
    assert tof_out_of_range["ranges"][27] is None
    assert not tof_out_of_range["range_valid"][27]
    assert not tof_out_of_range["target_hits"][27]
    out_of_range = frontal["frames"][1]["measurements"]["surround6"]
    assert out_of_range["ranges"][0] is None
    assert not out_of_range["range_valid"][0]
    assert not out_of_range["target_hits"][0]
    # A wall echo is a valid range without becoming a target detection.
    occluded = scenario(noiseless, "occluded_behind_wall")
    wall_echo = occluded["frames"][1]["measurements"]["surround6"]
    assert wall_echo["range_valid"][0]
    assert wall_echo["ranges"][0] == pytest.approx(1.85)
    assert not wall_echo["target_hits"][0]
    assert wall_echo["valid"]
    assert not wall_echo["detected"]


def test_noise_and_dropout_are_seeded_and_invalid_is_masked():
    first = build_sensor_lab(seed=42, noise_sigma_m=0.02, dropout_probability=0.1)
    second = build_sensor_lab(seed=42, noise_sigma_m=0.02, dropout_probability=0.1)
    assert first == second
    dropped = build_sensor_lab(seed=42, noise_sigma_m=0.02, dropout_probability=1.0)
    for scene in dropped["scenarios"]:
        for frame in scene["frames"]:
            for measurement in frame["measurements"].values():
                assert not measurement["valid"]
                assert not measurement["detected"]
                assert all(value is None for value in measurement["ranges"])
                assert not any(measurement["range_valid"])
                assert not any(measurement["target_hits"])


@pytest.mark.parametrize(
    "kwargs",
    [
        {"seed": True},
        {"seed": 1.5},
        {"noise_sigma_m": -0.01},
        {"noise_sigma_m": np.nan},
        {"dropout_probability": -0.01},
        {"dropout_probability": 1.01},
        {"dropout_probability": np.inf},
    ],
)
def test_invalid_builder_parameters_rejected(kwargs):
    with pytest.raises(ValueError):
        build_sensor_lab(**kwargs)


def test_checked_in_asset_and_cli_are_compact_and_reproducible(tmp_path):
    checked_in = json.loads(ASSET.read_text())
    assert checked_in == build_sensor_lab()
    assert ASSET.stat().st_size < 2_000_000
    output = tmp_path / "scenarios.json"
    subprocess.run(
        [sys.executable, str(ROOT / "scripts/build_sensor_lab.py"), "--output", str(output)],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    assert output.read_bytes() == ASSET.read_bytes()
