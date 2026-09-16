"""Deterministic MuJoCo raycast assay for candidate obstacle sensors.

This module is an offline hardware-simulation preview.  Profile noise, timing,
field of view and dropout are explicit engineering assumptions; they are not
vendor-calibrated specifications and no camera perception algorithm is modelled.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path

import mujoco
import numpy as np


DRONE_ORIGIN = np.array([0.0, 0.0, 1.2], dtype=float)
DURATION_S = 4.0
FRAME_DT_S = 0.05
TARGET_RADIUS_M = 0.25


def _unit(vector) -> tuple[float, float, float]:
    value = np.asarray(vector, dtype=float)
    value /= np.linalg.norm(value)
    return tuple(float(component) for component in value)


def _front_grid_directions() -> tuple[tuple[float, float, float], ...]:
    # ST's datasheet Table 2 specifies 45° horizontal, 45° vertical and 65°
    # diagonal FoV independently.  The preview uses the stated 45° axis bounds
    # and does not force rectilinear grid corners to reproduce the diagonal.
    tangent_extent = math.tan(math.radians(45.0 / 2.0))
    axes = np.linspace(-tangent_extent, tangent_extent, 8)
    return tuple(_unit((1.0, -horizontal, vertical)) for vertical in axes[::-1] for horizontal in axes)


@dataclass(frozen=True)
class SensorProfile:
    id: str
    label: str
    range_m: float
    hz: float
    latency_s: float
    directions: tuple[tuple[float, float, float], ...]
    rows: int
    cols: int

    def metadata(self) -> dict:
        return {
            "id": self.id,
            "label": self.label,
            "range_m": self.range_m,
            "hz": self.hz,
            "latency_s": self.latency_s,
            "directions": [list(direction) for direction in self.directions],
            "rows": self.rows,
            "cols": self.cols,
        }


@dataclass(frozen=True)
class Scenario:
    id: str
    label: str
    start: tuple[float, float, float]
    end: tuple[float, float, float]
    occluding_wall: bool = False

    def position(self, time_s: float) -> np.ndarray:
        fraction = float(np.clip(time_s / DURATION_S, 0.0, 1.0))
        return np.asarray(self.start) + fraction * (np.asarray(self.end) - np.asarray(self.start))


PROFILES = (
    SensorProfile(
        id="legacy8",
        label="Legacy 8 body rays",
        range_m=8.0,
        hz=20.0,
        latency_s=0.0,
        directions=tuple(map(_unit, (
            (1, 0, 0), (1, 1, 0), (1, -1, 0), (0, 1, 0),
            (0, -1, 0), (0, 0, 1), (0, 0, -1), (-1, 0, 0),
        ))),
        rows=1,
        cols=8,
    ),
    SensorProfile(
        id="front_tof",
        label="Front 8×8 ToF preview",
        range_m=4.0,
        hz=15.0,
        latency_s=0.08,
        directions=_front_grid_directions(),
        rows=8,
        cols=8,
    ),
    SensorProfile(
        id="surround6",
        label="Surround 6 narrow rays",
        range_m=4.0,
        hz=20.0,
        latency_s=0.05,
        directions=tuple(map(_unit, (
            (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1),
        ))),
        rows=1,
        cols=6,
    ),
)


SCENARIOS = (
    Scenario("frontal_approach", "Frontal approach", (4.5, 0.0, 1.2), (0.6, 0.0, 1.2)),
    Scenario("lateral_crossing", "Lateral crossing", (1.5, -2.0, 1.2), (1.5, 2.0, 1.2)),
    Scenario("blindside_crossing", "Blind-side crossing", (-0.6, -2.0, 1.2), (-0.6, 2.0, 1.2)),
    Scenario("overhead_descent", "Overhead descent", (1.0, 0.0, 3.6), (1.0, 0.0, 0.8)),
    Scenario("occluded_behind_wall", "Occluded behind wall", (4.0, 0.0, 1.2), (2.6, 0.0, 1.2), True),
)


ASSUMPTIONS = (
    "Offline fixed-pose assay: drone origin is [0,0,1.2] m with identity body orientation in a 20×20×5 m MuJoCo room.",
    "The target is a real MuJoCo mocap sphere of radius 0.25 m; target_hits is evaluation-only ground truth and is not available to perception.",
    "legacy8 uses eight normalized body rays, 8 m range, 20 Hz, and zero added delivery latency.",
    "front_tof uses ST datasheet Table 2 FoV values (45° horizontal, 45° vertical, 65° diagonal) and a geometric 8×8 ray preview over the stated axis bounds, with 4 m range, 15 Hz, and assumed 0.08 s delivery latency; no camera algorithm is included.",
    "surround6 uses narrow front/back/left/right/up/down rays, 4 m range, 20 Hz, and assumed 0.05 s delivery latency.",
    "The geometric rays represent sample centers only and do not model a sensor's full finite-zone response.",
    "Reflectivity, ambient-light interference, multipath, and false returns are not modelled.",
    "Sampling is independent of the 20 Hz output frames; the newest delivered sample is held and age_s equals frame time minus sample time.",
    "Noise and whole-sample dropout are deterministic synthetic knobs (seed 42 defaults), not vendor-calibrated hardware specifications.",
    "For front_tof and surround6, no echo or a nearest surface beyond range is null with range_valid=false; legacy8 remains an idealized clipped-range sensor. Dropped samples invalidate every ray.",
    "Detection metrics count output frames with at least one evaluation target hit; walls and room surfaces can yield valid ranges without target detection.",
    "This fixed-pose assay does not claim flight feasibility for the current 1 kg drone; it only compares geometric sensing coverage and timing.",
)


def _model(occluding_wall: bool) -> tuple[mujoco.MjModel, mujoco.MjData, int, int]:
    wall = ""
    if occluding_wall:
        wall = '<geom name="occluder" type="box" pos="2 0 1.5" size="0.15 1.1 1.5" rgba="0.5 0.4 0.35 1"/>'
    xml = f"""
<mujoco model="sensor_lab">
  <option gravity="0 0 0"/>
  <worldbody>
    <geom name="floor" type="plane" pos="0 0 0" size="10 10 0.1"/>
    <geom name="ceiling" type="box" pos="0 0 5.05" size="10 10 0.05"/>
    <geom name="wall_east" type="box" pos="10.05 0 2.5" size="0.05 10 2.5"/>
    <geom name="wall_west" type="box" pos="-10.05 0 2.5" size="0.05 10 2.5"/>
    <geom name="wall_north" type="box" pos="0 10.05 2.5" size="10 0.05 2.5"/>
    <geom name="wall_south" type="box" pos="0 -10.05 2.5" size="10 0.05 2.5"/>
    {wall}
    <body name="target" mocap="true" pos="4.5 0 1.2">
      <geom name="target_geom" type="sphere" size="{TARGET_RADIUS_M}" rgba="1 0.2 0.5 1"/>
    </body>
  </worldbody>
</mujoco>
"""
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    target_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "target")
    mocap_id = int(model.body_mocapid[target_body])
    target_geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "target_geom")
    return model, data, mocap_id, target_geom


def _ray_sample(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    target_geom: int,
    profile: SensorProfile,
    rng: np.random.Generator,
    noise_sigma_m: float,
    dropout_probability: float,
) -> dict:
    count = len(profile.directions)
    if rng.random() < dropout_probability:
        return {
            "ranges": [None] * count,
            "range_valid": [False] * count,
            "target_hits": [False] * count,
            "valid": False,
        }
    geomgroup = np.ones(6, dtype=np.uint8)
    geom_id = np.empty(1, dtype=np.int32)
    ranges: list[float | None] = []
    range_valid: list[bool] = []
    target_hits: list[bool] = []
    for direction in profile.directions:
        distance = mujoco.mj_ray(
            model,
            data,
            DRONE_ORIGIN,
            np.asarray(direction),
            geomgroup,
            True,
            -1,
            geom_id,
        )
        within_range = distance >= 0.0 and distance <= profile.range_m
        is_valid = profile.id == "legacy8" or within_range
        range_valid.append(bool(is_valid))
        target_hits.append(bool(is_valid and within_range and int(geom_id[0]) == target_geom))
        if not is_valid:
            ranges.append(None)
            continue
        measured = min(float(distance), profile.range_m) if distance >= 0.0 else profile.range_m
        if noise_sigma_m > 0.0:
            measured += float(rng.normal(0.0, noise_sigma_m))
        ranges.append(float(np.clip(measured, 0.0, profile.range_m)))
    return {
        "ranges": ranges,
        "range_valid": range_valid,
        "target_hits": target_hits,
        "valid": any(range_valid),
    }


def _profile_samples(
    scenario: Scenario,
    profile: SensorProfile,
    rng: np.random.Generator,
    noise_sigma_m: float,
    dropout_probability: float,
) -> list[dict]:
    model, data, mocap_id, target_geom = _model(scenario.occluding_wall)
    sample_count = int(math.floor(DURATION_S * profile.hz + 1e-9)) + 1
    samples = []
    for index in range(sample_count):
        sample_time = index / profile.hz
        data.mocap_pos[mocap_id] = scenario.position(sample_time)
        mujoco.mj_forward(model, data)
        sample = _ray_sample(
            model, data, target_geom, profile, rng, noise_sigma_m, dropout_probability
        )
        sample["sample_time"] = sample_time
        sample["delivery_time"] = sample_time + profile.latency_s
        samples.append(sample)
    return samples


def build_sensor_lab(
    *, seed: int = 42, noise_sigma_m: float = 0.02, dropout_probability: float = 0.02
) -> dict:
    """Build the JSON-serializable assay dataset with immutable metadata first."""

    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise ValueError("seed must be an integer")
    if not np.isfinite(noise_sigma_m) or noise_sigma_m < 0.0:
        raise ValueError("noise_sigma_m must be finite and non-negative")
    if not np.isfinite(dropout_probability) or not 0.0 <= dropout_probability <= 1.0:
        raise ValueError("dropout_probability must be finite and in [0,1]")
    rng = np.random.default_rng(int(seed))
    times = np.arange(int(round(DURATION_S / FRAME_DT_S)) + 1, dtype=float) * FRAME_DT_S
    scenario_output = []
    for scenario in SCENARIOS:
        sample_sets = {
            profile.id: _profile_samples(
                scenario, profile, rng, float(noise_sigma_m), float(dropout_probability)
            )
            for profile in PROFILES
        }
        cursors = {profile.id: 0 for profile in PROFILES}
        held: dict[str, dict | None] = {profile.id: None for profile in PROFILES}
        frames = []
        detection_counts = {profile.id: 0 for profile in PROFILES}
        first_detection = {profile.id: None for profile in PROFILES}
        for time_s in times:
            measurements = {}
            for profile in PROFILES:
                samples = sample_sets[profile.id]
                cursor = cursors[profile.id]
                while cursor < len(samples) and samples[cursor]["delivery_time"] <= time_s + 1e-12:
                    held[profile.id] = samples[cursor]
                    cursor += 1
                cursors[profile.id] = cursor
                current = held[profile.id]
                if current is None:
                    measurement = {
                        "ranges": [None] * len(profile.directions),
                        "range_valid": [False] * len(profile.directions),
                        "target_hits": [False] * len(profile.directions),
                        "age_s": None,
                        "max_range_m": profile.range_m,
                        "valid": False,
                        "detected": False,
                    }
                else:
                    valid = bool(current["valid"])
                    range_valid = list(current["range_valid"])
                    hits = list(current["target_hits"])
                    detected = any(hit and ray_valid for hit, ray_valid in zip(hits, range_valid))
                    measurement = {
                        "ranges": list(current["ranges"]),
                        "range_valid": range_valid,
                        "target_hits": hits,
                        "age_s": float(time_s - current["sample_time"]),
                        "max_range_m": profile.range_m,
                        "valid": valid,
                        "detected": detected,
                    }
                    if detected:
                        detection_counts[profile.id] += 1
                        if first_detection[profile.id] is None:
                            first_detection[profile.id] = float(time_s)
                measurements[profile.id] = measurement
            frames.append({
                "t": float(time_s),
                "object_position": scenario.position(float(time_s)).astype(float).tolist(),
                "measurements": measurements,
            })
        metrics = {
            profile.id: {
                "detection_fraction": detection_counts[profile.id] / len(frames),
                "first_detection_s": first_detection[profile.id],
            }
            for profile in PROFILES
        }
        scenario_output.append({
            "id": scenario.id,
            "label": scenario.label,
            "frames": frames,
            "metrics": metrics,
        })
    return {
        "schema": 1,
        "assumptions": list(ASSUMPTIONS) + [
            f"Generated with seed={int(seed)}, noise_sigma_m={float(noise_sigma_m):g}, "
            f"dropout_probability={float(dropout_probability):g}."
        ],
        "profiles": [profile.metadata() for profile in PROFILES],
        "scenarios": scenario_output,
    }


def write_sensor_lab(
    output: Path | str,
    *,
    seed: int = 42,
    noise_sigma_m: float = 0.02,
    dropout_probability: float = 0.02,
) -> dict:
    dataset = build_sensor_lab(
        seed=seed,
        noise_sigma_m=noise_sigma_m,
        dropout_probability=dropout_probability,
    )
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dataset, ensure_ascii=False, separators=(",", ":")) + "\n")
    return dataset


__all__ = [
    "ASSUMPTIONS",
    "DRONE_ORIGIN",
    "FRAME_DT_S",
    "PROFILES",
    "SCENARIOS",
    "SensorProfile",
    "Scenario",
    "build_sensor_lab",
    "write_sensor_lab",
]
