"""Goal-conditioned MaleCNS reservoir with an explicitly calibrated DN readout.

Only the six added sensory electrodes and the DN decoder are engineered here.
No goal, distance, world position, path planner or reflex is added to the action
after neural integration. Calibration is supervised system identification, not
reward learning or evidence of a biological navigation code.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import sparse

from .brain import MaleCNSBrain
from .goal_task import GOAL_FEATURE_NAMES
from .interfaces import NeuralInput
from .sensors import FEATURE_NAMES


class GoalConditionedBrain(MaleCNSBrain):
    mapping_seed = 2901
    goal_gain = 0.9

    def __init__(self, path="data/processed/malecns_v1.npz", seed=0, noise_scale=.01):
        super().__init__(path=path, seed=seed, noise_scale=noise_scale,
                         plasticity=False, vertical_mode="legacy")
        nav = np.flatnonzero(self.groups == "navigation")
        # Artificial, fixed, non-overlapping electrodes in the annotated CX
        # subset. Not validated retinotopy or six biological command channels.
        shuffled = np.random.default_rng(self.mapping_seed).permutation(nav)
        self.goal_map = sparse.csr_matrix(
            (np.full(len(nav), self.goal_gain, dtype=np.float32),
             (shuffled, np.arange(len(nav)) % 6)), shape=(len(self.ids), 6))
        # Resolve every DN instead of averaging 1314 cells into 32 pools. Only
        # 5*(N_DN+1) decoder weights are fitted; recurrent edges stay fixed.
        self.pool = sparse.csr_matrix((np.ones(len(self.dn), dtype=np.float32),
                                     (np.arange(len(self.dn)), self.dn)),
                                    shape=(len(self.dn), len(self.ids)))
        self.readout = np.zeros((5, len(self.dn) + 1), dtype=np.float32)
        self.readout[:, :len(self.dn)] = np.random.default_rng(1701).normal(
            0, .03, (5, len(self.dn)))
        self.initial_readout = self.readout.copy()
        self.action_scales = np.array([.65, .65, .55, .7, .5], dtype=np.float32)
        self.calibration_metadata = {"calibrated": False}
        self.reset(seed)

    def reset(self, seed):
        super().reset(seed)
        self.last_features = np.zeros(self.pool.shape[0]+1, dtype=np.float32)

    def _external_drive(self, sensors):
        if sensors.names != GOAL_FEATURE_NAMES or sensors.values.shape != (31,):
            raise ValueError("Goal sensor feature contract mismatch")
        if not np.isfinite(sensors.values).all():
            raise ValueError("Goal input must be finite")
        if np.any(sensors.values[25:] < 0) or np.any(sensors.values[25:] > 1):
            raise ValueError("Goal channels must lie in [0,1]")
        ordinary = super()._external_drive(NeuralInput(sensors.values[:25], FEATURE_NAMES))
        return ordinary + self.goal_map @ sensors.values[25:]

    def save_goal(self, path, metadata):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        meta = {**metadata, "calibrated": True, "method": "supervised DN-only ridge calibration",
                "mapping_seed": self.mapping_seed, "goal_gain": self.goal_gain,
                "noise_scale": self.noise_scale, "recurrent_gain": self.recurrent_gain,
                "decoder_weights": int(self.readout.size), "recurrent_edges_trained": 0}
        np.savez_compressed(path, version=np.array(1), readout=self.readout,
                            graph_hash=np.array(self.graph_hash), dn_ids=self.ids[self.dn],
                            feature_names=np.array(GOAL_FEATURE_NAMES),
                            action_scales=self.action_scales,
                            metadata=np.array(json.dumps(meta, sort_keys=True)))
        self.calibration_metadata = meta

    def load_goal(self, path):
        path = Path(path)
        with np.load(path, allow_pickle=False) as saved:
            meta = json.loads(str(saved["metadata"]))
            if (int(saved["version"]) != 1 or str(saved["graph_hash"]) != self.graph_hash
                    or tuple(saved["feature_names"]) != GOAL_FEATURE_NAMES
                    or not np.array_equal(saved["dn_ids"], self.ids[self.dn])
                    or not np.array_equal(saved["action_scales"], self.action_scales)
                    or meta.get("mapping_seed") != self.mapping_seed
                    or meta.get("goal_gain") != self.goal_gain
                    or meta.get("recurrent_gain") != self.recurrent_gain):
                raise ValueError("Goal checkpoint graph, mapping or dynamics mismatch")
            value = saved["readout"]
            if value.shape != self.readout.shape or not np.isfinite(value).all():
                raise ValueError("Invalid goal decoder weights")
            self.readout[:] = value
        self.initial_readout = self.readout.copy()
        self.calibration_metadata = {**meta, "checkpoint_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}

    def save(self, path):
        raise ValueError("Use save_goal for the goal-conditioned checkpoint")

    def load(self, path):
        raise ValueError("Use load_goal for the goal-conditioned checkpoint")
