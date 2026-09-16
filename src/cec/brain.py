"""Sparse connectome-constrained rate reservoir and plastic DN readout.

This module imports no embodiment or physics code. Rates and transmitter signs
are modelling assumptions, not reconstructed physiological measurements.
"""
from __future__ import annotations
import hashlib
from pathlib import Path
import numpy as np
from scipy import sparse
from .interfaces import ActionIntent, NeuralInput
from .sensors import FEATURE_NAMES

class MaleCNSBrain:
    def __init__(self, path="data/processed/malecns_v1.npz", seed=0, plasticity=False,
                 noise_scale=0.08, recurrent_gain=1.35, learning_rate=0.015,
                 vertical_mode="adaptive"):
        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError(f"Official MaleCNS graph missing: {path}. Run ./scripts/setup.sh")
        with np.load(self.path, allow_pickle=False) as data:
            if str(data["dataset"]) != "male-cns:v1.0":
                raise ValueError("Expected explicitly versioned official MaleCNS data")
            self.ids = data["ids"].copy()
            self.groups = data["groups"].copy()
            self.types = data["types"].copy()
            self.sides = data["sides"].copy()
            self.nt = data["neurotransmitters"].copy()
            pre, post, counts = data["pre"], data["post"], data["counts"]
            n = len(self.ids)
            if len(np.unique(self.ids)) != n or np.any(counts <= 0):
                raise ValueError("Invalid neuron IDs or synapse counts")
            signs = np.where(np.isin(self.nt, ["gaba", "glutamate", "histamine"]), -1., 1.)
            matrix = sparse.csr_matrix((counts * signs[pre], (post, pre)), shape=(n, n), dtype=np.float32)
            # Positive incoming absolute row normalization preserves sparsity,
            # relative synapse counts per target and presynaptic transmitter sign.
            row_norm = np.asarray(abs(matrix).sum(axis=1)).ravel()
            self.weights = sparse.diags(1/np.maximum(row_norm, 1)) @ matrix
        self.graph_hash = hashlib.sha256(self.path.read_bytes()).hexdigest()
        self.plasticity = bool(plasticity)
        self.noise_scale = float(noise_scale)
        self.recurrent_gain = float(recurrent_gain)
        self.learning_rate = float(learning_rate)
        if vertical_mode not in {"adaptive", "legacy"}:
            raise ValueError("vertical_mode must be adaptive or legacy")
        self.vertical_mode = vertical_mode
        self.dn = np.flatnonzero(self.groups == "descending")
        if len(self.dn) < 16 or not np.any(self.groups == "visual"):
            raise ValueError("Connectome must contain sensory and descending groups")
        # Fixed artificial electrode assignment independent of episode RNG.
        mapping_rng = np.random.default_rng(1701)
        self.input_map = np.zeros((n, len(FEATURE_NAMES)), dtype=np.float32)
        visual = np.flatnonzero(self.groups == "visual")
        for j, idx in enumerate(visual):
            # Anatomical side is retained; exact ray retinotopy is unvalidated.
            side = self.sides[idx]
            allowed = [0, 1, 3, 5, 6, 7] if side == "L" else [0, 2, 4, 5, 6, 7]
            ray = allowed[j % len(allowed)]
            self.input_map[idx, ray] = 0.8
            self.input_map[idx, 8+ray] = 0.45
        nav = np.flatnonzero(self.groups == "navigation")
        for j, idx in enumerate(nav):
            self.input_map[idx, 16+j % 9] = 0.4
        self.input_map = sparse.csr_matrix(self.input_map)
        # Correlated neural input noise is organized by cell type, not action.
        _, self.noise_group = np.unique(self.types, return_inverse=True)
        self.noise_mask = np.isin(self.groups, ["navigation", "intermediate"]).astype(np.float32)
        self.pool = sparse.csr_matrix((np.ones(len(self.dn)),
                      (np.arange(len(self.dn)) % 32, self.dn)), shape=(32, n))
        self.pool = sparse.diags(1/np.maximum(np.asarray(self.pool.sum(axis=1)).ravel(), 1)) @ self.pool
        self.readout = mapping_rng.normal(0, .65, (5, 33)).astype(np.float32)
        self.readout[:, -1] = [0.28, 0., 0., 0., 0.15]
        # The final feature is DN mean activity, not a free constant or motor rule.
        self.initial_readout = self.readout.copy()
        self.action_scales = np.array([.85, .55, .30, .85, .5], dtype=np.float32)
        if self.vertical_mode == "adaptive":
            self.action_scales[2] = .75
        self.disabled_neuron_mask = np.zeros(n, dtype=bool)
        self.reset(seed)

    def set_disabled(self, indices, disabled=True):
        """Apply a reversible intervention at a simulation decision boundary."""
        values = np.asarray(indices)
        if values.ndim != 1 or values.dtype.kind not in "iu" or np.any(values < 0) or np.any(values >= len(self.ids)):
            raise ValueError("indices must be valid integer neuron indices")
        if not isinstance(disabled, (bool, np.bool_)):
            raise ValueError("disabled must be boolean")
        self.disabled_neuron_mask[values] = disabled
        self.rates[self.disabled_neuron_mask] = 0
        self.adaptation[self.disabled_neuron_mask] = 0
        # Do not retain decoded drive from a subsequently lesioned population.
        if np.any(np.isin(values, self.dn)):
            self.vertical_tonic_drive = 0.0

    def reset(self, seed):
        self.rng = np.random.default_rng(seed)
        n = len(self.ids)
        # Warm-up reference uses the actual recurrent graph with baseline drive.
        self.reference = np.full(n, .25, dtype=np.float32)
        for _ in range(100):
            drive = .16 + self.recurrent_gain*(self.weights @ self.reference)
            self.reference += .2*(np.clip(np.tanh(drive), 0, 1)-self.reference)
        self.rates = self.reference.copy()
        self.rates[self.disabled_neuron_mask] = 0
        self.adaptation = np.zeros(n, dtype=np.float32)
        self.neural_noise = np.zeros(int(self.noise_group.max())+1, dtype=np.float32)
        self.eligibility = np.zeros_like(self.readout)
        self.output_average = np.zeros(5, dtype=np.float32)
        self.reward_average = 0.0
        self.last_features = np.zeros(33, dtype=np.float32)
        self.last_output = np.zeros(5, dtype=np.float32)
        self.weight_updates = 0
        self.elapsed = 0.0
        self.vertical_tonic_drive = 0.0

    def _external_drive(self, sensors: NeuralInput):
        if sensors.names != FEATURE_NAMES or sensors.values.shape != (len(FEATURE_NAMES),):
            raise ValueError("Sensor feature contract mismatch")
        if not np.isfinite(sensors.values).all():
            raise ValueError("Neural input must be finite")
        x = sensors.values.astype(np.float32, copy=True)
        # Energy state modulates sensory salience inside the CNS model.
        # No position, target bearing or final-action rule is introduced.
        x[23:25] *= .25 + 2.0*x[22]**2
        return self.input_map @ x

    def step(self, sensors: NeuralInput, dt: float) -> ActionIntent:
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("positive dt must be finite")
        external = self._external_drive(sensors)
        count = max(1, int(np.ceil(dt/.01)))
        h = dt/count
        for _ in range(count):
            decay = np.exp(-h/.7)
            self.neural_noise *= decay
            self.neural_noise += self.noise_scale*np.sqrt(1-decay**2)*self.rng.standard_normal(len(self.neural_noise))
            drive = (.16 + self.recurrent_gain*(self.weights @ self.rates) + external
                     - .35*self.adaptation + self.noise_mask*self.neural_noise[self.noise_group])
            self.rates += (1-np.exp(-h/.08))*(np.clip(np.tanh(drive), 0, 1)-self.rates)
            self.rates[self.disabled_neuron_mask] = 0
            self.adaptation += (1-np.exp(-h/1.5))*(self.rates-self.reference-self.adaptation)
        centered = self.rates-self.reference
        centered[self.disabled_neuron_mask] = 0
        deviation = (self.pool @ centered)*6
        self.last_features = np.r_[deviation, np.mean(self.rates[self.dn])*2].astype(np.float32)
        drive = self.readout @ self.last_features
        if self.vertical_mode == "adaptive":
            # Artificial DN readout adaptation, not a biological claim: reject
            # persistent DC bias on the bidirectional vertical intent channel.
            # No altitude, clock oscillator, obstacle rule or random action.
            tonic = self.vertical_tonic_drive
            self.vertical_tonic_drive += (1-np.exp(-dt/8.0))*(float(drive[2])-tonic)
            drive[2] -= tonic
        output = np.tanh(drive)
        # A local covariance Hebbian eligibility: pre-DN activity × fluctuating
        # postsynaptic readout, with delayed reward modulation in learn().
        fluctuation = output-self.output_average
        self.output_average += (1-np.exp(-dt/1.))*fluctuation
        self.eligibility *= np.exp(-dt/1.5)
        self.eligibility += dt*np.outer(fluctuation, self.last_features)
        self.last_output = output
        self.elapsed += dt
        return ActionIntent.from_array(output*self.action_scales)

    def learn(self, reward, dt):
        if not np.isfinite(reward) or not np.isfinite(dt) or dt <= 0:
            raise ValueError("reward and dt must be finite, dt positive")
        # Reward is a per-transition amount; normalize dense rewards for dt.
        rate = float(np.clip(reward/dt, -10, 10))
        advantage = np.clip(rate-self.reward_average, -5, 5)
        self.reward_average += (1-np.exp(-dt/5.))* (rate-self.reward_average)
        if self.plasticity:
            self.readout += self.learning_rate*dt*advantage*self.eligibility
            np.clip(self.readout, self.initial_readout-.5, self.initial_readout+.5, out=self.readout)
            self.weight_updates += 1

    def statistics(self):
        return {"neural_mean": float(np.mean(self.rates)), "neural_std": float(np.std(self.rates)),
                "neural_max": float(np.max(self.rates)), "dn_mean": float(np.mean(self.rates[self.dn])),
                "active_fraction": float(np.mean(self.rates > .05)),
                "readout_delta_norm": float(np.linalg.norm(self.readout-self.initial_readout)),
                "weight_updates": self.weight_updates, "neurons": len(self.ids), "connections": self.weights.nnz,
                "disabled_neurons": int(self.disabled_neuron_mask.sum())}

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, readout=self.readout, graph_hash=np.array(self.graph_hash),
                            feature_names=np.array(FEATURE_NAMES), version=np.array(2),
                            vertical_mode=np.array(self.vertical_mode))

    def load(self, path):
        with np.load(path, allow_pickle=False) as checkpoint:
            saved_mode = str(checkpoint["vertical_mode"]) if "vertical_mode" in checkpoint else "legacy"
            if saved_mode != self.vertical_mode:
                raise ValueError("Checkpoint vertical readout mode mismatch")
            if str(checkpoint["graph_hash"]) != self.graph_hash or tuple(checkpoint["feature_names"]) != FEATURE_NAMES:
                raise ValueError("Checkpoint graph or sensory contract mismatch")
            value = checkpoint["readout"]
            if value.shape != self.readout.shape or not np.isfinite(value).all():
                raise ValueError("Invalid readout checkpoint")
            self.readout[:] = value
