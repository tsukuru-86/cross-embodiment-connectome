"""Comparison controllers for Experiment 01.

The controllers in this module are deliberately kept outside the main brain
implementation.  They consume the same :class:`~cec.interfaces.NeuralInput`
boundary as a connectome brain and return the same morphology independent
``ActionIntent``.  In particular, they never inspect a MuJoCo object or an
environment position.
"""

from __future__ import annotations

from typing import Mapping

import numpy as np

from .interfaces import ActionIntent, NeuralInput


_RAYS = ("front", "front_left", "front_right", "left", "right", "up", "down", "back")
_ACTION_DIMENSION = 4  # urgency is a controller mode, not a movement goal


def _checked_dt(dt: float) -> float:
    """Return a finite positive control interval."""

    value = float(dt)
    if not np.isfinite(value) or value <= 0.0:
        raise ValueError("dt must be a finite positive number")
    return value


def _input_values(sensors: NeuralInput) -> Mapping[str, float]:
    """Build a small name to value view of a ``NeuralInput``.

    Named inputs make the baselines resilient to an adapter adding or
    reordering features.  The explicit shape check also prevents silently
    pairing the wrong sensor with a ray when malformed input is supplied.
    """

    values = np.asarray(sensors.values, dtype=float).reshape(-1)
    names = tuple(sensors.names)
    if values.size != len(names):
        raise ValueError("NeuralInput values and names must have equal length")
    if not np.isfinite(values).all():
        raise ValueError("NeuralInput values must be finite")
    return {name: float(value) for name, value in zip(names, values)}


def _feature(values: Mapping[str, float], name: str, default: float = 0.0) -> float:
    """Read a named feature, clipping it to the expected neural range."""

    value = values.get(name, default)
    return float(np.clip(value, -1.0, 1.0))


def _proximity(values: Mapping[str, float], ray: str) -> float:
    """Read encoded proximity, accepting a distance-like adapter as well.

    ``DistanceSensorAdapter`` emits ``proximity_*`` in [0, 1].  A few small
    experiments use a normalized ``distance_*`` signal instead; treating it
    as an inverse distance keeps this comparison controller useful without
    changing the shared interface.
    """

    if f"proximity_{ray}" in values:
        return float(np.clip(values[f"proximity_{ray}"], 0.0, 1.0))
    if f"distance_{ray}" in values:
        return float(np.clip(1.0 - values[f"distance_{ray}"], 0.0, 1.0))
    if f"range_{ray}" in values:
        return float(np.clip(1.0 - values[f"range_{ray}"], 0.0, 1.0))
    return 0.0


def _magnitude(action: ActionIntent) -> float:
    return float(np.linalg.norm(action.as_array()[:_ACTION_DIMENSION]))


class _ControllerStatistics:
    """Shared bookkeeping kept intentionally independent from policy logic."""

    def _reset_statistics(self) -> None:
        self._steps = 0
        self._reward_total = 0.0
        self._action_total = 0.0
        self._last_action = ActionIntent()

    def _record_action(self, action: ActionIntent) -> ActionIntent:
        self._steps += 1
        self._action_total += _magnitude(action)
        self._last_action = action
        return action

    def learn(self, reward: float, dt: float) -> None:
        _checked_dt(dt)
        reward = float(reward)
        if not np.isfinite(reward):
            raise ValueError("reward must be finite")
        self._reward_total += reward

    def statistics(self) -> dict[str, float]:
        steps = max(self._steps, 1)
        return {
            "steps": float(self._steps),
            "reward_total": float(self._reward_total),
            "mean_action_magnitude": float(self._action_total / steps),
            "last_action_magnitude": _magnitude(self._last_action),
        }


class RandomBrain(_ControllerStatistics):
    """A reproducible correlated random exploration control.

    A bounded movement goal is held for a short, random interval and the
    emitted action moves toward it with a first order response.  This gives a
    random baseline with persistence rather than frame-wise white noise.  The
    vertical channel is deliberately narrower because large climb commands
    are unsafe in the small closed room used by Experiment 01.
    """

    def __init__(self, seed: int = 0) -> None:
        self._seed = int(seed)
        self._rng = np.random.default_rng(self._seed)
        self._elapsed = 0.0
        self._goal_deadline = 0.0
        self._goal = np.zeros(_ACTION_DIMENSION, dtype=float)
        self._current = np.zeros(_ACTION_DIMENSION, dtype=float)
        self._reset_statistics()

    def reset(self, seed: int | None = None) -> None:
        if seed is not None:
            self._seed = int(seed)
        self._rng = np.random.default_rng(self._seed)
        self._elapsed = 0.0
        self._goal_deadline = 0.0
        self._goal.fill(0.0)
        self._current.fill(0.0)
        self._reset_statistics()

    def _sample_goal(self) -> None:
        self._goal = np.array(
            [
                self._rng.uniform(-0.48, 0.48),
                self._rng.uniform(-0.42, 0.42),
                self._rng.uniform(-0.16, 0.16),
                self._rng.uniform(-0.38, 0.38),
            ],
            dtype=float,
        )
        self._goal_deadline = self._elapsed + float(self._rng.uniform(0.8, 2.2))

    def step(self, sensors: NeuralInput, dt: float) -> ActionIntent:
        del sensors  # the random baseline intentionally has no sensory policy
        dt = _checked_dt(dt)
        self._elapsed += dt
        if self._elapsed >= self._goal_deadline:
            self._sample_goal()

        # Exponential smoothing gives a stable, timestep-independent response.
        alpha = 1.0 - np.exp(-dt / 0.45)
        self._current += alpha * (self._goal - self._current)
        action = ActionIntent.from_array(
            np.r_[np.clip(self._current, -1.0, 1.0), 0.20]
        )
        return self._record_action(action)


class HeuristicBrain(_ControllerStatistics):
    """Simple proximity/looming obstacle avoidance comparison controller."""

    def __init__(self, seed: int = 0) -> None:
        # The seed is part of the common brain constructor contract.  This
        # deterministic controller retains it for reproducible experiment
        # metadata, while policy output depends only on NeuralInput.
        self._seed = int(seed)
        self._reset_statistics()

    def reset(self, seed: int | None = None) -> None:
        if seed is not None:
            self._seed = int(seed)
        self._reset_statistics()

    def step(self, sensors: NeuralInput, dt: float) -> ActionIntent:
        _checked_dt(dt)
        values = _input_values(sensors)

        proximity = {ray: _proximity(values, ray) for ray in _RAYS}
        looming = {
            ray: float(np.clip(_feature(values, f"looming_{ray}"), 0.0, 1.0))
            for ray in _RAYS
        }
        # Looming is an early warning signal and receives enough weight to
        # brake before the proximity signal reaches its maximum.
        threat = {ray: float(np.clip(proximity[ray] + 0.70 * looming[ray], 0.0, 1.0)) for ray in _RAYS}

        front = max(threat["front"], 0.82 * threat["front_left"], 0.82 * threat["front_right"])
        left = max(threat["left"], 0.78 * threat["front_left"])
        right = max(threat["right"], 0.78 * threat["front_right"])

        # +lateral/+yaw mean left in the egocentric interface.  Therefore a
        # threat on the right produces a positive response and vice versa.
        side_error = right - left
        forward = float(np.clip(0.22 - 0.95 * front, -0.72, 0.22))
        lateral = float(np.clip(0.78 * side_error, -0.72, 0.72))
        yaw = float(
            np.clip(
                0.62 * side_error + 0.22 * (threat["front_right"] - threat["front_left"]),
                -0.85,
                0.85,
            )
        )

        # Keep altitude near its current level unless one of the vertical rays
        # reports a nearby surface.  Equal up/down pressure cancels exactly.
        vertical = float(np.clip(0.62 * (threat["down"] - threat["up"]), -0.45, 0.45))
        urgency = float(np.clip(0.12 + 0.58 * max(front, left, right, threat["up"], threat["down"]), 0.0, 1.0))
        action = ActionIntent(forward, lateral, vertical, yaw, urgency)
        return self._record_action(action)


class StubBrain(_ControllerStatistics):
    """Fixed action source used to test adapters and experiment plumbing."""

    def __init__(self, action: ActionIntent = ActionIntent()) -> None:
        if not isinstance(action, ActionIntent):
            raise TypeError("action must be an ActionIntent")
        self.action = action
        self._reset_statistics()

    def reset(self, seed: int | None = None) -> None:
        del seed
        self._reset_statistics()

    def step(self, sensors: NeuralInput, dt: float) -> ActionIntent:
        del sensors
        _checked_dt(dt)
        return self._record_action(self.action)


__all__ = ["RandomBrain", "HeuristicBrain", "StubBrain"]
