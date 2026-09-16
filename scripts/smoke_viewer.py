#!/usr/bin/env python3
"""Non-GUI smoke test for a running local CEC Brain Viewer server."""

from __future__ import annotations

import argparse
import asyncio
from datetime import datetime, timezone
import json
from pathlib import Path
import time
import uuid

from aiohttp import ClientSession, WSMsgType
import numpy as np

from cec.telemetry import TelemetryFrame, telemetry_frame_bytes


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "experiments" / "viewer-api-smoke.json"


async def _receive(socket, neuron_count: int, *, timeout: float = 5.0):
    message = await socket.receive(timeout=timeout)
    if message.type == WSMsgType.BINARY:
        return "frame", TelemetryFrame.unpack(message.data, neuron_count), bytes(message.data)
    if message.type == WSMsgType.TEXT:
        return "json", json.loads(message.data), None
    raise RuntimeError(f"unexpected WebSocket message: {message.type.name}")


async def _next_frame(socket, neuron_count: int, *, timeout: float = 8.0):
    deadline = time.monotonic() + timeout
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("timed out waiting for telemetry frame")
        kind, value, packet = await _receive(socket, neuron_count, timeout=remaining)
        if kind == "frame":
            return value, packet


async def _command(socket, neuron_count: int, payload: dict, *, timeout: float = 8.0):
    command_id = f"smoke-{uuid.uuid4().hex}"
    request = {**payload, "id": command_id}
    await socket.send_json(request)
    deadline = time.monotonic() + timeout
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(f"timed out waiting for command ACK: {payload}")
        kind, value, _ = await _receive(socket, neuron_count, timeout=remaining)
        if kind != "json":
            continue
        if value.get("type") == "error" and value.get("id") in {None, command_id}:
            raise RuntimeError(value.get("error", "viewer command failed"))
        if value.get("type") == "ack" and value.get("id") == command_id:
            return value


async def smoke(base_url: str) -> dict:
    base_url = base_url.rstrip("/")
    ws_url = ("ws://" + base_url[7:] if base_url.startswith("http://") else base_url) + "/ws"
    started = datetime.now(timezone.utc).isoformat()
    socket = None
    restored: dict[str, bool] = {"speed": False, "descending": False, "obstacle": False}
    results: dict = {"schema": "cec-viewer-api-smoke-v1", "started_utc": started, "base_url": base_url}

    timeout = __import__("aiohttp").ClientTimeout(total=20.0)
    async with ClientSession(timeout=timeout) as session:
        status_before_connect = await (await session.get(f"{base_url}/status")).json()
        if not status_before_connect.get("alive"):
            raise RuntimeError("simulation worker is not alive")
        results["status_before_connect"] = status_before_connect

        metadata = await (await session.get(f"{base_url}/brain/metadata.json")).json()
        descending = np.flatnonzero(np.asarray(metadata["active_groups"]) == "descending")
        if descending.size == 0:
            raise AssertionError("metadata has no active descending neurons")

        socket = await session.ws_connect(ws_url, heartbeat=20, max_msg_size=128 * 1024)
        neuron_count = 0
        hello = None
        try:
            deadline = time.monotonic() + 10.0
            while hello is None:
                message = await socket.receive(timeout=max(0.1, deadline - time.monotonic()))
                if message.type != WSMsgType.TEXT:
                    continue
                candidate = json.loads(message.data)
                if candidate.get("type") == "hello":
                    hello = candidate
            neuron_count = int(hello["n"])
            assert neuron_count == 6033
            assert hello.get("telemetry_version") in {2, 3, 4}
            assert len(hello["active_ids"]) == neuron_count
            assert telemetry_frame_bytes(neuron_count, version=2) == 144 + 2 * neuron_count + 4 * 25
            initial_obstacle = np.asarray(
                hello["scene"]["interactive_obstacle"]["position"], dtype=float
            )
            results["hello"] = {
                "n": neuron_count,
                "recording": hello["recording"],
                "seed": hello["seed"],
                "episode_index": hello.get("episode_index"),
                "graph_sha256": hello.get("graph_sha256"),
            }
            results["descending_neurons"] = int(descending.size)

            baseline = []
            for _ in range(6):
                frame, _ = await _next_frame(socket, neuron_count)
                baseline.append(frame)
            sequences = [frame.sequence for frame in baseline]
            timestamps = [frame.timestamp for frame in baseline]
            assert all(b > a for a, b in zip(sequences, sequences[1:])), sequences
            assert all(b > a for a, b in zip(timestamps, timestamps[1:])), timestamps
            activity_changed = any(
                not np.array_equal(baseline[0].rates, frame.rates) for frame in baseline[1:]
            )
            action_changed = any(
                not np.array_equal(baseline[0].action, frame.action) for frame in baseline[1:]
            )
            assert activity_changed, "quantized neural activity did not change"
            assert action_changed, "ActionIntent did not change"
            results["live_frames"] = {
                "sequences": sequences,
                "timestamps": timestamps,
                "activity_changed": activity_changed,
                "action_changed": action_changed,
            }

            obstacle_target = [
                -8.0 if initial_obstacle[0] >= 0 else 8.0,
                -8.0 if initial_obstacle[1] >= 0 else 8.0,
                4.0 if initial_obstacle[2] < 2.5 else 0.6,
            ]
            obstacle_ack = await _command(
                socket,
                neuron_count,
                {"type": "obstacle_target", "position": obstacle_target},
            )
            obstacle_frame = None
            for _ in range(20):
                frame, _ = await _next_frame(socket, neuron_count)
                assert frame.version == hello["telemetry_version"]
                assert frame.ray_distances is not None and frame.ray_distances.shape == (8,)
                if not np.allclose(frame.obstacle_position, initial_obstacle):
                    obstacle_frame = frame
                    break
            assert obstacle_frame is not None, "interactive obstacle did not move"
            results["interactive_obstacle"] = {
                "ack": obstacle_ack,
                "initial_position": initial_obstacle.tolist(),
                "target": obstacle_target,
                "observed_position": obstacle_frame.obstacle_position.tolist(),
                "frame_sequence": obstacle_frame.sequence,
                "ray_distances": obstacle_frame.ray_distances.tolist(),
            }

            obstacle_restore_ack = await _command(
                socket,
                neuron_count,
                {"type": "obstacle_target", "position": initial_obstacle.tolist()},
            )
            restored["obstacle"] = True
            results["obstacle_restore_ack"] = obstacle_restore_ack

            speed_ack = await _command(socket, neuron_count, {"type": "speed", "value": 1.25})
            speed_observed = False
            for _ in range(12):
                frame, _ = await _next_frame(socket, neuron_count)
                if np.isclose(frame.speed_multiplier, 1.25, rtol=0, atol=1e-6):
                    speed_observed = True
                    break
            assert speed_observed
            results["speed_1_25"] = {"ack": speed_ack, "observed_in_frame": True}

            restore_ack = await _command(socket, neuron_count, {"type": "speed", "value": 1.0})
            restored["speed"] = True
            results["speed_restore_ack"] = restore_ack

            silence_ack = await _command(
                socket,
                neuron_count,
                {"type": "silence", "population": "descending", "disabled": True},
            )
            zero_observed = False
            zero_sequence = None
            for _ in range(20):
                frame, _ = await _next_frame(socket, neuron_count)
                if (
                    np.all(frame.disabled[descending])
                    and np.all(frame.rates[descending] == 0.0)
                    and np.array_equal(frame.action, np.zeros(5, dtype=np.float32))
                ):
                    zero_observed = True
                    zero_sequence = frame.sequence
                    break
            assert zero_observed, "descending lesion did not produce zero rates/actions"
            results["descending_silence"] = {
                "ack": silence_ack,
                "zero_frame_sequence": zero_sequence,
                "rates_zero": True,
                "actions_zero": True,
            }

            enable_ack = await _command(
                socket,
                neuron_count,
                {"type": "silence", "population": "descending", "disabled": False},
            )
            restored["descending"] = True
            results["descending_enable_ack"] = enable_ack

            recording_id = hello["recording"]
            index = None
            for _ in range(25):
                index_response = await session.get(f"{base_url}/recording/{recording_id}/index")
                assert index_response.status == 200
                index = await index_response.json()
                if index["frames"] > 0:
                    break
                await asyncio.sleep(0.25)
            assert index is not None
            assert index["frames"] > 0
            frame_index = int(index["frames"]) - 1
            replay_url = f"{base_url}/recording/{recording_id}/frame/{frame_index}"
            replay_one = await (await session.get(replay_url)).read()
            replay_two = await (await session.get(replay_url)).read()
            assert replay_one == replay_two
            assert len(replay_one) == int(index["frame_bytes"])
            replay = TelemetryFrame.unpack(replay_one, neuron_count)
            assert replay.timestamp == index["timestamps"][frame_index]
            results["recording_replay"] = {
                "recording": recording_id,
                "frames_in_index": int(index["frames"]),
                "frame_index": frame_index,
                "frame_bytes": len(replay_one),
                "binary_equal_on_repeat_fetch": True,
                "timestamp_equal_to_index": True,
                "sequence": replay.sequence,
            }
        finally:
            # Restore independently so one failed restore does not suppress the
            # other. Commands are idempotent and remain safe if the test failed
            # before applying the corresponding intervention.
            if socket is not None and not socket.closed and neuron_count:
                if not restored["obstacle"] and hello is not None:
                    try:
                        initial = hello["scene"]["interactive_obstacle"]["position"]
                        await _command(
                            socket,
                            neuron_count,
                            {"type": "obstacle_target", "position": initial},
                        )
                        restored["obstacle"] = True
                    except Exception as error:
                        results["obstacle_restore_error"] = repr(error)
                if not restored["descending"]:
                    try:
                        await _command(
                            socket,
                            neuron_count,
                            {"type": "silence", "population": "descending", "disabled": False},
                        )
                        restored["descending"] = True
                    except Exception as error:
                        results["descending_restore_error"] = repr(error)
                if not restored["speed"]:
                    try:
                        await _command(socket, neuron_count, {"type": "speed", "value": 1.0})
                        restored["speed"] = True
                    except Exception as error:
                        results["speed_restore_error"] = repr(error)
                await socket.close()

        assert all(restored.values()), f"controls were not restored: {restored}"
        disconnected_status = await (await session.get(f"{base_url}/status")).json()
        await asyncio.sleep(1.1)
        continued_status = await (await session.get(f"{base_url}/status")).json()
        assert continued_status.get("alive")
        assert float(continued_status["simulation_time"]) > float(disconnected_status["simulation_time"])
        results["disconnect_independence"] = {
            "before_simulation_time": disconnected_status["simulation_time"],
            "after_simulation_time": continued_status["simulation_time"],
            "advanced": True,
            "alive": True,
        }
        results["controls_restored"] = restored
        results["finished_utc"] = datetime.now(timezone.utc).isoformat()
        results["passed"] = True
        return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8765")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output = args.output.resolve()
    try:
        output.relative_to(ROOT.resolve())
    except ValueError as error:
        raise SystemExit("output must be inside PROJECT_ROOT") from error
    result = asyncio.run(smoke(args.url))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"passed": result["passed"], "output": str(output.relative_to(ROOT))}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
