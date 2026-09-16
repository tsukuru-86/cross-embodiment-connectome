#!/usr/bin/env python3
"""Non-GUI HTTP/WebSocket smoke for the real CEC4 neural-goal driver."""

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
DEFAULT_OUTPUT = ROOT / "experiments" / "goal-viewer-api-smoke.json"


async def receive(socket, neuron_count: int, timeout: float = 8.0):
    message = await socket.receive(timeout=timeout)
    if message.type == WSMsgType.BINARY:
        packet = bytes(message.data)
        return "frame", TelemetryFrame.unpack(packet, neuron_count), packet
    if message.type == WSMsgType.TEXT:
        return "json", json.loads(message.data), None
    raise RuntimeError(f"unexpected WebSocket message: {message.type.name}")


async def command(socket, neuron_count: int, payload: dict, timeout: float = 10.0):
    command_id = f"goal-smoke-{uuid.uuid4().hex}"
    await socket.send_json({**payload, "id": command_id})
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        kind, value, _ = await receive(socket, neuron_count, deadline - time.monotonic())
        if kind == "json" and value.get("id") == command_id:
            if value.get("type") == "error":
                raise RuntimeError(value.get("error", "goal command failed"))
            if value.get("type") == "ack":
                return value
    raise TimeoutError(f"command ACK timed out: {payload}")


async def goal_frame(socket, neuron_count: int, timeout: float = 10.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        kind, value, packet = await receive(socket, neuron_count, deadline - time.monotonic())
        if kind == "frame" and value.driver == 3:
            return value, packet
    raise TimeoutError("neural-goal telemetry was not observed")


async def run_smoke(base_url: str) -> dict:
    base_url = base_url.rstrip("/")
    ws_url = f"ws://{base_url.removeprefix('http://')}/ws"
    result = {
        "schema": "cec-goal-viewer-api-smoke-v1",
        "base_url": base_url,
        "started_utc": datetime.now(timezone.utc).isoformat(),
    }
    restored = False
    neuron_count = 0
    socket = None

    async with ClientSession() as session:
        socket = await session.ws_connect(ws_url, heartbeat=20, max_msg_size=128 * 1024)
        try:
            hello = None
            while hello is None:
                message = await socket.receive(timeout=10.0)
                if message.type == WSMsgType.TEXT:
                    candidate = json.loads(message.data)
                    if candidate.get("type") == "hello":
                        hello = candidate
            neuron_count = int(hello["n"])
            assert neuron_count == 6033
            assert hello["telemetry_version"] == 4
            assert len(hello["goal_feature_names"]) == 6
            assert telemetry_frame_bytes(neuron_count, 4) == int(
                hello.get("frame_bytes", telemetry_frame_bytes(neuron_count, 4))
            )
            checkpoint = hello["goal_checkpoint"]
            calibration = checkpoint.get("calibration_metadata", checkpoint.get("metadata", {}))
            if isinstance(calibration.get("metadata"), dict):
                calibration = calibration["metadata"]
            assert checkpoint["exists"] and checkpoint["sha256"]
            assert calibration.get("calibrated") is True
            assert calibration.get("recurrent_edges_trained") == 0
            metadata_response = await session.get(f"{base_url}/brain/metadata.json")
            assert metadata_response.status == 200
            metadata = await metadata_response.json()
            descending = np.flatnonzero(np.asarray(metadata["active_groups"]) == "descending")
            assert descending.size == 1314
            result["hello"] = {
                "recording": hello["recording"],
                "n": neuron_count,
                "telemetry_version": hello["telemetry_version"],
                "checkpoint_sha256": checkpoint["sha256"],
                "calibration_method": calibration.get("method"),
                "decoder_weights": calibration.get("decoder_weights"),
                "recurrent_edges_trained": calibration.get("recurrent_edges_trained"),
            }

            ack = await command(
                socket,
                neuron_count,
                {"type": "navigation", "mode": "neural_goal", "route": [1]},
            )
            frames = []
            packets = []
            for _ in range(4):
                frame, packet = await goal_frame(socket, neuron_count)
                frames.append(frame)
                packets.append(packet)
            chosen, chosen_packet = frames[-1], packets[-1]
            assert all(frame.version == 4 and frame.driver == 3 for frame in frames)
            assert all(frame.target_id == 1 and frame.route_length == 1 for frame in frames)
            assert all(not frame.avoidance_active for frame in frames)
            assert all(np.any(frame.goal_features > 0.0) for frame in frames)
            assert all(frame.neural_mean > 0.0 and np.any(frame.rates > 0.0) for frame in frames)
            assert any(not np.array_equal(frames[0].rates, frame.rates) for frame in frames[1:])
            assert max(float(np.max(np.abs(frame.action))) for frame in frames) > 1e-5
            position_change = float(np.linalg.norm(frames[-1].position - frames[0].position))
            assert position_change > 1e-4
            result["neural_goal"] = {
                "ack": ack,
                "sequences": [frame.sequence for frame in frames],
                "target_id": chosen.target_id,
                "target_position": chosen.target_position.tolist(),
                "goal_features": chosen.goal_features.tolist(),
                "neural_mean": chosen.neural_mean,
                "activity_changes": True,
                "position_change_m": position_change,
                "max_action_magnitude": max(float(np.max(np.abs(frame.action))) for frame in frames),
                "engineered_avoidance_override": False,
            }

            silence_ack = await command(
                socket,
                neuron_count,
                {"type": "silence", "population": "descending", "disabled": True},
            )
            silenced = None
            for _ in range(25):
                frame, _ = await goal_frame(socket, neuron_count)
                if (
                    np.all(frame.disabled[descending])
                    and np.all(frame.rates[descending] == 0.0)
                    and np.array_equal(frame.action, np.zeros(5, dtype=np.float32))
                ):
                    silenced = frame
                    break
            assert silenced is not None
            enable_ack = await command(
                socket,
                neuron_count,
                {"type": "silence", "population": "descending", "disabled": False},
            )
            resumed = None
            for _ in range(25):
                frame, _ = await goal_frame(socket, neuron_count)
                if (
                    not np.any(frame.disabled[descending])
                    and np.any(frame.rates[descending] > 0.0)
                    and np.any(np.abs(frame.action) > 1e-5)
                ):
                    resumed = frame
                    break
            assert resumed is not None
            result["goal_brain_silence"] = {
                "disable_ack": silence_ack,
                "enable_ack": enable_ack,
                "disabled_count": int(np.count_nonzero(silenced.disabled)),
                "disabled_rates_zero": True,
                "action_zero": True,
                "rates_and_action_resumed": True,
                "resumed_sequence": resumed.sequence,
            }

            recording_id = hello["recording"]
            frame_index = None
            index = None
            for _ in range(65):
                response = await session.get(f"{base_url}/recording/{recording_id}/index")
                assert response.status == 200
                index = await response.json()
                matching = [i for i, timestamp in enumerate(index["timestamps"])
                            if timestamp == chosen.timestamp]
                if matching:
                    frame_index = matching[-1]
                    break
                await asyncio.sleep(0.25)
            assert index is not None and frame_index is not None
            replay_response = await session.get(
                f"{base_url}/recording/{recording_id}/frame/{frame_index}"
            )
            replay_packet = await replay_response.read()
            assert replay_packet == chosen_packet
            replay = TelemetryFrame.unpack(replay_packet, neuron_count)
            assert replay.driver == 3
            np.testing.assert_array_equal(replay.goal_features, chosen.goal_features)
            result["replay"] = {
                "frame_index": frame_index,
                "frame_bytes": len(replay_packet),
                "timestamp": replay.timestamp,
                "driver": replay.driver,
                "exact_live_packet_equality": True,
                "goal_features_equal": True,
            }

            restore_ack = await command(
                socket, neuron_count, {"type": "navigation", "mode": "malecns"}
            )
            restored = True
            result["restore"] = restore_ack
        finally:
            if socket is not None and not socket.closed and neuron_count and not restored:
                try:
                    result["restore"] = await command(
                        socket, neuron_count, {"type": "navigation", "mode": "malecns"}
                    )
                    restored = True
                except Exception as error:
                    result["restore_error"] = repr(error)
            if socket is not None:
                await socket.close()

        assert restored
        before = await (await session.get(f"{base_url}/status")).json()
        await asyncio.sleep(1.1)
        after = await (await session.get(f"{base_url}/status")).json()
        assert before.get("alive") and after.get("alive")
        assert float(after["simulation_time"]) > float(before["simulation_time"])
        result["disconnect_independence"] = {
            "before_simulation_time": before["simulation_time"],
            "after_simulation_time": after["simulation_time"],
            "advanced": True,
        }
        result["passed"] = True
        result["finished_utc"] = datetime.now(timezone.utc).isoformat()
        return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8765")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    output = args.output.resolve()
    try:
        output.relative_to(ROOT.resolve())
    except ValueError as error:
        raise SystemExit("output must be inside PROJECT_ROOT") from error
    result = asyncio.run(run_smoke(args.url))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"passed": True, "output": str(output.relative_to(ROOT))}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
