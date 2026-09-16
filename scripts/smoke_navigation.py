#!/usr/bin/env python3
"""Non-GUI HTTP/WebSocket smoke for navigation drivers and CEC3 replay."""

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
DEFAULT_OUTPUT = ROOT / "experiments" / "navigation-api-smoke.json"


async def receive(socket, neuron_count: int, timeout: float = 5.0):
    message = await socket.receive(timeout=timeout)
    if message.type == WSMsgType.BINARY:
        return "frame", TelemetryFrame.unpack(message.data, neuron_count), bytes(message.data)
    if message.type == WSMsgType.TEXT:
        return "json", json.loads(message.data), None
    raise RuntimeError(f"unexpected WebSocket message: {message.type.name}")


async def command(socket, neuron_count: int, payload: dict, timeout: float = 8.0):
    command_id = f"navigation-smoke-{uuid.uuid4().hex}"
    await socket.send_json({**payload, "id": command_id})
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        kind, value, _ = await receive(socket, neuron_count, deadline - time.monotonic())
        if kind == "json" and value.get("id") == command_id:
            if value.get("type") == "error":
                raise RuntimeError(value.get("error", "navigation command failed"))
            if value.get("type") == "ack":
                return value
    raise TimeoutError(f"command ACK timed out: {payload}")


async def expect_driver(socket, neuron_count: int, driver: int, timeout: float = 8.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        kind, value, packet = await receive(socket, neuron_count, deadline - time.monotonic())
        if kind == "frame" and value.driver == driver:
            return value, packet
    raise TimeoutError(f"driver {driver} was not observed")


async def run_smoke(base_url: str) -> dict:
    base_url = base_url.rstrip("/")
    ws_url = f"ws://{base_url.removeprefix('http://')}/ws"
    result = {
        "schema": "cec-navigation-api-smoke-v1",
        "base_url": base_url,
        "started_utc": datetime.now(timezone.utc).isoformat(),
    }
    socket = None
    neuron_count = 0
    restored = False

    async with ClientSession() as session:
        socket = await session.ws_connect(ws_url, heartbeat=20, max_msg_size=128 * 1024)
        hello = None
        try:
            while hello is None:
                message = await socket.receive(timeout=10.0)
                if message.type == WSMsgType.TEXT:
                    candidate = json.loads(message.data)
                    if candidate.get("type") == "hello":
                        hello = candidate
            neuron_count = int(hello["n"])
            assert neuron_count == 6033
            assert hello.get("telemetry_version") in {3, 4}
            assert len(hello["scene"]["waypoints"]) == 5
            assert telemetry_frame_bytes(neuron_count, 3) == 96 + 2 * neuron_count + 100 + 48 + 32
            result["hello"] = {
                "n": neuron_count,
                "recording": hello["recording"],
                "initial_driver": hello["config"]["driver"],
                "waypoints": hello["scene"]["waypoints"],
            }

            waypoint_ack = await command(
                socket, neuron_count, {"type": "navigation", "mode": "waypoint", "route": [1]}
            )
            waypoint_frame, waypoint_packet = await expect_driver(socket, neuron_count, 1)
            assert waypoint_frame.version == hello["telemetry_version"]
            assert waypoint_frame.target_id == 1
            assert waypoint_frame.route_index == 0
            assert waypoint_frame.route_length == 1
            assert waypoint_frame.neural_mean == 0.0
            assert np.array_equal(waypoint_frame.rates, np.zeros(neuron_count))
            result["waypoint"] = {
                "ack": waypoint_ack,
                "sequence": waypoint_frame.sequence,
                "target_id": waypoint_frame.target_id,
                "target_position": waypoint_frame.target_position.tolist(),
                "brain_rates_zero": True,
            }

            hold_ack = await command(socket, neuron_count, {"type": "navigation", "mode": "hold"})
            hold_frame, hold_packet = await expect_driver(socket, neuron_count, 2)
            assert hold_frame.target_id == 0
            assert hold_frame.route_length == 0
            assert hold_frame.neural_mean == 0.0
            assert np.array_equal(hold_frame.rates, np.zeros(neuron_count))
            result["hold"] = {
                "ack": hold_ack,
                "sequence": hold_frame.sequence,
                "target_position": hold_frame.target_position.tolist(),
                "brain_rates_zero": True,
            }

            rejected_id = f"navigation-smoke-{uuid.uuid4().hex}"
            await socket.send_json(
                {
                    "type": "silence",
                    "population": "descending",
                    "disabled": True,
                    "id": rejected_id,
                }
            )
            while True:
                kind, value, _ = await receive(socket, neuron_count)
                if kind == "json" and value.get("id") == rejected_id:
                    assert value["type"] == "error"
                    assert "baseline driver" in value["error"]
                    result["baseline_lesion_rejected"] = value["error"]
                    break

            restore_ack = await command(
                socket, neuron_count, {"type": "navigation", "mode": "malecns"}
            )
            restored = True
            resumed, _ = await expect_driver(socket, neuron_count, 0)
            assert resumed.neural_mean > 0.0
            assert np.any(resumed.rates > 0.0)
            result["malecns_restore"] = {
                "ack": restore_ack,
                "sequence": resumed.sequence,
                "neural_mean": resumed.neural_mean,
                "brain_rates_resumed": True,
            }

            recording_id = hello["recording"]
            index = None
            frame_indices = None
            live_frames = (("waypoint", waypoint_frame, waypoint_packet), ("hold", hold_frame, hold_packet))
            for _ in range(65):
                response = await session.get(f"{base_url}/recording/{recording_id}/index")
                assert response.status == 200
                index = await response.json()
                timestamps = index.get("timestamps", [])
                try:
                    frame_indices = [timestamps.index(frame.timestamp) for _, frame, _ in live_frames]
                except ValueError:
                    frame_indices = None
                if frame_indices is not None:
                    break
                await asyncio.sleep(0.25)
            assert index and frame_indices is not None, "live navigation frames were not flushed to recording"
            replay_results = {}
            for (label, live_frame, live_packet), frame_index in zip(live_frames, frame_indices):
                response = await session.get(
                    f"{base_url}/recording/{recording_id}/frame/{frame_index}"
                )
                replay_packet = await response.read()
                assert replay_packet == live_packet
                replay = TelemetryFrame.unpack(replay_packet, neuron_count)
                assert replay.version == hello["telemetry_version"]
                assert replay.timestamp == index["timestamps"][frame_index] == live_frame.timestamp
                assert replay.driver == live_frame.driver
                assert replay.target_id == live_frame.target_id
                np.testing.assert_array_equal(replay.target_position, live_frame.target_position)
                replay_results[label] = {
                    "frame_index": frame_index,
                    "frame_bytes": len(replay_packet),
                    "version": replay.version,
                    "driver": replay.driver,
                    "target_id": replay.target_id,
                    "target_position": replay.target_position.tolist(),
                    "exact_live_packet_equality": True,
                    "timestamp_equal_to_index": True,
                }
            result["replay"] = replay_results
        finally:
            if socket is not None and not socket.closed and neuron_count and not restored:
                try:
                    await command(socket, neuron_count, {"type": "navigation", "mode": "malecns"})
                    restored = True
                except Exception as error:
                    result["restore_error"] = repr(error)
            if socket is not None:
                await socket.close()

        assert restored, "MaleCNS driver was not restored"
        status_before = await (await session.get(f"{base_url}/status")).json()
        assert status_before.get("alive")
        await asyncio.sleep(1.1)
        status_after = await (await session.get(f"{base_url}/status")).json()
        assert status_after.get("alive")
        assert float(status_after["simulation_time"]) > float(status_before["simulation_time"])
        result["disconnect_independence"] = {
            "before_simulation_time": status_before["simulation_time"],
            "after_simulation_time": status_after["simulation_time"],
            "advanced": True,
            "alive": True,
        }
        result["final_status"] = status_after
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
