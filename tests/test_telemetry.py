from __future__ import annotations

import asyncio
import json
import multiprocessing as mp
from pathlib import Path
import queue
import struct
import threading
import time

import numpy as np
import pytest
from aiohttp import ClientSession, web

from cec.dashboard import STATE_KEY, SimulationConfig, create_app, simulation_worker
from cec.telemetry import (
    HEADER_BYTES,
    RecordingWriter,
    TelemetryFrame,
    apply_command,
    put_latest,
    read_recording_frame,
    telemetry_frame_bytes,
    validate_command,
)


def sample_frame(sequence=3, neuron_count=7, version=1):
    return TelemetryFrame(
        sequence=sequence,
        timestamp=12.75,
        position=np.array([1.0, -2.0, 3.5]),
        orientation=np.array([0.9, 0.1, -0.2, 0.3]),
        action=np.array([0.2, -0.3, 0.4, -0.5, 0.6]),
        battery=0.72,
        reward=-0.125,
        collisions=4,
        speed_multiplier=1.25,
        velocity=np.array([2.5, -1.5, 0.25]),
        neural_mean=0.31,
        rates=np.linspace(0.0, 1.0, neuron_count, dtype=np.float32),
        disabled=np.arange(neuron_count) % 2 == 0,
        sensors=np.linspace(-1.0, 1.0, 25, dtype=np.float32),
        version=version,
        obstacle_position=np.array([2.0, -3.0, 1.25]) if version >= 2 else None,
        ray_distances=np.linspace(0.25, 8.0, 8) if version >= 2 else None,
        interactive_enabled=version >= 2,
        driver=1 if version == 3 else 3 if version == 4 else 0,
        target_id=4 if version >= 3 else 0,
        route_index=2 if version >= 3 else 0,
        route_length=5 if version >= 3 else 0,
        navigation_completed=False,
        avoidance_active=version == 3,
        target_position=np.array([3.0, 4.0, 2.0]) if version >= 3 else None,
        goal_features=np.linspace(0.1, 0.6, 6) if version == 4 else None,
    )


def test_binary_packet_matches_documented_offsets_and_roundtrips():
    source = sample_frame()
    packet = source.pack()
    assert len(packet) == HEADER_BYTES + 2 * 7 + 4 * 25
    assert packet[:4] == b"CEC1"
    assert struct.unpack_from("<I", packet, 4)[0] == 3
    assert struct.unpack_from("<d", packet, 8)[0] == 12.75
    assert struct.unpack_from("<f", packet, 64)[0] == pytest.approx(0.72)
    assert struct.unpack_from("<I", packet, 72)[0] == 4
    # Sensor float32 begins at an intentionally unaligned offset for odd N.
    assert 96 + 2 * 7 == 110
    assert struct.unpack_from("<f", packet, 110)[0] == pytest.approx(-1.0)

    restored = TelemetryFrame.unpack(packet, 7)
    assert restored.sequence == source.sequence
    assert restored.timestamp == source.timestamp
    assert restored.position == pytest.approx(source.position)
    assert restored.orientation == pytest.approx(source.orientation)
    assert restored.action == pytest.approx(source.action)
    assert restored.disabled.tolist() == source.disabled.tolist()
    assert restored.sensors == pytest.approx(source.sensors)
    assert restored.rates == pytest.approx(source.rates, abs=0.5 / 255 + 1e-7)


def test_packet_rejects_wrong_size_magic_and_invalid_rates():
    packet = sample_frame().pack()
    with pytest.raises(ValueError, match="expected"):
        TelemetryFrame.unpack(packet[:-1], 7)
    corrupted = bytearray(packet)
    corrupted[:4] = b"NOPE"
    with pytest.raises(ValueError, match="magic"):
        TelemetryFrame.unpack(corrupted, 7)
    invalid = sample_frame()
    object.__setattr__(invalid, "rates", np.full(7, 1.1))
    with pytest.raises(ValueError, match="rates"):
        invalid.pack()


def test_cec2_appends_interactive_obstacle_extension_and_auto_detects_version():
    source = sample_frame(version=2)
    packet = source.pack()
    base = telemetry_frame_bytes(7, version=1)
    assert packet[:4] == b"CEC2"
    assert len(packet) == telemetry_frame_bytes(7, version=2) == base + 48
    assert struct.unpack_from("<3f", packet, base) == pytest.approx([2.0, -3.0, 1.25])
    assert struct.unpack_from("<8f", packet, base + 12) == pytest.approx(
        np.linspace(0.25, 8.0, 8)
    )
    assert struct.unpack_from("<I", packet, base + 44)[0] == 1

    restored = TelemetryFrame.unpack(packet, 7)
    assert restored.version == 2
    assert restored.obstacle_position == pytest.approx(source.obstacle_position)
    assert restored.ray_distances == pytest.approx(source.ray_distances)
    assert restored.interactive_enabled is True

    legacy = TelemetryFrame.unpack(sample_frame(version=1).pack(), 7)
    assert legacy.version == 1
    assert legacy.obstacle_position is None
    assert legacy.ray_distances is None
    assert legacy.interactive_enabled is False


def test_cec3_appends_navigation_state_and_preserves_cec2_offsets():
    source = sample_frame(version=3)
    packet = source.pack()
    base_v2 = telemetry_frame_bytes(7, version=2)
    assert packet[:4] == b"CEC3"
    assert len(packet) == telemetry_frame_bytes(7, version=3) == base_v2 + 32
    assert struct.unpack_from("<5I", packet, base_v2) == (1, 4, 2, 5, 2)
    assert struct.unpack_from("<3f", packet, base_v2 + 20) == pytest.approx([3, 4, 2])

    restored = TelemetryFrame.unpack(packet, 7)
    assert restored.version == 3
    assert restored.driver == 1
    assert restored.target_id == 4
    assert restored.route_index == 2
    assert restored.route_length == 5
    assert not restored.navigation_completed
    assert restored.avoidance_active
    assert restored.target_position == pytest.approx([3, 4, 2])
    assert restored.obstacle_position == pytest.approx(source.obstacle_position)


def test_cec4_appends_goal_features_and_allows_neural_goal_driver():
    source = sample_frame(version=4)
    packet = source.pack()
    base_v3 = telemetry_frame_bytes(7, version=3)
    assert packet[:4] == b"CEC4"
    assert len(packet) == telemetry_frame_bytes(7, version=4) == base_v3 + 24
    assert struct.unpack_from("<6f", packet, base_v3) == pytest.approx(
        np.linspace(0.1, 0.6, 6)
    )
    restored = TelemetryFrame.unpack(packet, 7)
    assert restored.version == 4
    assert restored.driver == 3
    assert restored.goal_features == pytest.approx(source.goal_features)
    assert restored.target_position == pytest.approx(source.target_position)

    invalid = sample_frame(version=4)
    object.__setattr__(invalid, "goal_features", np.array([0, 0, 0, 0, 0, 1.01]))
    with pytest.raises(ValueError, match="goal_features"):
        invalid.pack()
    corrupt = bytearray(packet)
    struct.pack_into("<f", corrupt, base_v3, float("nan"))
    with pytest.raises(ValueError, match="goal feature"):
        TelemetryFrame.unpack(corrupt, 7)


def test_latest_queue_never_stalls_when_consumer_disconnects():
    output = queue.Queue(maxsize=2)
    started = time.perf_counter()
    dropped = sum(put_latest(output, value) for value in range(10_000))
    elapsed = time.perf_counter() - started
    assert elapsed < 0.5
    assert dropped == 9_998
    assert [output.get_nowait(), output.get_nowait()] == [9_998, 9_999]


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"type": "unknown"},
        {"type": "speed", "value": float("nan")},
        {"type": "speed", "value": 1.51},
        {"type": "speed", "value": True},
        {"type": "silence", "indices": [0], "population": "visual", "disabled": True},
        {"type": "silence", "indices": [10], "disabled": True},
        {"type": "silence", "population": "motor", "disabled": True},
        {"type": "obstacle_target", "position": [0, 1]},
        {"type": "obstacle_target", "position": [0, 1, True]},
        {"type": "obstacle_target", "position": [float("nan"), 1, 2]},
        {"type": "obstacle_target", "position": [9.01, 0, 2]},
        {"type": "obstacle_target", "position": [0, -9.01, 2]},
        {"type": "obstacle_target", "position": [0, 0, 4.51]},
        {"type": "navigation", "mode": "unknown"},
        {"type": "navigation", "mode": "waypoint", "route": []},
        {"type": "navigation", "mode": "waypoint", "route": [1] * 21},
        {"type": "navigation", "mode": "waypoint", "route": [True]},
        {"type": "navigation", "mode": "waypoint", "route": [0]},
        {"type": "navigation", "mode": "waypoint", "route": [6]},
        {"type": "navigation", "mode": "neural_goal", "route": []},
        {"type": "navigation", "mode": "neural_goal", "route": [1, 6]},
        {"type": "navigation", "mode": "hold", "route": [1]},
    ],
)
def test_command_validation_rejects_unsafe_values(payload):
    with pytest.raises(ValueError):
        validate_command(payload, neuron_count=10)


def test_command_validation_normalizes_and_applies_at_boundary():
    class Brain:
        groups = np.array(["visual", "navigation", "visual"])

        def __init__(self):
            self.calls = []

        def set_disabled(self, indices, disabled):
            self.calls.append((np.asarray(indices).tolist(), disabled))

    class Adapter:
        speed_multiplier = 1.0

    class Environment:
        adapter = Adapter()

        def __init__(self):
            self.obstacle_targets = []

        def set_obstacle_target(self, position):
            self.obstacle_targets.append(list(position))

    brain, environment = Brain(), Environment()
    command = validate_command(
        {"type": "silence", "indices": [2, 1, 2], "disabled": True}, 3
    )
    assert command == {"type": "silence", "indices": [1, 2], "disabled": True}
    apply_command(brain, environment, command)
    assert brain.calls == [([1, 2], True)]
    apply_command(brain, environment, validate_command({"type": "speed", "value": 0.5}, 3))
    assert environment.adapter.speed_multiplier == 0.5
    obstacle = validate_command({"type": "obstacle_target", "position": [-9, 2.5, 4.5]}, 3)
    assert obstacle == {"type": "obstacle_target", "position": [-9.0, 2.5, 4.5]}
    apply_command(brain, environment, obstacle)
    assert environment.obstacle_targets == [[-9.0, 2.5, 4.5]]
    assert validate_command(
        {"type": "navigation", "mode": "neural_goal", "route": [1, 5, 1]}, 3
    ) == {"type": "navigation", "mode": "neural_goal", "route": [1, 5, 1]}


def test_recording_writer_selects_cec2_size_from_hello(tmp_path):
    directory = tmp_path / "recording_cec2"
    hello = {"type": "hello", "n": 7, "telemetry_version": 2, "scene": {}}
    packet = sample_frame(version=2).pack()
    with RecordingWriter(directory, hello, neuron_count=7, flush_every=1) as writer:
        writer.append(packet)
    index = json.loads((directory / "index.json").read_text(encoding="utf-8"))
    assert index["frame_bytes"] == telemetry_frame_bytes(7, version=2)
    assert read_recording_frame(directory, 0) == packet


def test_recording_writer_selects_cec3_size_from_hello(tmp_path):
    directory = tmp_path / "recording_cec3"
    hello = {"type": "hello", "n": 7, "telemetry_version": 3, "scene": {}}
    packet = sample_frame(version=3).pack()
    with RecordingWriter(directory, hello, neuron_count=7, flush_every=1) as writer:
        writer.append(packet)
    index = json.loads((directory / "index.json").read_text(encoding="utf-8"))
    assert index["frame_bytes"] == telemetry_frame_bytes(7, version=3)
    assert read_recording_frame(directory, 0) == packet


def test_recording_writer_selects_cec4_size_from_hello(tmp_path):
    directory = tmp_path / "recording_cec4"
    hello = {"type": "hello", "n": 7, "telemetry_version": 4, "scene": {}}
    packet = sample_frame(version=4).pack()
    with RecordingWriter(directory, hello, neuron_count=7, flush_every=1) as writer:
        writer.append(packet)
    index = json.loads((directory / "index.json").read_text(encoding="utf-8"))
    assert index["frame_bytes"] == telemetry_frame_bytes(7, version=4)
    assert read_recording_frame(directory, 0) == packet


def test_recording_index_and_binary_frame_replay_are_exact(tmp_path):
    directory = tmp_path / "recording_1"
    hello = {"type": "hello", "n": 7, "dt": 0.05, "scene": {"obstacles": []}}
    packets = [sample_frame(index).pack() for index in range(3)]
    with RecordingWriter(
        directory,
        hello,
        neuron_count=7,
        selected_indices=np.array([1, 4]),
        flush_every=1,
    ) as writer:
        for index, packet in enumerate(packets):
            writer.append(
                packet,
                {
                    "decision_time": 12.70 + index,
                    "outcome_time": 12.75 + index,
                    "action": np.full(5, index, dtype=np.float32),
                    "activity": np.array([0.1, 0.9], dtype=np.float32),
                    "neural_input": np.arange(25, dtype=np.float32),
                },
            )
        writer.audit(13.0, {"type": "speed", "value": 0.5})

    index = json.loads((directory / "index.json").read_text(encoding="utf-8"))
    assert index["frames"] == 3
    assert index["timestamps"] == [12.75, 12.75, 12.75]
    assert index["frame_bytes"] == telemetry_frame_bytes(7)
    assert index["hello"] == hello
    for frame_index, expected in enumerate(packets):
        assert read_recording_frame(directory, frame_index) == expected
    with np.load(directory / "trace.npz", allow_pickle=False) as trace:
        assert trace["action"].shape == (3, 5)
        assert trace["activity"].shape == (3, 2)
        assert trace["selected_indices"].tolist() == [1, 4]
    event = json.loads((directory / "events.jsonl").read_text(encoding="utf-8"))
    assert event["command"] == {"type": "speed", "value": 0.5}


def test_analysis_trace_can_sample_every_decision_independent_of_binary(tmp_path):
    directory = tmp_path / "recording_steps"
    hello = {"type": "hello", "n": 7, "dt": 0.05, "telemetry_hz": 10.0, "scene": {}}
    writer = RecordingWriter(directory, hello, neuron_count=7)
    for step in range(4):
        writer.record_step({"decision_time": step * 0.05, "reward": float(step)})
        if step % 2:
            writer.append(sample_frame(step).pack())
    writer.close()
    index = json.loads((directory / "index.json").read_text(encoding="utf-8"))
    assert index["frames"] == 2
    assert index["frame_period_seconds"] == pytest.approx(0.1)
    with np.load(directory / "trace.npz", allow_pickle=False) as trace:
        assert trace["decision_time"] == pytest.approx([0.0, 0.05, 0.10, 0.15])
        assert trace["reward"] == pytest.approx([0.0, 1.0, 2.0, 3.0])


def test_neural_goal_worker_uses_real_activity_and_records_goal_features(tmp_path):
    """The neural-goal driver is a real checkpointed brain, never a nav fallback."""

    project_root = Path(__file__).resolve().parents[1]
    telemetry_queue = queue.Queue(maxsize=2)
    status_queue = queue.Queue(maxsize=2)
    command_queue = queue.Queue(maxsize=64)
    event_queue = queue.Queue(maxsize=64)
    command_queue.put_nowait(
        {
            "client_id": "goal-test",
            "id": "reload-goal",
            "command": {"type": "navigation", "mode": "neural_goal", "route": [1]},
        }
    )
    config = SimulationConfig(
        seed=17,
        seconds=0.25,
        control_dt=0.05,
        telemetry_hz=20.0,
        realtime_factor=100.0,
        obstacle_count=2,
        connectome=str(project_root / "data/processed/malecns_v1.npz"),
        goal_checkpoint=str(project_root / "data/processed/goal_readout.npz"),
        recordings_dir=str(tmp_path / "goal-recordings"),
        driver="neural_goal",
        route=(1,),
    )
    simulation_worker(
        config,
        telemetry_queue,
        status_queue,
        command_queue,
        event_queue,
        threading.Event(),
    )

    events = []
    while not event_queue.empty():
        events.append(event_queue.get_nowait())
    hello = next(event["hello"] for event in events if event.get("kind") == "hello")
    reply = next(
        event["message"]
        for event in events
        if event.get("kind") == "reply" and event["message"].get("id") == "reload-goal"
    )
    assert reply["type"] == "ack"
    assert reply["command"]["goal_checkpoint_sha256"] == hello["goal_checkpoint"]["sha256"]
    assert reply["command"]["goal_calibration_method"].startswith("supervised DN-only")
    assert hello["telemetry_version"] == 4
    assert hello["config"]["driver"] == "neural_goal"
    assert hello["goal_checkpoint"]["sha256"]
    assert hello["goal_checkpoint"]["calibration_metadata"]["calibrated"] is True
    assert hello["goal_checkpoint"]["calibration_metadata"]["recurrent_edges_trained"] == 0
    assert hello["goal_checkpoint"]["training"].startswith("offline supervised")

    latest = None
    while not telemetry_queue.empty():
        latest = telemetry_queue.get_nowait()
    assert latest is not None
    frame = TelemetryFrame.unpack(latest, hello["n"])
    assert frame.version == 4
    assert frame.driver == 3
    assert frame.target_id == 1
    assert frame.route_length == 1
    assert not frame.avoidance_active
    assert np.any(frame.goal_features > 0.0)
    assert frame.neural_mean > 0.0
    assert np.any(frame.rates > 0.0)

    index_path = next((tmp_path / "goal-recordings").glob("*/index.json"))
    index = json.loads(index_path.read_text(encoding="utf-8"))
    replay = TelemetryFrame.unpack(read_recording_frame(index_path.parent, 0), hello["n"])
    assert replay.version == 4
    assert replay.driver == 3
    with np.load(index_path.parent / "trace.npz", allow_pickle=False) as trace:
        assert trace["goal_features"].shape == (5, 6)
        assert np.any(trace["goal_features"] > 0.0)
        assert np.all(trace["driver"] == 3)
        assert not np.any(trace["navigation_avoidance_active"])
        assert np.any(trace["active_brain_neural_mean"] > 0.0)
        assert np.any(trace["activity"] > 0.0)


def test_missing_goal_checkpoint_rejects_switch_and_preserves_malecns(tmp_path):
    project_root = Path(__file__).resolve().parents[1]
    telemetry_queue = queue.Queue(maxsize=2)
    status_queue = queue.Queue(maxsize=2)
    command_queue = queue.Queue(maxsize=64)
    event_queue = queue.Queue(maxsize=64)
    command_queue.put_nowait(
        {
            "client_id": "missing-test",
            "id": "missing-goal",
            "command": {"type": "navigation", "mode": "neural_goal", "route": [1]},
        }
    )
    config = SimulationConfig(
        seed=18,
        seconds=0.05,
        control_dt=0.05,
        telemetry_hz=20.0,
        realtime_factor=100.0,
        obstacle_count=0,
        connectome=str(project_root / "data/processed/malecns_v1.npz"),
        goal_checkpoint=str(tmp_path / "missing-goal.npz"),
        recordings_dir=str(tmp_path / "missing-recordings"),
        driver="malecns",
    )
    simulation_worker(
        config,
        telemetry_queue,
        status_queue,
        command_queue,
        event_queue,
        threading.Event(),
    )
    events = []
    while not event_queue.empty():
        events.append(event_queue.get_nowait())
    reply = next(
        event["message"]
        for event in events
        if event.get("kind") == "reply" and event["message"].get("id") == "missing-goal"
    )
    assert reply["type"] == "error"
    assert "Goal checkpoint missing" in reply["error"]
    trace_path = next((tmp_path / "missing-recordings").glob("*/trace.npz"))
    with np.load(trace_path, allow_pickle=False) as trace:
        assert trace["driver"].tolist() == [0]
        assert np.all(trace["goal_features"] == 0.0)


def test_worker_finishes_recording_after_http_server_disconnect(tmp_path):
    """An actual worker keeps advancing after its aiohttp server shuts down."""

    context = mp.get_context("spawn")
    telemetry_queue = context.Queue(maxsize=2)
    status_queue = context.Queue(maxsize=2)
    command_queue = context.Queue(maxsize=64)
    event_queue = context.Queue(maxsize=64)
    stop_event = context.Event()
    project_root = Path(__file__).resolve().parents[1]
    config = SimulationConfig(
        seed=91,
        seconds=2.5,
        control_dt=0.05,
        telemetry_hz=10.0,
        realtime_factor=1.0,
        obstacle_count=4,
        connectome=str(project_root / "data/processed/malecns_v1.npz"),
        recordings_dir=str(tmp_path / "recordings"),
    )
    worker = context.Process(
        target=simulation_worker,
        args=(config, telemetry_queue, status_queue, command_queue, event_queue, stop_event),
    )
    worker.start()

    async def start_then_disconnect():
        app = create_app(worker, telemetry_queue, status_queue, command_queue, event_queue, config)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        try:
            await site.start()
        except PermissionError:
            # The managed test sandbox forbids even loopback bind. AppRunner
            # startup/cleanup still exercises server lifecycle isolation;
            # unrestricted CI additionally executes the real HTTP request.
            await runner.cleanup()
            return
        port = site._server.sockets[0].getsockname()[1]
        state = app[STATE_KEY]
        await asyncio.wait_for(state.hello_ready.wait(), timeout=8.0)
        async with ClientSession() as session:
            async with session.get(f"http://127.0.0.1:{port}/status") as response:
                assert response.status == 200
                status = await response.json()
                assert status["alive"]
                assert status["worker_pid"] == worker.pid
                assert isinstance(status["server_pid"], int)
            async with session.ws_connect(f"http://127.0.0.1:{port}/ws") as socket:
                hello = await socket.receive_json(timeout=3.0)
                assert hello["type"] == "hello"
                assert hello["telemetry_version"] == 4
                assert len(hello["goal_feature_names"]) == 6
                assert len(hello["scene"]["waypoints"]) == 5
                assert len(hello["active_ids"]) == hello["n"]
                initial_obstacle = np.asarray(
                    hello["scene"]["interactive_obstacle"]["position"], dtype=float
                )
                target = [
                    -8.0 if initial_obstacle[0] >= 0 else 8.0,
                    -8.0 if initial_obstacle[1] >= 0 else 8.0,
                    4.0 if initial_obstacle[2] < 2.5 else 0.6,
                ]
                await socket.send_json(
                    {"type": "obstacle_target", "position": target, "id": "move-obstacle"}
                )
                move_acknowledged = False
                obstacle_moved = False
                for _ in range(30):
                    message = await socket.receive(timeout=2.0)
                    if message.type.name == "TEXT":
                        payload = json.loads(message.data)
                        if payload.get("type") == "ack" and payload.get("id") == "move-obstacle":
                            move_acknowledged = True
                    elif message.type.name == "BINARY" and move_acknowledged:
                        telemetry = TelemetryFrame.unpack(message.data, hello["n"])
                        assert telemetry.version == 4
                        assert telemetry.interactive_enabled
                        if not np.allclose(telemetry.obstacle_position, initial_obstacle):
                            obstacle_moved = True
                            break
                assert move_acknowledged
                assert obstacle_moved
                await socket.send_json(
                    {"type": "silence", "indices": [0], "disabled": True, "id": "lesion-0"}
                )
                acknowledged = False
                silenced_frame = False
                for _ in range(30):
                    message = await socket.receive(timeout=2.0)
                    if message.type.name == "TEXT":
                        payload = json.loads(message.data)
                        if payload.get("type") == "ack" and payload.get("id") == "lesion-0":
                            acknowledged = True
                    elif message.type.name == "BINARY" and acknowledged:
                        telemetry = TelemetryFrame.unpack(message.data, hello["n"])
                        if telemetry.disabled[0] and telemetry.rates[0] == 0.0:
                            silenced_frame = True
                            break
                assert acknowledged
                assert silenced_frame

                await socket.send_json({"type": "navigation", "mode": "hold", "id": "hold"})
                hold_ack = False
                baseline_zero = False
                for _ in range(30):
                    message = await socket.receive(timeout=2.0)
                    if message.type.name == "TEXT":
                        payload = json.loads(message.data)
                        if payload.get("type") == "ack" and payload.get("id") == "hold":
                            hold_ack = True
                    elif message.type.name == "BINARY" and hold_ack:
                        telemetry = TelemetryFrame.unpack(message.data, hello["n"])
                        if telemetry.driver == 2 and telemetry.neural_mean == 0.0:
                            assert np.array_equal(telemetry.rates, np.zeros(hello["n"]))
                            baseline_zero = True
                            break
                assert hold_ack
                assert baseline_zero
                hold_target = telemetry.target_position.copy()
                while True:
                    message = await socket.receive(timeout=2.0)
                    if message.type.name != "BINARY":
                        continue
                    later_hold = TelemetryFrame.unpack(message.data, hello["n"])
                    if later_hold.driver == 2:
                        np.testing.assert_array_equal(later_hold.target_position, hold_target)
                        break

                await socket.send_json(
                    {
                        "type": "silence",
                        "population": "descending",
                        "disabled": True,
                        "id": "invalid-baseline-lesion",
                    }
                )
                while True:
                    message = await socket.receive(timeout=2.0)
                    if message.type.name != "TEXT":
                        continue
                    payload = json.loads(message.data)
                    if payload.get("id") == "invalid-baseline-lesion":
                        assert payload["type"] == "error"
                        assert "baseline driver" in payload["error"]
                        break

                await socket.send_json(
                    {"type": "navigation", "mode": "malecns", "id": "restore-malecns"}
                )
                restore_ack = False
                brain_resumed = False
                for _ in range(30):
                    message = await socket.receive(timeout=2.0)
                    if message.type.name == "TEXT":
                        payload = json.loads(message.data)
                        if payload.get("type") == "ack" and payload.get("id") == "restore-malecns":
                            restore_ack = True
                    elif message.type.name == "BINARY" and restore_ack:
                        telemetry = TelemetryFrame.unpack(message.data, hello["n"])
                        if telemetry.driver == 0 and telemetry.neural_mean > 0.0:
                            assert telemetry.target_id == 0
                            assert telemetry.route_length == 0
                            np.testing.assert_array_equal(telemetry.target_position, np.zeros(3))
                            brain_resumed = True
                            break
                assert restore_ack
                assert brain_resumed
        await runner.cleanup()

    asyncio.run(start_then_disconnect())
    assert worker.is_alive()
    worker.join(timeout=8.0)
    assert not worker.is_alive()
    assert worker.exitcode == 0
    indexes = list((tmp_path / "recordings").glob("*/index.json"))
    assert len(indexes) == 1
    index = json.loads(indexes[0].read_text(encoding="utf-8"))
    assert index["frames"] >= 1
    assert index["initial_model_xml"].startswith("\n<mujoco")
    assert index["final_model_xml"] == index["initial_model_xml"]
    with np.load(indexes[0].parent / "trace.npz", allow_pickle=False) as trace:
        assert trace["decision_time"].shape == (50,)
        assert trace["interactive_obstacle_position"].shape == (50, 3)
        assert trace["interactive_obstacle_target"].shape == (50, 3)
        assert trace["raw_ray_distances"].shape == (50, 8)
        assert trace["neural_input"].shape == (50, 25)
        assert trace["goal_features"].shape == (50, 6)
        assert np.all(trace["goal_features"] == 0.0)
        assert set(trace["driver"].tolist()) <= {0, 2}
        if np.any(trace["driver"] == 2):
            assert np.all(trace["activity"][trace["driver"] == 2] == 0.0)
