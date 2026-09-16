"""Headless figures and optional GUI replay for saved experiment traces."""

from __future__ import annotations

import json
from pathlib import Path
import threading
import time
from typing import Any, Iterable

import numpy as np


def _pyplot():
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    return plt


def _load_trace(path: str | Path) -> dict[str, np.ndarray]:
    with np.load(Path(path), allow_pickle=False) as source:
        return {name: source[name].copy() for name in source.files}


def plot_trajectory(trace_path: str | Path, output_path: str | Path | None = None) -> Path:
    """Render plan and altitude views without requiring a display server."""

    source = Path(trace_path)
    data = _load_trace(source)
    output = Path(output_path) if output_path is not None else source.with_name(source.stem + "_trajectory.png")
    output.parent.mkdir(parents=True, exist_ok=True)
    position = np.asarray(data["position"], dtype=float)
    timeline = np.asarray(data["time"], dtype=float)
    reward = np.asarray(data.get("cumulative_reward", np.zeros(timeline.shape)), dtype=float)
    controller = str(data.get("controller", np.asarray("controller")).item())

    plt = _pyplot()
    figure, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), constrained_layout=True)
    plan, altitude, reward_axis = axes
    from matplotlib.patches import Circle, Rectangle

    obstacle_text = str(data.get("obstacles_json", np.asarray("[]")).item())
    palette = {
        "pillar_thin": "#1f9aaa",
        "pillar_thick": "#315ca8",
        "low_box": "#e69f2e",
        "tall_box": "#c43d31",
        "partition_wall": "#74469a",
        "gate_post": "#15918d",
        "generic": "#687987",
    }
    projected_overhead = False
    for obstacle in json.loads(obstacle_text):
        x, y = obstacle["position"][:2]
        size = obstacle["size"]
        category = obstacle.get("category", "generic")
        overhead = category in {"overhead_beam", "gate_beam"}
        color = "#29a561" if overhead else palette.get(category, "#687987")
        if obstacle["kind"] == "cylinder":
            patch = Circle((x, y), size[0], color=color, alpha=0.65)
        else:
            patch = Rectangle(
                (x - size[0], y - size[1]),
                2 * size[0],
                2 * size[1],
                facecolor=color,
                edgecolor="#17653d" if overhead else color,
                hatch="////" if overhead else None,
                alpha=0.22 if overhead else 0.65,
                label="overhead projection" if overhead and not projected_overhead else None,
            )
            projected_overhead = projected_overhead or overhead
        plan.add_patch(patch)
    dock = np.asarray(data.get("dock_position", np.array([-7.2, -7.2, 0.035])), dtype=float)
    plan.add_patch(Circle((dock[0], dock[1]), 0.72, color="#36a269", alpha=0.55, label="dock"))
    if len(position):
        color = timeline if len(timeline) == len(position) else np.arange(len(position))
        points = plan.scatter(position[:, 0], position[:, 1], c=color, s=8, cmap="viridis")
        plan.plot(position[:, 0], position[:, 1], color="#24445c", alpha=0.35, linewidth=0.8)
        plan.scatter(position[0, 0], position[0, 1], marker="o", color="#2ca25f", label="start")
        plan.scatter(position[-1, 0], position[-1, 1], marker="x", color="#de2d26", label="end")
        figure.colorbar(points, ax=plan, label="time (s)", pad=0.03)
        altitude.plot(timeline, position[:, 2], color="#4c78a8")
    layout = str(data.get("environment_layout", np.asarray("unknown")).item())
    plan.set(
        xlabel="x (m)",
        ylabel="y (m)",
        title=f"{controller} trajectory\nlayout={layout}; hatched = overhead projection",
        xlim=(-10, 10),
        ylim=(-10, 10),
    )
    plan.set_aspect("equal", adjustable="box")
    plan.grid(alpha=0.2)
    plan.legend(loc="best")
    altitude.set(xlabel="simulation time (s)", ylabel="altitude (m)", title="Altitude")
    altitude.grid(alpha=0.2)
    reward_axis.plot(timeline, reward, color="#e45756")
    reward_axis.set(xlabel="simulation time (s)", ylabel="cumulative reward", title="Reward")
    reward_axis.grid(alpha=0.2)
    figure.savefig(output, dpi=160)
    plt.close(figure)
    return output


def plot_comparison(
    evaluation_rows: Iterable[dict[str, Any]],
    training_rows: Iterable[dict[str, Any]],
    output_path: str | Path,
) -> Path:
    """Plot controller metrics and the plasticity training curve."""

    evaluations = list(evaluation_rows)
    training = list(training_rows)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    controllers = list(dict.fromkeys(str(row["controller"]) for row in evaluations))
    colors = ["#4c78a8", "#f58518", "#54a24b", "#b279a2", "#e45756"]
    metrics = (
        ("explored_area_m2", "Explored area (m²)"),
        ("collision_count", "Collisions"),
        ("cumulative_reward", "Cumulative reward"),
        ("simulation_speed_rtf", "Realtime factor"),
    )

    plt = _pyplot()
    figure, axes = plt.subplots(2, 3, figsize=(14, 8), constrained_layout=True)
    for axis, (key, title) in zip(axes.flat[:4], metrics):
        means = []
        errors = []
        for controller in controllers:
            values = [float(row[key]) for row in evaluations if row["controller"] == controller]
            means.append(float(np.mean(values)) if values else np.nan)
            errors.append(float(np.std(values)) if values else 0.0)
        x = np.arange(len(controllers))
        axis.bar(x, means, yerr=errors, capsize=3, color=colors[: len(controllers)])
        axis.set_xticks(x, controllers, rotation=25, ha="right")
        axis.set_title(title)
        axis.grid(axis="y", alpha=0.2)

    learning_axis = axes.flat[4]
    seeds = sorted({int(row["brain_seed"]) - int(row["episode_index"]) for row in training})
    for seed, color in zip(seeds, colors):
        rows = [
            row
            for row in training
            if int(row["brain_seed"]) - int(row["episode_index"]) == seed
        ]
        rows.sort(key=lambda row: int(row["episode_index"]))
        learning_axis.plot(
            [int(row["episode_index"]) + 1 for row in rows],
            [float(row["cumulative_reward"]) for row in rows],
            marker="o",
            color=color,
            label=f"seed {seed}",
        )
    learning_axis.set(xlabel="training episode", ylabel="cumulative reward", title="Plasticity learning curve")
    learning_axis.grid(alpha=0.2)
    if seeds:
        learning_axis.legend()

    resource_axis = axes.flat[5]
    resource_axis.axis("off")
    lines = ["Resource use (evaluation mean)"]
    for controller in controllers:
        rows = [row for row in evaluations if row["controller"] == controller]
        rtf = np.mean([float(row["simulation_speed_rtf"]) for row in rows])
        rss = np.mean([float(row["peak_rss_mb"]) for row in rows])
        cpu = np.mean([float(row["cpu_usage_percent"]) for row in rows])
        lines.append(f"{controller}: {rtf:.1f}× RTF, {rss:.0f} MB, {cpu:.0f}% CPU")
    resource_axis.text(0.02, 0.98, "\n".join(lines), va="top", family="monospace", fontsize=9)
    figure.savefig(output, dpi=160)
    plt.close(figure)
    return output


def replay_trace(
    trace_path: str | Path,
    *,
    viewer: bool = False,
    speed: float = 1.0,
    output_path: str | Path | None = None,
) -> Path | None:
    """Replay a saved trace in MuJoCo or render a static trajectory.

    GUI replay changes only ``qpos`` and is intentionally independent of the
    simulation loop.  On macOS it must be launched with ``mjpython``.
    """

    if speed <= 0:
        raise ValueError("speed must be positive")
    if not viewer:
        return plot_trajectory(trace_path, output_path)
    import mujoco
    import mujoco.viewer

    trace = _load_trace(trace_path)
    positions = np.asarray(trace["position"], dtype=float)
    orientations = np.asarray(trace["orientation"], dtype=float)
    timeline = np.asarray(trace["time"], dtype=float)
    seed = int(np.asarray(trace.get("environment_seed", np.asarray(0))).item())
    model_xml = str(np.asarray(trace.get("model_xml", np.asarray(""))).item())
    environment = None
    if model_xml:
        model = mujoco.MjModel.from_xml_string(model_xml)
        data = mujoco.MjData(model)
    else:
        # Legacy traces predate embedded MJCF. Reconstruct using all metadata
        # available, while new traces always take the exact-MJCF path above.
        from .physics import DroneEnvironment

        layout = str(np.asarray(trace.get("environment_layout", np.asarray("mixed"))).item())
        count = int(np.asarray(trace.get("configured_obstacle_count", np.asarray(24))).item())
        environment = DroneEnvironment(seed=seed, layout=layout, obstacle_count=count)
        model, data = environment.model, environment.data
    try:
        with mujoco.viewer.launch_passive(model, data) as window:
            previous = 0.0
            for index, timestamp in enumerate(timeline):
                if not window.is_running():
                    break
                data.qpos[:3] = positions[index]
                data.qpos[3:7] = orientations[index]
                data.qvel[:] = 0.0
                mujoco.mj_forward(model, data)
                window.sync()
                delay = max(0.0, float(timestamp) - previous) / speed
                time.sleep(delay)
                previous = float(timestamp)
    finally:
        if environment is not None:
            environment.close()
    return None


def run_live(
    brain,
    *,
    brain_seed: int = 11,
    env_seed: int = 11,
    seconds: float = 600.0,
    control_dt: float = 0.05,
    physics_dt: float = 0.005,
    battery: float = 1.0,
    layout: str = "mixed",
    obstacle_count: int = 24,
    flight_profile: str = "agile",
    render_fps: float = 30.0,
    realtime_factor: float = 1.0,
    learn: bool = False,
) -> dict[str, Any]:
    """Show a live, real-time-paced simulation with rendering decoupled.

    MuJoCo owns the main thread while a worker advances physics and the brain.
    A small shared lock prevents the renderer from copying state during a
    transition. Closing the window stops the worker cleanly.
    """

    timing = np.asarray([seconds, control_dt, physics_dt, render_fps, realtime_factor], dtype=float)
    if not np.all(np.isfinite(timing)) or np.any(timing <= 0):
        raise ValueError("live timing arguments must be finite and positive")
    if not np.isfinite(battery) or not 0.0 <= battery <= 1.0:
        raise ValueError("battery must be finite and in [0, 1]")

    import mujoco
    import mujoco.viewer

    from .physics import DroneEnvironment
    from .runner import transition_reward
    from .sensors import DistanceSensorAdapter

    env = DroneEnvironment(
        seed=int(env_seed),
        physics_dt=float(physics_dt),
        battery=float(battery),
        layout=layout,
        obstacle_count=obstacle_count,
        flight_profile=flight_profile,
    )
    adapter = DistanceSensorAdapter()
    brain.reset(int(brain_seed))
    adapter.reset()
    state_lock = threading.Lock()
    stop = threading.Event()
    finished = threading.Event()
    errors: list[BaseException] = []
    status: dict[str, Any] = {
        "simulation_time_s": 0.0,
        "steps": 0,
        "battery": float(env.battery),
        "collisions": 0,
        "action": np.zeros(5),
        "neural": {},
    }

    def simulate() -> None:
        try:
            with state_lock:
                current = env.observe()
            initial_time = float(current.time)
            wall_start = time.perf_counter()
            next_report = 1.0
            visited = {tuple(np.floor(np.asarray(env.position[:2]) + 0.5).astype(int))}
            previous_collisions = int(env.collision_count)
            while not stop.is_set():
                elapsed = float(current.time) - initial_time
                remaining = seconds - elapsed
                if remaining <= max(1e-9, control_dt * 1e-9):
                    break
                target_wall = wall_start + elapsed / realtime_factor
                delay = target_wall - time.perf_counter()
                if delay > 0 and stop.wait(delay):
                    break
                dt = min(control_dt, remaining)
                neural_input = adapter.encode(current, dt)
                action = brain.step(neural_input, dt)
                with state_lock:
                    current = env.step(action, dt)
                    cell = tuple(np.floor(np.asarray(env.position[:2]) + 0.5).astype(int))
                    entered_new_cell = cell not in visited
                    visited.add(cell)
                    new_collisions = max(0, int(env.collision_count) - previous_collisions)
                    previous_collisions = int(env.collision_count)
                    status.update(
                        simulation_time_s=float(current.time) - initial_time,
                        steps=int(status["steps"]) + 1,
                        battery=float(current.battery),
                        collisions=int(env.collision_count),
                        action=action.as_array().copy(),
                        neural=brain.statistics(),
                    )
                if learn:
                    reward = transition_reward(
                        current,
                        dt,
                        entered_new_cell=entered_new_cell,
                        new_collisions=new_collisions,
                    )
                    brain.learn(reward, dt)
                if elapsed >= next_report:
                    action_text = np.array2string(action.as_array(), precision=2, suppress_small=True)
                    print(
                        f"live t={elapsed:6.1f}s battery={current.battery:0.3f} "
                        f"collisions={env.collision_count} action={action_text}",
                        flush=True,
                    )
                    next_report += 1.0
                if env.crashed or env.battery <= 0.0:
                    break
        except BaseException as error:  # propagated on the GUI/main thread
            errors.append(error)
            stop.set()
        finally:
            finished.set()

    worker = threading.Thread(target=simulate, name="cec-live-simulation", daemon=True)
    try:
        with mujoco.viewer.launch_passive(env.model, env.data) as window:
            window.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            window.cam.trackbodyid = mujoco.mj_name2id(
                env.model, mujoco.mjtObj.mjOBJ_BODY, "drone"
            )
            window.cam.distance = 6.0
            window.cam.azimuth = 135.0
            window.cam.elevation = -25.0
            worker.start()
            frame_period = 1.0 / render_fps
            while window.is_running() and not finished.is_set():
                frame_start = time.perf_counter()
                with state_lock:
                    action = np.asarray(status["action"], dtype=float)
                    neural = dict(status["neural"])
                    neural_text = ""
                    if "neural_mean" in neural:
                        neural_text = (
                            f"neural mean {float(neural['neural_mean']):.3f}\n"
                            f"DN mean {float(neural.get('dn_mean', 0.0)):.3f}"
                        )
                    window.set_texts(
                        (
                            mujoco.mjtFontScale.mjFONTSCALE_150,
                            mujoco.mjtGridPos.mjGRID_TOPLEFT,
                            "Cross-Embodiment Connectome\n"
                            f"{layout} / {flight_profile} / {obstacle_count} obstacles\n"
                            f"time {float(status['simulation_time_s']):6.1f} s\n"
                            f"battery {float(status['battery']):.3f}\n"
                            f"collisions {int(status['collisions'])}\n"
                            f"forward {action[0]:+.2f}  lateral {action[1]:+.2f}\n"
                            f"vertical {action[2]:+.2f}  yaw {action[3]:+.2f}",
                            neural_text,
                        )
                    )
                    window.sync()
                stop.wait(max(0.0, frame_period - (time.perf_counter() - frame_start)))
            if window.is_running():
                with state_lock:
                    window.sync()
    finally:
        stop.set()
        if worker.is_alive():
            worker.join(timeout=max(2.0, 2.0 * control_dt / realtime_factor))
        env.close()
    if errors:
        raise errors[0]
    result = {
        "simulation_time_s": float(status["simulation_time_s"]),
        "steps": int(status["steps"]),
        "battery": float(status["battery"]),
        "collision_count": int(status["collisions"]),
        "environment_layout": str(layout),
        "configured_obstacle_count": int(obstacle_count),
        "flight_profile": str(flight_profile),
        "final_action": np.asarray(status["action"], dtype=float).tolist(),
        "neural_statistics": brain.statistics(),
        "closed_by_user": bool(float(status["simulation_time_s"]) < seconds - control_dt),
    }
    return result


__all__ = ["plot_comparison", "plot_trajectory", "replay_trace", "run_live"]
