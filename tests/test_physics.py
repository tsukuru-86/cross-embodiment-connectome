import numpy as np
import pytest

from cec.interfaces import ActionIntent, RAY_NAMES
from cec.physics import DroneAdapter, DroneEnvironment, QuadrotorController


def run(env, action, seconds, control_dt=0.05):
    frame = env.observe()
    for _ in range(round(seconds / control_dt)):
        frame = env.step(action, control_dt)
    return frame


def test_components_are_exposed_and_step_is_exact():
    env = DroneEnvironment(seed=2, obstacles=False)
    assert isinstance(env.adapter, DroneAdapter)
    assert isinstance(env.controller, QuadrotorController)
    start = env.observe().time
    frame = env.step(ActionIntent(), dt=0.053)
    assert frame.time == pytest.approx(start + 0.053, abs=1e-10)
    assert frame.orientation.shape == (4,)
    assert frame.angular_velocity.shape == (3,)
    assert frame.acceleration.shape == (3,)
    assert frame.velocity.shape == (3,)
    assert frame.distances.shape == (len(RAY_NAMES),)
    assert np.all(np.isfinite(np.concatenate((frame.orientation, frame.angular_velocity, frame.acceleration))))
    env.close()


def test_speed_multiplier_scales_body_adapter_without_changing_intent():
    frame = DroneEnvironment(seed=2, obstacles=False).observe()
    action = ActionIntent(forward=0.6, lateral=-0.2, vertical=0.8, yaw=0.5, urgency=0.4)
    slow = DroneAdapter()
    fast = DroneAdapter()
    slow.speed_multiplier = 0.5
    fast.speed_multiplier = 1.5
    slow_command = slow.command(action, frame, 0.05)
    fast_command = fast.command(action, frame, 0.05)
    assert np.linalg.norm(fast_command.desired_velocity_world[:2]) == pytest.approx(
        3.0 * np.linalg.norm(slow_command.desired_velocity_world[:2])
    )
    assert fast_command.desired_yaw_rate == pytest.approx(3.0 * slow_command.desired_yaw_rate)
    # Vertical motion slows below 1x but never exceeds the validated climb envelope.
    assert fast_command.desired_velocity_world[2] == pytest.approx(
        2.0 * slow_command.desired_velocity_world[2]
    )
    assert action == ActionIntent(forward=0.6, lateral=-0.2, vertical=0.8, yaw=0.5, urgency=0.4)


@pytest.mark.parametrize("value", [0.0, 0.249, 1.501, np.nan, np.inf, -np.inf, True, "fast"])
def test_speed_multiplier_rejects_invalid_values(value):
    adapter = DroneAdapter()
    with pytest.raises(ValueError):
        adapter.speed_multiplier = value
    assert adapter.speed_multiplier == 1.0


def test_speed_multiplier_changes_physical_response_ratio():
    distances = {}
    for multiplier in (0.5, 1.5):
        env = DroneEnvironment(seed=3, obstacles=False)
        env.adapter.speed_multiplier = multiplier
        run(env, ActionIntent(forward=0.6), 2.0)
        distances[multiplier] = float(env.position[0])
        assert not env.crashed
    assert distances[1.5] / distances[0.5] == pytest.approx(3.0, rel=0.12)


def test_nonfinite_physics_timestep_is_rejected():
    with pytest.raises(ValueError):
        DroneEnvironment(physics_dt=float("nan"))
    with pytest.raises(ValueError):
        DroneEnvironment(flight_profile="racing")


def test_seeded_obstacle_geometry_is_reproducible_and_clear_of_spawn():
    first = DroneEnvironment(seed=73)
    second = DroneEnvironment(seed=73)
    assert first.obstacles == second.obstacles
    assert first.model_xml == second.model_xml
    assert len(first.obstacles) == 24
    categories = {item.category for item in first.obstacles}
    assert {"pillar_thin", "pillar_thick", "low_box", "tall_box", "partition_wall",
            "overhead_beam", "gate_post", "gate_beam"} <= categories
    assert len([item for item in first.obstacles if item.category == "gate_beam"]) == 3
    assert all(np.linalg.norm(np.asarray(item.position[:2])) > 2.2 for item in first.obstacles)
    assert not first.observe().collision
    changed = first.obstacles
    first.reset()
    assert first.obstacles != changed


@pytest.mark.parametrize("layout", ["mixed", "warehouse", "slalom"])
def test_dense_layout_variants_compile_and_respect_count(layout):
    env = DroneEnvironment(seed=18, layout=layout, obstacle_count=27)
    assert env.layout == layout
    assert env.obstacle_count == 27
    assert len(env.obstacles) == 27
    assert not env.observe().collision


def test_rays_hit_partition_and_overhead_geometry():
    import mujoco

    env = DroneEnvironment(seed=21)
    overhead = next(item for item in env.obstacles if item.category == "overhead_beam")
    beam_bottom = overhead.position[2] - overhead.size[2]
    env.data.qpos[:3] = np.array([overhead.position[0], overhead.position[1], beam_bottom - 0.8])
    env.data.qpos[3:7] = np.array([1.0, 0.0, 0.0, 0.0])
    env.data.qvel[:] = 0.0
    mujoco.mj_forward(env.model, env.data)
    up = env.observe().distances[RAY_NAMES.index("up")]
    assert up == pytest.approx(0.8, abs=0.04)

    wall = next(item for item in env.obstacles if item.category == "partition_wall")
    sx, sy, _ = wall.size
    if sx < sy:
        env.data.qpos[:3] = np.array([wall.position[0] - sx - 0.8, wall.position[1], 1.0])
        env.data.qpos[3:7] = np.array([1.0, 0.0, 0.0, 0.0])
    else:
        env.data.qpos[:3] = np.array([wall.position[0], wall.position[1] - sy - 0.8, 1.0])
        env.data.qpos[3:7] = np.array([np.sqrt(0.5), 0.0, 0.0, np.sqrt(0.5)])
    mujoco.mj_forward(env.model, env.data)
    front = env.observe().distances[RAY_NAMES.index("front")]
    assert front == pytest.approx(0.8, abs=0.04)

    low_box = next(item for item in env.obstacles if item.category == "low_box")
    env.data.qpos[:3] = np.array([
        low_box.position[0] - low_box.size[0] - 0.8,
        low_box.position[1],
        low_box.position[2],
    ])
    env.data.qpos[3:7] = np.array([1.0, 0.0, 0.0, 0.0])
    mujoco.mj_forward(env.model, env.data)
    front = env.observe().distances[RAY_NAMES.index("front")]
    assert front == pytest.approx(0.8, abs=0.04)


def test_rays_ignore_drone_and_see_room_boundaries():
    env = DroneEnvironment(seed=1, obstacles=False)
    distances = env.observe().distances
    assert np.all(distances > 0.5)
    assert distances[RAY_NAMES.index("down")] == pytest.approx(1.2, abs=0.03)
    assert distances[RAY_NAMES.index("up")] == pytest.approx(3.8, abs=0.08)
    assert distances[RAY_NAMES.index("front")] == pytest.approx(8.0)


def test_hover_is_stable_for_sixty_seconds():
    env = DroneEnvironment(seed=4, obstacles=False)
    run(env, ActionIntent(), 60.0)
    assert not env.crashed
    assert env.collision_count == 0
    assert np.linalg.norm(env.position[:2]) < 0.20
    assert env.position[2] == pytest.approx(1.2, abs=0.12)
    assert np.linalg.norm(env.velocity) < 0.15


def test_agile_profile_hover_and_command_repertoire_are_stable():
    hover = DroneEnvironment(seed=41, obstacles=False, flight_profile="agile")
    run(hover, ActionIntent(), 60.0)
    assert not hover.crashed
    assert hover.collision_count == 0
    assert hover.position[2] == pytest.approx(1.2, abs=0.12)

    forward = DroneEnvironment(seed=41, obstacles=False, flight_profile="agile")
    peak_speed = 0.0
    for _ in range(60):
        forward.step(ActionIntent(forward=0.7), 0.05)
        peak_speed = max(peak_speed, float(np.linalg.norm(forward.velocity)))
        assert np.all(np.isfinite(forward.data.ctrl))
        assert np.all((forward.data.ctrl >= 0.0) & (forward.data.ctrl <= 8.0))
    assert 4.0 < forward.position[0] < 8.0
    assert peak_speed > 1.6
    assert not forward.crashed

    yaw_env = DroneEnvironment(seed=41, obstacles=False, flight_profile="agile")
    frame = run(yaw_env, ActionIntent(yaw=0.7), 2.0)
    w, x, y, z = frame.orientation
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    assert abs(yaw) > 1.8
    assert yaw_env.position[2] == pytest.approx(1.2, abs=0.15)
    assert not yaw_env.crashed


def test_agile_profile_brakes_after_command_transition_without_speed_overshoot():
    env = DroneEnvironment(seed=42, obstacles=False, flight_profile="agile")
    run(env, ActionIntent(forward=0.8), 1.5)
    release_speed = float(np.linalg.norm(env.velocity))
    post_release_peak = 0.0
    for _ in range(60):
        env.step(ActionIntent(), 0.05)
        post_release_peak = max(post_release_peak, float(np.linalg.norm(env.velocity)))
    assert post_release_peak <= release_speed + 1e-6
    assert np.linalg.norm(env.velocity) < 0.01
    assert env.position[0] < 5.0
    assert not env.crashed
    assert env.collision_count == 0


def test_agile_profile_at_maximum_speed_multiplier_remains_stable_and_brakes():
    env = DroneEnvironment(seed=43, obstacles=False, flight_profile="agile")
    env.adapter.speed_multiplier = 1.5
    run(env, ActionIntent(), 60.0)
    assert env.position[2] == pytest.approx(1.2, abs=0.12)
    assert not env.crashed

    peak_motor = 0.0
    for _ in range(40):
        env.step(ActionIntent(forward=1.0, yaw=0.25), 0.05)
        peak_motor = max(peak_motor, float(np.max(env.data.ctrl)))
        assert np.all(np.isfinite(env.data.ctrl))
    release_speed = float(np.linalg.norm(env.velocity))
    post_release_peak = 0.0
    for _ in range(80):
        env.step(ActionIntent(), 0.05)
        post_release_peak = max(post_release_peak, float(np.linalg.norm(env.velocity)))
    assert peak_motor <= 8.0
    assert post_release_peak <= release_speed + 1e-6
    assert np.linalg.norm(env.velocity) < 0.01
    assert env.position[2] == pytest.approx(1.2, abs=0.12)
    assert not env.crashed
    assert env.collision_count == 0


@pytest.mark.parametrize(
    ("action", "axis", "sign"),
    [
        (ActionIntent(forward=1.0), 0, 1),
        (ActionIntent(forward=-1.0), 0, -1),
        (ActionIntent(lateral=1.0), 1, 1),
        (ActionIntent(lateral=-1.0), 1, -1),
        (ActionIntent(vertical=1.0), 2, 1),
        (ActionIntent(vertical=-1.0), 2, -1),
    ],
)
def test_translation_commands(action, axis, sign):
    env = DroneEnvironment(seed=5, obstacles=False)
    initial = env.position.copy()
    run(env, action, 1.5)
    displacement = env.position[axis] - initial[axis]
    assert sign * displacement > (0.18 if axis == 2 else 0.35)
    assert not env.crashed


def test_yaw_command_rotates_without_losing_hover():
    env = DroneEnvironment(seed=6, obstacles=False)
    frame = run(env, ActionIntent(yaw=0.65), 2.0)
    w, x, y, z = frame.orientation
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    assert abs(yaw) > 0.7
    assert env.position[2] == pytest.approx(1.2, abs=0.15)
    assert np.linalg.norm(env.position[:2]) < 0.2


def test_energy_depletion_gates_motors():
    env = DroneEnvironment(seed=8, obstacles=False, battery=0.00001)
    env.step(ActionIntent(), 0.05)
    assert env.battery == 0.0
    env.step(ActionIntent(), 0.05)
    assert np.all(env.data.ctrl == 0.0)
    assert env.battery_consumption == pytest.approx(0.00001)


def test_charging_requires_physical_landed_state_at_dock():
    env = DroneEnvironment(seed=9, obstacles=False, battery=0.2)
    # Inside the beacon/pad footprint but separated from the pad: no charge.
    env.data.qpos[:3] = np.array([env.dock_position[0], env.dock_position[1], 0.13])
    env.data.qvel[:] = 0.0
    import mujoco

    mujoco.mj_forward(env.model, env.data)
    env.step(ActionIntent(), 0.005)
    assert not env.charging

    env.data.qpos[:3] = np.array([env.dock_position[0], env.dock_position[1], 0.108])
    env.data.qvel[:] = 0.0
    env.adapter.reset(env.data.qpos[2])
    env.controller.reset(np.eye(3))
    mujoco.mj_forward(env.model, env.data)
    before = env.battery
    run(env, ActionIntent(vertical=-1.0), 0.20, control_dt=0.05)
    assert env.charging
    assert env.charging_success == 1
    assert env.battery > before
    assert env.collision_count == 0


def test_floor_and_obstacle_contacts_are_real_collision_events():
    floor_env = DroneEnvironment(seed=10, obstacles=False)
    run(floor_env, ActionIntent(vertical=-1.0), 3.0)
    assert floor_env.collision_count >= 1
    assert floor_env.crashed

    obstacle_env = DroneEnvironment(seed=11, obstacles=True)
    obstacle = obstacle_env.obstacles[0]
    # Intersect the hull with the obstacle surface; placing one convex geom
    # wholly inside another is not a supported MuJoCo contact configuration.
    contact_position = np.asarray(obstacle.position).copy()
    contact_position[0] += obstacle.size[0]
    obstacle_env.data.qpos[:3] = contact_position
    obstacle_env.data.qvel[:] = 0.0
    import mujoco

    mujoco.mj_forward(obstacle_env.model, obstacle_env.data)
    frame = obstacle_env.observe()
    assert frame.collision
    assert obstacle_env.collision_count == 1


def test_collision_episode_requires_sustained_separation_before_recount():
    env = DroneEnvironment(seed=12, obstacles=True)
    obstacle = env.obstacles[0]
    contact_position = np.asarray(obstacle.position).copy()
    contact_position[0] += obstacle.size[0]
    import mujoco

    def place(position):
        env.data.qpos[:3] = position
        env.data.qvel[:] = 0.0
        mujoco.mj_forward(env.model, env.data)
        return env.observe()

    assert place(contact_position).collision
    assert env.collision_count == 1

    # Brief separation followed by renewed/chattering contact is one episode.
    place(np.array([0.0, 0.0, 1.2]))
    run(env, ActionIntent(), 0.20)
    assert place(contact_position).collision
    assert env.collision_count == 1

    # A sustained contact-free interval arms the next genuine impact.
    place(np.array([0.0, 0.0, 1.2]))
    run(env, ActionIntent(), 0.30)
    assert place(contact_position).collision
    assert env.collision_count == 2
