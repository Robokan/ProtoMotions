# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0

"""The fork's velocity-command steering (``protomotions/envs/steering``).

SteeringCommandControl (random walk, ramp, spawn seeding, buttons, gamepad,
markers), its observation/reward kernels and command shaping, and the
MaskedMimic velocity-command harness built on it -- all over the
``TaskInputs`` fakes, no simulator.
"""

import math
from types import SimpleNamespace

import pytest
import torch

from protomotions.envs.context import published_vocabulary_errors
from protomotions.envs.context_views import EnvContext
from protomotions.envs.control.masked_mimic_control import (
    MaskedMimicVelocityCommandConfig,
)
from protomotions.envs.steering.command import (
    SteeringCommandControl,
    SteeringCommandControlConfig,
    _sample_beta44,
    compute_steering_command_obs,
    compute_steering_command_reward,
    shape_command_to_achievable,
    steering_command_for,
    steering_command_obs_factory,
    steering_command_reward_factory,
)
from protomotions.envs.steering.masked_mimic_command import (
    MaskedMimicSteeringControl,
    MaskedMimicSteeringControlConfig,
)
from protomotions.tests.support.fake_reference import fake_reference
from protomotions.tests.support.task_inputs import (
    make_robot,
    make_robot_state,
    make_task_inputs,
)


def _yaw_quat(yaw):
    """xyzw quaternion for a rotation about world +z."""
    half = yaw * 0.5
    quat = torch.zeros(yaw.shape[0], 4)
    quat[:, 2] = torch.sin(half)
    quat[:, 3] = torch.cos(half)
    return quat


def _state(num_envs, pos=None, yaw=None, vel=None, ang_vel=None, bodies=1):
    pos = torch.zeros(num_envs, 3) if pos is None else torch.as_tensor(pos).float()
    yaw = torch.zeros(num_envs) if yaw is None else torch.as_tensor(yaw).float()
    rot = _yaw_quat(yaw)[:, None].repeat(1, bodies, 1)
    v = torch.zeros(num_envs, 3) if vel is None else torch.as_tensor(vel).float()
    w = torch.zeros(num_envs, 3) if ang_vel is None else torch.as_tensor(ang_vel).float()
    return make_robot_state(
        pos[:, None].repeat(1, bodies, 1),
        rotations=rot,
        velocities=v[:, None].repeat(1, bodies, 1),
        ang_velocities=w[:, None].repeat(1, bodies, 1),
    )


def _command_control(num_envs=2, seed=0, **kwargs):
    generator = torch.Generator().manual_seed(seed)
    inputs = make_task_inputs(num_envs, generator=generator, **kwargs.pop("inputs", {}))
    return SteeringCommandControl(SteeringCommandControlConfig(**kwargs), inputs)


# ---------------------------------------------------------------------------
# SteeringCommandControl
# ---------------------------------------------------------------------------


def test_publishes_exactly_the_declared_steering_cmd_names():
    control = _command_control(num_envs=3, num_buttons=2)
    assert control.namespaces == ("steering_cmd",)
    published = control.publish(None)
    assert published_vocabulary_errors(published) == []
    assert published["steering_cmd.buttons"].shape == (3, 2)
    sliced = control.publish(torch.tensor([2]))
    assert sliced["steering_cmd.fwd_cmd"].shape == (1,)


def test_reset_seeds_target_from_spawn_velocity_in_heading_frame():
    """RSI drops the robot mid-gait: the command starts at what it is doing."""
    control = _command_control(num_envs=2, forward_vel_max=4.0, side_vel_max=1.0)
    yaw = torch.tensor([0.0, math.pi / 2])
    # env 1 faces +y and moves +y at 2 m/s: forward 2 in its heading frame.
    state = _state(
        2,
        yaw=yaw,
        vel=[[1.5, 0.5, 0.0], [0.0, 2.0, 0.0]],
        ang_vel=[[0, 0, 0.3], [0, 0, -0.4]],
    )
    control.reset_rows(torch.arange(2), state)
    target = control._target
    torch.testing.assert_close(target[0], torch.tensor([1.5, 0.3, 0.5]))
    torch.testing.assert_close(target[1], torch.tensor([2.0, -0.4, 0.0]), atol=1e-5, rtol=0)
    # The desired command is the same seed, clipped into the box.
    torch.testing.assert_close(control._desired, target)
    assert bool((control._change_steps >= 125).all())


def test_out_of_range_spawn_clips_only_the_desired_command():
    control = _command_control(num_envs=1, forward_vel_max=2.0)
    control.reset_rows(torch.arange(1), _state(1, vel=[[3.0, 0.0, 0.0]]))
    assert control._target[0, 0].item() == pytest.approx(3.0)
    assert control._desired[0, 0].item() == pytest.approx(2.0)


def test_advance_ramps_as_a_first_order_lag():
    control = _command_control(num_envs=1)
    control.reset_rows(torch.arange(1), _state(1))
    control._desired[:] = torch.tensor([[2.0, 1.0, -0.5]])
    control._rates[:] = 0.5
    control._target[:] = 0.0
    control.advance(_state(1))
    torch.testing.assert_close(
        control._target, torch.tensor([[2.0, 1.0, -0.5]]) * 0.5 * 0.1
    )


def test_resample_happens_when_due_and_not_for_external_commands():
    control = _command_control(num_envs=2)
    control.reset_rows(torch.arange(2), _state(2))
    control.inputs.clock.progress_buf[:] = 1000
    before = control._change_steps.clone()
    control.advance(_state(2))
    assert bool((control._change_steps > before).all())

    external = _command_control(num_envs=2, command_source="external")
    external.reset_rows(torch.arange(2), _state(2))
    external.set_command(torch.tensor([[9.0, 0.5, 0.0], [1.0, -9.0, 0.2]]))
    external.inputs.clock.progress_buf[:] = 1000
    steps = external._change_steps.clone()
    external.advance(_state(2))
    assert torch.equal(external._change_steps, steps)
    # set_command clamps into the box.
    torch.testing.assert_close(
        external._desired, torch.tensor([[4.0, 0.5, 0.0], [1.0, -2.0, 0.2]])
    )


def test_draws_are_reproducible_on_the_control_generator():
    a = _command_control(num_envs=4, seed=3)
    b = _command_control(num_envs=4, seed=3)
    for control in (a, b):
        control.reset_rows(torch.arange(4), _state(4))
        control.resample(torch.arange(4), _state(4))
    assert torch.equal(a._desired, b._desired)
    assert torch.equal(a._rates, b._rates)
    assert torch.equal(a._change_steps, b._change_steps)


def test_turn_is_drawn_absolutely_from_a_centred_beta():
    samples = _sample_beta44(200000, torch.device("cpu"), torch.Generator().manual_seed(0))
    # Beta(4, 4): mean 1/2, variance ab/((a+b)^2 (a+b+1)) = 16/576.
    assert samples.mean().item() == pytest.approx(0.5, abs=3e-3)
    assert samples.var().item() == pytest.approx(16 / 576, abs=1e-3)


def test_reset_clears_held_buttons_only_for_the_reset_rows():
    control = _command_control(num_envs=2, num_buttons=2)
    control.set_buttons(torch.ones(2, 2))
    control.reset_rows(torch.tensor([1]), _state(1))
    assert torch.equal(control.button_state, torch.tensor([[1.0, 1.0], [0.0, 0.0]]))


class _Pad:
    def __init__(self, channels, buttons, active=True):
        self._state = (channels, buttons, active)

    def state(self):
        return self._state


def test_gamepad_drives_only_the_viewer_selected_env():
    control = _command_control(num_envs=3, num_buttons=2, command_source="gamepad")
    control.reset_rows(torch.arange(3), _state(3))
    control.inputs.ui.active_env_id = 2
    control._gamepad = _Pad([1.0, -0.5, 2.0], [0.0, 1.0, 1.0])
    before = control._target.clone()
    control._rates.zero_()  # isolate the pad from the ramp
    control.advance(_state(3))
    torch.testing.assert_close(control._target[2], torch.tensor([4.0, -1.0, 1.0]))
    assert torch.equal(control._target[:2], before[:2])
    assert torch.equal(control.button_state[2], torch.tensor([0.0, 1.0]))

    # An idle pad releases the robot to the random generator.
    control._gamepad = _Pad([0.0, 0.0, 0.0], [0.0, 0.0], active=False)
    held = control._target.clone()
    control.advance(_state(3))
    assert torch.equal(control._target, held)


def test_shaped_command_is_what_is_published():
    control = _command_control(num_envs=1, shape_commands=True, forward_vel_max=4.0)
    control._target[:] = torch.tensor([[4.0, 2.0, 1.0]])
    published = control.publish(None)
    expected_fwd = (0.6 * 9.81 * 4.0 / 2.0) ** 0.5
    assert published["steering_cmd.fwd_cmd"].item() == pytest.approx(expected_fwd, rel=1e-4)
    assert published["steering_cmd.turn_cmd"].item() == pytest.approx(2.0)
    assert published["steering_cmd.side_cmd"].item() < 1.0


def test_markers_are_empty_headless_and_hide_while_a_button_is_held():
    headless = _command_control(num_envs=2)
    assert headless.create_visualization_markers(True) == {}
    assert headless.get_markers_state(_state(2)) == {}

    shown = _command_control(num_envs=2, num_buttons=1, inputs={"headless": False})
    assert set(shown.create_visualization_markers(False)) == {
        "steering_dir",
        "steering_turn",
    }
    shown._target[:] = torch.tensor([[2.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    shown.set_buttons(torch.tensor([[0.0], [1.0]]))
    markers = shown.get_markers_state(_state(2, pos=[[1.0, 1.0, 0.5], [0.0, 0.0, 0.5]]))
    direction = markers["steering_dir"].translation
    assert direction.shape == (2, 1, 3)
    torch.testing.assert_close(direction[0, 0], torch.tensor([2.0, 1.0, 0.02]))
    assert direction[1, 0, 2].item() == -1.0
    assert markers["steering_turn"].translation[1, 0, 2].item() == -1.0


def test_state_is_snapshotted_and_restored():
    control = _command_control(num_envs=2)
    control.reset_rows(torch.arange(2), _state(2, vel=[[1.0, 0, 0], [0.5, 0, 0]]))
    snapshot = control.save_state()
    control._target.add_(5.0)
    control.load_state(snapshot)
    torch.testing.assert_close(control._target[:, 0], torch.tensor([1.0, 0.5]))


def test_sibling_lookup_is_per_env():
    first = _command_control(num_envs=2)
    second = _command_control(num_envs=2)
    assert steering_command_for(first.inputs) is first
    assert steering_command_for(second.inputs) is second
    with pytest.raises(RuntimeError, match="exactly one"):
        steering_command_for(make_task_inputs(2))


# ---------------------------------------------------------------------------
# Kernels and factories
# ---------------------------------------------------------------------------


def test_factories_bind_the_steering_cmd_namespace():
    obs = steering_command_obs_factory()
    assert obs.dynamic_vars["fwd_cmd"] is EnvContext.steering_cmd.fwd_cmd
    assert obs.dynamic_vars["buttons"] is EnvContext.steering_cmd.buttons
    assert obs.dynamic_vars["root_ang_vel"] is EnvContext.current.root_ang_vel
    rew = steering_command_reward_factory(-1.0, 3.0, 1.5, 0.5, weight=0.7, pre_shaped=True)
    assert rew.meta.weight == 0.7
    assert rew.static_params["forward_vel_max"] == 3.0
    assert rew.static_params["pre_shaped"] is True
    assert "weight" not in rew.static_params


def test_obs_layout_is_twelve_plus_one_per_button():
    n = 3
    obs = compute_steering_command_obs(
        _yaw_quat(torch.zeros(n)),
        torch.zeros(n, 3),
        torch.zeros(n, 3),
        torch.ones(n),
        torch.full((n,), 2.0),
        torch.full((n,), 3.0),
        torch.zeros(n, 2),
    )
    assert obs.shape == (n, 14)
    torch.testing.assert_close(obs[0, :3], torch.tensor([1.0, 2.0, 3.0]))
    torch.testing.assert_close(obs[0, 3:6], torch.tensor([0.0, 0.0, -1.0]))


def _shape(fwd, turn, side, fwd_max=2.5, side_max=0.3, mu=0.6):
    return shape_command_to_achievable(
        torch.tensor([fwd]),
        torch.tensor([turn]),
        torch.tensor([side]),
        forward_vel_max=fwd_max,
        side_vel_max=side_max,
        friction_mu=mu,
    )


def test_command_shaping_collapses_strafe_as_forward_speed_rises():
    """Sprint-and-strafe is 19 s of the whole go2 corpus. Full lateral stick
    at full forward stick has to mean "as much as is possible here"."""
    _, standing = _shape(0.0, 0.0, 0.3)
    _, half = _shape(1.25, 0.0, 0.3)
    _, sprint = _shape(2.5, 0.0, 0.3)
    assert standing.item() == pytest.approx(0.3)
    assert sprint.item() < 0.05
    assert standing.item() > half.item() > sprint.item()


def test_command_shaping_leaves_an_achievable_command_untouched():
    fwd, side = _shape(0.2, 0.0, 0.1)
    assert fwd.item() == pytest.approx(0.2)
    assert side.item() == pytest.approx(0.1)


def test_command_shaping_caps_forward_speed_in_a_hard_turn():
    fwd, _ = _shape(4.0, 2.0, 0.0, fwd_max=4.0)
    assert fwd.item() == pytest.approx((0.6 * 9.81 * 4.0 / 2.0) ** 0.5, rel=1e-3)


def test_command_shaping_is_not_idempotent_when_the_friction_cap_bites():
    """Why the reward takes pre_shaped: re-applying the cap shrinks it again."""
    once, _ = _shape(4.0, 2.0, 0.0, fwd_max=4.0)
    twice, _ = _shape(once.item(), 2.0, 0.0, fwd_max=4.0)
    assert twice.item() < once.item() - 1e-3


def test_steering_reward_pre_shaped_scores_the_command_it_was_given():
    rew = compute_steering_command_reward(
        _yaw_quat(torch.tensor([0.0])),
        torch.tensor([[2.0, 0.05, 0.0]]),
        torch.tensor([[0.0, 0.0, 1.0]]),
        torch.tensor([2.0]),
        torch.tensor([1.0]),
        torch.tensor([0.05]),
        forward_vel_min=-1.0,
        forward_vel_max=2.5,
        turn_vel_max=1.5,
        side_vel_max=0.3,
        pre_shaped=True,
    )
    assert rew.item() == pytest.approx(1.0, abs=1e-5)


# ---------------------------------------------------------------------------
# MaskedMimic steering (velocity-command conditioning)
# ---------------------------------------------------------------------------

_BODIES = ("base_link", "FL_thigh", "FL_foot")


def _motion_lib(num_clips=4, length=5.0):
    def state(ids, times):
        n = len(ids)
        pos = torch.zeros(n, len(_BODIES), 3)
        # Height rises with speed: z = 0.34 + 0.015 * vx, vx = ids.
        speed = ids.float()
        pos[:, :, 2] = (0.34 + 0.015 * speed)[:, None]
        vel = torch.zeros(n, len(_BODIES), 3)
        vel[:, :, 0] = speed[:, None]
        return make_robot_state(pos, velocities=vel, dof_pos=torch.zeros(n, 2))

    return SimpleNamespace(
        get_motion_length=lambda ids: torch.full_like(ids, length, dtype=torch.float),
        get_motion_state=state,
        num_motions=lambda: num_clips,
    )


def _mm_inputs(num_envs, motion_times=None, **kwargs):
    motion = SimpleNamespace(
        num_envs=num_envs,
        device=torch.device("cpu"),
        motion_manager=SimpleNamespace(
            motion_ids=torch.zeros(num_envs, dtype=torch.long),
            motion_times=(
                torch.zeros(num_envs) if motion_times is None else motion_times
            ),
            get_done_tracks=lambda env_ids=None: torch.zeros(
                num_envs if env_ids is None else len(env_ids), dtype=torch.bool
            ),
            assign=lambda env_ids, motion_ids=None, motion_times=None: (
                motion.motion_manager.motion_times.__setitem__(env_ids, motion_times)
            ),
        ),
        motion_lib=_motion_lib(),
    )
    robot = make_robot(
        _BODIES,
        hinge_axes_map={i: torch.tensor([[0.0, 0.0, 1.0]]) for i in (1, 2)},
        default_root_height=0.2868,
    )
    return make_task_inputs(
        num_envs,
        robot=robot,
        reference=fake_reference(motion),
        generator=torch.Generator().manual_seed(0),
        **kwargs,
    )


def _mm_control(num_envs=2, horizon=1.0, steps=5, inputs=None, **kwargs):
    inputs = inputs or _mm_inputs(num_envs)
    command = SteeringCommandControl(SteeringCommandControlConfig(), inputs)
    config = MaskedMimicSteeringControlConfig(
        num_masked_future_steps=steps, horizon_sec=horizon, **kwargs
    )
    control = MaskedMimicSteeringControl(config, inputs)
    return control, command


def _integrate_command(x0, y0, h0, fwd, turn, side, horizon, sub_steps=20000):
    """Forward Euler reference for the closed-form roll-out."""
    dt = horizon / sub_steps
    x, y, h = x0, y0, h0
    for _ in range(sub_steps):
        x += (fwd * math.cos(h) - side * math.sin(h)) * dt
        y += (fwd * math.sin(h) + side * math.cos(h)) * dt
        h += turn * dt
    return x, y, h


@pytest.mark.parametrize(
    "fwd,turn,side",
    [
        (1.5, 0.8, 0.0),  # forward arc
        (1.0, 0.0, 0.0),  # straight (the omega -> 0 branch)
        (-0.7, -1.2, 0.4),  # backward, right turn, strafing
        (0.0, 2.0, 0.9),  # spin in place while strafing
    ],
)
def test_masked_mimic_steering_rollout_matches_integrated_command(fwd, turn, side):
    control, command = _mm_control(num_envs=1, horizon=1.0)
    command._target[:] = torch.tensor([[fwd, turn, side]])
    root_pos = torch.tensor([[3.0, -2.0, 0.3]])
    root_rot = _yaw_quat(torch.tensor([0.7]))
    target_xy, target_heading = control._rollout(root_pos, root_rot, control._lead_times())
    assert target_xy.shape == (1, 5, 2)
    x, y, h = _integrate_command(3.0, -2.0, 0.7, fwd, turn, side, 1.0)
    assert target_xy[0, -1, 0].item() == pytest.approx(x, abs=1e-3)
    assert target_xy[0, -1, 1].item() == pytest.approx(y, abs=1e-3)
    assert target_heading[0, -1].item() == pytest.approx(h, abs=1e-4)


def test_masked_mimic_steering_rollout_is_anchored_on_the_live_root():
    control, command = _mm_control(num_envs=1)
    command._target[:] = torch.tensor([[1.0, 0.5, 0.0]])
    root_rot = _yaw_quat(torch.tensor([0.3]))
    here, _ = control._rollout(torch.tensor([[0.0, 0.0, 0.3]]), root_rot, control._lead_times())
    there, _ = control._rollout(
        torch.tensor([[10.0, -4.0, 0.3]]), root_rot, control._lead_times()
    )
    assert torch.allclose(there, here + torch.tensor([10.0, -4.0]), atol=1e-5)


def test_masked_mimic_steering_conditions_only_the_base_link():
    control, _ = _mm_control(num_envs=2, steps=5)
    assert bool(control.masked_mimic_target_poses_masks.all())
    masks = control.masked_mimic_target_bodies_masks.view(2, 5, 3, 2)
    assert bool(masks[:, :, 0, :].all())
    assert not bool(masks[:, :, 1:, :].any())


def test_masked_mimic_steering_can_leave_yaw_unconditioned():
    control, _ = _mm_control(num_envs=2, steps=5, condition_rotation=False)
    masks = control.masked_mimic_target_bodies_masks.view(2, 5, 3, 2)
    assert bool(masks[:, :, 0, 0].all())
    assert not bool(masks[:, :, 0, 1].any())


def test_masked_mimic_steering_never_ends_the_episode():
    assert MaskedMimicSteeringControl.terminations(
        MaskedMimicSteeringControlConfig(), None
    ) == {}


def test_masked_mimic_steering_lead_times_span_the_horizon():
    control, _ = _mm_control(num_envs=1, horizon=1.0, steps=5)
    assert torch.allclose(
        control._offsets, torch.tensor([0.2, 0.4, 0.6, 0.8, 1.0]), atol=1e-6
    )


def _fitted(control, a=0.34, b=0.015, lo=0.27, hi=0.372):
    control._height_a, control._height_b = a, b
    control._height_lo, control._height_hi = lo, hi
    return control


def test_masked_mimic_steering_current_height_carries_no_instruction():
    control, _ = _mm_control(num_envs=2)
    _fitted(control)
    current = torch.tensor([[0.31], [0.355]])
    out = control._target_heights(torch.tensor([[2.0], [0.0]]), current)
    assert torch.allclose(out, current)


def test_masked_mimic_steering_current_height_still_lifts_a_sunken_robot():
    control, _ = _mm_control(num_envs=2)
    _fitted(control, lo=0.27, hi=0.372)
    out = control._target_heights(torch.zeros(2, 1), torch.tensor([[0.05], [0.9]]))
    assert torch.allclose(out, torch.tensor([[0.27], [0.372]]))


def test_masked_mimic_steering_corpus_height_rises_with_commanded_speed():
    control, _ = _mm_control(num_envs=2, height_mode="corpus")
    _fitted(control, a=0.34, b=0.015)
    out = control._target_heights(
        torch.tensor([[0.0], [2.0]]), torch.tensor([[0.31], [0.31]])
    )
    assert out[0].item() == pytest.approx(0.34, abs=1e-6)
    assert out[1].item() == pytest.approx(0.37, abs=1e-6)


def test_masked_mimic_steering_fits_height_from_the_corpus():
    control, _ = _mm_control(num_envs=1, height_mode="corpus", height_fit_samples=512)
    assert control._height_a == pytest.approx(0.34, abs=1e-4)
    assert control._height_b == pytest.approx(0.015, abs=1e-4)
    assert control._corpus_max_speed == pytest.approx(3.0, abs=1e-4)


def test_masked_mimic_steering_publishes_the_command_as_the_prompt():
    control, command = _mm_control(num_envs=2)
    state = _state(2, pos=[[1.0, 2.0, 0.36], [-1.0, 0.0, 0.36]], bodies=3)
    command.reset_rows(torch.arange(2), state)
    control.reset_rows(torch.arange(2), state)
    command._target[:] = torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, 0.5]])
    control.advance(state)

    published = control.publish(None)
    assert published_vocabulary_errors(published) == []
    ref_pos = published["masked_mimic.ref_pos"]
    assert ref_pos.shape == (2, 5, 3, 3)
    # 1 m/s forward from (1, 2): 1 m ahead at the 1 s slot, at current height.
    torch.testing.assert_close(ref_pos[0, -1, 0], torch.tensor([2.0, 2.0, 0.36]))
    torch.testing.assert_close(ref_pos[1, -1, 0], torch.tensor([-1.0, 0.5, 0.36]))
    torch.testing.assert_close(
        published["masked_mimic.time_offsets"][0],
        torch.tensor([0.2, 0.4, 0.6, 0.8, 1.0]),
    )
    sliced = control.publish(torch.tensor([1]))
    torch.testing.assert_close(sliced["masked_mimic.ref_pos"], ref_pos[[1]])

    # The motion clock is wrapped into the clip so the mimic lookups stay valid.
    reference = control.inputs.reference
    reference._motion.motion_manager.motion_times[:] = torch.tensor([6.0, 1.0])
    control.advance(state)
    torch.testing.assert_close(reference.times, torch.tensor([1.0, 1.0]))


def test_masked_mimic_steering_feeds_the_velocity_modality_when_trained_with_it():
    control, command = _mm_control(
        num_envs=1,
        velocity_command=MaskedMimicVelocityCommandConfig(horizon_seconds=0.5),
    )
    state = _state(1, yaw=[math.pi / 2], bodies=3)
    command.reset_rows(torch.arange(1), state)
    control.reset_rows(torch.arange(1), state)
    command._target[:] = torch.tensor([[2.0, 0.0, 0.0]])
    published = control.publish(None)
    # Facing +y at 2 m/s forward: world velocity (0, 2), visible.
    torch.testing.assert_close(
        published["masked_mimic.average_velocity"],
        torch.tensor([[0.0, 2.0]]),
        atol=1e-5,
        rtol=0,
    )
    assert bool(published["masked_mimic.velocity_command_mask"].all())


def test_masked_mimic_steering_markers_trace_the_commanded_arc():
    control, command = _mm_control(num_envs=2, inputs=_mm_inputs(2, headless=False))
    state = _state(2, bodies=3)
    assert control.get_markers_state(state) == {}  # nothing before a reset
    command.reset_rows(torch.arange(2), state)
    control.reset_rows(torch.arange(2), state)
    markers = control.get_markers_state(state)
    assert markers["mm_steering_targets"].translation.shape == (2, 5, 3)
