# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0

"""The go2 ball chase (``envs/control/ball_chase.py`` and its siblings) over
the ``TaskInputs`` fakes, no simulator.

The goal-control tests are the fork's ball-chase tests, carried over from
the old env-stub harness: the rule ("be at the ball, facing it, by then"),
the single counting-down deadline and the turn budget. The rest pin the
new-contract plumbing: the chase world's roles, the ball source's registry
state and throws, the published conditioning, the recorder's one-step label
lag and the VLA driver's override.
"""

import math
from types import SimpleNamespace

import pytest
import torch

from protomotions.envs.control.ball_chase import (
    BallChaseCommandSource,
    MaskedMimicGoalControl,
    MaskedMimicGoalControlConfig,
    ball_chase_target_config,
)
from protomotions.envs.control.chase_world import ChaseWorld
from protomotions.envs.control.env_separation import (
    EnvSeparationProbe,
    EnvSeparationProbeConfig,
)
from protomotions.envs.control.lerobot_recorder import (
    masked_target_names,
    masked_targets,
)
from protomotions.envs.control.speed_probe import RootSpeedProbe, RootSpeedProbeConfig
from protomotions.envs.control.target_control import TargetControl
from protomotions.envs.control.vla_driver import VlaGoalControl, VlaGoalControlConfig
from protomotions.tests.support.fake_reference import fake_reference
from protomotions.tests.support.task_inputs import (
    make_robot,
    make_robot_state,
    make_task_inputs,
)

_BODIES = ("base_link", "FL_thigh", "FL_foot")


def _yaw_quat(yaw):
    """xyzw quaternion for a rotation about world +z."""
    half = yaw * 0.5
    quat = torch.zeros(yaw.shape[0], 4)
    quat[:, 2] = torch.sin(half)
    quat[:, 3] = torch.cos(half)
    return quat


def _state(num_envs, pos=None, yaw=None, bodies=len(_BODIES)):
    pos = torch.zeros(num_envs, 3) if pos is None else torch.as_tensor(pos).float()
    yaw = torch.zeros(num_envs) if yaw is None else torch.as_tensor(yaw).float()
    rot = _yaw_quat(yaw)[:, None].repeat(1, bodies, 1)
    return make_robot_state(
        pos[:, None].repeat(1, bodies, 1), rotations=rot, dof_pos=torch.zeros(num_envs, 2)
    )


def _motion_lib(num_clips=4, length=5.0):
    def state(ids, times):
        n = len(ids)
        pos = torch.zeros(n, len(_BODIES), 3)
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


def _inputs(num_envs, **kwargs):
    motion = SimpleNamespace(
        num_envs=num_envs,
        device=torch.device("cpu"),
        motion_manager=SimpleNamespace(
            motion_ids=torch.zeros(num_envs, dtype=torch.long),
            motion_times=torch.zeros(num_envs),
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


def _goal_control(num_envs=1, steps=5, horizon=1.0, inputs=None, cls=None, **kwargs):
    # Explicit top speed and yaw rate: otherwise they are measured from the
    # corpus, which the fake motion library only pretends to be.
    kwargs.setdefault("max_speed", 1.5)
    kwargs.setdefault("max_yaw_rate", 3.5)
    inputs = inputs or _inputs(num_envs)
    config_cls = VlaGoalControlConfig if cls is VlaGoalControl else MaskedMimicGoalControlConfig
    cfg = config_cls(num_masked_future_steps=steps, horizon_sec=horizon, **kwargs)
    control = (cls or MaskedMimicGoalControl)(cfg, inputs)
    # A bare ball: the goal control reads ball velocity and plan id THROUGH
    # its command source (getattr, so absent means a static ball on one
    # plan), which is what a stationary stub ball should look like.
    ball = SimpleNamespace(
        tar_pos=torch.zeros(num_envs, 3),
        command_source=SimpleNamespace(plan_id=torch.zeros(num_envs, dtype=torch.long)),
        config=SimpleNamespace(marker_z_offset=0.12),
    )
    ChaseWorld.of(inputs).register("ball", ball)
    return control, ball


def _lead(control):
    return control._lead_times()


# ---------------------------------------------------------------------------
# The rule: be at the ball, facing it, by the deadline
# ---------------------------------------------------------------------------


def test_ball_chase_target_is_the_ball_at_every_lead_time():
    """The rule is "be at the ball, by t+dt_k" -- no waypoint ladder and no
    speed cap."""
    control, ball = _goal_control(num_envs=1, steps=5)
    ball.tar_pos = torch.tensor([[6.0, 0.0, 0.0]])

    xy, heading = control._rollout(
        torch.zeros(1, 3), _yaw_quat(torch.tensor([0.0])), _lead(control)
    )

    assert xy.shape == (1, 5, 2)
    for k in range(5):
        assert xy[0, k, 0].item() == pytest.approx(6.0, abs=1e-4)
        assert xy[0, k, 1].item() == pytest.approx(0.0, abs=1e-6)
        assert heading[0, k].item() == pytest.approx(0.0, abs=1e-6)


def test_ball_chase_faces_the_ball_whatever_way_it_is_pointing():
    control, ball = _goal_control(num_envs=1)
    ball.tar_pos = torch.tensor([[0.0, 4.0, 0.0]])  # 90 deg to the left

    _, heading = control._rollout(
        torch.zeros(1, 3), _yaw_quat(torch.tensor([0.0])), _lead(control)
    )

    assert heading[0].allclose(torch.full((5,), torch.pi / 2), atol=1e-5)


def test_ball_chase_target_is_re_anchored_so_approach_slows_itself():
    """No braking logic: as the dog closes, the remaining distance -- and with
    it the speed the target implies -- shrinks on its own."""
    control, ball = _goal_control(num_envs=1)
    ball.tar_pos = torch.tensor([[5.0, 0.0, 0.0]])

    def at(x):
        control._root_pos[:] = torch.tensor([[x, 0.0, 0.3]])
        return control._command()[0, 0]

    far = at(0.0)  # 5.0 m to run
    near = at(4.8)  # 0.2 m to run

    assert far == pytest.approx(1.5, rel=0.05)
    assert near < far / 3.0


def test_ball_chase_stop_distance_zero_aims_at_the_ball_itself():
    control, ball = _goal_control(num_envs=1)
    ball.tar_pos = torch.tensor([[2.0, 0.0, 0.0]])

    xy, _ = control._rollout(
        torch.zeros(1, 3), _yaw_quat(torch.tensor([0.0])), _lead(control)
    )

    assert xy[0, -1, 0].item() == pytest.approx(2.0, abs=1e-4)


def test_ball_chase_shows_exactly_one_target():
    """MaskedMimic's five slots belong to the checkpoint; the task can only
    refuse to use them."""
    control, _ = _goal_control(num_envs=2, steps=5)

    poses = control.mm_poses_masks
    assert not bool(poses[:, :-1].any())  # near slots hidden
    assert bool(poses[:, -1].all())  # deadline slot visible

    bodies = control.mm_bodies_masks.view(2, 5, 3, 2)
    assert not bool(bodies[:, :-1].any())  # and they carry no pose features
    assert bool(bodies[:, -1, 0, 0].all())  # base link still conditioned
    assert not bool(bodies[:, -1, 1:].any())  # and nothing else


def test_ball_chase_has_a_single_deadline_not_a_ladder():
    control, ball = _goal_control(num_envs=1, steps=5, max_speed=2.0)
    ball.tar_pos = torch.tensor([[6.0, 0.0, 0.0]])

    lead = _lead(control)

    assert lead.shape == (1, 5)
    assert lead[0].allclose(lead[0, 0].expand(5))
    assert lead[0, 0].item() == pytest.approx(3.0, rel=1e-3)  # 6 m / 2 m/s


def test_ball_chase_deadline_counts_down_as_time_passes():
    control, ball = _goal_control(num_envs=1, steps=5, max_speed=2.0)
    ball.tar_pos = torch.tensor([[6.0, 0.0, 0.0]])
    clock = control.inputs.clock.progress_buf

    clock[:] = 0
    first = _lead(control)[0, 0].item()
    clock[:] = 25  # +0.5 s at dt=0.02
    later = _lead(control)[0, 0].item()

    assert first == pytest.approx(3.0, rel=1e-3)
    assert later == pytest.approx(2.5, rel=1e-3)  # counted down, not reset


def test_ball_chase_a_new_throw_sets_a_new_deadline():
    control, ball = _goal_control(num_envs=1, steps=5, max_speed=2.0)
    ball.tar_pos = torch.tensor([[6.0, 0.0, 0.0]])
    clock = control.inputs.clock.progress_buf
    clock[:] = 0
    _lead(control)

    # Same plan, ball rolled nearer: the original deadline keeps counting down.
    clock[:] = 25
    ball.tar_pos = torch.tensor([[2.0, 0.0, 0.0]])
    assert _lead(control)[0, 0].item() == pytest.approx(2.5, rel=1e-3)

    # Caught and re-thrown: a new plan, so a new deadline from now.
    ball.command_source.plan_id += 1
    fresh = _lead(control)[0, 0].item()

    assert fresh == pytest.approx(1.0, rel=1e-3)  # 2 m / 2 m/s, from now


def test_ball_chase_deadline_budgets_the_turn_not_just_the_run():
    control, ball = _goal_control(
        num_envs=1, max_speed=2.0, max_yaw_rate=3.5, position_gate_zero_deg=0.0
    )

    ball.tar_pos = torch.tensor([[4.0, 0.0, 0.0]])  # dead ahead
    control._deadline_plan[:] = -1  # force a fresh plan
    ahead = _lead(control)[0, 0].item()

    ball.tar_pos = torch.tensor([[-4.0, 0.0, 0.0]])  # directly behind
    control._deadline_plan[:] = -1
    behind = _lead(control)[0, 0].item()

    assert ahead == pytest.approx(2.0, rel=1e-3)  # 4 m / 2 m/s, no turn
    assert behind == pytest.approx(2.0 + math.pi / 3.5, rel=1e-2)
    assert behind > ahead


def test_ball_chase_holds_position_target_when_the_ball_is_behind():
    control, ball = _goal_control(
        num_envs=1, max_speed=2.0,
        position_gate_full_deg=60.0, position_gate_zero_deg=120.0,
    )
    root = torch.zeros(1, 3)
    rot = _yaw_quat(torch.tensor([0.0]))  # facing +x

    ball.tar_pos = torch.tensor([[-4.0, 0.0, 0.0]])  # directly behind
    control._deadline_plan[:] = -1
    xy, heading = control._rollout(root, rot, _lead(control))

    assert torch.linalg.norm(xy[0], dim=-1).max() < 1e-4
    assert heading[0].abs().allclose(torch.full((5,), torch.pi), atol=1e-4)


def test_ball_chase_position_target_is_full_when_the_ball_is_ahead():
    control, ball = _goal_control(num_envs=1, max_speed=2.0)
    ball.tar_pos = torch.tensor([[4.0, 0.0, 0.0]])
    control._deadline_plan[:] = -1

    xy, _ = control._rollout(
        torch.zeros(1, 3), _yaw_quat(torch.tensor([0.0])), _lead(control)
    )

    assert xy[0, -1, 0].item() == pytest.approx(4.0, abs=1e-4)


# ---------------------------------------------------------------------------
# The contract: lifecycle, publish, never terminates
# ---------------------------------------------------------------------------


def test_goal_control_never_ends_the_episode():
    assert MaskedMimicGoalControl.terminations(MaskedMimicGoalControlConfig(), None) == {}


def test_goal_control_publishes_the_composed_goal_as_the_global_targets():
    control, ball = _goal_control(num_envs=2, steps=5, max_speed=2.0)
    ball.tar_pos = torch.tensor([[4.0, 0.0, 0.0], [0.0, -3.0, 0.0]])
    state = _state(2, pos=[[0.0, 0.0, 0.34], [0.0, 0.0, 0.34]])
    control.reset_rows(torch.arange(2), state)
    control.advance(state)

    published = control.publish(None)
    assert published["masked_mimic.ref_pos"].shape == (2, 5, 3, 3)
    assert published["masked_mimic.ref_rot"].shape == (2, 5, 3, 4)
    assert published["masked_mimic.time_offsets"].shape == (2, 5)
    assert published["masked_mimic.target_bodies_masks"].shape == (2, 5 * 3 * 2)
    assert any(key.startswith("mimic.") for key in published)
    # The deadline slot's base link is the ball (stop_distance 0) ...
    target = published["masked_mimic.ref_pos"][:, -1, 0, :2]
    assert torch.allclose(target, ball.tar_pos[:, :2], atol=1e-4)
    # ... facing it.
    rot = published["masked_mimic.ref_rot"][:, -1, 0]
    from protomotions.utils import rotations

    heading = rotations.calc_heading(rot, True)
    assert torch.allclose(heading, torch.tensor([0.0, -math.pi / 2]), atol=1e-4)
    # Sliced rows are the same rows.
    sliced = control.publish(torch.tensor([1]))
    assert torch.equal(sliced["masked_mimic.ref_pos"][0], published["masked_mimic.ref_pos"][1])


def test_recorder_label_is_the_conditioning_composed_a_step_earlier():
    """The frame in hand was rendered before this step's update, so the
    recorder labels it with the conditioning composed at the previous step
    (the fork's _last_mm)."""
    control, ball = _goal_control(num_envs=1, max_speed=2.0)
    ball.tar_pos = torch.tensor([[4.0, 0.0, 0.0]])
    control.reset_rows(torch.arange(1), _state(1))
    before = control.recorded_conditioning().ref_pos.clone()

    ball.tar_pos = torch.tensor([[0.0, 4.0, 0.0]])
    ball.command_source.plan_id += 1  # a throw
    control.advance(_state(1))

    assert torch.equal(control.recorded_conditioning().ref_pos, before)
    assert control._mm.ref_pos[0, -1, 0, 1].item() == pytest.approx(4.0, abs=1e-4)


def test_recorder_action_names_cover_every_conditionable_body():
    control, _ = _goal_control(num_envs=1)
    names = masked_target_names(control)
    assert names[0] == "base_link_x" and names[-1] == "seconds"
    assert len(names) == 3 * 9 + 3 * 2 + 1


# ---------------------------------------------------------------------------
# The ball: a TargetControl with a BallChaseCommandSource
# ---------------------------------------------------------------------------


def _ball(num_envs=2, **kwargs):
    inputs = _inputs(num_envs)
    ball = TargetControl(ball_chase_target_config(**kwargs), inputs)
    return ball, inputs


def test_ball_source_registers_its_control_as_the_ball():
    ball, inputs = _ball()
    assert isinstance(ball.command_source, BallChaseCommandSource)
    assert ChaseWorld.of(inputs).peer("ball") is ball


def test_a_throw_lands_in_the_annulus_and_bumps_the_plan():
    ball, _ = _ball(num_envs=64, throw_min=2.0, throw_max=4.0)
    state = _state(64)
    ball.reset_rows(torch.arange(64), state)

    rng = torch.linalg.norm(ball.tar_pos[:, :2], dim=-1)
    assert bool((rng >= 2.0 - 1e-5).all()) and bool((rng <= 4.0 + 1e-5).all())
    source = ball.command_source
    assert bool((source.plan_id == 1).all()) and bool((source.throw_id == 1).all())


def test_a_catch_counts_and_throws_again():
    ball, _ = _ball(num_envs=2)
    ball.reset_rows(torch.arange(2), _state(2))
    source = ball.command_source
    first = ball.tar_pos.clone()

    # Env 0 stands on its ball; env 1 stays put.
    pos = torch.stack([first[0], torch.zeros(3)])
    ball.advance(_state(2, pos=pos))

    assert source.catches.tolist() == [1, 0]
    assert source.plan_id.tolist() == [2, 1]
    assert not torch.equal(ball.tar_pos[0], first[0])
    assert torch.equal(ball.tar_pos[1], first[1])


def test_catch_counters_survive_an_episode_reset():
    """Catches and throw ids key the recorder and the demonstrator across a
    reset, as in the fork (they never reset there)."""
    ball, _ = _ball(num_envs=1)
    ball.reset_rows(torch.arange(1), _state(1))
    ball.advance(_state(1, pos=ball.tar_pos.clone()))
    assert int(ball.command_source.catches[0]) == 1

    ball.reset_rows(torch.arange(1), _state(1))
    assert int(ball.command_source.catches[0]) == 1
    assert int(ball.command_source.throw_id[0]) == 3


def test_an_answered_question_asks_for_the_next_throw():
    ball, _ = _ball(num_envs=1)
    ball.reset_rows(torch.arange(1), _state(1))
    source = ball.command_source
    source.rethrow_requested[:] = True
    ball.advance(_state(1))
    assert int(source.throw_id[0]) == 2
    assert not bool(source.rethrow_requested[0])


def test_every_colour_has_a_marker_slot_and_only_the_wanted_one_is_the_target():
    ball, _ = _ball(num_envs=8, colors=["red", "green", "blue"], distractor_prob=1.0)
    ball.reset_rows(torch.arange(8), _state(8))
    source = ball.command_source
    slots = source.marker_slots()
    assert [name for name, *_ in slots] == ["red", "green", "blue"]
    for i, (_, _, xy, shown) in enumerate(slots):
        wanted = source.color == i
        assert torch.equal(xy[wanted], ball.tar_pos[wanted, :2])
        # With distractor_prob 1 every other colour is on the ground.
        assert bool(shown[~wanted].all())


def test_retarget_swaps_the_target_with_a_distractor():
    ball, _ = _ball(num_envs=1, colors=["red", "green"], distractor_prob=1.0)
    ball.reset_rows(torch.arange(1), _state(1))
    source = ball.command_source
    old_slot = int(source.color[0])
    other = 1 - old_slot
    old_xy = ball.tar_pos[0, :2].clone()
    new_xy = source.others_pos[0, other].clone()

    source.retarget(torch.tensor([0]), torch.tensor([other]))

    assert int(source.color[0]) == other
    assert torch.allclose(ball.tar_pos[0, :2], new_xy)
    assert torch.allclose(source.others_pos[0, old_slot], old_xy)


# ---------------------------------------------------------------------------
# The VLA driver: the label stays the demonstrator's
# ---------------------------------------------------------------------------


def test_vla_reply_drives_the_prior_and_the_demonstrator_stays_the_label():
    control, ball = _goal_control(num_envs=1, cls=VlaGoalControl, max_speed=2.0)
    ball.tar_pos = torch.tensor([[4.0, 0.0, 0.0]])
    control.reset_rows(torch.arange(1), _state(1))
    demo = control._mm

    # The VLA answers with exactly what the demonstrator would send, but the
    # ball has since moved: the label follows the ball, the drive the VLA.
    act = masked_targets(
        demo, control, control._root_pos, control._root_rot, control.inputs.ground_height
    )
    control._apply(act)
    ball.tar_pos = torch.tensor([[0.0, 3.0, 0.0]])
    ball.command_source.plan_id += 1
    control._compose()

    assert control._label_mm.ref_pos[0, -1, 0, 1].item() == pytest.approx(3.0, abs=1e-4)
    sent = control.publish(None)["masked_mimic.ref_pos"][0, -1, 0]
    assert sent[:2].tolist() == pytest.approx([4.0, 0.0], abs=1e-4)


# ---------------------------------------------------------------------------
# The probes
# ---------------------------------------------------------------------------


def test_probes_read_the_state_they_are_handed_and_publish_nothing(capsys):
    inputs = _inputs(2)
    speed = RootSpeedProbe(RootSpeedProbeConfig(report_every_steps=2), inputs)
    separation = EnvSeparationProbe(
        EnvSeparationProbeConfig(report_every_steps=1), inputs
    )
    state = _state(2, pos=[[0.0, 0.0, 0.3], [3.0, 4.0, 0.3]])
    for _ in range(2):
        speed.advance(state)
        separation.advance(state)
    assert speed.publish(None) == {} and separation.publish(None) == {}
    assert "5.0" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# The whole chase, unprivileged, through the eye, recorded
# ---------------------------------------------------------------------------


def _chase(num_envs=4, frames=None, tmp_path=None, **ball_kwargs):
    """ball, goal, recorder and eye, in recipe order, over one TaskInputs."""
    from protomotions.envs.control.camera_eye import CameraEye, CameraEyeConfig
    from protomotions.envs.control.lerobot_recorder import (
        LeRobotRecorder,
        LeRobotRecorderConfig,
    )

    inputs = _inputs(num_envs)
    world = ChaseWorld.of(inputs)
    if frames is not None:
        world.bind(camera_images=lambda kind: {"front_camera": frames} if kind == "rgb" else {})
    ball = TargetControl(ball_chase_target_config(**ball_kwargs), inputs)
    goal = MaskedMimicGoalControl(
        MaskedMimicGoalControlConfig(
            max_speed=2.0, max_yaw_rate=3.5, fov_deg=120.0, sight_aspect=16 / 9,
            sight_forward_m=0.33, eye_component="camera_eye", report_every_steps=5,
        ),
        inputs,
    )
    recorder = None
    if tmp_path is not None:
        recorder = LeRobotRecorder(
            LeRobotRecorderConfig(
                root=str(tmp_path), fps=5.0, episode_steps=5, max_episodes=2,
                exit_when_done=False, eye_component="camera_eye",
            ),
            inputs,
        )
    eye = CameraEye(CameraEyeConfig(hz=5.0 if tmp_path is not None else 50.0), inputs)
    controls = [c for c in (ball, goal, recorder, eye) if c is not None]
    return inputs, controls


def _run(inputs, controls, steps, state):
    everything = torch.arange(inputs.num_envs)
    for control in controls:
        control.reset_rows(everything, state)
    for _ in range(steps):
        inputs.clock.progress_buf.add_(1)
        for control in controls:
            control.advance(state)
        for control in controls:
            control.publish(None)


def test_unprivileged_chase_looks_answers_and_sweeps(capsys):
    inputs, controls = _chase(
        num_envs=6, look_frac=0.5, no_ball_frac=0.3, colors=["red", "green"],
        any_color_frac=0.5,
    )
    _run(inputs, controls, 12, _state(6))
    ball, goal = controls[0], controls[1]
    # Something is believed or swept for every env, and the answer is one of
    # the three.
    assert set(goal._answer.tolist()) <= {0, 1, 2}
    assert goal._ball_in_view.dtype == torch.bool
    # Blind envs sweep: their heading target is the sweep leg, not the ball.
    blind = ~goal._ball_seen
    if bool(blind.any()):
        assert torch.equal(
            goal._command_heading(goal._root_pos)[blind], goal._sweep_heading[blind]
        )
    assert "[chase-vision]" in capsys.readouterr().out
    assert ChaseWorld.of(inputs).peer("eye").zoom.shape == (6,)


def test_recorder_writes_pursuits_from_the_eye_crop(tmp_path, monkeypatch):
    from protomotions.envs.control.lerobot_recorder import LeRobotRecorder

    written = []
    monkeypatch.setattr(
        LeRobotRecorder, "_write_video",
        lambda self, index, frames: written.append(("video", index, frames[0].shape)),
    )
    monkeypatch.setattr(
        LeRobotRecorder, "_write_parquet",
        lambda self, index, rows: written.append(("rows", index, rows)),
    )
    monkeypatch.setattr(LeRobotRecorder, "_write_meta", lambda self: None)
    frames = torch.rand(2, 72, 128, 3)
    inputs, controls = _chase(num_envs=2, frames=frames, tmp_path=tmp_path)
    # Far apart: a neighbour in frame ends the pursuit (min_neighbour_m).
    # 5 frames at 5 Hz is the shortest episode kept: 50 control steps.
    _run(inputs, controls, 55, _state(2, pos=[[0.0, 0.0, 0.34], [500.0, 0.0, 0.34]]))

    recorder = controls[2]
    videos = [w for w in written if w[0] == "video"]
    rows = [w for w in written if w[0] == "rows"]
    assert videos and rows
    assert videos[0][2] == (224, 224, 3)  # the eye's crop, not the sensor frame
    row = rows[0][2][0]
    goal = controls[1]
    assert len(row["action"]) == len(masked_target_names(goal)) + 3  # + next gaze
    # gravity, lin vel, ang vel, 2 dofs pos + vel, the gaze (no foot loads
    # without contacts).
    assert len(row["observation.state"]) == 9 + 4 + 3
    assert recorder._done


# ---------------------------------------------------------------------------
# The VLA driver's request loop, against a server in this process
# ---------------------------------------------------------------------------


class _VlaServer:
    """Answers each request after ``late`` polls, with chunks of ``chunk``."""

    def __init__(self, names, late, chunk=10):
        self.names, self.late, self.chunk = names, late, chunk
        self.sent = []
        self._polls = 0

    def send(self, request):
        self.sent.append(request)
        self._polls = 0

    def poll(self, timeout):
        self._polls += 1
        return self._polls > self.late

    def recv(self):
        envs = len(self.sent[-1]["envs"])
        act = torch.zeros(envs, self.chunk, len(self.names))
        for name in ("base_link_fwd_x", "base_link_up_z", "base_link_on", "base_link_rot_on"):
            act[..., self.names.index(name)] = 1.0
        # Frame j asks for x = j + 1: which frame is applied can be read off.
        act[..., self.names.index("base_link_x")] = torch.arange(self.chunk) + 1.0
        act[..., self.names.index("gaze_zoom")] = 2.0
        return {"actions": act.tolist(), "answers": ["yes, I see it"] * envs,
                "action_ms": 1.0, "answer_ms": 1.0}


def _vla_chase(late, **vla):
    from protomotions.envs.control.camera_eye import CameraEye, CameraEyeConfig

    inputs = _inputs(2)
    frames = torch.rand(2, 72, 128, 3)
    ChaseWorld.of(inputs).bind(
        camera_images=lambda kind: {"front_camera": frames} if kind == "rgb" else {}
    )
    ball = TargetControl(ball_chase_target_config(), inputs)
    goal = VlaGoalControl(
        VlaGoalControlConfig(
            max_speed=2.0, max_yaw_rate=3.5, fov_deg=120.0, sight_aspect=16 / 9,
            sight_forward_m=0.33, eye_component="camera_eye", **vla,
        ),
        inputs,
    )
    eye = CameraEye(CameraEyeConfig(hz=50.0), inputs)
    names = masked_target_names(goal) + ["gaze_u", "gaze_v", "gaze_zoom"]
    goal._conn = _VlaServer(names, late)
    return inputs, [ball, goal, eye]


def _advance(inputs, controls, steps, state):
    for _ in range(steps):
        inputs.clock.progress_buf.add_(1)
        for control in controls:
            control.advance(state)


@pytest.mark.parametrize("late, sync", [(12, False), (0, True)])
def test_vla_loop_runs_its_chunks_and_keeps_asking(late, sync):
    inputs, controls = _vla_chase(late, async_inference=not sync)
    goal = controls[1]
    state = _state(2)
    for control in controls:
        control.reset_rows(torch.arange(2), state)
    _advance(inputs, controls, 40, state)

    assert len(goal._conn.sent) >= 2
    assert goal._vla_has and goal._vla_prev == ["yes, I see it"] * 2
    # The frame applied is the one due now, not the chunk's first.
    due = int((goal._vla_ticks - 1) * inputs.dt / goal._frame_dt - goal._chunk_t0 / goal._frame_dt + 1e-6)
    assert goal._applied == due
    assert goal._vla_pos[0, 0, 0].item() == pytest.approx(due + 1.0, abs=1e-4)
    if late:
        assert max(goal._lag_frames) > 0


def test_vla_loop_survives_an_env_reset():
    inputs, controls = _vla_chase(late=2)
    goal = controls[1]
    state = _state(2)
    for control in controls:
        control.reset_rows(torch.arange(2), state)
    _advance(inputs, controls, 200, state)
    asked = len(goal._conn.sent)

    # Env 0 starts over: its episode clock goes back to zero.
    first = torch.tensor([0])
    inputs.clock.progress_buf[first] = 0
    for control in controls:
        control.reset_rows(first, _state(1))
    _advance(inputs, controls, 40, state)

    assert len(goal._conn.sent) >= asked + 3
    assert bool(goal._vla_bits[0].any())
    assert goal._conn.sent[-1]["envs"][0]["elapsed"] < 40 * inputs.dt + 1e-4


# ---------------------------------------------------------------------------
# The control contract, over the chase controls
# ---------------------------------------------------------------------------


def _every_chase_control(tmp_path):
    """One of each chase control (and the probes) over one TaskInputs."""
    from protomotions.envs.control.camera_eye import CameraEye, CameraEyeConfig
    from protomotions.envs.control.camera_marker import CameraMarker, CameraMarkerConfig
    from protomotions.envs.control.camera_probe import CameraProbe, CameraProbeConfig
    from protomotions.envs.control.chase_caption import ChaseCaption, ChaseCaptionConfig
    from protomotions.envs.control.lerobot_recorder import (
        LeRobotRecorder,
        LeRobotRecorderConfig,
    )
    from protomotions.envs.control.pose_command import (
        PoseTestControl,
        PoseTestControlConfig,
    )

    def world_of_its_own(make):
        inputs = _inputs(2)
        # The pose test reads its keyframes from the motion library by clip
        # name.
        ChaseWorld.of(inputs).bind(
            motion_lib=SimpleNamespace(
                motion_files=["clips/25_clip_1.motion"],
                get_motion_state=_motion_lib().get_motion_state,
            )
        )
        ChaseWorld.of(inputs).register(
            "ball",
            SimpleNamespace(
                tar_pos=torch.zeros(2, 3),
                command_source=SimpleNamespace(plan_id=torch.zeros(2, dtype=torch.long)),
            ),
        )
        return make(inputs)

    inputs = _inputs(2)
    ball = TargetControl(ball_chase_target_config(colors=["red", "green"]), inputs)
    goal = MaskedMimicGoalControl(
        MaskedMimicGoalControlConfig(max_speed=2.0, max_yaw_rate=3.5), inputs
    )
    controls = [
        ball,
        goal,
        RootSpeedProbe(RootSpeedProbeConfig(), inputs),
        EnvSeparationProbe(EnvSeparationProbeConfig(), inputs),
        LeRobotRecorder(LeRobotRecorderConfig(root=str(tmp_path)), inputs),
        CameraProbe(CameraProbeConfig(), inputs),
        CameraMarker(CameraMarkerConfig(), inputs),
        ChaseCaption(ChaseCaptionConfig(), inputs),
        CameraEye(CameraEyeConfig(), inputs),
        world_of_its_own(
            lambda i: VlaGoalControl(VlaGoalControlConfig(max_speed=2.0, max_yaw_rate=3.5), i)
        ),
        world_of_its_own(
            lambda i: PoseTestControl(PoseTestControlConfig(max_speed=2.0, max_yaw_rate=3.5), i)
        ),
    ]
    return controls


def test_every_chase_control_holds_no_handle_and_registers_every_per_env_tensor(tmp_path):
    from protomotions.tests.test_control_contract import HANDLES, bare_per_env_tensors

    controls = _every_chase_control(tmp_path)
    state = _state(2, pos=[[0.0, 0.0, 0.34], [500.0, 0.0, 0.34]])
    for control in controls:
        control.reset_rows(torch.arange(2), state)
    # Run every control but the VLA driver (it would dial its server), so
    # their lazily built state exists too.
    for control in controls[:9] + controls[10:]:
        control.advance(state)
    for control in controls:
        name = type(control).__name__
        for attribute, value in vars(control).items():
            assert attribute != "env", name
            assert not isinstance(value, HANDLES), (name, attribute)
        for path, tensor in bare_per_env_tensors(control, 2):
            assert control.state.owns(tensor), (name, path)


def test_a_pose_throw_holds_a_corpus_pose_where_the_dog_stands(capsys):
    """"sit" / "beg": every conditionable leg body is conditioned on the
    corpus keyframes, placed where the dog is, then the throw is judged."""
    from protomotions.envs.control.poses import GO2_POSES, POSE_RELEASE

    legs = [f"{leg}_{part}" for leg in ("FL", "FR", "RL", "RR") for part in ("thigh", "calf", "foot")]
    bodies = ["base_link"] + legs
    clips = sorted(
        {step["clip"] for chain in (*GO2_POSES.values(), *POSE_RELEASE.values()) for step in chain}
    )

    def pose_state(ids, times):
        n = len(ids)
        pos = torch.zeros(n, len(bodies), 3)
        pos[:, :, 2] = 0.3
        pos[:, 1:, 0] = 0.1
        return make_robot_state(pos, dof_pos=torch.zeros(n, 2))

    lib = SimpleNamespace(
        motion_files=[f"clips/{c}.motion" for c in clips],
        get_motion_state=pose_state,
        get_motion_length=lambda ids: torch.full_like(ids, 5.0, dtype=torch.float),
        num_motions=lambda: len(clips),
    )
    motion = SimpleNamespace(
        num_envs=2, device=torch.device("cpu"),
        motion_manager=SimpleNamespace(
            motion_ids=torch.zeros(2, dtype=torch.long), motion_times=torch.zeros(2),
            get_done_tracks=lambda env_ids=None: torch.zeros(2, dtype=torch.bool),
            assign=lambda env_ids, motion_ids=None, motion_times=None: None,
        ),
        motion_lib=lib,
    )
    robot = make_robot(
        bodies, hinge_axes_map={i: torch.tensor([[0.0, 0.0, 1.0]]) for i in range(1, len(bodies))},
    )
    inputs = make_task_inputs(
        2, robot=robot, reference=fake_reference(motion),
        generator=torch.Generator().manual_seed(0),
    )
    ball = TargetControl(ball_chase_target_config(pose_frac=1.0, poses=["sit", "beg"]), inputs)
    goal = MaskedMimicGoalControl(
        MaskedMimicGoalControlConfig(max_speed=2.0, max_yaw_rate=3.5, pose_settle_sec=0.04),
        inputs,
    )
    pos = torch.zeros(2, len(bodies), 3)
    pos[1, :, 0] = 500.0
    state = make_robot_state(pos, dof_pos=torch.zeros(2, 2))
    for control in (ball, goal):
        control.reset_rows(torch.arange(2), state)
    for _ in range(10):
        inputs.clock.progress_buf.add_(1)
        ball.advance(state)
        goal.advance(state)
    assert bool((ball.command_source.pose >= 0).all())
    # Past the settle every leg body is conditioned, position and rotation.
    masks = goal.mm_bodies_masks.view(2, 5, len(bodies), 2)
    assert bool(masks[:, -1].all())
    # The keyframe is placed at the dog: env 1's trunk target is near x=500.
    assert goal.mm_ref_pos[1, -1, 0, 0].item() == pytest.approx(500.0, abs=0.5)
    assert "[chase-pose]" in capsys.readouterr().out
