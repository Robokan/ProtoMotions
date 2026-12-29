# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0

"""Velocity-command conditioning for a trained MaskedMimic policy.

MaskedMimic is conditioned on sparse future body poses. This component swaps
the motion-library lookup for a kinematic roll-out of the steering command:
the anchor (base link) is the ONLY conditioned body, and its target at t+dt_k
is where the robot would be if it held the commanded (forward, yaw-rate,
lateral) velocity for dt_k seconds starting from where it is RIGHT NOW.

The roll-out is re-anchored on the live anchor pose every step, so the
targets carry no accumulated tracking error -- they encode a velocity, not a
path. Put the target 0.2 s in front at 1 m/s and the policy walks at 1 m/s.

How this relates to upstream's native goals
(``envs/control/masked_mimic_tasks``): their steering mode needs a checkpoint
trained with the velocity-command modality (``MaskedMimicControlConfig.
velocity_command``) and is driven by heading + speed from a script or the
keyboard. This harness drives ANY MaskedMimic checkpoint -- including the
pose-only ones the fork trained -- through the pose prompt, from an
omnidirectional (forward, yaw, lateral) command, a gamepad, or an external
controller (the ball chase). When the checkpoint does carry the
velocity-command modality, the same command is also published there
(``masked_mimic.average_velocity``, visible), so both channels agree.

The command itself (random walk, ramping, gamepad teleop, the green direction
arrow and the spinning turn dial) comes from the ordinary steering component
in this package, which must be registered ALONGSIDE this one:

    control_components = {
        "steering_cmd": SteeringCommandControlConfig(...),
        "masked_mimic": MaskedMimicSteeringControlConfig(...),
    }

Nothing here is trained: it is an evaluation harness for an existing
MaskedMimic checkpoint, so the observation and model configs must stay
byte-identical to the ones it was distilled with.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import torch
from torch import Tensor

from protomotions.envs.control.masked_mimic_control import (
    MaskedMimicControl,
    MaskedMimicControlConfig,
)
from protomotions.envs.control.mimic_control import MimicControl
from protomotions.envs.control.task_inputs import TaskInputs
from protomotions.envs.steering.command import steering_command_for
from protomotions.simulator.base_simulator.config import (
    MarkerConfig,
    MarkerState,
    VisualizationMarkerConfig,
)
from protomotions.simulator.base_simulator.simulator_state import RobotState
from protomotions.utils import rotations


# Below this yaw rate the arc roll-out is replaced by its straight-line limit
# (the closed form divides by omega).
_STRAIGHT_EPS = 1e-4


def _num_clips(reference) -> int:
    """How many clips the installed motion library holds.

    ``PlacedReference`` answers per-clip questions but not the corpus size,
    which the height fit needs to draw clips uniformly.
    """
    count = getattr(reference, "num_clips", None)
    if count is not None:
        return int(count() if callable(count) else count)
    return int(reference._motion.motion_lib.num_motions())


@dataclass
class MaskedMimicSteeringControlConfig(MaskedMimicControlConfig):
    """Configuration for velocity-command MaskedMimic conditioning.

    Attributes:
        command_component: Key of the sibling SteeringCommandControl in the
            env's control_components dict. Its ramped command drives the
            roll-out. (Kept for config compatibility: the sibling is found as
            the one SteeringCommandControl built in the same env.)
        horizon_sec: Time of the FARTHEST conditioned target. The
            num_masked_future_steps targets are spread evenly over
            (0, horizon_sec], so the default 1.0 s with 5 steps gives
            0.2/0.4/0.6/0.8/1.0 s.
        height_mode: Where the commanded base-link height comes from.
            "current" keeps the target at the height the robot is ALREADY at,
            so the z channel carries no instruction and the command is purely
            planar -- the closest thing to masking height out, which the mask
            itself cannot express (one bit covers the whole translation
            vector, so dropping z would drop x and y with it). Height
            regulation is then left to the policy's own prior. Still clamped
            to the corpus band, so a robot that sinks is pulled back up
            instead of dragging its own target into the floor.
            "corpus" commands the height the corpus carries at the commanded
            speed (a linear fit, see _measure_height_fit).
            "fixed" commands target_root_height.
        target_root_height: The height used by height_mode="fixed".
        height_fit_samples: How many random corpus poses the fit and the
            clamp band are built from.
        condition_rotation: Condition the base link's orientation as well as
            its position. Off = position only, letting the policy pick its own
            facing. Measured worse on the chase (11.2-14.2 catches/min against
            15.8-23.2), so the facing command earns its place.
        preserve_tilt: Build the rotation target by turning the robot's
            CURRENT orientation about world up to the desired heading, so the
            target keeps the roll and pitch the body actually has. Off builds
            a pure-yaw quaternion, which also commands perfectly level -- an
            attitude no real dog holds while turning, and nothing like what
            MaskedMimic is conditioned on in training, where the rotation
            target is the CLIP's own rigid_body_rot with its real tilt
            (corpus mean 7.8 deg; only 38.7% of frames within 5 deg of level).
        report_every_steps: Print a commanded-vs-achieved velocity summary
            every N env steps. 0 disables it.
    """

    _target_: str = (
        "protomotions.envs.steering.masked_mimic_command.MaskedMimicSteeringControl"
    )

    command_component: str = "steering_cmd"
    horizon_sec: float = 1.0
    height_mode: str = "current"
    target_root_height: Optional[float] = None
    height_fit_samples: int = 8192
    condition_rotation: bool = True
    preserve_tilt: bool = True
    report_every_steps: int = 0
    # Draw the conditioned base-link targets in the viewer. Off keeps the
    # scene (and any onboard camera frame) to what the robot really sees.
    show_target_markers: bool = True


class MaskedMimicSteeringControl(MaskedMimicControl):
    """MaskedMimic conditioning driven by a velocity command, not a clip.

    Replaces the three motion-library behaviours of the parent:
      * target times are a fixed ladder instead of sampled clip offsets,
      * body masks are fixed to "anchor only" instead of resampled,
      * target poses are integrated from the command instead of looked up.

    ``mimic.*`` is still published by MimicControl (the motion library is the
    reset/RSI source), but nothing the MaskedMimic prompt carries comes from
    it: the optional local and style streams are published hidden, and the
    velocity-command modality (when the checkpoint has one) carries the
    command.
    """

    config: MaskedMimicSteeringControlConfig

    @classmethod
    def terminations(cls, config, robot_config):
        """Never reset: the command is open-ended, the clip is not the task."""
        return {}

    def __init__(self, config: MaskedMimicSteeringControlConfig, inputs: TaskInputs):
        super().__init__(config, inputs)
        device = inputs.device
        num_envs = inputs.num_envs
        num_steps = config.num_masked_future_steps
        constant, add = self.state.constant, self.state.add

        # Evenly spaced lead times over (0, horizon].
        self._offsets = constant(
            "steering_offsets",
            torch.linspace(
                config.horizon_sec / num_steps,
                config.horizon_sec,
                num_steps,
                device=device,
                dtype=torch.float,
            ),
        )

        # The conditioned body is the anchor; the mask index is its slot
        # inside trackable_bodies_subset.
        robot = inputs.robot
        body_names = robot.kinematic_info.body_names
        self._root_body_id = int(robot.anchor_body_index)
        cond_ids = self.conditionable_body_ids.tolist()
        if self._root_body_id not in cond_ids:
            raise ValueError(
                f"anchor body {body_names[self._root_body_id]!r} is not in "
                "trackable_bodies_subset -- MaskedMimic cannot be conditioned on it"
            )
        self._root_cond_idx = cond_ids.index(self._root_body_id)
        self._num_bodies = len(body_names)

        # Height fit, measured from the corpus (see _measure_height_fit).
        # robot_config.default_root_height is NOT usable here: it is the
        # KINEMATIC standing height of the default joint pose (0.2868 m on the
        # go2), while the repacked corpus carries the body 6-9 cm higher and
        # rises with speed (0.345 m at rest, 0.376 m above 2 m/s). Commanding
        # the kinematic height asks the policy to crouch below anything it was
        # ever shown, at every speed, which flattens the gait it will offer.
        self._height_a: Optional[float] = None
        self._height_b = 0.0
        self._height_lo = 0.0
        self._height_hi = 0.0
        self._corpus_max_speed: Optional[float] = None
        self._corpus_max_yaw: Optional[float] = None

        # Every conditioned pose is visible, and only the anchor is
        # conditioned within it. Both are constant, so build them once.
        self.masked_mimic_target_poses_masks = constant(
            "steering_poses_masks",
            torch.ones(num_envs, num_steps, dtype=torch.bool, device=device),
        )
        fixed = torch.zeros(
            num_envs,
            num_steps,
            self.num_conditionable_bodies,
            2,
            dtype=torch.bool,
            device=device,
        )
        fixed[:, :, self._root_cond_idx, 0] = True  # translation
        if config.condition_rotation:
            fixed[:, :, self._root_cond_idx, 1] = True  # rotation
        self.masked_mimic_target_bodies_masks = constant(
            "steering_bodies_masks", fixed.view(num_envs, -1)
        )
        # Anchor sub-masks (only published when the checkpoint has them):
        # translation [XY, Z] both on; rotation [full, heading] per
        # condition_rotation.
        self._anchor_translation_mask = constant(
            "steering_anchor_translation_mask",
            torch.ones(num_envs, num_steps, 2, dtype=torch.bool, device=device),
        )
        self._anchor_rotation_mask = constant(
            "steering_anchor_rotation_mask",
            torch.full(
                (num_envs, num_steps, 2),
                bool(config.condition_rotation),
                dtype=torch.bool,
                device=device,
            ),
        )

        # Identity quaternion (xyzw) used to fill the masked-out bodies. Zeros
        # would be multiplied out by the mask, but only after passing through
        # quat_rotate, which turns a zero quaternion into NaN.
        self._identity_quat = constant(
            "steering_identity_quat",
            torch.tensor([0.0, 0.0, 0.0, 1.0], device=device, dtype=torch.float),
        )

        # The latched anchor pose the roll-out starts from (written by
        # reset_rows and advance from the state the env read, so publish is a
        # pure read).
        self._anchor_pos = add("steering_anchor_pos", (3,), torch.float, 0.0)
        self._anchor_rot = add(
            "steering_anchor_rot", (4,), torch.float, self._identity_quat.cpu()
        )

        self._initialized = False
        self._command_source = None  # the sibling SteeringCommandControl, lazily

        # Commanded-vs-achieved accumulators for the periodic readout.
        self._report_steps = 0
        self._report_abs_err = constant(
            "steering_report_err", torch.zeros(3, device=device, dtype=torch.float)
        )
        self._report_abs_cmd = constant(
            "steering_report_cmd", torch.zeros(3, device=device, dtype=torch.float)
        )

        reference = inputs.reference
        if reference is not None and reference.has_clips:
            self._measure_height_fit()

    # ------------------------------------------------------------------
    # Height
    # ------------------------------------------------------------------

    def _measure_height_fit(self):
        """Fit commanded anchor height against speed, from the motion library.

        Least squares on random corpus poses, clamped to the observed 5th-95th
        percentile band so an extrapolated command can never ask for a height
        the corpus does not contain.
        """
        if self.config.height_mode == "fixed":
            fixed = self.config.target_root_height
            if fixed is None:
                raise ValueError('height_mode="fixed" needs target_root_height')
            self._height_a = float(fixed)
            self._height_b = 0.0
            self._height_lo = self._height_hi = float(fixed)
            self._corpus_max_speed = None
            self._corpus_max_yaw = None
            return

        device, generator = self.inputs.device, self.inputs.generator
        reference = self.inputs.reference
        num = self.config.height_fit_samples
        motion_ids = torch.randint(
            0, _num_clips(reference), (num,), device=device, generator=generator
        )
        lengths = reference.lengths(motion_ids)
        times = torch.rand(num, device=device, generator=generator) * lengths
        state = reference.raw(motion_ids, times)
        anchor = self._root_body_id
        z = state.rigid_body_pos[:, anchor, 2]
        speed = state.rigid_body_vel[:, anchor, :2].norm(dim=-1)

        var = speed.var()
        slope = (
            ((speed - speed.mean()) * (z - z.mean())).mean() / var
            if float(var) > 1e-8
            else torch.zeros((), device=z.device)
        )
        self._height_b = float(slope)
        self._height_a = float(z.mean() - slope * speed.mean())
        self._height_lo = float(z.quantile(0.05))
        self._height_hi = float(z.quantile(0.95))
        # Top sustained speed this corpus demonstrates, for tasks that need to
        # turn a distance into a deadline. p99 rather than the outright max:
        # the max is a single-frame spike (4.10 m/s on the go2) while p99
        # (2.44) sits at the fastest sustained gait (fastest clip mean 2.60).
        self._corpus_max_speed = float(speed.quantile(0.99))
        # Same statistic for the turn, for the same reason: a deadline that
        # budgets |bearing| / top_yaw needs the fastest SUSTAINED pivot.
        yaw_rate = state.rigid_body_ang_vel[:, anchor, 2].abs()
        self._corpus_max_yaw = float(yaw_rate.quantile(0.99))
        print(
            f"[mm-steering] commanded root height from corpus: "
            f"{self._height_a:.4f} + {self._height_b:.4f}*speed, clamped to "
            f"[{self._height_lo:.4f}, {self._height_hi:.4f}] "
            f"(robot default_root_height is "
            f"{self.inputs.robot.default_root_height:.4f}); "
            f"corpus p99 speed {self._corpus_max_speed:.2f} m/s, "
            f"p99 yaw rate {self._corpus_max_yaw:.2f} rad/s",
            flush=True,
        )

    def _target_heights(self, speed_cmd: Tensor, current: Tensor) -> Tensor:
        """Commanded anchor height above terrain, per env.

        Args:
            speed_cmd: Commanded planar speed [envs, 1].
            current: The robot's CURRENT height above terrain [envs, 1].
        """
        if self._height_a is None:
            # No corpus to fit from (no clips installed): leave height alone.
            return current
        if self.config.height_mode == "current":
            # z carries no instruction: the target sits exactly where the
            # robot already is, so rel_pos.z is 0 and the command is purely
            # planar. The mask itself cannot express this -- one bit covers
            # the whole translation vector, so dropping z drops x and y too.
            height = current
        else:
            height = self._height_a + self._height_b * speed_cmd
        # Clamped even in "current" mode, so a robot that sinks is pulled back
        # up rather than dragging its own target into the floor.
        return height.clamp(self._height_lo, self._height_hi)

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def _latch(self, env_ids: Optional[Tensor], state: RobotState) -> None:
        rows = slice(None) if env_ids is None else env_ids
        anchor = self._root_body_id
        self._anchor_pos[rows] = state.rigid_body_pos[:, anchor]
        self._anchor_rot[rows] = state.rigid_body_rot[:, anchor]

    def reset_rows(self, env_ids: Tensor, state: RobotState) -> None:
        """Reset without sampling a prompt plan -- times and masks are fixed
        here (the registry's clear leaves the parent's optional streams
        hidden)."""
        MimicControl.reset_rows(self, env_ids, state)
        if len(env_ids) == 0:
            return
        if self._height_a is None and self.inputs.reference.has_clips:
            self._measure_height_fit()
        self._latch(env_ids, state)
        self._initialized = True

    def advance(self, state: RobotState) -> Dict[str, Tensor]:
        """Latch the anchor pose and keep the motion clock in range.

        The clip is never the objective here, but MimicControl still queries
        the motion library at the reference times, and the env keeps
        advancing them past the end of the clip once nothing asks for a
        reset. Wrapping keeps every lookup in bounds without teleporting the
        robot.
        """
        logging = MimicControl.advance(self, state)
        self._latch(None, state)
        reference = self.inputs.reference
        if self._initialized and reference.has_clips:
            lengths = reference.lengths(reference.ids).clamp_min(self.inputs.dt)
            wrapped = reference.times.remainder(lengths)
            if bool((wrapped != reference.times).any()):
                all_ids = torch.arange(self.inputs.num_envs, device=self.inputs.device)
                reference.assign(all_ids, times=wrapped)
        if self._initialized and self.config.report_every_steps > 0:
            self._accumulate_tracking(state)
        return logging

    # ------------------------------------------------------------------
    # Tracking readout
    # ------------------------------------------------------------------

    def _accumulate_tracking(self, state: RobotState):
        """Average |command - achieved| per channel, in the heading frame.

        The command is a velocity, so this is the only thing that says whether
        the target roll-out is being followed: the marker spheres show where
        the robot was TOLD to be, not whether it got there.
        """
        anchor = self._root_body_id
        rot = state.rigid_body_rot[:, anchor]
        heading_inv = rotations.calc_heading_quat_inv(rot, True)
        local_vel = rotations.quat_rotate(
            heading_inv, state.rigid_body_vel[:, anchor], True
        )
        achieved = torch.stack(
            [local_vel[:, 0], state.rigid_body_ang_vel[:, anchor, 2], local_vel[:, 1]],
            dim=-1,
        )
        cmd = self._command()
        self._report_abs_err += (achieved - cmd).abs().mean(dim=0)
        self._report_abs_cmd += cmd.abs().mean(dim=0)
        self._report_steps += 1

        if self._report_steps < self.config.report_every_steps:
            return
        err = (self._report_abs_err / self._report_steps).tolist()
        mag = (self._report_abs_cmd / self._report_steps).tolist()
        print(
            "[mm-steering] mean |cmd-achieved| over "
            f"{self._report_steps} steps x {self.inputs.num_envs} envs -- "
            f"forward {err[0]:.3f} m/s (|cmd| {mag[0]:.3f}), "
            f"yaw {err[1]:.3f} rad/s (|cmd| {mag[1]:.3f}), "
            f"lateral {err[2]:.3f} m/s (|cmd| {mag[2]:.3f})",
            flush=True,
        )
        self._report_steps = 0
        self._report_abs_err.zero_()
        self._report_abs_cmd.zero_()

    # ------------------------------------------------------------------
    # Command roll-out
    # ------------------------------------------------------------------

    def _lead_times(self) -> Tensor:
        """Lead times of the conditioned slots, [envs, steps].

        Fixed ladder here. Per-env rather than a bare [steps] vector so a
        subclass can set the deadline from the task -- e.g. scaling it with
        the distance left to run, instead of demanding the same 1 s of a goal
        1 m away and one 8 m away.
        """
        return self._offsets.unsqueeze(0).expand(self.inputs.num_envs, -1)

    def _command(self) -> Tensor:
        """The sibling steering component's published [forward, yaw, lateral].

        command(), not the raw _target: when that component shapes commands
        into the achievable region, the targets must be built from the shaped
        value or the robot is handed one command and scored on another.
        """
        if self._command_source is None:
            self._command_source = steering_command_for(self.inputs)
        return self._command_source.command()

    def _rollout(
        self,
        root_pos: Tensor,
        root_rot: Tensor,
        lead: Tensor,
        cmd: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor]:
        """Integrate the command from the live anchor pose.

        With a constant body-frame velocity (v_f, v_s) and yaw rate w, heading
        is h(t) = h0 + w*t and the world velocity is
            xdot = v_f*cos(h) - v_s*sin(h)
            ydot = v_f*sin(h) + v_s*cos(h)
        which integrates in closed form; the w -> 0 limit is the straight line.

        Args:
            cmd: [rows, 3] command for these rows; None reads every env's.

        Returns:
            Tuple of (target_xy [rows, steps, 2], target_heading [rows, steps]).
        """
        if cmd is None:
            cmd = self._command()
        fwd = cmd[:, 0:1]
        turn = cmd[:, 1:2]
        side = cmd[:, 2:3]

        h0 = rotations.calc_heading(root_rot, True).unsqueeze(-1)  # [rows, 1]
        t = lead  # [rows, steps]
        h = h0 + turn * t  # [rows, steps]

        straight = turn.abs() < _STRAIGHT_EPS
        turn_safe = torch.where(straight, torch.ones_like(turn), turn)
        arc_a = (torch.sin(h) - torch.sin(h0)) / turn_safe
        arc_b = (torch.cos(h) - torch.cos(h0)) / turn_safe
        # w -> 0 limits of the two integrals.
        lin_a = torch.cos(h0) * t
        lin_b = -torch.sin(h0) * t
        a = torch.where(straight, lin_a, arc_a)
        b = torch.where(straight, lin_b, arc_b)

        x = root_pos[:, 0:1] + fwd * a + side * b
        y = root_pos[:, 1:2] - fwd * b + side * a
        return torch.stack([x, y], dim=-1), h

    def _targets(
        self, root_pos: Tensor, root_rot: Tensor, rows
    ) -> Tuple[Tensor, Tensor, Tensor]:
        """The commanded anchor targets of ``rows`` from the given anchor pose.

        Returns:
            (target_pos [n, steps, 3], target_rot [n, steps, 4], lead [n, steps]).
        """
        ground_height = self.inputs.ground_height
        cmd = self._command()[rows]
        lead = self._lead_times()[rows]
        num_rows, num_steps = lead.shape
        target_xy, target_heading = self._rollout(root_pos, root_rot, lead, cmd)

        ground = ground_height(target_xy.reshape(-1, 2)).view(num_rows, num_steps)
        speed_cmd = cmd[:, [0, 2]].norm(dim=-1, keepdim=True)
        current_height = root_pos[:, 2:3] - ground_height(root_pos[:, :2]).view(
            num_rows, 1
        )
        height = self._target_heights(speed_cmd, current_height)  # [n, 1]
        target_pos = torch.cat([target_xy, (ground + height).unsqueeze(-1)], dim=-1)

        up = torch.zeros(num_rows * num_steps, 3, device=root_pos.device)
        up[:, 2] = 1.0
        if self.config.preserve_tilt:
            # Turn the body's CURRENT orientation about world up to the
            # commanded heading. The target then carries the roll and pitch
            # the dog actually has, the way a clip's rigid_body_rot does,
            # instead of also demanding it be perfectly level.
            heading_now = rotations.calc_heading(root_rot, True).unsqueeze(-1)
            delta = (target_heading - heading_now).reshape(-1)
            spin = rotations.quat_from_angle_axis(delta, up, True)
            current = root_rot.unsqueeze(1).expand(-1, num_steps, -1).reshape(-1, 4)
            target_rot = rotations.quat_mul(spin, current, True).view(
                num_rows, num_steps, 4
            )
        else:
            target_rot = rotations.quat_from_angle_axis(
                target_heading.reshape(-1), up, True
            ).view(num_rows, num_steps, 4)
        return target_pos, target_rot, lead

    # ------------------------------------------------------------------
    # Publishing
    # ------------------------------------------------------------------

    def publish(self, env_ids: Optional[Tensor]) -> Dict[str, Any]:
        """Publish the commanded anchor targets as the sparse conditioning.

        ``mimic.*`` still comes from the motion library: the tracking rewards
        and evaluators read it, and nothing in the MaskedMimic prompt does.
        """
        published = MimicControl.publish(self, env_ids)
        rows = slice(None) if env_ids is None else env_ids
        num_steps = self.config.num_masked_future_steps

        root_pos, root_rot = self._anchor_pos[rows], self._anchor_rot[rows]
        target_pos, target_rot, lead = self._targets(root_pos, root_rot, rows)
        num_rows = lead.shape[0]

        # Masked-out bodies are zeroed downstream; they only need to be finite.
        ref_pos = target_pos.unsqueeze(2).repeat(1, 1, self._num_bodies, 1)
        ref_rot = self._identity_quat.view(1, 1, 1, 4).repeat(
            num_rows, num_steps, self._num_bodies, 1
        )
        ref_pos[:, :, self._root_body_id, :] = target_pos
        ref_rot[:, :, self._root_body_id, :] = target_rot

        reference = self.inputs.reference
        motion_times = (
            reference.times[rows]
            if reference.has_clips
            else torch.zeros(num_rows, device=lead.device)
        )
        fields: Dict[str, Tensor] = {
            "ref_pos": ref_pos,
            "ref_rot": ref_rot,
            "target_times": motion_times.unsqueeze(-1) + lead,
            "time_offsets": lead,
            "target_poses_masks": self.masked_mimic_target_poses_masks[rows],
            "target_bodies_masks": self.masked_mimic_target_bodies_masks[rows],
        }
        if self.anchor_translation_mask is not None:
            fields.update(
                anchor_translation_mask=self._anchor_translation_mask[rows],
                anchor_rotation_mask=self._anchor_rotation_mask[rows],
            )
        # The optional clip-driven modalities keep their published layout but
        # stay hidden: no plan is ever sampled, so their registry masks are
        # all False.
        if self.local_stream is not None:
            fields.update(
                self._stream_context(
                    "local_", self.local_stream, motion_times, env_ids
                )
            )
        if self.config.style is not None:
            fields.update(self._query_style_samples(env_ids))
        if self.config.velocity_command is not None:
            # The command itself, as the planar world velocity the modality
            # carries: the roll-out's displacement over its horizon.
            horizon = self.config.velocity_command.horizon_seconds
            end_xy, _ = self._rollout(
                root_pos,
                root_rot,
                torch.full((num_rows, 1), horizon, device=lead.device),
                self._command()[rows],
            )
            fields.update(
                average_velocity=(end_xy[:, 0] - root_pos[:, :2]) / horizon,
                velocity_command_mask=torch.ones(
                    num_rows, 1, dtype=torch.bool, device=lead.device
                ),
            )
        published.update(
            {f"masked_mimic.{name}": value for name, value in fields.items()}
        )
        return published

    # ------------------------------------------------------------------
    # Visualization
    # ------------------------------------------------------------------

    def create_visualization_markers(
        self, headless: bool
    ) -> Dict[str, VisualizationMarkerConfig]:
        """One sphere per conditioned lead time, tracing the commanded arc.

        Replaces the parent's per-body blue/yellow/red spheres: only the
        anchor is conditioned, so there is one target per future step. The
        velocity readouts the user steers by (green direction arrow, spinning
        turn dial) come from the sibling steering component.
        """
        if headless or not self.config.show_target_markers:
            return {}
        return {
            "mm_steering_targets": VisualizationMarkerConfig(
                type="sphere",
                color=(1.0, 0.25, 0.25),
                markers=[
                    MarkerConfig(size="small")
                    for _ in range(self.config.num_masked_future_steps)
                ],
            ),
        }

    def get_markers_state(self, state: RobotState) -> Dict[str, MarkerState]:
        if (
            self.inputs.headless
            or not self.config.show_target_markers
            or not self._initialized
        ):
            return {}
        anchor = self._root_body_id
        target_pos, _, _ = self._targets(
            state.rigid_body_pos[:, anchor],
            state.rigid_body_rot[:, anchor],
            slice(None),
        )
        num_envs, num_steps = self.inputs.num_envs, self.config.num_masked_future_steps
        return {
            "mm_steering_targets": MarkerState(
                translation=target_pos.view(num_envs, -1, 3),
                orientation=self._identity_quat.view(1, 1, 4).repeat(
                    num_envs, num_steps, 1
                ),
            ),
        }


__all__ = ["MaskedMimicSteeringControl", "MaskedMimicSteeringControlConfig"]
