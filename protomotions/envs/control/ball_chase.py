# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0

"""Chase-the-ball task: a red ball, and a dog whose job is to reach it.

Two pieces, deliberately separate:

* ``BallChaseCommandSource`` -- where the ball goes. Extends the ordinary
  random target sampler with the thing that makes it a CHASE rather than a
  waypoint: the ball respawns as soon as the torso gets within the success
  radius, so the task never ends and the robot is always pursuing. Counts
  catches per env.

* ``MaskedMimicGoalControl`` -- where the DOG is told to be. It emits
  MaskedMimic base-link targets directly: the ball, by t+dt_k. No learning.

Going straight to positional targets is the point. MaskedMimic is natively
conditioned on poses-at-times, so routing a goal through a velocity command
and re-integrating it back into positions (which is what the steering harness
does) is a lossy round trip through a representation that cannot express
"be 2 feet from the ball" at all -- and the velocity route needs pursuit gains
to tune, where the direct one needs none: the waypoint ladder saturates at the
goal, so arrival slows by construction.

It is also the format a VLA will emit, which matters for what this is FOR.

Which is why the chase can also be run UNPRIVILEGED (``--unprivileged``): the
demonstrator is then restricted to what a front camera would show it, and when
the ball is not in frame it believes -- correctly, most of the time -- that the
ball is behind, which makes it turn and look. A demonstrator that tracks a ball
through the back of its own head teaches a student that cannot. See
``MaskedMimicGoalControlConfig.fov_deg``.

That split is the point for data collection. The pursuit controller is a
demonstrator: it produces (what the robot sees, where the ball is) ->
(MaskedMimic targets) pairs at whatever scale you want to run envs, which is
exactly the supervision a VLA needs to learn to emit those targets itself.
Swap BallPursuitControl for a learned high-level policy later and the rest of
the task -- ball, success radius, markers, obs, reward -- is unchanged.
"""

import math
from dataclasses import dataclass, field, fields
from typing import Any, Dict, List, Optional, Tuple

import torch
from torch import Tensor

from protomotions.envs.control import command_source as command_sources
from protomotions.envs.control.chase_world import ChaseWorld, ground_heights_of
from protomotions.envs.control.command_source import RandomTargetCommandSourceConfig
from protomotions.envs.control.mimic_control import MimicControl
from protomotions.envs.control.target_control import TargetControlConfig
from protomotions.envs.control.task_inputs import TaskInputs
from protomotions.envs.steering.masked_mimic_command import (
    MaskedMimicSteeringControl,
    MaskedMimicSteeringControlConfig,
)
from protomotions.simulator.base_simulator.config import MarkerState
from protomotions.simulator.base_simulator.simulator_state import RobotState
from protomotions.utils import rotations


# 2 feet, the brief. Kept as a named constant because it is a task definition,
# not a tuning knob.
TWO_FEET_M = 0.6096

# The answer to a throw's question ("can you see a ball?" / "chase the ball").
ANSWER_NONE, ANSWER_YES, ANSWER_NO = 0, 1, 2

# Ball colours by name. Saturated and far apart in hue, so under the scene's
# lighting no two are ever the same few pixels -- the question is which
# colour, and the answer has to be in the picture.
BALL_PALETTE: Dict[str, Tuple[float, float, float]] = {
    "red": (1.0, 0.1, 0.1),
    "green": (0.1, 0.8, 0.15),
    "blue": (0.1, 0.25, 1.0),
    "yellow": (1.0, 0.85, 0.05),
}

# Range bands for the closing-speed readout. An average hides a chase that
# sprints the first four metres and then crawls the last one.
_RANGE_BANDS = [(0.0, 1.0), (1.0, 2.0), (2.0, 4.0), (4.0, 99.0)]

# Bearing-error bands (degrees) for the path-efficiency readout. Efficiency is
# closing rate divided by actual speed: 1.0 is running straight at the ball,
# 0.0 is moving without shortening the gap at all. It separates "slow" from
# "fast but pointed wrong", which a speed number alone cannot -- the chase runs
# at a median 1.86 m/s while the gap closes at ~1.2, so about a third of the
# motion is going somewhere other than the ball.
_BEARING_BANDS = [(0.0, 30.0), (30.0, 60.0), (60.0, 120.0), (120.0, 180.0)]


@dataclass
class BallChaseCommandSourceConfig(RandomTargetCommandSourceConfig):
    """Ball placement: random, and respawned the moment it is caught."""

    _target_: str = (
        "protomotions.envs.control.ball_chase.BallChaseCommandSource"
    )

    # Re-throw distance. Far enough that catching it means travelling, close
    # enough that the robot can actually SEE it -- which is now a measured
    # number rather than a hopeful one. Counting red pixels in recorded
    # camera frames against the ball's true range, for balls geometrically
    # inside the 120 deg frame:
    #
    #     range     detected   median area   width
    #     0-2 m      100.0%      101-607 px   17-50 px
    #     2-3 m      100.0%           48 px     10 px
    #     3-4 m       99.4%           24 px      7 px
    #     4-5 m       92.8%           16 px      6 px
    #     5-6 m       71.5%            8 px      5 px
    #     6-9 m      ~53%             4-5 px     3 px
    #
    # The knee is between 4 and 5 m: a 0.12 m ball subtends 3 px at 7 m and
    # the camera simply does not resolve it. Beyond the cap the demonstrator
    # would be chasing something absent from the student's input. 4 m also
    # sits inside MaskedMimic's trained displacement (p90 2.1 m, p99 5.7 m),
    # so it fixes the "too far, so it just walks" case at the same time.
    # Raise it with --throw-max if you want the range and accept the misses.
    tar_dist_min: float = 2.0
    tar_dist_max: float = 4.0
    # Give up and re-throw if the ball has not been caught in this long. The
    # base class' tar_change_time_* do this; the defaults here are much longer
    # because a chase should be allowed to take a while.
    tar_change_time_min: float = 20.0
    tar_change_time_max: float = 30.0
    # Print catches / mean range / mean time-to-catch every N steps. This is
    # the only thing that distinguishes a dog that is CHASING from one merely
    # wandering near a ball. 0 disables it.
    report_every_steps: int = 250
    # Moving ball. Each throw also draws a velocity -- uniform random
    # direction, speed in [ball_speed_min, ball_speed_max] m/s -- which the
    # ball keeps until it is caught or re-thrown. The dog does not chase the
    # ball's current position: MaskedMimicGoalControl aims at where the ball
    # WILL be when the deadline arrives (an intercept), see _set_deadline.
    # With target_bounds set the ball reflects off the edges; unbounded
    # otherwise.
    moving: bool = False
    ball_speed_min: float = 0.5
    ball_speed_max: float = 2.0
    # A moving ball occasionally changes direction (and speed): a Poisson
    # process with this mean interval in seconds. Each change is a new plan
    # for the dog -- intercept and deadline are re-solved once. 0 disables.
    ball_turn_mean_sec: float = 5.0
    # Leash for a MOVING ball. Rolling at up to ball_speed_max with 20-30 s
    # before the timeout re-throws it, an unbounded ball ends up tens of
    # metres away and invisible -- the cap above only governs where it is
    # THROWN. Past this distance from the robot it is thrown again.
    # None: use tar_dist_max, so "as far as it is ever thrown" is also "as
    # far as it is ever allowed to get". 0 disables.
    leash_m: Optional[float] = None
    # Each throw is a QUESTION as well as a ball. With probability look_frac
    # it asks "can you see a ball?" instead of "chase the red ball": the dog
    # searches, faces the ball when it finds it, answers, holds, and the next
    # throw follows -- no catch. With probability no_ball_frac there is no
    # ball at all (hidden, unseeable, uncatchable): the dog sweeps a full
    # turn and answers no. Without no-ball throws a model learns that the
    # answer is always yes. See MaskedMimicGoalControl._update_answer.
    look_frac: float = 0.0
    no_ball_frac: float = 0.0
    # Several balls, one wanted. Each throw picks the target's colour from
    # these (uniformly); every OTHER colour is also on the ground with
    # probability distractor_prob. The question names the target's colour,
    # so "yes" means THAT ball: a red ball in view answers "can you see a
    # green ball?" with no. One colour is the old single red ball.
    colors: List[str] = field(default_factory=lambda: ["red"])
    distractor_prob: float = 0.5
    # Share of throws whose prompt names no colour ("get the ball"): every
    # ball on the ground is fair game, and the first one the dog sees
    # becomes its target (MaskedMimicGoalControl._lock_any_ball). A no-ball
    # throw of this kind has no balls at all.
    any_color_frac: float = 0.0
    # Share of throws that are a POSE command instead of a ball request
    # ("sit", "beg"): the dog takes the named mocap pose where it stands,
    # holds it, and the next throw follows (poses.GO2_POSES). The balls stay
    # where they fell, as distractors the dog must ignore.
    pose_frac: float = 0.0
    poses: List[str] = field(default_factory=lambda: ["sit", "beg"])
    # Distractors land in the same annulus as the target, at least this far
    # from it and from each other, so no two balls read as one blob.
    distractor_min_sep_m: float = 1.0



class BallChaseCommandSource(command_sources.RandomTargetCommandSource):
    """Random ball placement that respawns on a catch.

    A helper of its TargetControl: its per-env state lives in the control's
    child registry ``ball`` (row reset, snapshot and restore reach it). The
    counters that must survive an episode reset -- catches and the plan /
    throw ids the demonstrator and the recorder key on -- are registered
    ``shared`` (snapshotted, never row-reset), as they never reset in the
    fork either. Registers the control as the chase world's ``ball``.
    """

    config: BallChaseCommandSourceConfig

    def __init__(self, config: BallChaseCommandSourceConfig, control):
        super().__init__(config, control)
        inputs = control.inputs
        n, dev = inputs.num_envs, inputs.device
        self._world = ChaseWorld.of(inputs)
        self._world.register("ball", control)
        state = control.state.child("ball")
        add = state.add

        def counter(name: str) -> Tensor:
            return state.shared(name, torch.zeros(n, dtype=torch.long, device=dev))

        self.catches = counter("catches")
        # Per-env step count since the current ball appeared, so "how long did
        # that catch take" is recoverable for logging and for dataset filtering.
        self.steps_since_throw = add("steps_since_throw", (), torch.long, 0)
        self.last_catch_steps = counter("last_catch_steps")
        self._report_steps = 0
        self._report_catches = 0
        self._report_range_sum = 0.0
        self._report_closing_sum = 0.0
        # Last step's range, for the closing-speed readout (valid once
        # _report_have_prev).
        self._report_prev_range = state.shared(
            "report_prev_range", torch.zeros(n, device=dev)
        )
        self._report_have_prev = False
        self._report_band_sum = [0.0] * len(_RANGE_BANDS)
        self._report_band_n = [0] * len(_RANGE_BANDS)
        self._eff_sum = [0.0] * len(_BEARING_BANDS)
        self._eff_spd = [0.0] * len(_BEARING_BANDS)
        self._eff_n = [0] * len(_BEARING_BANDS)
        self._report_catch_steps = []
        # Ball velocity (m/s, planar); zeros unless config.moving.
        self._tar_vel = add("tar_vel", (2,), torch.float, 0.0)
        # Incremented on every throw AND every direction change. The goal
        # control keys its deadline to this, not to the ball's position, so a
        # moving ball does not restart the deadline every step -- only when
        # the plan genuinely changes.
        self.plan_id = counter("plan_id")
        # Bumped on a throw only (plan_id also bumps on a course change).
        self.throw_id = counter("throw_id")
        # This throw's question and whether it has a ball; see the config.
        self.look = add("look", (), torch.bool, False)
        self.present = add("present", (), torch.bool, True)
        # Set by the goal control once a question has been answered and
        # held: the next step throws again.
        self.rethrow_requested = add("rethrow_requested", (), torch.bool, False)
        # Which colour is wanted (index into config.colors), and where the
        # other colours' balls lie (per colour slot; the target's slot unused).
        k = len(config.colors)
        self.color = add("color", (), torch.long, 0)
        self.others_pos = add("others_pos", (k, 2), torch.float, 0.0)
        self.others_on = add("others_on", (k,), torch.bool, False)
        # This throw's pose command: an index into config.poses, -1 for none.
        self.pose = add("pose", (), torch.long, -1)
        # "get the ball": no colour named yet (any_mode), and whether the
        # dog has picked one (locked).
        self.any_mode = add("any_mode", (), torch.bool, False)
        self.locked = add("locked", (), torch.bool, False)

    # ------------------------------------------------------------------
    # Draws
    # ------------------------------------------------------------------

    def _rand(self, num: int) -> Tensor:
        inputs = self.control.inputs
        return torch.rand(num, device=inputs.device, generator=inputs.generator)

    def _randint(self, high: int, num: int) -> Tensor:
        inputs = self.control.inputs
        return torch.randint(
            0, high, (num,), device=inputs.device, generator=inputs.generator
        )

    # ------------------------------------------------------------------
    # Throws
    # ------------------------------------------------------------------

    def reset(self, env_ids: Tensor, anchor_pos: Tensor, anchor_rot: Tensor) -> None:
        super().reset(env_ids, anchor_pos, anchor_rot)
        self.steps_since_throw[env_ids] = 0

    def throw(self, env_ids: Tensor, root_pos: Tensor, root_rot: Tensor) -> None:
        """Throw again for ``env_ids`` from their root poses (rows of env_ids)."""
        if len(env_ids) == 0:
            return
        self._set_random_target(env_ids, root_pos, root_rot)

    def _throw_from(self, env_ids: Tensor, state: RobotState) -> None:
        anchor = self.control.inputs.robot.anchor_body_index
        self.throw(
            env_ids,
            state.rigid_body_pos[env_ids, anchor],
            state.rigid_body_rot[env_ids, anchor],
        )

    def _set_random_target(
        self, env_ids: Tensor, root_pos: Tensor, root_rot: Tensor
    ) -> None:
        """A throw: place the ball (base behaviour), then give it a velocity."""
        super()._set_random_target(env_ids, root_pos, root_rot)
        self.plan_id[env_ids] += 1
        self.throw_id[env_ids] += 1
        self.rethrow_requested[env_ids] = False
        num = len(env_ids)
        self.look[env_ids] = self._rand(num) < self.config.look_frac
        self.present[env_ids] = self._rand(num) >= self.config.no_ball_frac
        self.any_mode[env_ids] = self._rand(num) < self.config.any_color_frac
        is_pose = self._rand(num) < self.config.pose_frac
        which = self._randint(max(len(self.config.poses), 1), num)
        self.pose[env_ids] = torch.where(is_pose, which, torch.full_like(which, -1))
        # A pose command is neither a question nor a colour request.
        self.look[env_ids] &= ~is_pose
        self.any_mode[env_ids] &= ~is_pose
        # A request typed by a person (VLA driving): every throw asks it.
        force_look = getattr(self, "force_look", None)
        force_color = getattr(self, "force_color", None)
        if force_look is not None:
            self.look[env_ids] = bool(force_look)
        if force_color is not None:
            self.any_mode[env_ids] = force_color < 0
        force_pose = getattr(self, "force_pose", None)
        if force_pose is not None:
            self.pose[env_ids] = int(force_pose)
            if force_pose >= 0:
                self.look[env_ids] = False
                self.any_mode[env_ids] = False
        # A new question gets a new-looking room (SimulatorConfig.rooms).
        self._world.randomize_rooms(env_ids)
        self.locked[env_ids] = False
        self._scatter_colors(env_ids, root_pos[:, :2])
        # "no ball" for a colourless prompt means no ball of ANY colour.
        empty = env_ids[self.any_mode[env_ids] & ~self.present[env_ids]]
        self.others_on[empty] = False
        if not self.config.moving:
            self._tar_vel[env_ids] = 0.0
            return
        self._sample_velocity(env_ids)
        # An absent ball does not roll: nothing for a leash to re-throw.
        self._tar_vel[env_ids] *= self.present[env_ids].float().unsqueeze(-1)

    def _scatter_colors(self, env_ids: Tensor, center: Tensor) -> None:
        """Pick the wanted colour and lay the distractors down around the dog
        (``center``: the dog's planar position, one row per env of env_ids)."""
        k = len(self.config.colors)
        num = len(env_ids)
        self.color[env_ids] = self._randint(k, num)
        force_color = getattr(self, "force_color", None)
        if force_color is not None and force_color >= 0:
            self.color[env_ids] = int(force_color)
        self.others_on[env_ids] = False
        if k < 2:
            return
        target = self.control.tar_pos[env_ids, :2]
        lo = max(self.config.tar_dist_min, self.control.config.tar_proximity_threshold)
        hi = max(self.config.tar_dist_max, lo)
        placed = [target]
        for slot in range(k):
            on = (self._rand(num) < self.config.distractor_prob) & (
                self.color[env_ids] != slot
            )
            # A few tries at a spot clear of every ball already down.
            best = None
            for _ in range(8):
                dist = lo + self._rand(num) * (hi - lo)
                ang = self._rand(num) * 2 * math.pi
                cand = center + torch.stack([dist * torch.cos(ang), dist * torch.sin(ang)], -1)
                cand = self._clamp_to_room(cand, env_ids)
                clear = torch.stack(
                    [torch.linalg.norm(cand - p, dim=-1) for p in placed], -1
                ).min(-1).values >= self.config.distractor_min_sep_m
                best = cand if best is None else torch.where(clear.unsqueeze(-1), cand, best)
                if bool(clear.all()):
                    break
            self.others_pos[env_ids, slot] = best
            self.others_on[env_ids, slot] = on
            placed.append(torch.where(on.unsqueeze(-1), best, target))

    def retarget(self, env_ids: Tensor, slots: Tensor) -> None:
        """Make the ball in colour slot `slots` the target ("get the ball").

        The old target -- if it was on the ground -- stays where it was, as
        that colour's distractor. Not a throw: plan_id is left alone, so the
        recorder keeps the episode going; the goal control re-plans because
        acquiring a ball changes its belief.
        """
        if len(env_ids) == 0:
            return
        old = self.color[env_ids]
        old_xy = self.control.tar_pos[env_ids, :2].clone()
        new_xy = self.others_pos[env_ids, slots]
        self.control.tar_pos[env_ids, :2] = new_xy
        self.others_pos[env_ids, old] = old_xy
        self.others_on[env_ids, old] = self.present[env_ids]
        self.others_on[env_ids, slots] = False
        self.color[env_ids] = slots
        self.present[env_ids] = True
        self._tar_vel[env_ids] = 0.0
        self.control._update_target_heights(env_ids)

    def _room_bounds(self) -> Optional[Tensor]:
        """[N, 4] (x_lo, x_hi, y_lo, y_hi) of each env's room floor, or None.

        With SimulatorConfig.rooms every ball stays inside its own room,
        a ball-width in from the edge.
        """
        return self._world.room_bounds(0.3)

    def _clamp_to_room(self, xy: Tensor, env_ids: Tensor) -> Tensor:
        bounds = self._room_bounds()
        if bounds is None:
            return xy
        b = bounds[env_ids]
        return torch.stack(
            [torch.maximum(torch.minimum(xy[:, 0], b[:, 1]), b[:, 0]),
             torch.maximum(torch.minimum(xy[:, 1], b[:, 3]), b[:, 2])], dim=-1
        )

    def color_name(self) -> List[str]:
        """The wanted colour's name, per env."""
        names = self.config.colors
        return [names[i] for i in self.color.tolist()]

    def marker_slots(self):
        """(name, rgb, xy [N, 2], shown [N]) per colour, for TargetControl.

        The wanted colour's slot is the target itself -- shown when this
        throw has one -- and every other slot is that colour's distractor.
        """
        slots = []
        target = self.control.tar_pos[:, :2]
        for i, name in enumerate(self.config.colors):
            wanted = self.color == i
            xy = torch.where(wanted.unsqueeze(-1), target, self.others_pos[:, i])
            shown = torch.where(wanted, self.present, self.others_on[:, i])
            slots.append((name, BALL_PALETTE[name], xy, shown))
        return slots

    def _sample_velocity(self, env_ids: Tensor) -> None:
        num = len(env_ids)
        speed = self.config.ball_speed_min + self._rand(num) * max(
            self.config.ball_speed_max - self.config.ball_speed_min, 0.0
        )
        angle = self._rand(num) * 2 * torch.pi
        self._tar_vel[env_ids, 0] = speed * torch.cos(angle)
        self._tar_vel[env_ids, 1] = speed * torch.sin(angle)

    def _advance_ball(self, state: RobotState) -> None:
        """Integrate the moving ball one control step; sometimes change course."""
        control = self.control
        inputs = control.inputs
        if self.config.ball_turn_mean_sec > 0:
            p = inputs.dt / self.config.ball_turn_mean_sec
            turn = self._rand(inputs.num_envs) < p
            ids = turn.nonzero(as_tuple=False).flatten()
            if len(ids) > 0:
                self._sample_velocity(ids)
                self._tar_vel[ids] *= self.present[ids].float().unsqueeze(-1)
                self.plan_id[ids] += 1   # the dog must re-solve its intercept
        control.tar_pos[:, :2] += self._tar_vel * inputs.dt
        leash = self.config.leash_m
        if leash is None:
            leash = self.config.tar_dist_max
        if leash > 0:
            gone = (
                torch.linalg.norm(
                    control.tar_pos[:, :2] - state.root_pos[:, :2], dim=-1
                )
                > leash
            )
            ids = gone.nonzero(as_tuple=False).flatten()
            if len(ids) > 0:
                self._throw_from(ids, state)
        if self._target_bounds is not None:
            x_min, x_max, y_min, y_max = self._target_bounds
            pos = control.tar_pos
            for axis, (lo, hi) in enumerate(((x_min, x_max), (y_min, y_max))):
                out = (pos[:, axis] < lo) | (pos[:, axis] > hi)
                self._tar_vel[out, axis] = -self._tar_vel[out, axis]
                pos[:, axis] = pos[:, axis].clamp(lo, hi)
        rooms = self._room_bounds()
        if rooms is not None:
            pos = control.tar_pos
            for axis in (0, 1):
                lo, hi = rooms[:, 2 * axis], rooms[:, 2 * axis + 1]
                out = (pos[:, axis] < lo) | (pos[:, axis] > hi)
                self._tar_vel[out, axis] = -self._tar_vel[out, axis]
                pos[:, axis] = torch.maximum(torch.minimum(pos[:, axis], hi), lo)
        control._update_target_heights(
            torch.arange(inputs.num_envs, device=inputs.device)
        )

    def advance(self, state: RobotState) -> None:
        # Timeout re-throw (the base class' behaviour).
        super().advance(state)
        if self.config.moving:
            self._advance_ball(state)

        self.steps_since_throw += 1
        asked = self.rethrow_requested.nonzero(as_tuple=False).flatten()
        if len(asked) > 0:
            self.steps_since_throw[asked] = 0
            self._throw_from(asked, state)
        rng = self.control.distance_to_target()
        self._report(rng, state)
        # A question is not a chase, and a ball that is not there cannot be
        # caught: both end by being answered instead.
        caught = (
            (rng <= self.control.config.tar_proximity_threshold)
            & self.present
            & ~self.look
            & (self.pose < 0)
        )
        ids = caught.nonzero(as_tuple=False).flatten()
        if len(ids) == 0:
            return
        self.catches[ids] += 1
        self.last_catch_steps[ids] = self.steps_since_throw[ids]
        self._report_catch_steps.extend(self.steps_since_throw[ids].tolist())
        self._report_catches += len(ids)
        self.steps_since_throw[ids] = 0
        self._throw_from(ids, state)

    def _accumulate_efficiency(self, rate: Tensor, sane: Tensor, state: RobotState) -> None:
        """How much of the dog's motion actually shortens the gap, by bearing.

        High speed with a low closing rate means it is running hard in the
        wrong direction -- arcing toward the ball rather than pivoting and
        then sprinting. Speed alone cannot tell those apart.
        """
        speed = state.root_vel[:, :2].norm(dim=-1)
        delta = self.control.tar_pos[:, :2] - state.root_pos[:, :2]
        heading = rotations.calc_heading(state.root_rot, True)
        goal_heading = torch.atan2(delta[:, 1], delta[:, 0])
        bearing = torch.rad2deg(
            torch.atan2(
                torch.sin(goal_heading - heading),
                torch.cos(goal_heading - heading),
            ).abs()
        )
        moving = sane & (speed > 0.2)
        for i, (lo, hi) in enumerate(_BEARING_BANDS):
            m = moving & (bearing >= lo) & (bearing < hi)
            if bool(m.any()):
                self._eff_sum[i] += float((rate[m] / speed[m]).sum())
                self._eff_spd[i] += float(speed[m].sum())
                self._eff_n[i] += int(m.sum())

    def _report(self, rng: Tensor, state: RobotState) -> None:
        every = self.config.report_every_steps
        if every <= 0:
            return
        dt = self.control.inputs.dt
        self._report_steps += 1
        self._report_range_sum += float(rng.mean())
        # Closing speed: how fast the gap to the ball is actually shrinking.
        # This is the number that separates "running" from "taking its
        # time", and a dog merely moving cannot fake it. Re-throws are
        # dropped: a respawn jumps the range and would read as a huge
        # negative closing rate.
        if self._report_have_prev:
            rate = (self._report_prev_range - rng) / dt
            sane = rate.abs() < 10.0
            if bool(sane.any()):
                self._report_closing_sum += float(rate[sane].mean())
            for i, (lo, hi) in enumerate(_RANGE_BANDS):
                m = sane & (rng >= lo) & (rng < hi)
                if bool(m.any()):
                    self._report_band_sum[i] += float(rate[m].sum())
                    self._report_band_n[i] += int(m.sum())
            self._accumulate_efficiency(rate, sane, state)
        self._report_prev_range.copy_(rng)
        self._report_have_prev = True
        if self._report_steps < every:
            return
        n_env = self.control.inputs.num_envs
        secs = self._report_steps * dt
        per_min = self._report_catches / max(secs, 1e-6) / n_env * 60.0
        ttc = self._report_catch_steps
        ttc_s = (sum(ttc) / len(ttc) * dt) if ttc else float("nan")
        print(
            f"[ball-chase] {self._report_catches} catches in {secs:.0f}s x "
            f"{n_env} dogs ({per_min:.1f}/min/dog), mean range "
            f"{self._report_range_sum / self._report_steps:.2f} m, mean "
            f"closing speed "
            f"{self._report_closing_sum / self._report_steps:.2f} m/s, mean "
            f"time-to-catch {ttc_s:.1f} s",
            flush=True,
        )
        bands = "  ".join(
            (f"{lo:g}-{hi:g}m {self._report_band_sum[i]/self._report_band_n[i]:5.2f}"
             if self._report_band_n[i] else f"{lo:g}-{hi:g}m    --")
            for i, (lo, hi) in enumerate(_RANGE_BANDS)
        )
        print(f"[ball-chase]   closing m/s by range: {bands}", flush=True)
        eff = "  ".join(
            (f"{lo:g}-{hi:g}deg eff {self._eff_sum[i]/self._eff_n[i]:+.2f} "
             f"spd {self._eff_spd[i]/self._eff_n[i]:.2f}"
             if self._eff_n[i] else f"{lo:g}-{hi:g}deg --")
            for i, (lo, hi) in enumerate(_BEARING_BANDS)
        )
        print(f"[ball-chase]   by bearing: {eff}", flush=True)
        self._eff_sum = [0.0] * len(_BEARING_BANDS)
        self._eff_spd = [0.0] * len(_BEARING_BANDS)
        self._eff_n = [0] * len(_BEARING_BANDS)
        self._report_steps = 0
        self._report_catches = 0
        self._report_range_sum = 0.0
        self._report_closing_sum = 0.0
        self._report_band_sum = [0.0] * len(_RANGE_BANDS)
        self._report_band_n = [0] * len(_RANGE_BANDS)
        self._report_catch_steps = []

    def _sample_heading_relative_target(
        self, env_ids: Tensor, root_pos: Tensor, root_rot: Tensor
    ) -> None:
        """Throw the ball to an annulus around the robot, not a disc.

        The base sampler draws the distance from U(0, tar_dist_max), so a
        meaningful share of throws land inside the success radius and are
        caught instantly -- the robot would "win" without moving, and a
        dataset built from it would be mostly standing still.
        """
        num = len(env_ids)
        device = self.control.inputs.device
        tar_pos = self.control.tar_pos
        lo = max(self.config.tar_dist_min, self.control.config.tar_proximity_threshold)
        dist = lo + self._rand(num) * max(self.config.tar_dist_max - lo, 0.0)
        angle = self._rand(num) * 2 * torch.pi

        local = torch.zeros(num, 3, device=device)
        local[:, 0] = dist * torch.cos(angle)
        local[:, 1] = dist * torch.sin(angle)
        heading_rot = rotations.calc_heading_quat(root_rot, w_last=True)
        world = rotations.quat_rotate(heading_rot, local, w_last=True)
        tar_pos[env_ids, :2] = root_pos[:, :2] + world[:, :2]

        if self._target_bounds is not None:
            x_min, x_max, y_min, y_max = self._target_bounds
            tar_pos[env_ids, 0] = tar_pos[env_ids, 0].clamp(x_min, x_max)
            tar_pos[env_ids, 1] = tar_pos[env_ids, 1].clamp(y_min, y_max)
        tar_pos[env_ids, :2] = self._clamp_to_room(tar_pos[env_ids, :2], env_ids)
        self.control._update_target_heights(env_ids)


def ball_chase_target_config(
    success_radius: float = TWO_FEET_M,
    throw_min: float = 2.0,
    throw_max: float = 4.0,
    moving: bool = False,
    ball_speed_min: float = 0.5,
    ball_speed_max: float = 2.0,
    ball_turn_mean_sec: float = 5.0,
    look_frac: float = 0.0,
    no_ball_frac: float = 0.0,
    colors: Optional[List[str]] = None,
    distractor_prob: float = 0.5,
    any_color_frac: float = 0.0,
    pose_frac: float = 0.0,
    poses: Optional[List[str]] = None,
) -> TargetControlConfig:
    """A red ball, caught at success_radius, re-thrown on every catch."""
    return TargetControlConfig(
        tar_proximity_threshold=success_radius,
        marker_color=(1.0, 0.1, 0.1),
        marker_size="huge",
        # A real prim per env so the ball casts a shadow (instancer markers
        # do not under RTX). The chase runs at viewer env counts.
        marker_cast_shadows=True,
        # The ball is the one thing in this scene the robot is supposed to
        # see, so it is the one marker allowed into camera frames.
        marker_camera_visible=True,
        # "huge" is a 0.12 m radius; rest the ball on the ground (visual only,
        # the catch test uses the planar target position).
        marker_z_offset=0.12,
        proximity_planar=True,
        # The chase is the task; falling over is failure, but wandering is not.
        enable_fall_termination=False,
        command_source=BallChaseCommandSourceConfig(
            tar_dist_min=throw_min,
            tar_dist_max=throw_max,
            moving=moving,
            ball_speed_min=ball_speed_min,
            ball_speed_max=ball_speed_max,
            ball_turn_mean_sec=ball_turn_mean_sec,
            look_frac=look_frac,
            no_ball_frac=no_ball_frac,
            colors=list(colors or ["red"]),
            distractor_prob=distractor_prob,
            any_color_frac=any_color_frac,
            pose_frac=pose_frac,
            poses=list(poses or ["sit", "beg"]),
        ),
    )


@dataclass
class MaskedMimicGoalControlConfig(MaskedMimicSteeringControlConfig):
    """MaskedMimic conditioning that points the dog at a goal position.

    The target IS the ball, at each conditioned lead time, facing it. That is
    the whole rule. No speed cap, no waypoint ladder, no bearing dead band, no
    yaw-rate ramp: give the policy the position and the time and let it work
    out how fast to run and how to turn (Eric, 2026-09-20 -- an earlier
    version had all four and the dog crawled a wide arc, because each one was
    another place for me to quietly throttle it).

    Approach still slows on its own: the target is re-anchored every step, so
    as the dog closes, the remaining distance -- and with it the speed the
    target implies -- shrinks to nothing.

    Attributes:
        target_component: Key of the TargetControl holding the ball. Kept
            for older bundles: the ball is the chase world's "ball" (the
            one TargetControl a BallChaseCommandSource is built in).
        stop_distance: How far short of the ball to aim. Default 0: aim AT the
            ball and let the two-foot success radius be tripped on the way in.
            Aiming at the boundary asks the dog to stop exactly on the
            threshold and parks it just outside -- measured, mean range stuck
            at 1.2-2.8 m against 4.4-5.3 m when aiming at the ball.
        max_speed: The robot's top speed, used ONLY to turn a distance into
            a deadline: horizon = |bearing| / max_yaw_rate + range / max_speed
            (see _set_deadline; max_yaw_rate defaults to the corpus p99 yaw
            rate, measured alongside this). Not a cap -- nothing
            clamps what the dog attempts, and it may beat the deadline or miss
            it. Using the TOP speed rather than a comfortable one is the point
            (Eric): it makes the deadline the most urgent one physics allows,
            so the instruction is "get there as fast as you can" rather than
            "amble over". None measures it from the corpus (p99 of root speed
            -- 2.44 m/s on the go2, against a 2.60 m/s fastest clip mean and a
            4.10 m/s single-frame spike), which keeps it robot-agnostic.
        min_horizon_sec: Numerical guard only -- it keeps the deadline off
            zero so nothing divides by it. NOT a brake. At 0.05 s it sits
            below the p10 of the nearest lead time the policy trained on, so
            the implied speed holds at top speed the whole way in and the dog
            runs AT the ball instead of easing off. The old 0.5 s floor was a
            deceleration ramp in disguise: inside 1.2 m the implied speed
            became range/0.5 and decayed to nothing (Eric: "no deceleration
            ramp!!!"). The dog does not need to STOP at the ball, it needs to
            REACH it -- the ball is re-thrown the instant it does.
        max_horizon_sec: Ceiling on the deadline. Working mimic playback sits
            far further out than a fixed ladder suggests -- measured in steady
            state, the furthest slot has a median of 5.54 s and a p90 of
            22.2 s, and only 21.9% of all lead times are under 1 s. 15 s is
            comfortably inside that.
    """

    _target_: str = "protomotions.envs.control.ball_chase.MaskedMimicGoalControl"

    target_component: str = "ball"
    stop_distance: float = 0.0
    max_speed: Optional[float] = None
    max_yaw_rate: Optional[float] = None
    # How many conditioned slots carry a target. 1 gives the endpoint only,
    # which leaves the PACE undetermined: "be at X in 2 s" is satisfied just
    # as well by ambling there in 2 s as by sprinting and waiting, so nothing
    # prefers a natural gait (Eric: even after turning it "often moves slowly
    # to the target in an unantural way"). More than one pins where the dog
    # should be ALONG the way, and two positions at two times ARE a velocity
    # -- which is how mimic playback never leaves the pace open.
    visible_targets: int = 1
    # Bearing gate on the POSITION target only; the rotation target always
    # faces the ball. Measured, the dog's motion is counterproductive when the
    # ball is behind it:
    #
    #     bearing        efficiency   speed
    #     0-30 deg         +0.94      2.02
    #     30-60 deg        +0.78      1.44
    #     60-120 deg       +0.25      1.10
    #     120-180 deg      -0.64      1.35   <- running AWAY at 1.35 m/s
    #
    # Efficiency is closing rate over speed. Negative means it drives forward
    # and curves round instead of pivoting, so a position commanded BEHIND the
    # dog produces velocity pointing away from it. Holding the position target
    # near the robot while the bearing is large deletes that instruction: only
    # the facing stays live, so the dog pivots, and the position extends toward
    # the ball as it comes round.
    #
    # This is structurally the cos(bearing) scale Eric cut earlier, but that
    # was framed as a speed throttle and tested under an impossible deadline.
    # It is not a throttle: at 120-180 deg the useful speed is already
    # negative. Set position_gate_zero_deg <= position_gate_full_deg to
    # disable it.
    # How much of a turn must be finished BEFORE running, as a function of
    # bearing. A ball behind has to be turned to on the spot; one 45 deg off
    # can be turned into gradually, while running (Eric).
    #
    # The gate scales TWO things together, and that is the point. Gating only
    # the position (measured, earlier) made things WORSE: the deadline stayed
    # at turn+run, so the instruction became "be here, facing the ball, in 3
    # seconds", which invites loitering -- and the dog wandered forward
    # instead. Gating the deadline too makes a large bearing mean "pivot, and
    # you have |bearing|/top_yaw to do it": 0.89 s for 180 deg on the go2.
    #
    # Staging then falls out by itself: the short pivot-only deadline expires,
    # a new one is set from the now-smaller bearing, and it carries more of
    # the run each time.
    #
    # DISABLED by default (zero <= full). Measured three ways against the
    # ungated build, on one checkpoint:
    #
    #                              catches   0-30   30-60  60-120  120-180
    #     ungated                  13.6/min  +0.87  +0.61  +0.11   -0.66
    #     position gated only      13.4/min  +0.96  +0.78  +0.15   -0.88
    #     turn-first (both gated)  13.3/min  +0.91  +0.72  +0.30   -0.82
    #
    # Gating buys efficiency in the middle bands and costs speed everywhere,
    # netting the same catch rate -- and it never produced the pivot it was
    # built for: 120-180 deg stays strongly negative under all three. Even
    # with the position target sitting on the robot AND a 0.89 s pivot-only
    # deadline, an instruction saying nothing but "turn, now", the dog still
    # drives away at ~1.1 m/s. That motion is the policy's own prior and no
    # reshaping of the target reaches it.
    #
    # Ungated is also what Eric judged in the viewer: "pretty good... it only
    # makes mistakes sometimes". Naturalness is the criterion here and the
    # catch-rate metric cannot see it.
    #
    # full: at or below this bearing the run is fully in the budget and the
    #       position target reaches the ball.
    # zero: at or above it neither is -- a pure pivot.
    # Set zero > full to enable.
    position_gate_full_deg: float = 45.0
    position_gate_zero_deg: float = 0.0
    min_horizon_sec: float = 0.05
    max_horizon_sec: float = 15.0

    # ------------------------------------------------------------------
    # Unprivileged sight: what the dog would actually know from a camera
    # ------------------------------------------------------------------
    # The chase as shipped is PRIVILEGED -- the ball's position is read
    # straight out of the simulator, including when it is behind the robot.
    # A go2 cannot see behind itself, and a VLA watching its front camera
    # will not be handed that either, so a demonstrator trained on
    # privileged targets teaches a behaviour the student cannot reproduce:
    # the moment the ball leaves the frame the expert keeps tracking it and
    # the student has nothing to track it with.
    #
    # fov_deg > 0 takes the truth away. The ball is KNOWN only while it
    # falls inside a forward cone of this total width (yaw only -- the
    # camera is modelled as a heading-frame wedge, not a pinhole: pitch and
    # roll do not gate it, and nothing occludes). Outside it the dog holds
    # a BELIEF instead, and the belief is the one a dog actually acts on:
    # if I cannot see it, it is behind me. That belief is a position target
    # behind the robot, so the existing machinery turns it into a pivot,
    # and pivoting sweeps the camera -- the search falls out of the belief
    # rather than being a separate mode with its own controller.
    #
    # 0 disables all of this and restores the privileged chase exactly.
    fov_deg: float = 0.0
    # How far the ball can be recognised at all. 0 = unlimited (the cone is
    # then the only gate).
    sight_range_m: float = 0.0
    # Where the eye is. A camera is not at the root: the go2's lens sits
    # 0.33 m ahead of base_link, and testing the cone from the root instead
    # of the lens quietly lies at the edges. Measured against 3600 recorded
    # frames: every single acquisition the camera could not corroborate was
    # at 55-60 deg from the root, which parallax puts at 59-67 deg from the
    # lens -- outside a 120 deg frame. Moving the test to the lens took
    # "the demonstrator can see it but the camera cannot" from 0.9% of
    # frames to 0.00%. Control stays rooted at the root; only SIGHT moves.
    sight_forward_m: float = 0.0
    # And how far above the root it is: the projection needs the full lens
    # position, or a ball near the frame's top/bottom edge is misjudged.
    sight_up_m: float = 0.0
    # The frame's width / height. 0 keeps the yaw-only wedge above. > 0
    # tests sight the way the camera renders it: the ball projected through
    # a level pinhole of fov_deg across, riding the FULL body pose -- so a
    # rolled or pitched dog sees what its camera sees, including a ball the
    # wedge would call out of view, and the frame's top and bottom gate too.
    sight_aspect: float = 0.0
    # The ball's radius: a ball whose centre is just outside the frame is
    # still partly on screen, and is counted seen while a clear cap of it is.
    ball_radius_m: float = 0.12
    # Name of a CameraEye component. Set, the ball is known only while it is
    # inside the eye's window -- what the student is actually shown -- and
    # not merely somewhere in the full frame. Needs sight_aspect > 0.
    eye_component: Optional[str] = None
    # Name of an onboard camera that also renders distance_to_camera. Set,
    # a ball is only seen if nothing is drawn in front of it at its pixel --
    # a box, a wall, another ball. Geometry alone cannot know that once the
    # scene has things in it (SimulatorConfig.rooms). None: no occlusion.
    sight_camera: Optional[str] = None
    # How much nearer than the ball's surface the rendered depth may be and
    # still count as the ball itself (m): absorbs the frame being one
    # control step older than the pose it is tested against.
    occlusion_tolerance_m: float = 0.15
    # Searching is a SWEEP IN PLACE: the dog turns one way, steadily, until
    # the ball enters the frame. It does not travel.
    #
    # The first version of this put a believed ball behind the robot and let
    # the ordinary machinery chase it, which was wrong in a way worth
    # recording: the deadline budgets turn PLUS run, so once the dog came
    # round and still saw nothing, it ran at a point it had invented, in a
    # direction chosen by where it happened to be facing when it lost sight
    # (Eric: "if it faces that target and doesn't see the ball then it runs
    # the wrong direction"). Searching by moving also makes the problem
    # harder -- it changes the bearing to everything it has not looked at
    # yet, and a ball can be carried out of range by the search for it.
    #
    # A sweep has no such failure. The position target stays on the robot,
    # so the only live instruction is "face this way by then", and the leg
    # is a pure pivot. Each leg turns search_turn_deg further in the SAME
    # direction -- the side the ball was last seen leaving, and otherwise
    # left -- so consecutive legs compose into one continuous rotation that
    # covers every bearing rather than rocking back and forth. 90 deg is
    # short enough that the dog never finishes a leg and stands waiting,
    # and long enough to read as a decisive turn.
    search_turn_deg: float = 90.0
    # Which way to sweep. The obvious signal -- the side the ball was last
    # seen leaving -- is the one thing we cannot use: ACT refuses
    # n_obs_steps != 1, so the student sees a single frame, and two frames
    # with no ball in them look identical whichever side it left by. Giving
    # them opposite labels trains an L1 regressor towards the average of
    # left and right, which is standing still.
    #
    # The dog's own WEIGHT is observable (Eric). A go2 has foot force
    # sensors, they are in observation.state, and load already favours one
    # side when it is mid-stride -- so "turn the way you are already
    # leaning" is both a function of the input and the cheaper turn
    # biomechanically. It carries no information about where the BALL is,
    # which is fine: nothing does. Its job is to make the choice consistent
    # rather than lucky, and the turn then sustains its own lean, so the
    # sweep holds its direction once it starts.
    #
    # Set false to fall back to the last side the ball was seen leaving --
    # faster, and correct only for a student with memory.
    search_follows_lean: bool = True
    # How fast to sweep. A search turned at the dog's top yaw rate is a
    # search run blind: the VLA that has to do the seeing will be sampling at
    # vla_hz, and between two of its frames the whole scene rotates by
    # (yaw rate / vla_hz). At the corpus top yaw of ~3.2 rad/s that is 18 deg
    # a frame, which is a lot of apparent motion to detect a small ball
    # across -- and the answer it returns is already that stale by the time
    # it acts on it. So the SEARCH leg is budgeted at a deliberate rate
    # instead of the top one:
    #
    #     search yaw = search_deg_per_frame * vla_hz
    #
    # 10 deg at 10 Hz = 100 deg/s, which holds any bearing inside a 120 deg
    # cone for 1.2 s -- 12 frames to notice a ball in, against 6 at top yaw,
    # and consecutive frames overlap by more than 90% of the cone. A 90 deg
    # leg therefore takes 0.9 s, and a full revolution 3.6 s.
    #
    # The budget is the only thing that sets pace here (there is no rate
    # limiter anywhere): a longer deadline for the same turn IS a slower
    # turn, which is exactly how the slow-turn bug worked in reverse. Clamped
    # to the top yaw rate, since budgeting faster than the robot can pivot
    # just makes the deadline unmeetable. Only the search is slowed -- the
    # moment the ball is acquired the chase re-plans at full speed.
    vla_hz: float = 10.0
    search_deg_per_frame: float = 10.0
    # A search turn walks a tight circle, the way the corpus dogs turn
    # slowly -- not a pivot on the spot. The corpus's slow turns (738 s under
    # 0.6 m/s and over 30 deg/s): median 63 deg/s, creeping forward at
    # 0.17 m/s, drifting 0.07 m/s into the turn. The dog creeps less than
    # the chord it is shown, so this is set by what it DOES: 0.23 m gave
    # 0.09 m/s, 0.4 m gave 0.28 m/s; 0.3 m lands on the corpus. 0 pivots.
    search_turn_radius_m: float = 0.3
    # Answering (BallChaseCommandSourceConfig.look_frac / no_ball_frac). A
    # question is answered "yes" the moment the ball is seen, and "no" once
    # the dog has turned no_ball_sweep_deg without seeing it -- a full turn,
    # every bearing looked at. A "look" question then holds this long
    # (facing the ball, or standing where it gave up) before the next throw;
    # a chase that answers "no" does the same, while a chase that answers
    # "yes" runs on to the catch.
    no_ball_sweep_deg: float = 360.0
    answer_hold_sec: float = 1.5
    # Pose commands (BallChaseCommandSourceConfig.pose_frac): reach the pose
    # in this long (split across its chain), then hold it before the next throw.
    pose_reach_sec: float = 1.5
    pose_hold_sec: float = 2.0
    # A pose throw first stops the dog where it is (trunk only, like the
    # start of a search) for this long, then anchors the pose where it
    # actually came to rest. Folding into a sit from a 2.75 m/s run tumbles
    # it (measured: nose-down -63 deg).
    pose_settle_sec: float = 1.0
    # Which bodies a pose conditions besides the trunk (position AND
    # orientation for the trunk), and whether their orientations too. Every
    # conditionable leg body, positioned AND oriented: with only the four
    # feet' positions, a dog up in a beg ignored every target pulling its
    # paws down -- it would not drop back to the sit (16 of 51 did), and then
    # reared and fell when told to get up. With the legs' orientations, 64 of
    # 64 begged, dropped and stood (measured 2026-09-30).
    pose_bodies: List[str] = field(
        default_factory=lambda: [
            f"{leg}_{part}" for leg in ("FL", "FR", "RL", "RR")
            for part in ("thigh", "calf", "foot")
        ]
    )
    pose_rotations: bool = True


@dataclass
class GoalConditioning:
    """The six global-target names MaskedMimic is conditioned on, as values.

    What the demonstrator (or a driver on top of it) hands the prior in one
    step; the recorder's action label is made from it
    (``lerobot_recorder.masked_targets``). ``ref_pos`` [N, steps, bodies, 3]
    and ``ref_rot`` [.., 4] cover every body (the masks pick the
    conditioned ones), ``time_offsets`` [N, steps] are seconds left.
    """

    ref_pos: Tensor
    ref_rot: Tensor
    target_times: Tensor
    time_offsets: Tensor
    target_poses_masks: Tensor
    target_bodies_masks: Tensor

    def clone(self) -> "GoalConditioning":
        return GoalConditioning(
            *(getattr(self, f.name).clone() for f in fields(self))
        )

    def copy_(self, other: "GoalConditioning") -> "GoalConditioning":
        """Write ``other`` into these tensors in place."""
        for f in fields(self):
            getattr(self, f.name).copy_(getattr(other, f.name))
        return self


class MaskedMimicGoalControl(MaskedMimicSteeringControl):
    """Base-link targets that say "be at the ball, facing it, by then".

    As shipped the dog is told three things and no more:

      * WHERE  -- the ball, ungated, at full distance.
      * FACING -- straight at the ball, every slot, no rate limit.
      * WHEN   -- |bearing|/top_yaw + range/top_speed, so the turn is paid
                  for on top of the run.

    Unprivileged (fov_deg > 0) adds a fourth: when the ball is not in view,
    WHERE and FACING come from the belief that it is behind, and WHEN is
    budgeted at a deliberate sweep rate rather than the top one, so whatever
    is doing the looking gets enough frames to look in.

    It is never told to finish turning BEFORE running. That sequencing is what
    the bearing gates would add, and they are off by default because they were
    measured and did not deliver it.

    Lifecycle (``control/base.py``): ``advance`` latches the robot state the
    env read, looks (belief), answers, keeps the reference clock in range and
    composes this step's conditioning into registry slots; ``publish`` hands
    those slots out with the parent's ``mimic.*`` names. Everything that
    used to read the simulator reads the latched state; the ball, the eye
    and the cameras come from the chase world (``chase_world.py``). Registers
    as the chase world's ``goal``.
    """

    config: MaskedMimicGoalControlConfig

    def __init__(self, config: MaskedMimicGoalControlConfig, inputs: TaskInputs):
        super().__init__(config, inputs)
        self._world = ChaseWorld.of(inputs)
        self._world.register("goal", self)
        n, dev = inputs.num_envs, inputs.device
        steps = config.num_masked_future_steps
        add, constant = self.state.add, self.state.constant
        k = self.num_conditionable_bodies

        # There is ONE target: the torso, at the ball, by the deadline.
        #
        # MaskedMimic's five conditioning slots are a property of the trained
        # checkpoint, not of this task -- NUM_FUTURE_STEPS=5 fixes the
        # observation widths and the transformer's sequence length, so losing
        # them means retraining. All this task can do is refuse to use them:
        # every slot but one is masked out of the attention mask AND of the
        # pose features, so nothing downstream sees more than a single target.
        self._visible = min(max(int(config.visible_targets), 1), steps)
        poses_row = torch.zeros(steps, dtype=torch.bool, device=dev)
        poses_row[-self._visible:] = True
        bodies_row = torch.zeros(steps, k, 2, dtype=torch.bool, device=dev)
        bodies_row[-self._visible:, self._root_cond_idx, 0] = True  # translation
        if config.condition_rotation:
            bodies_row[-self._visible:, self._root_cond_idx, 1] = True  # rotation
        self._base_bodies_row = constant("goal_base_bodies_row", bodies_row.view(-1))
        # The published conditioning (composed each step; the masks reset to
        # the base layout above).
        self.mm_poses_masks = add("mm_poses_masks", (steps,), torch.bool, poses_row)
        self.mm_bodies_masks = add(
            "mm_bodies_masks", (steps * k * 2,), torch.bool, self._base_bodies_row
        )
        identity = self._identity_quat.cpu()
        self.mm_ref_pos = add("mm_ref_pos", (steps, self._num_bodies, 3), torch.float, 0.0)
        self.mm_ref_rot = add(
            "mm_ref_rot", (steps, self._num_bodies, 4), torch.float,
            identity.expand(steps, self._num_bodies, 4),
        )
        self.mm_time_offsets = add("mm_time_offsets", (steps,), torch.float, 0.0)
        self.mm_target_times = add("mm_target_times", (steps,), torch.float, 0.0)
        self._marker_target_pos = add("marker_target_pos", (steps, 3), torch.float, 0.0)
        # This step's and the previous step's DEMONSTRATOR conditioning (the
        # recorder labels with the previous one, as the fork did), in the
        # registry: snapshot and restore carry them.
        self._demo = self._conditioning_slots("demo")
        self._prev = self._conditioning_slots("prev")
        self._have_demo = False
        self._have_prev = False

        # The latched robot measurement (reset_rows / advance): everything
        # that read the simulator's root state reads this.
        self._root_pos = add("root_pos", (3,), torch.float, 0.0)
        self._root_rot = add("root_rot", (4,), torch.float, identity)
        self._root_vel = add("root_vel", (3,), torch.float, 0.0)
        self._root_ang_vel = add("root_ang_vel", (3,), torch.float, 0.0)
        self._body_pos = add("body_pos", (self._num_bodies, 3), torch.float, 0.0)

        # Absolute deadline per env, in elapsed seconds. Set once per throw
        # and then counted DOWN -- see _lead_times.
        self._deadline = add("deadline", (), torch.float, 0.0)
        # Which throw the deadline belongs to (-1: none yet). Keyed to the
        # throw, not the ball's position, so a moving ball does not restart
        # the deadline every step.
        self._deadline_plan = add("deadline_plan", (), torch.long, -1)
        # Where the ball was predicted to be at the deadline, as solved when
        # the plan was issued. Kept for readouts; the live target is
        # _target_xy(), which re-evaluates the prediction from the current
        # ball measurement every step.
        self._intercept_xy = add("intercept_xy", (2,), torch.float, 0.0)

        # --- belief state (unprivileged mode; inert when fov_deg == 0) ---
        # Is the ball in view RIGHT NOW. Privileged mode pins this True.
        privileged = not self._unprivileged()
        self._ball_seen = add("ball_seen", (), torch.bool, privileged)
        # Is it inside the camera / eye window this step. Differs from
        # _ball_seen only while the eye is widening its view after the ball
        # slipped out of a zoomed window: the dog still believes, but does
        # not see. The recorder's ball_visible label is this.
        self._ball_in_view = add("ball_in_view", (), torch.bool, privileged)
        # The last sighting, carried forward at its measured velocity. This
        # -- not the live ball -- is what the dog chases, so a belief held
        # past the moment of sight is dead reckoning, never a peek.
        self._held_xy = add("held_xy", (2,), torch.float, 0.0)
        self._held_vel = add("held_vel", (2,), torch.float, 0.0)
        # Heading (world yaw) the current sweep leg is turning towards.
        self._sweep_heading = add("sweep_heading", (), torch.float, 0.0)
        # Which way to sweep: +1 left, -1 right.
        self._search_sign = add("search_sign", (), torch.float, 1.0)
        # Bearing at the last honest sighting -- which side it was on when it
        # was last actually visible. Not the bearing at the moment of loss:
        # a catch re-throws the ball before the next look, so that reading
        # would be of the NEW ball and would leak its position into the
        # search direction.
        self._last_bearing = add("last_bearing", (), torch.float, 0.0)
        self._lean_warned = False
        # Bumped whenever the BELIEF changes (acquired / lost). The deadline
        # is keyed to this as well as to the ball's plan id, so acquiring the
        # ball re-plans immediately instead of finishing the search leg.
        self._epoch = add("epoch", (), torch.long, 0)
        self._deadline_epoch = add("deadline_epoch", (), torch.long, -1)
        self._sight_steps = 0
        self._sight_seen = 0
        self._blind_run = add("blind_run", (), torch.long, 0)
        self._blind_spans = []
        # The answer to this throw's question: ANSWER_NONE / YES / NO, when
        # it was given, how far the dog has turned blind looking for it, and
        # which throw it belongs to.
        self._answer = add("answer", (), torch.long, ANSWER_NONE)
        self._answer_at = add("answer_at", (), torch.float, 0.0)
        self._blind_turn = add("blind_turn", (), torch.float, 0.0)
        self._prev_heading = add("prev_heading", (), torch.float, 0.0)
        self._answer_throw = add("answer_throw", (), torch.long, -1)
        # Pose commands: where the pose goes, which way it faces, when it began.
        self._pose_anchor_xy = add("pose_anchor_xy", (2,), torch.float, 0.0)
        self._pose_anchor_heading = add("pose_anchor_heading", (), torch.float, 0.0)
        self._pose_start = add("pose_start", (), torch.float, 0.0)
        # Which segment the anchor was taken for (-1: none yet this throw).
        self._pose_anchor_seg = add("pose_anchor_seg", (), torch.long, -1)
        # Stand up before whatever comes next: until this time the trunk is
        # held at standing height (see _compose).
        self._stand_until = add("stand_until", (), torch.float, 0.0)
        self._was_pose = add("was_pose", (), torch.bool, False)
        self._pose_segments = None
        # What each pose throw came out as, judged over its hold (_judge_pose).
        self._pose_asked = add("pose_asked", (), torch.long, -1)
        self._pose_hold_steps = add("pose_hold_steps", (), torch.float, 0.0)
        self._pose_paws_sum = add("pose_paws_sum", (), torch.float, 0.0)
        self._pose_pitch_sum = add("pose_pitch_sum", (), torch.float, 0.0)
        # (front paws, nose-up, trunk height) at the start and end of the hold.
        self._pose_first = add("pose_first", (3,), torch.float, 0.0)
        self._pose_last = add("pose_last", (3,), torch.float, 0.0)
        # Lowest nose-up and trunk height over the hold: a fall shows here.
        self._pose_low = add("pose_low", (2,), torch.float, 1e3)
        # How it looked at the end of each stage of its chain, for the report.
        self._pose_prev_stage = add("pose_prev_stage", (), torch.long, -2)
        self._pose_path = [[] for _ in range(n)]
        self._pose_tally = {}
        self._pose_mask_dirty = False
        self._pose_row = None
    def _conditioning_slots(self, prefix: str) -> GoalConditioning:
        """Registry slots shaped like the published conditioning."""
        add = self.state.add
        steps = self.config.num_masked_future_steps
        bodies = self._num_bodies
        width = steps * self.num_conditionable_bodies * 2
        identity = self._identity_quat.cpu().expand(steps, bodies, 4)
        return GoalConditioning(
            ref_pos=add(f"{prefix}_ref_pos", (steps, bodies, 3), torch.float, 0.0),
            ref_rot=add(f"{prefix}_ref_rot", (steps, bodies, 4), torch.float, identity),
            target_times=add(f"{prefix}_target_times", (steps,), torch.float, 0.0),
            time_offsets=add(f"{prefix}_time_offsets", (steps,), torch.float, 0.0),
            target_poses_masks=add(f"{prefix}_poses_masks", (steps,), torch.bool, False),
            target_bodies_masks=add(f"{prefix}_bodies_masks", (width,), torch.bool, False),
        )

    @property
    def _mm(self) -> Optional[GoalConditioning]:
        """What the demonstrator composed this step (None before the first)."""
        return self._demo if self._have_demo else None

    @property
    def _last_mm(self) -> Optional[GoalConditioning]:
        """What it composed the step before (None before the second)."""
        return self._prev if self._have_prev else None

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def _latch(self, env_ids: Optional[Tensor], state: RobotState) -> None:
        """Keep the measured root and body poses (None: every env, a full
        state; otherwise ``state`` holds those rows)."""
        super()._latch(env_ids, state)
        rows = slice(None) if env_ids is None else env_ids
        self._root_pos[rows] = state.root_pos
        self._root_rot[rows] = state.root_rot
        self._root_vel[rows] = state.root_vel
        self._root_ang_vel[rows] = state.root_ang_vel
        self._body_pos[rows] = state.rigid_body_pos

    def reset_rows(self, env_ids: Tensor, state: RobotState) -> None:
        """A fresh plan for ``env_ids``: the registry's clear forgets the
        throw's deadline (``deadline_plan`` -1), so the first step plans
        from scratch, then the dog looks before the conditioning is built --
        otherwise it plans its first deadline against a stale belief and
        opens with a search leg while the ball sits in front of it."""
        super().reset_rows(env_ids, state)
        if len(env_ids) == 0:
            return
        self._update_belief()
        self._compose()

    def advance(self, state: RobotState) -> Dict[str, Tensor]:
        """Look first, then plan; the ball component has already moved."""
        # Not the steering harness' advance: its readout reads _command(),
        # which plans deadlines, and here the dog must look first.
        logging = MimicControl.advance(self, state)
        if self._have_demo:
            self._prev.copy_(self._demo)
            self._have_prev = True
        self._latch(None, state)
        self._update_belief()
        self._update_answer()
        if self._initialized:
            self._wrap_reference_clock()
            if self.config.report_every_steps > 0:
                self._accumulate_tracking(state)
        self._report_sight()
        self._compose()
        return logging

    def _wrap_reference_clock(self) -> None:
        """Keep the reference clock inside its clip.

        The clip is never the objective here, but the ``mimic.*`` names are
        still read from the motion library at the clip time, which runs past
        the clip's end once nothing ends the episode with it. Wrapping keeps
        every lookup in bounds without teleporting the robot (the declared
        writer, ``PlacedReference.assign``; as the steering harness does).
        """
        reference = self.inputs.reference
        if reference is None or not reference.has_clips:
            return
        lengths = reference.lengths(reference.ids).clamp_min(self.inputs.dt)
        wrapped = reference.times.remainder(lengths)
        if bool((wrapped != reference.times).any()):
            all_ids = torch.arange(self.inputs.num_envs, device=self.inputs.device)
            reference.assign(all_ids, times=wrapped)

    def recorded_conditioning(self) -> Optional[GoalConditioning]:
        """The demonstrator's conditioning the recorder labels a frame with:
        the one composed at the previous step (the frame in hand was
        rendered before this step's update)."""
        return self._last_mm if self._last_mm is not None else self._mm

    # ------------------------------------------------------------------
    # Corpus statistics (the steering harness' height fit measures them)
    # ------------------------------------------------------------------

    def _corpus_stats(self) -> None:
        reference = self.inputs.reference
        if self._height_a is None and reference is not None and reference.has_clips:
            self._measure_height_fit()

    def _top_speed(self) -> float:
        """The robot's top speed, measured from the corpus unless configured."""
        if self.config.max_speed is not None:
            return max(float(self.config.max_speed), 1e-6)
        if self._corpus_max_speed is None:
            self._corpus_stats()
        return max(self._corpus_max_speed or 1.0, 1e-6)

    def _top_yaw(self) -> float:
        """Top yaw rate, measured from the corpus unless configured."""
        if self.config.max_yaw_rate is not None:
            return max(float(self.config.max_yaw_rate), 1e-6)
        if self._corpus_max_yaw is None:
            self._corpus_stats()
        return max(self._corpus_max_yaw or 1.0, 1e-6)

    def _search_yaw(self) -> float:
        """Yaw rate to budget a SEARCH leg at, in rad/s.

        Slow enough that the policy doing the looking gets a usable number of
        frames per cone-width of sweep -- see search_deg_per_frame. Never
        faster than the robot can actually pivot.
        """
        rate = math.radians(
            max(self.config.search_deg_per_frame, 1e-3)
            * max(self.config.vla_hz, 1e-3)
        )
        return min(rate, self._top_yaw())

    def _fractions(self) -> Tensor:
        """Where each visible slot sits, as a fraction of the remaining
        distance AND of the remaining time -- so the pace they imply is
        constant and reachable by construction."""
        n = self.config.num_masked_future_steps
        f = torch.ones(n, device=self.inputs.device)
        f[-self._visible:] = (
            torch.arange(1, self._visible + 1, device=self.inputs.device).float()
            / self._visible
        )
        return f

    def _bearing_gate(self, bearing: Tensor) -> Tensor:
        """1 when the dog is pointed at the ball, 0 when it is behind.

        bearing in RADIANS. Scales the position target and the run term of the
        deadline together, so the two never disagree about whether the dog is
        pivoting or running. All ones when disabled, the default -- see
        position_gate_full_deg for the measurements that turned it off.
        """
        full = self.config.position_gate_full_deg
        zero = self.config.position_gate_zero_deg
        if zero <= full:
            return torch.ones_like(bearing)
        deg = torch.rad2deg(bearing.abs())
        return ((zero - deg) / (zero - full)).clamp(0.0, 1.0)

    # ------------------------------------------------------------------
    # The ball (the chase world's "ball": a TargetControl)
    # ------------------------------------------------------------------

    def _ball(self):
        return self._world.peer("ball")

    def _goal_xy(self) -> Tensor:
        """The ball's CURRENT planar position (catch test, readouts)."""
        return self._ball().tar_pos[:, :2]

    def _ball_source(self):
        return self._ball().command_source

    def _ball_vel(self) -> Tensor:
        """Planar ball velocity; zeros for a static ball or a plain source."""
        vel = getattr(self._ball_source(), "_tar_vel", None)
        if vel is None:
            return torch.zeros_like(self._goal_xy())
        return vel

    def _plan_id(self) -> Tensor:
        """Bumps on every throw and every ball direction change."""
        pid = getattr(self._ball_source(), "plan_id", None)
        if pid is None:
            # Plain sources never re-throw on their own; treat as one plan.
            return torch.zeros(
                self.inputs.num_envs, dtype=torch.long, device=self.inputs.device
            )
        return pid

    def _now(self) -> Tensor:
        """Elapsed seconds per env (the episode clock)."""
        return self.inputs.clock.progress_buf.float() * self.inputs.dt

    # ------------------------------------------------------------------
    # Sight and belief
    # ------------------------------------------------------------------

    def _unprivileged(self) -> bool:
        """True when the dog has to earn the ball's position by looking."""
        return self.config.fov_deg > 0.0

    def _bearing_to(self, xy: Tensor) -> Tensor:
        """Signed bearing to a planar point, in the robot's heading frame."""
        delta = xy - self._root_pos[:, :2]
        heading = rotations.calc_heading(self._root_rot, True)
        to = torch.atan2(delta[:, 1], delta[:, 0])
        return torch.atan2(torch.sin(to - heading), torch.cos(to - heading))

    def _eye_xy(self) -> Tensor:
        """Where the camera is: ahead of the root by sight_forward_m."""
        eye = self._root_pos[:, :2]
        if self.config.sight_forward_m == 0.0:
            return eye
        heading = rotations.calc_heading(self._root_rot, True)
        forward = torch.stack([torch.cos(heading), torch.sin(heading)], dim=-1)
        return eye + forward * self.config.sight_forward_m

    def _ball_image(self):
        """The ball's (u, v, depth, tan_h, tan_v) in the front camera image.

        See camera_eye.project_to_camera. The ball is drawn resting on the
        ground, so its centre is the target height plus the marker offset.
        """
        return self._image_of(self._goal_xy())

    def _image_of(self, xy: Tensor):
        """_ball_image for a ball resting at planar xy (any colour's)."""
        from protomotions.envs.control.camera_eye import project_to_camera

        target = self._ball()
        ball = target.tar_pos.clone()
        ball[:, :2] = xy
        ball[:, 2] += getattr(target.config, "marker_z_offset", 0.0)
        return project_to_camera(
            ball, self._root_pos, self._root_rot, self.config.sight_forward_m,
            self.config.fov_deg, self.config.sight_aspect,
            lens_up_m=self.config.sight_up_m,
        )

    def _eye(self):
        """The chase world's eye, when this config looks through one."""
        if not self.config.eye_component:
            return None
        return self._world.peer("eye")

    def _in_view(self) -> Tensor:
        """Is the ball inside the forward cone (and close enough to see).

        With sight_aspect set this is the camera itself (or the eye's window
        inside it): see _ball_image. The wedge below is the fallback.
        Measured from the LENS.
        """
        delta = self._goal_xy() - self._eye_xy()
        if self.config.sight_aspect > 0:
            u, v, depth, tan_h, tan_v = self._ball_image()
            radius = self.config.ball_radius_m
            eye = self._eye()
            if eye is not None:
                seen = eye.contains(u, v, depth, radius, tan_h, tan_v)
            else:
                from protomotions.envs.control.camera_eye import window_contains

                zero = torch.zeros_like(u)
                seen = window_contains(
                    u, v, depth, radius, tan_h, tan_v, zero, zero, torch.ones_like(u)
                )
            seen = seen & self._unoccluded(u, v, depth, tan_h, tan_v)
        else:
            heading = rotations.calc_heading(self._root_rot, True)
            to = torch.atan2(delta[:, 1], delta[:, 0])
            bearing = torch.atan2(
                torch.sin(to - heading), torch.cos(to - heading)
            ).abs()
            seen = bearing <= math.radians(self.config.fov_deg) * 0.5
        if self.config.sight_range_m > 0:
            rng = torch.linalg.norm(delta, dim=-1)
            seen = seen & (rng <= self.config.sight_range_m)
        return seen & self._ball_present()

    def _lock_any_ball(self) -> None:
        """"get the ball": the first ball the dog sees becomes the target.

        Until then every ball on the ground is tested against the camera (or
        the eye's window); the one nearest the middle of the view wins a tie.
        Nothing is known about a ball before it is seen, so the choice uses
        only what is in frame -- exactly what a student could do.
        """
        source = self._ball_source()
        pending = getattr(source, "any_mode", None)
        if pending is None or self.config.sight_aspect <= 0:
            return
        pending = pending & ~source.locked
        if not bool(pending.any()):
            return
        radius = self.config.ball_radius_m
        eye = self._eye()
        from protomotions.envs.control.camera_eye import window_contains

        n, dev = self.inputs.num_envs, self.inputs.device
        best = torch.full((n,), -1, dtype=torch.long, device=dev)
        best_u = torch.full((n,), float("inf"), device=dev)
        for slot, (_, _, xy, shown) in enumerate(source.marker_slots()):
            u, v, depth, tan_h, tan_v = self._image_of(xy)
            if eye is not None:
                seen = eye.contains(u, v, depth, radius, tan_h, tan_v)
            else:
                zero = torch.zeros_like(u)
                seen = window_contains(u, v, depth, radius, tan_h, tan_v, zero, zero, torch.ones_like(u))
            seen = seen & self._unoccluded(u, v, depth, tan_h, tan_v)
            better = pending & shown & seen & (u.abs() < best_u)
            best = torch.where(better, torch.full_like(best, slot), best)
            best_u = torch.where(better, u.abs(), best_u)
        found = best >= 0
        if not bool(found.any()):
            return
        swap = found & (best != source.color)
        ids = swap.nonzero(as_tuple=False).flatten()
        source.retarget(ids, best[ids])
        source.locked |= found
        self._held_xy.copy_(
            torch.where(found.unsqueeze(-1), self._goal_xy(), self._held_xy)
        )

    def _unoccluded(self, u: Tensor, v: Tensor, depth: Tensor, tan_h: float, tan_v: float) -> Tensor:
        """Nothing rendered in front of a ball at (u, v, depth)?

        Reads the sight camera's distance_to_camera image at the ball's
        pixel and compares it with the ball's own distance. Balls off the
        frame (a sliver at the edge) and frames without depth pass.
        """
        n = self.inputs.num_envs
        yes = torch.ones(n, dtype=torch.bool, device=self.inputs.device)
        if not self.config.sight_camera:
            return yes
        dist = self._world.camera_images("distance_to_camera").get(
            self.config.sight_camera
        )
        if dist is None:
            # Say so: silently skipping this is "the ball behind the box is
            # seen" with nothing to show for it.
            self._world.warn_once(
                "depth",
                f"[chase-vision] sight_camera '{self.config.sight_camera}' "
                "renders no distance_to_camera -- occlusion is NOT tested.",
            )
            return yes
        dist = dist.reshape(n, dist.shape[1], dist.shape[2], -1)[..., 0]
        h, w = dist.shape[1], dist.shape[2]
        inside = (u.abs() <= 1.0) & (v.abs() <= 1.0) & (depth > 0)
        px = ((u + 1.0) * 0.5 * w).long().clamp(0, w - 1)
        py = ((v + 1.0) * 0.5 * h).long().clamp(0, h - 1)
        drawn = dist[torch.arange(n, device=dist.device), py.to(dist.device), px.to(dist.device)].to(u.device)
        ball = depth * torch.sqrt(1.0 + (u * tan_h) ** 2 + (v * tan_v) ** 2)
        surface = ball - self.config.ball_radius_m - self.config.occlusion_tolerance_m
        clear = ~torch.isfinite(drawn) | (drawn >= surface)
        self._occlusion_tests = getattr(self, "_occlusion_tests", 0) + int(inside.sum())
        self._occlusion_blocked = getattr(self, "_occlusion_blocked", 0) + int(
            (inside & ~clear).sum()
        )
        return ~inside | clear

    # What the demonstrator would command -- the recorder's labels. Its own
    # plan here; a driver that lets something else steer (VlaGoalControl)
    # keeps these pointed at the demonstrator, which is what DAgger records.
    def _label_target_xy(self) -> Tensor:
        return self._target_xy()

    def _label_holding(self) -> Tensor:
        return self._holding()

    def _label_command_heading(self, root_pos: Tensor) -> Tensor:
        return self._command_heading(root_pos)

    # ------------------------------------------------------------------
    # Pose commands ("sit", "beg"): hold a mocap pose where the dog stands
    # ------------------------------------------------------------------

    def _pose_index(self) -> Tensor:
        pose = getattr(self._ball_source(), "pose", None)
        if pose is None:
            return torch.full(
                (self.inputs.num_envs,), -1, dtype=torch.long, device=self.inputs.device
            )
        return pose

    def _pose_active(self) -> Tensor:
        return self._pose_index() >= 0

    def _pose_chains(self) -> list:
        """Per configured pose, its timed segments (loaded from the corpus once).

        A pose throw is: each step of poses.GO2_POSES in turn (a keyframe
        reached in its reach time, else pose_reach_sec; or a played clip
        stretch, in real time), a hold of the last (poses.POSE_HOLD_SEC, else
        pose_hold_sec), then its release (poses.POSE_RELEASE) -- the way the
        corpus leaves that pose -- before the next throw.
        """
        if self._pose_segments is None:
            from protomotions.envs.control.poses import (
                GO2_POSES, POSE_HOLD_SEC, POSE_RELEASE, load_step,
            )

            dev = self.inputs.device
            names = list(getattr(self._ball_source().config, "poses", []))
            lib = self._world.motion_lib()

            def seconds(step):
                if step["kind"] == "play":
                    return abs(step["t1"] - step["t0"])
                return step["reach"] if step["reach"] is not None else self.config.pose_reach_sec

            segments = []
            for name in names:
                main = [load_step(lib, st, dev) for st in GO2_POSES[name]]
                hold = {"kind": "hold", "of": len(main) - 1,
                        "frame": main[-1]["frame"],
                        "sec": POSE_HOLD_SEC.get(name, self.config.pose_hold_sec)}
                release = [load_step(lib, st, dev) for st in POSE_RELEASE.get(name, [])]
                for st in main + release:
                    st["sec"] = seconds(st)
                segments.append(main + [hold] + release)
            width = max((len(sg) for sg in segments), default=1)
            p_n = max(len(names), 1)
            seg_end = torch.zeros(p_n, width, device=dev)
            seg_hold = torch.zeros(p_n, width, dtype=torch.bool, device=dev)
            nseg = torch.ones(p_n, dtype=torch.long, device=dev)
            reached_at = torch.zeros(p_n, device=dev)
            hold_end = torch.zeros(p_n, device=dev)
            for p, (name, sg) in enumerate(zip(names, segments)):
                ends = torch.tensor([st["sec"] for st in sg], device=dev).cumsum(0)
                seg_end[p, : len(sg)] = ends
                seg_end[p, len(sg):] = ends[-1]
                seg_hold[p, : len(sg)] = torch.tensor(
                    [st["kind"] == "hold" for st in sg], device=dev
                )
                nseg[p] = len(sg)
                h = len(GO2_POSES[name])  # index of the hold segment
                reached_at[p] = ends[h - 1]
                hold_end[p] = ends[h]
            # Tables over the poses, not the envs: registered constants (a
            # pose count equal to the env count would otherwise read as a
            # bare per-env tensor to the attribute guard).
            constant = self.state.constant
            self._pose_seg_end = constant("pose_seg_end", seg_end)
            self._pose_seg_hold = constant("pose_seg_hold", seg_hold)
            self._pose_nseg = constant("pose_nseg", nseg)
            self._pose_reached_at = constant("pose_reached_at", reached_at)
            self._pose_hold_end = constant("pose_hold_end", hold_end)
            self._pose_total = constant("pose_total", seg_end[:, -1].clone())
            body = list(self.inputs.robot.kinematic_info.body_names)
            front = [body.index(b) for b in ("FL_foot", "FR_foot") if b in body]
            for name, sg in zip(names, segments):
                k = sg[len(GO2_POSES[name])]["frame"]
                paws = float(k["pos"][front, 2].min()) if front else float("nan")
                print(
                    f"[chase-pose] {name} = {k['spec']}: trunk {float(k['pos'][0, 2]):.2f} m, "
                    f"nose-up {k['pitch']:+.0f} deg, front paws {paws:.2f} m",
                    flush=True,
                )
            self._pose_segments = segments
        return self._pose_segments

    def _pose_timing(self):
        """(segment per env, -1 while settling; its absolute start; end; is a hold)."""
        self._pose_chains()
        pose = self._pose_index().clamp_min(0)
        ends = self._pose_seg_end[pose]                       # [N, S]
        settle = self.config.pose_settle_sec
        base = self._pose_start + settle
        elapsed = self._now() - base
        seg = (ends <= elapsed.unsqueeze(-1)).sum(dim=-1)
        seg = torch.minimum(seg, self._pose_nseg[pose] - 1)
        end = ends.gather(1, seg.unsqueeze(-1)).squeeze(-1)
        start = torch.where(
            seg > 0, ends.gather(1, (seg - 1).clamp_min(0).unsqueeze(-1)).squeeze(-1),
            torch.zeros_like(end),
        )
        hold = self._pose_seg_hold[pose].gather(1, seg.unsqueeze(-1)).squeeze(-1)
        settling = elapsed < 0
        seg = torch.where(settling, torch.full_like(seg, -1), seg)
        return seg, base + start, torch.where(settling, base, base + end), hold & ~settling

    def _pose_stage(self):
        """(segment per env: -1 settling; the deadline its targets count down to).

        A keyframe's deadline is the end of its reach; a played stretch
        counts down to its end, so its targets are the clip's frames that
        far ahead; a hold's deadline is already past: "be in it now".
        """
        seg, start, end, hold = self._pose_timing()
        return seg, torch.where(hold, start, end)

    def _pose_done_sec(self) -> Tensor:
        """Seconds from the throw until the pose is reached (settle + chain)."""
        self._pose_chains()
        return self.config.pose_settle_sec + self._pose_reached_at[self._pose_index().clamp_min(0)]

    def _pose_hold_end_sec(self) -> Tensor:
        """Seconds from the throw until its hold ends and the release begins."""
        self._pose_chains()
        return self.config.pose_settle_sec + self._pose_hold_end[self._pose_index().clamp_min(0)]

    def _pose_end_sec(self) -> Tensor:
        """Seconds from the throw until the pose throw is over (release done)."""
        self._pose_chains()
        return self.config.pose_settle_sec + self._pose_total[self._pose_index().clamp_min(0)]

    def _pose_mask_row(self) -> Tensor:
        """[steps * conditionable * 2] mask of one pose target."""
        if self._pose_row is None:
            steps = self.config.num_masked_future_steps
            cond = self.conditionable_body_ids.tolist()
            names = list(self.inputs.robot.kinematic_info.body_names)
            row = torch.zeros(
                steps, len(cond), 2, dtype=torch.bool, device=self.inputs.device
            )
            row[:, cond.index(self._root_body_id), :] = True
            for b in self.config.pose_bodies:
                row[:, cond.index(names.index(b)), 0] = True
                row[:, cond.index(names.index(b)), 1] = self.config.pose_rotations
            self._pose_row = self.state.constant("pose_mask_row", row.view(-1))
        return self._pose_row

    def _pose_lead(self, lead: Tensor) -> Tensor:
        active = self._pose_active()
        if not bool(active.any()):
            return lead
        _, deadline = self._pose_stage()
        remaining = (deadline - self._now()).clamp(
            self.config.min_horizon_sec, self.config.max_horizon_sec
        )
        pose_lead = remaining.unsqueeze(-1) * self._fractions().unsqueeze(0)
        return torch.where(active.unsqueeze(-1), pose_lead, lead)

    # ------------------------------------------------------------------
    # Composing the conditioning
    # ------------------------------------------------------------------

    def _rollout_conditioning(self) -> GoalConditioning:
        """The commanded base-link targets as the sparse conditioning (the
        roll-out of ``_rollout``, at heights from ``_target_heights``)."""
        num_envs = self.inputs.num_envs
        num_steps = self.config.num_masked_future_steps
        device = self.inputs.device
        ground_height = self.inputs.ground_height

        root_pos, root_rot = self._root_pos, self._root_rot
        lead = self._lead_times()
        target_xy, target_heading = self._rollout(root_pos, root_rot, lead)

        ground = ground_heights_of(ground_height, target_xy)  # [envs, steps]
        cmd = self._command()
        speed_cmd = cmd[:, [0, 2]].norm(dim=-1, keepdim=True)
        current_height = root_pos[:, 2:3] - ground_height(root_pos[:, :2]).view(num_envs, 1)
        height = self._target_heights(speed_cmd, current_height)  # [envs, 1]
        target_pos = torch.cat(
            [target_xy, (ground + height).unsqueeze(-1)], dim=-1
        )  # [envs, steps, 3]

        up = torch.zeros(num_envs * num_steps, 3, device=device, dtype=torch.float)
        up[:, 2] = 1.0
        if self.config.preserve_tilt:
            # Turn the body's CURRENT orientation about world up to the
            # commanded heading: the target carries the roll and pitch the
            # dog actually has, the way a clip's rigid_body_rot does.
            heading_now = rotations.calc_heading(root_rot, True).unsqueeze(-1)
            delta = (target_heading - heading_now).reshape(-1)
            spin = rotations.quat_from_angle_axis(delta, up, True)
            current = root_rot.unsqueeze(1).expand(-1, num_steps, -1).reshape(-1, 4)
            target_rot = rotations.quat_mul(spin, current, True).view(
                num_envs, num_steps, 4
            )
        else:
            target_rot = rotations.quat_from_angle_axis(
                target_heading.reshape(-1), up, True
            ).view(num_envs, num_steps, 4)

        # Masked-out bodies are zeroed downstream; they only need to be finite.
        ref_pos = target_pos.unsqueeze(2).repeat(1, 1, self._num_bodies, 1)
        ref_rot = self._identity_quat.view(1, 1, 1, 4).repeat(
            num_envs, num_steps, self._num_bodies, 1
        )
        ref_pos[:, :, self._root_body_id, :] = target_pos
        ref_rot[:, :, self._root_body_id, :] = target_rot

        reference = self.inputs.reference
        clip_times = (
            reference.times.unsqueeze(-1)
            if reference is not None and reference.has_clips
            else self._now().unsqueeze(-1)
        )
        return GoalConditioning(
            ref_pos=ref_pos,
            ref_rot=ref_rot,
            target_times=clip_times + lead,
            time_offsets=lead,
            target_poses_masks=self.mm_poses_masks.clone(),
            target_bodies_masks=self.mm_bodies_masks.clone(),
        )

    def _compose(self) -> None:
        """Build this step's conditioning and write it to the published slots."""
        active = self._pose_active()
        if bool(active.any()):
            stage, _ = self._pose_stage()
            # Settling: an ordinary "stop here" (trunk only). Every step after
            # that goes where the dog is when it begins, facing its way --
            # except a hold, which stays where its step put it.
            hold = self._pose_timing()[3]
            begun = active & (stage >= 0) & (stage != self._pose_anchor_seg) & ~hold
            if bool(begun.any()):
                self._pose_anchor_xy[begun] = self._root_pos[begun, :2]
                self._pose_anchor_heading[begun] = rotations.calc_heading(
                    self._root_rot[begun], True
                )
            self._pose_anchor_seg.copy_(
                torch.where(active & (stage >= 0), stage, self._pose_anchor_seg)
            )
            active = active & (stage >= 0)
        # Only touch the body mask around pose throws (and once after, to put
        # it back): something else may be steering it (PoseTestControl).
        if bool(active.any()) or self._pose_mask_dirty:
            mask = self._base_bodies_row.unsqueeze(0).expand(
                self.inputs.num_envs, -1
            ).clone()
            if bool(active.any()):
                mask[active] = self._pose_mask_row()
            self.mm_bodies_masks.copy_(mask)
            self._pose_mask_dirty = bool(active.any())
        mm = self._rollout_conditioning()
        # Stand up: the chase's height rule is "wherever the trunk already
        # is", so a dog still folded from a pose -- or one sinking while it
        # stops -- would be told to stay down (measured: it settled to 0.24 m
        # and lay down instead of sitting). Hold the corpus standing height.
        standing = (self._now() < self._stand_until) & ~active
        if self._height_a is None:
            self._corpus_stats()
        if bool(standing.any()) and self._height_a is not None:
            xy = mm.ref_pos[standing][:, :, self._root_body_id, :2]
            ground = ground_heights_of(self.inputs.ground_height, xy)
            mm.ref_pos[standing, :, self._root_body_id, 2] = ground + float(self._height_a)
        if bool(active.any()):
            self._place_poses(mm, active)
        # What MaskedMimic is told this step, as the demonstrator sees it.
        self._remember(mm)
        self._write(self._drive(mm))

    def _place_poses(self, mm: GoalConditioning, active: Tensor) -> None:
        """Overwrite the posing envs' targets with their pose chain's frames."""
        from protomotions.envs.control.poses import place, place_bodies, play_frames

        segments = self._pose_chains()
        pose = self._pose_index()
        stage, _ = self._pose_stage()
        seg_start = self._pose_timing()[1]
        now = self._now()
        lead = mm.time_offsets
        ground_height = self.inputs.ground_height
        lib = self._world.motion_lib()
        steps = mm.ref_pos.shape[1]
        for p, chain in enumerate(segments):
            for k, step in enumerate(chain):
                rows = active & (pose == p) & (stage == k)
                if not bool(rows.any()):
                    continue
                anchor_xy = self._pose_anchor_xy[rows]
                anchor_h = self._pose_anchor_heading[rows]
                if step["kind"] == "hold":
                    step = chain[step["of"]]
                    if step["kind"] == "play":
                        # The played stretch's last frame, where it put it.
                        tau = torch.full_like(anchor_h, step["sec"])
                        lead_rows = torch.zeros(anchor_h.shape[0], steps, device=anchor_h.device)
                    else:
                        tau = None
                else:
                    tau = now[rows] - seg_start[rows]
                    lead_rows = lead[rows]
                if step["kind"] == "play" and tau is not None:
                    r = anchor_h.shape[0]
                    # Backwards when t1 < t0: the conditioning is poses at
                    # times, so a clip played in reverse is as valid a target.
                    way = 1.0 if step["t1"] >= step["t0"] else -1.0
                    times = step["t0"] + way * (tau.unsqueeze(-1) + lead_rows).clamp(0.0, step["sec"])
                    pos_rel, rot_rel = play_frames(lib, step, times)
                    b = pos_rel.shape[1]
                    pos, rot = place_bodies(
                        pos_rel, rot_rel,
                        anchor_xy.repeat_interleave(steps, 0), anchor_h.repeat_interleave(steps, 0),
                        ground_height,
                    )
                    mm.ref_pos[rows] = pos.view(r, steps, b, 3)
                    mm.ref_rot[rows] = rot.view(r, steps, b, 4)
                else:
                    pos, rot = place(step["frame"], anchor_xy, anchor_h, ground_height)
                    mm.ref_pos[rows] = pos.unsqueeze(1).expand(-1, steps, -1, -1)
                    mm.ref_rot[rows] = rot.unsqueeze(1).expand(-1, steps, -1, -1)

    def _remember(self, mm: GoalConditioning) -> None:
        """Keep ``mm`` as this step's demonstrator conditioning."""
        self._demo.copy_(mm)
        self._have_demo = True

    def _drive(self, mm: GoalConditioning) -> GoalConditioning:
        """What is actually sent: the demonstrator's own conditioning here; a
        driver (VlaGoalControl) replaces it with its own."""
        return mm

    def _write(self, mm: GoalConditioning) -> None:
        """Store the conditioning in the published slots (and the markers)."""
        self.mm_ref_pos.copy_(mm.ref_pos)
        self.mm_ref_rot.copy_(mm.ref_rot)
        self.mm_target_times.copy_(mm.target_times)
        self.mm_time_offsets.copy_(mm.time_offsets)
        self.mm_poses_masks.copy_(mm.target_poses_masks)
        self.mm_bodies_masks.copy_(mm.target_bodies_masks)
        self._marker_target_pos.copy_(mm.ref_pos[:, :, self._root_body_id])

    def publish(self, env_ids: Optional[Tensor]) -> Dict[str, Any]:
        """The parent's ``mimic.*`` names, and the composed goal as the global
        ``masked_mimic.*`` targets (plus whatever other modality the trained
        canvas carries, served as the parent serves it)."""
        published = MimicControl.publish(self, env_ids)
        rows = slice(None) if env_ids is None else env_ids
        fields_: Dict[str, Tensor] = {
            "ref_pos": self.mm_ref_pos[rows],
            "ref_rot": self.mm_ref_rot[rows],
            "target_times": self.mm_target_times[rows],
            "time_offsets": self.mm_time_offsets[rows],
            "target_poses_masks": self.mm_poses_masks[rows],
            "target_bodies_masks": self.mm_bodies_masks[rows],
        }
        if self.anchor_translation_mask is not None:
            fields_.update(
                anchor_translation_mask=self._anchor_translation_mask[rows],
                anchor_rotation_mask=self._anchor_rotation_mask[rows],
            )
        if self.local_stream is not None:
            motion_times = self.inputs.reference.times[rows]
            fields_.update(
                self._stream_context("local_", self.local_stream, motion_times, env_ids)
            )
        if self.config.style is not None:
            fields_.update(self._query_style_samples(env_ids))
        if self.config.velocity_command is not None:
            # The velocity the goal implies: the farthest target's planar
            # displacement over its lead time.
            root = self._root_body_id
            lead = self.mm_time_offsets[rows, -1:].clamp_min(self.inputs.dt)
            shift = self.mm_ref_pos[rows, -1, root, :2] - self._root_pos[rows, :2]
            fields_.update(
                average_velocity=shift / lead,
                velocity_command_mask=torch.ones(
                    shift.shape[0], 1, dtype=torch.bool, device=shift.device
                ),
            )
        published.update(
            {f"masked_mimic.{name}": value for name, value in fields_.items()}
        )
        return published

    # ------------------------------------------------------------------
    # The question, the answer and the pose throw
    # ------------------------------------------------------------------

    def _ball_present(self) -> Tensor:
        """False on a throw with no ball: nothing there to be seen."""
        present = getattr(self._ball_source(), "present", None)
        if present is None:
            return torch.ones(
                self.inputs.num_envs, dtype=torch.bool, device=self.inputs.device
            )
        return present

    def _look_mode(self) -> Tensor:
        """True on a "can you see a ball?" throw: find it, face it, answer."""
        look = getattr(self._ball_source(), "look", None)
        if look is None:
            return torch.zeros(
                self.inputs.num_envs, dtype=torch.bool, device=self.inputs.device
            )
        return look

    def _holding(self) -> Tensor:
        """Envs told to stay where they are, with only a heading to meet.

        A look question with the ball in view (turn to face it), a question
        answered "no" (stand), and a pose. A search is NOT held: it walks the
        corpus's small turning circle (see _searching / _target_xy).
        """
        if not self._unprivileged():
            return self._look_mode() | self._pose_active()
        held = (
            (self._look_mode() & self._ball_seen) | (self._answer == ANSWER_NO)
            | self._pose_active()
        )
        if self.config.search_turn_radius_m <= 0:
            held = held | ~self._ball_seen
        return held

    def _searching(self) -> Tensor:
        """Sweeping for a ball it cannot see (not a pose, not given up)."""
        if not self._unprivileged():
            return torch.zeros(
                self.inputs.num_envs, dtype=torch.bool, device=self.inputs.device
            )
        return ~self._ball_seen & (self._answer != ANSWER_NO) & ~self._pose_active()

    def _command_heading(self, root_pos: Tensor) -> Tensor:
        """The world heading the conditioning asks for.

        Towards what it is going to, except while blind, when it is the
        sweep -- which after a "no" is simply where the dog stopped.
        """
        delta = self._target_xy() - root_pos[:, :2]
        heading = torch.atan2(delta[:, 1], delta[:, 0])
        if self._unprivileged():
            heading = torch.where(self._ball_seen, heading, self._sweep_heading)
        return torch.where(self._pose_active(), self._pose_anchor_heading, heading)

    def _update_answer(self) -> None:
        """Say yes when the ball is seen, no after a full turn without it.

        Runs after the belief update. A new throw clears the answer. Once a
        look question (or any "no") has been held for answer_hold_sec the
        ball is asked to throw again, which ends the episode for the
        recorder the same way a catch does.
        """
        source = self._ball_source()
        throw = getattr(source, "throw_id", None)
        if throw is None:
            return
        heading = rotations.calc_heading(self._root_rot, True)
        fresh = throw != self._answer_throw
        if bool(fresh.any()):
            self._answer[fresh] = ANSWER_NONE
            self._blind_turn[fresh] = 0.0
            self._answer_throw[fresh] = throw[fresh]
            # A pose goes where the dog is now, facing the way it faces.
            self._pose_anchor_xy[fresh] = self._root_pos[fresh, :2]
            self._pose_anchor_heading[fresh] = heading[fresh]
            self._pose_start[fresh] = self._now()[fresh]
            self._pose_anchor_seg[fresh] = -1
            self._judge_pose(fresh & self._was_pose)
            self._pose_asked[fresh] = self._pose_index()[fresh]
            # Going into a pose -- or into anything from a pose that left the
            # dog down -- stand up first. A pose's own release already ends
            # standing (poses.POSE_RELEASE), and from a sit a trunk-only
            # stand-up is a beg.
            stand = fresh & (self._was_pose | self._pose_active())
            self._stand_until[stand] = self._now()[stand] + self.config.pose_settle_sec
        turned = torch.atan2(
            torch.sin(heading - self._prev_heading),
            torch.cos(heading - self._prev_heading),
        ).abs()
        self._prev_heading.copy_(heading)
        # A privileged chase pins _ball_seen True; presence keeps an absent
        # ball from being "seen" there too.
        seen = self._ball_seen & self._ball_present()
        blind = ~seen
        self._blind_turn.copy_(
            torch.where(blind & ~fresh, self._blind_turn + turned, torch.zeros_like(turned))
        )
        now = self._now()
        pending = self._answer == ANSWER_NONE
        yes = pending & seen
        no = pending & blind & (
            self._blind_turn >= math.radians(self.config.no_ball_sweep_deg)
        )
        if bool(yes.any()):
            self._answer[yes] = ANSWER_YES
            self._answer_at[yes] = now[yes]
        if bool(no.any()):
            self._answer[no] = ANSWER_NO
            self._answer_at[no] = now[no]
            # Stop sweeping where it gave up, and re-plan to stand there.
            self._sweep_heading[no] = heading[no]
            self._epoch[no] += 1
        answered = self._answer != ANSWER_NONE
        ends = answered & (self._look_mode() | (self._answer == ANSWER_NO))
        held = (now - self._answer_at) >= self.config.answer_hold_sec
        request = getattr(source, "rethrow_requested", None)
        if request is not None:
            request |= ends & held & ~self._pose_active()
        # A pose command ignores the balls: "doing it" until the pose's
        # deadline, "done" after, and the next throw once it has been held.
        posing = self._pose_active()
        self._was_pose.copy_(posing)
        if bool(posing.any()):
            elapsed = now - self._pose_start
            done_at = self._pose_done_sec()
            reached = elapsed >= done_at
            self._answer.copy_(
                torch.where(
                    posing,
                    torch.where(reached, torch.full_like(self._answer, ANSWER_YES),
                                torch.full_like(self._answer, ANSWER_NONE)),
                    self._answer,
                )
            )
            if request is not None:
                request |= posing & (elapsed >= self._pose_end_sec())
            self._watch_pose(posing & reached & (elapsed < self._pose_hold_end_sec()))
            self._trace_pose(posing)

    def _trace_pose(self, posing: Tensor) -> None:
        stage, _ = self._pose_stage()
        stage = torch.where(posing, stage, torch.full_like(stage, -2))
        moved = posing & (stage != self._pose_prev_stage) & (self._pose_prev_stage >= -1)
        if bool(moved.any()):
            paws, pitch, trunk = self._pose_measures()
            for e in moved.nonzero(as_tuple=False).flatten().tolist():
                self._pose_path[e].append(
                    f"{float(trunk[e]):.2f}/{float(pitch[e]):+.0f}/{float(paws[e]):.2f}"
                )
        self._pose_prev_stage.copy_(stage)

    def _pose_measures(self):
        """(lower front foot above ground, trunk nose-up, trunk height) per env,
        m and deg, from the latched measurement."""
        names = list(self.inputs.robot.kinematic_info.body_names)
        front = [names.index(b) for b in ("FL_foot", "FR_foot")]
        feet = self._body_pos[:, front]
        ground = ground_heights_of(self.inputs.ground_height, feet[..., :2])
        paws = (feet[..., 2] - ground).min(dim=-1).values
        x = torch.zeros_like(self._root_pos)
        x[:, 0] = 1.0
        fwd = rotations.quat_rotate(self._root_rot, x, True)
        pitch = torch.rad2deg(torch.atan2(fwd[:, 2], torch.linalg.norm(fwd[:, :2], dim=-1)))
        trunk = self._root_pos[:, 2] - self.inputs.ground_height(self._root_pos[:, :2]).view(-1)
        return paws, pitch, trunk

    def _watch_pose(self, holding: Tensor) -> None:
        if not bool(holding.any()):
            return
        paws, pitch, trunk = self._pose_measures()
        now = torch.stack([paws, pitch, trunk], dim=-1)
        first = holding & (self._pose_hold_steps == 0)
        self._pose_first[first] = now[first]
        self._pose_last[holding] = now[holding]
        self._pose_low[holding] = torch.minimum(self._pose_low[holding], now[holding][:, 1:])
        self._pose_hold_steps += holding.float()
        self._pose_paws_sum += torch.where(holding, paws, torch.zeros_like(paws))
        self._pose_pitch_sum += torch.where(holding, pitch, torch.zeros_like(pitch))

    def _judge_pose(self, ended: Tensor) -> None:
        """Say what a finished pose throw looked like over its hold.

        Nose down past 25 deg or the trunk under 20 cm at any point is a
        fall. Otherwise, over the hold: both front paws off the ground by
        more than 15 cm (the beg keyframe has them at 34 / 36) is a beg;
        paws down with the trunk at sitting height (the sit keyframe is at
        0.30 m, standing 0.34+) is a sit; anything else -- still standing --
        is neither.
        """
        names = list(getattr(self._ball_source().config, "poses", []))
        for e in ended.nonzero(as_tuple=False).flatten().tolist():
            asked, steps = int(self._pose_asked[e]), float(self._pose_hold_steps[e])
            if asked < 0 or steps <= 0:
                continue
            paws = float(self._pose_paws_sum[e]) / steps
            pitch = float(self._pose_pitch_sum[e]) / steps
            trunk = float(self._pose_last[e, 2])
            low_nose, low_trunk = self._pose_low[e].tolist()
            if low_nose < -25.0 or low_trunk < 0.20:
                got = "fell"
            elif paws > 0.15:
                got = "beg"
            elif paws < 0.08 and trunk < 0.32:
                got = "sit"
            else:
                got = "other"
            want = names[asked]
            key = (want, got)
            self._pose_tally[key] = self._pose_tally.get(key, 0) + 1
            so_far = ", ".join(
                f"{w}: " + " ".join(f"{g} {c}" for (w2, g), c in sorted(self._pose_tally.items()) if w2 == w)
                for w in names
            )
            a, b = self._pose_first[e].tolist(), self._pose_last[e].tolist()
            path = " > ".join(self._pose_path[e])
            self._pose_path[e] = []
            print(
                f"[chase-pose] dog {e} asked {want} -> {got} (hold mean: paws {paws:.2f} m, "
                f"nose-up {pitch:+.0f}; start paws {a[0]:.2f} nose {a[1]:+.0f} trunk {a[2]:.2f} "
                f"-> end paws {b[0]:.2f} nose {b[1]:+.0f} trunk {b[2]:.2f}) "
                f"[stage ends trunk/nose/paws: {path}] | so far {so_far}",
                flush=True,
            )
        self._pose_hold_steps[ended] = 0.0
        self._pose_paws_sum[ended] = 0.0
        self._pose_pitch_sum[ended] = 0.0
        self._pose_low[ended] = 1e3

    def _update_belief(self) -> None:
        """Look, and note the moments the answer changes.

        Only the CHANGES matter downstream: acquiring or losing the ball
        bumps the epoch, which is what makes the deadline re-plan. While the
        answer holds steady nothing re-plans, exactly as with a moving ball
        whose velocity is known -- see _lead_times.
        """
        if not self._unprivileged():
            return
        self._lock_any_ball()
        in_view = self._in_view()
        self._ball_in_view.copy_(in_view)
        seen = in_view
        eye = self._eye()
        if eye is not None:
            # Out of a ZOOMED window is not lost: the eye is widening its
            # view a level at a time (CameraEye.next_gaze), and until it is
            # all the way out the dog keeps chasing its last sighting. Only
            # a ball still missing at zoom 1 starts a search.
            widening = self._ball_seen & ~in_view & (eye.zoom > 1.0)
            seen = in_view | widening
            self._held_xy.copy_(
                torch.where(
                    widening.unsqueeze(-1),
                    self._held_xy + self._held_vel * self.inputs.dt,
                    self._held_xy,
                )
            )
        mask = in_view.unsqueeze(-1)
        self._held_xy.copy_(torch.where(mask, self._goal_xy(), self._held_xy))
        self._held_vel.copy_(torch.where(mask, self._ball_vel(), self._held_vel))
        lost = self._ball_seen & ~seen
        if bool(lost.any()):
            # Fix the sweep direction once, at the moment sight is lost, and
            # hold it for the whole search: a direction that can change
            # mid-sweep is a dog rocking between two headings.
            if self.config.search_follows_lean:
                side = self._lean_sign()
            else:
                side = torch.where(
                    self._last_bearing >= 0,
                    torch.ones_like(self._search_sign),
                    -torch.ones_like(self._search_sign),
                )
            self._search_sign.copy_(torch.where(lost, side, self._search_sign))
        changed = lost | (seen & ~self._ball_seen)
        if bool(changed.any()):
            self._epoch[changed] += 1
        self._ball_seen.copy_(seen)
        if bool(in_view.any()):
            self._last_bearing.copy_(
                torch.where(in_view, self._bearing_to(self._goal_xy()), self._last_bearing)
            )

    def _latch_search(self, env_ids: Tensor) -> None:
        """Aim the next leg of the sweep: search_turn_deg further round.

        Measured from the heading the dog has NOW, so legs compose -- each
        one picks up where the last finished and the rotation continues in
        one direction instead of rocking between two. Stored as an absolute
        world heading so the target stops receding once it is reached.
        """
        heading = rotations.calc_heading(self._root_rot, True)
        self._sweep_heading[env_ids] = (
            heading + self._search_sign * math.radians(self.config.search_turn_deg)
        )[env_ids]

    def _foot_load(self) -> Optional[Tensor]:
        """Load under each contact body (``robot.contact_bodies`` order), or
        None if unavailable."""
        names = list(getattr(self.inputs.robot, "contact_bodies", None) or [])
        if not names or isinstance(self.inputs.robot.contact_bodies, str):
            return None
        return self._world.contact_load(names)

    def _lean_sign(self) -> Tensor:
        """+1 if the weight is on the left feet, -1 if on the right.

        The go2 names its feet FL/FR/RL/RR, so the second letter is the
        side. Falls back to +1 when the load cannot be read or the robot
        has no left/right feet to compare -- an arbitrary but CONSTANT
        choice, which is the property that matters.
        """
        default = torch.ones(self.inputs.num_envs, device=self.inputs.device)
        load = self._foot_load()
        names = list(getattr(self.inputs.robot, "contact_bodies", None) or [])
        left = [i for i, n in enumerate(names) if len(n) > 1 and n[1] in "Ll"]
        right = [i for i, n in enumerate(names) if len(n) > 1 and n[1] in "Rr"]
        if load is None or not left or not right or load.shape[1] != len(names):
            # Say so. Falling back to a constant is survivable behaviour but
            # it is NOT the configured one.
            if not self._lean_warned:
                print(
                    "[chase-vision] search_follows_lean is on but foot load "
                    f"is unreadable (load={None if load is None else tuple(load.shape)}, "
                    f"contact_bodies={names}) -- sweeping one fixed "
                    "direction instead.",
                    flush=True,
                )
                self._lean_warned = True
            return default
        bias = load[:, left].sum(-1) - load[:, right].sum(-1)
        return torch.where(bias >= 0, default, -default)

    def _sweep_error(self) -> Tensor:
        """Signed angle still to turn on this leg."""
        heading = rotations.calc_heading(self._root_rot, True)
        delta = self._sweep_heading - heading
        return torch.atan2(torch.sin(delta), torch.cos(delta))

    def _belief_xy(self) -> Tensor:
        """Where to stand. The ball when it can be seen, here when it cannot.

        A searching dog has no belief about WHERE the ball is -- that is what
        it is searching for -- so it does not pretend to one. Its own
        position is the honest answer, and as a target it says "do not
        travel", leaving the heading as the only live instruction.
        """
        if not self._unprivileged():
            return self._goal_xy()
        here = self._root_pos[:, :2]
        # _held_xy IS the live ball whenever it is in view (refreshed each
        # look); it only differs while a zoomed-out eye is re-finding it.
        return torch.where(self._ball_seen.unsqueeze(-1), self._held_xy, here)

    def _belief_vel(self) -> Tensor:
        """Believed ball velocity -- zero for a belief, which is not moving."""
        if not self._unprivileged():
            return self._ball_vel()
        return torch.where(
            self._ball_seen.unsqueeze(-1),
            self._held_vel,
            torch.zeros_like(self._goal_xy()),
        )

    def _target_xy(self) -> Tensor:
        """The point to run at: where the ball will be when the deadline arrives.

        Re-evaluated EVERY step from the current ball state against the fixed
        deadline. Only the DEADLINE is per plan; if a better estimate reveals
        it cannot be met, it expires and _lead_times re-plans from where the
        dog actually is. Unprivileged: this is the BELIEF, not the ball.
        """
        have = (self._deadline_plan >= 0).unsqueeze(-1)
        remaining = (self._deadline - self._now()).clamp(
            self.config.min_horizon_sec, self.config.max_horizon_sec
        )
        ball = self._belief_xy()
        live = ball + self._belief_vel() * remaining.unsqueeze(-1)
        target = torch.where(have, live, ball)
        searching = self._searching()
        if self.config.search_turn_radius_m > 0 and bool(searching.any()):
            # The chord of the turn still to make, on a circle of the corpus's
            # radius: it starts at the dog and closes to it as the leg ends,
            # so the dog creeps round the circle while it sweeps.
            heading = rotations.calc_heading(self._root_rot, True)
            err = self._sweep_error()
            chord = 2.0 * self.config.search_turn_radius_m * torch.sin(err.abs() * 0.5)
            ang = heading + 0.5 * err
            arc = self._root_pos[:, :2] + chord.unsqueeze(-1) * torch.stack(
                [torch.cos(ang), torch.sin(ang)], dim=-1
            )
            target = torch.where(searching.unsqueeze(-1), arc, target)
        return target

    def _intercept_run_time(self, delta: Tensor, vel: Tensor, tau: Tensor) -> Tensor:
        """Running time s (after a turn of tau) to meet a ball moving at vel.

        Solves |delta + vel (tau + s)| = top_speed s + stop_distance for the
        smallest s >= 0. With vel = 0 this is exactly (range - stop) /
        top_speed, the static-ball budget. If the ball outruns the dog
        (no positive root) the run term falls back to the horizon ceiling.
        """
        vmax = self._top_speed()
        stop = self.config.stop_distance
        q = delta + vel * tau.unsqueeze(-1)
        a = (vel * vel).sum(-1) - vmax * vmax
        b = 2.0 * ((q * vel).sum(-1) - vmax * stop)
        c = (q * q).sum(-1) - stop * stop
        fallback = (self.config.max_horizon_sec - tau).clamp_min(0.0)
        inf = torch.full_like(a, float("inf"))

        # Degenerate (|vel| == top_speed): linear.
        linear = torch.where(b.abs() > 1e-9, -c / torch.where(b.abs() > 1e-9, b, torch.ones_like(b)), inf)
        disc = b * b - 4.0 * a * c
        safe_a = torch.where(a.abs() > 1e-9, a, torch.ones_like(a))
        root = disc.clamp_min(0.0).sqrt()
        r1 = (-b - root) / (2.0 * safe_a)
        r2 = (-b + root) / (2.0 * safe_a)
        pos1 = torch.where(r1 >= 0, r1, inf)
        pos2 = torch.where(r2 >= 0, r2, inf)
        quad = torch.where(disc >= 0, torch.minimum(pos1, pos2), inf)
        s = torch.where(a.abs() > 1e-9, quad, linear)
        s = torch.where(torch.isfinite(s), s, fallback)
        return s.clamp(0.0, self.config.max_horizon_sec)

    def _lead_times(self) -> Tensor:
        """Time remaining until the deadline -- counting DOWN.

        The deadline is ABSOLUTE, set once when the ball is thrown, exactly as
        MaskedMimic target times are absolute moments in a clip. What the
        policy sees is therefore 2.00 s, 1.98 s, 1.96 s ... and that countdown
        is the urgency signal it was distilled against. A fresh throw sets a
        new deadline; so does letting one expire (the miss case).
        """
        now = self._now()
        expired = (self._deadline - now) <= self.config.min_horizon_sec
        # Restart per THROW, never per ball movement. A throw or course
        # change is only news if the dog can SEE it: when blind, the ball's
        # plan id is privileged information.
        plan_changed = self._plan_id() != self._deadline_plan
        if self._unprivileged():
            plan_changed = plan_changed & self._ball_seen
        restart = expired | plan_changed | (self._epoch != self._deadline_epoch)
        if bool(restart.any()):
            self._set_deadline(restart)
        # Both bounds, not just the floor: a stale deadline (clock rewound
        # under it) would otherwise pass straight through as an absurd lead.
        remaining = (self._deadline - now).clamp(
            self.config.min_horizon_sec, self.config.max_horizon_sec
        )
        return self._pose_lead(remaining.unsqueeze(-1) * self._fractions().unsqueeze(0))

    def _set_deadline(self, env_ids: Tensor) -> None:
        """Budget turn + run from now: the most urgent time the robot could
        actually meet, fixed for the rest of this throw. ``env_ids`` may be a
        bool mask or ids."""
        mask = torch.zeros(
            self.inputs.num_envs, dtype=torch.bool, device=self.inputs.device
        )
        mask[env_ids] = True
        if self._unprivileged():
            # Planning with nothing in view: (re-)latch the sweep leg here and
            # only here, so every leg is measured from the heading the dog has
            # now and consecutive legs keep the sweep going.
            blind = mask & ~self._ball_seen & (self._answer != ANSWER_NO)
            if bool(blind.any()):
                self._latch_search(blind)
        root_pos = self._root_pos
        ball = self._belief_xy()
        delta = ball - root_pos[:, :2]

        # Budget the TURN as well as the run: a 180 deg turn takes 0.89 s at
        # the go2's measured 3.51 rad/s, which range/top_speed alone ignores.
        heading = rotations.calc_heading(self._root_rot, True)
        goal_heading = torch.atan2(delta[:, 1], delta[:, 0])
        bearing = torch.atan2(
            torch.sin(goal_heading - heading), torch.cos(goal_heading - heading)
        ).abs()
        # Moving ball: the run term is an INTERCEPT, not the current range.
        vel = self._belief_vel()
        # A search leg is swept at the deliberate rate; a leg planned against
        # a real sighting is turned as fast as the dog can.
        yaw_rate = torch.full_like(bearing, self._top_yaw())
        if self._unprivileged():
            yaw_rate = torch.where(
                self._ball_seen, yaw_rate, torch.full_like(bearing, self._search_yaw())
            )
        tau = bearing / yaw_rate
        run = self._intercept_run_time(delta, vel, tau)
        # Fixed point: the turn depends on where the intercept is, and the
        # intercept depends on how long the turn takes.
        for _ in range(8):
            point = ball + vel * (tau + run).unsqueeze(-1)
            d2 = point - root_pos[:, :2]
            heading2 = torch.atan2(d2[:, 1], d2[:, 0])
            bearing = torch.atan2(
                torch.sin(heading2 - heading), torch.cos(heading2 - heading)
            ).abs()
            tau = bearing / yaw_rate
            run = self._intercept_run_time(delta, vel, tau)
        budget = (tau + self._bearing_gate(bearing) * run).clamp(
            self.config.min_horizon_sec, self.config.max_horizon_sec
        )
        # A look question turns to face the ball and goes nowhere: the budget
        # is the turn alone, at full yaw rate.
        budget = torch.where(
            self._look_mode(),
            tau.clamp(self.config.min_horizon_sec, self.config.max_horizon_sec),
            budget,
        )
        if self._unprivileged():
            # Searching: no run term at all -- "face that way by then".
            sweep = (self._sweep_error().abs() / self._search_yaw()).clamp(
                self.config.min_horizon_sec, self.config.max_horizon_sec
            )
            budget = torch.where(self._ball_seen, budget, sweep)
        now = self._now()
        self._deadline[env_ids] = now[env_ids] + budget[env_ids]
        self._intercept_xy[env_ids] = (ball + vel * budget.unsqueeze(-1))[env_ids]
        self._deadline_plan[env_ids] = self._plan_id()[env_ids]
        self._deadline_epoch[env_ids] = self._epoch[env_ids]

    def _report_sight(self) -> None:
        """How much of the chase is spent blind, and how long a search takes."""
        every = self.config.report_every_steps
        if every <= 0 or not self._unprivileged():
            return
        self._sight_steps += 1
        self._sight_seen += int(self._ball_seen.sum())
        self._blind_run[~self._ball_seen] += 1
        done = self._ball_seen & (self._blind_run > 0)
        if bool(done.any()):
            self._blind_spans.extend(self._blind_run[done].tolist())
            self._blind_run[done] = 0
        if self._sight_steps < every:
            return
        steps = max(self._sight_steps * self.inputs.num_envs, 1)
        spans = self._blind_spans
        blind_s = (
            sum(spans) / len(spans) * self.inputs.dt if spans else float("nan")
        )
        sweep = math.degrees(self._search_yaw())
        dwell = self.config.fov_deg / max(sweep, 1e-6)
        tests = getattr(self, "_occlusion_tests", 0)
        if tests:
            print(
                f"[chase-vision] occlusion: {getattr(self, '_occlusion_blocked', 0)} "
                f"of {tests} in-frame looks blocked by something nearer",
                flush=True,
            )
            self._occlusion_tests = self._occlusion_blocked = 0
        print(
            f"[chase-vision] ball in view {100.0 * self._sight_seen / steps:.0f}% "
            f"of steps, {len(spans)} reacquisitions, mean {blind_s:.1f} s to "
            f"find it (fov {self.config.fov_deg:.0f} deg, sweeping in place "
            f"{self.config.search_turn_deg:.0f} deg per leg at "
            f"{sweep:.0f} deg/s = {dwell:.1f} s / "
            f"{dwell * self.config.vla_hz:.0f} frames in view at "
            f"{self.config.vla_hz:.0f} Hz)",
            flush=True,
        )
        self._sight_steps = 0
        self._sight_seen = 0
        self._blind_spans = []

    def _rollout(
        self,
        root_pos: Tensor,
        root_rot: Tensor,
        lead: Tensor,
        cmd: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor]:
        """(target_xy [envs, steps, 2], target_heading [envs, steps]): the
        intercept point (for a static ball, the ball), faced, by the deadline."""
        delta = self._target_xy() - root_pos[:, :2]
        rng = torch.linalg.norm(delta, dim=-1, keepdim=True)
        direction = delta / rng.clamp_min(1e-6)

        aim = (rng - self.config.stop_distance).clamp_min(0.0)
        goal = root_pos[:, :2] + direction * aim
        heading = torch.atan2(direction[:, 1], direction[:, 0])

        steps = self.config.num_masked_future_steps
        # Optional bearing gate, OFF by default (see position_gate_full_deg).
        cur = rotations.calc_heading(root_rot, True)
        bearing = torch.atan2(
            torch.sin(heading - cur), torch.cos(heading - cur)
        )
        gate = self._bearing_gate(bearing)
        frac = self._fractions().view(1, steps, 1) * gate.view(-1, 1, 1)
        # Each visible slot sits the same fraction of the way along as it does
        # through the remaining time, so together they state a steady PACE.
        along = root_pos[:, :2].unsqueeze(1) + (
            goal - root_pos[:, :2]
        ).unsqueeze(1) * frac
        # A search does not travel, a look question only turns to face the
        # ball, and a "no" stands still: every slot sits on the robot, and
        # the only live instruction is the heading.
        hold = self._holding()
        along = torch.where(
            hold.view(-1, 1, 1), root_pos[:, :2].unsqueeze(1), along
        )
        heading = self._command_heading(root_pos)
        return along, heading.unsqueeze(-1).expand(-1, steps)

    def _command(self) -> Tensor:
        """The velocity the goal implies -- for the readout and the corpus
        height only. Never drives anything."""
        delta = self._belief_xy() - self._root_pos[:, :2]
        rng = torch.linalg.norm(delta, dim=-1)
        heading = rotations.calc_heading(self._root_rot, True)
        goal_heading = torch.atan2(delta[:, 1], delta[:, 0])
        error = torch.atan2(
            torch.sin(goal_heading - heading), torch.cos(goal_heading - heading)
        )
        horizon = self._lead_times()[:, -1].clamp_min(1e-6)
        return torch.stack(
            [rng / horizon, error / horizon, torch.zeros_like(rng)], dim=-1
        )

    # ------------------------------------------------------------------
    # Visualization
    # ------------------------------------------------------------------

    def get_markers_state(self, state: RobotState) -> Dict[str, MarkerState]:
        if (
            not self.config.show_target_markers
            or self.inputs.headless
            or not self._initialized
        ):
            return {}
        n, steps = self.inputs.num_envs, self.config.num_masked_future_steps
        return {
            "mm_steering_targets": MarkerState(
                translation=self._marker_target_pos.view(n, -1, 3).clone(),
                orientation=self._identity_quat.view(1, 1, 4).repeat(n, steps, 1),
            ),
        }
