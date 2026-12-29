# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0

"""Get-up training: a bank of settled falls, a recovery window, crash replays.

A port of IsaacLabASE's ``AmpGetupEnv`` onto the owner/phase structure.
:class:`GetupResets` is driven by four ``EnvConfig`` fields:

- ``fall_init_prob``: a reset starts from a settled fallen pose sampled from
  a bank built once at startup (``generate``, the build's recovery phase):
  every env is dropped from its standing height above the default pose with
  a uniformly random orientation, holding a constant random PD target, and
  physics runs ``fall_state_settle_steps`` control steps. Whatever it lands
  in is a reachable fallen pose by construction. The root height is stored
  RELATIVE TO THE GROUND THE POSE SETTLED ON (not to the robot's lowest body
  origin: colliders reach below their origins, so that buried them), and
  non-finite settles are dropped (a diverging backend would otherwise bank
  NaN poses that poison every episode spawned from them).
- ``recovery_episode_prob``: an env that actually TERMINATED continues from
  the pose it died in, so it practises recovering from its own failures.
- ``recovery_steps``: both kinds get that many control steps of immunity:
  every termination entry and the timeout are suppressed while
  ``recovery_counter > 0`` (``entry_immune`` / ``timeout_immune``, applied by
  ``TerminationManager.compute``). The viewer's reset request is never
  suppressed (it is a separate input of the manager).
- ``random_getup_prob`` (deprecated): a reset teleports to a random
  orientation and random joint angles; those envs (``is_getup_env``) are
  never terminated on the recipe's checks and their reward is replaced by a
  local recover-to-pose reward (``override_reward``).

It sits beside upstream's :class:`~.recovery.RecoveryBank`
(``recovery_reset``), which has no immunity window, no crash replay and
stores absolute heights; the two are independent.

The env calls ``tick`` in the step's clock phase, ``apply`` in the reset's
recover phase (before the row clears, so ``terminate_buf`` still holds the
episode's outcome), ``entry_immune`` / ``timeout_immune`` in the score
phase, and ``generate`` once at build. The counters are on the snapshot
walk; the bank is a constant generated once (like the RecoveryBank's).
Every draw uses the ``recovery`` stage's generator and is skipped entirely
while the feature is off.
"""

from __future__ import annotations

from typing import Any, Callable, Optional

import torch
from torch import Tensor

from protomotions.simulator.base_simulator.simulator_state import ResetState
from protomotions.utils.rotations import quat_rotate_inverse


class GetupResets:
    """Fall-state bank, recovery counters and the get-up reset dispatch."""

    name = "getup"

    def __init__(
        self,
        config,
        robot_config,
        simulator,
        terrain,
        action_stage,
        num_envs: int,
        dt: float,
        device: torch.device,
        generator: Optional[torch.Generator],
    ):
        self.fall_init_prob = float(getattr(config, "fall_init_prob", 0.0))
        self.recovery_episode_prob = float(
            getattr(config, "recovery_episode_prob", 0.0)
        )
        self.recovery_steps = int(getattr(config, "recovery_steps", 100))
        self.fall_state_settle_steps = int(
            getattr(config, "fall_state_settle_steps", 50)
        )
        self.random_getup_prob = float(getattr(config, "random_getup_prob", 0.0))
        self.robot_config = robot_config
        self.simulator = simulator
        self.terrain = terrain
        self.action_stage = action_stage
        self.num_envs = num_envs
        self.dt = dt
        self.device = device
        self.generator = generator

        # Steps of termination immunity an episode still has.
        self.recovery_counter = torch.zeros(num_envs, device=device, dtype=torch.long)
        # True while an env is in a random-orientation get-up episode.
        self.is_getup_env = torch.zeros(num_envs, device=device, dtype=torch.bool)
        # Which envs the last reset started on the floor (fall-init or crash).
        self.fall_reset_mask = torch.zeros(num_envs, device=device, dtype=torch.bool)
        self.fall_states: Optional[dict] = None

    # ------------------------------------------------------------------
    @property
    def enabled(self) -> bool:
        """Fall-init or crash-replay episodes (with their recovery window)."""
        return self.fall_init_prob > 0.0 or self.recovery_episode_prob > 0.0

    @property
    def random_enabled(self) -> bool:
        return self.random_getup_prob > 0.0

    @property
    def active(self) -> bool:
        return self.enabled or self.random_enabled

    # ------------------------------------------------------------------
    # Step side
    # ------------------------------------------------------------------
    def tick(self) -> None:
        """One step of the recovery window passes (the step's clock phase)."""
        if self.enabled:
            self.recovery_counter.sub_(1).clamp_(min=0)

    def entry_immune(self) -> Optional[Tensor]:
        """Envs whose termination entries are suppressed this step, or None."""
        if not self.active:
            return None
        immune = self.is_getup_env.clone()
        if self.enabled:
            immune |= self.recovery_counter > 0
        return immune

    def timeout_immune(self) -> Optional[Tensor]:
        """Envs whose timeout is suppressed (inside the recovery window), or None."""
        if not self.enabled:
            return None
        return self.recovery_counter > 0

    def override_reward(self, ctx, reward: Tensor) -> Tensor:
        """Random get-up envs earn a local recover-to-pose reward instead of the
        (absolute) tracking reward: joint-position match plus the reference's
        gravity-relative up axis, both observable with IMU + encoders and
        reachable in place. Needs a mimic control (``mimic.ref_state``)."""
        if not self.random_enabled or not bool(self.is_getup_env.any()):
            return reward
        cur_dof = ctx["current.dof_pos"]
        ref_dof = ctx["mimic.ref_state.dof_pos"]
        cur_rot = ctx["current.root_rot"]  # xyzw
        anchor = self.robot_config.anchor_body_index
        ref_rot = ctx["mimic.ref_state.rigid_body_rot"][:, anchor]
        dof_err = (cur_dof - ref_dof).abs().mean(dim=-1)
        gdir = torch.tensor([0.0, 0.0, -1.0], device=cur_rot.device).expand(
            cur_rot.shape[0], 3
        )
        cur_g = quat_rotate_inverse(cur_rot, gdir, True)
        ref_g = quat_rotate_inverse(ref_rot, gdir, True)
        orient_err = 1.0 - (cur_g * ref_g).sum(dim=-1).clamp(-1.0, 1.0)
        getup = 0.6 * torch.exp(-5.0 * dof_err) + 0.4 * torch.exp(-3.0 * orient_err)
        return torch.where(self.is_getup_env, getup, reward)

    # ------------------------------------------------------------------
    # Reset side
    # ------------------------------------------------------------------
    def apply(
        self, env_ids: Tensor, new_states: ResetState, terminated: Tensor
    ) -> Tensor:
        """The reset's get-up dispatch, in place on ``new_states``.

        ``terminated`` is ``terminate_buf[env_ids]`` of the episode that just
        ended (crash replays only continue envs that fell, not timeouts).
        Returns the mask over ``env_ids`` of the envs that start on the floor.
        """
        floor = torch.zeros(len(env_ids), device=self.device, dtype=torch.bool)
        if self.random_enabled:
            self._apply_random(env_ids, new_states)
        if self.enabled:
            floor = self._apply_fall_and_recovery(env_ids, new_states, terminated)
        return floor

    @staticmethod
    def _zero_velocities(states: ResetState, idx: Tensor) -> None:
        for attr in ("root_vel", "root_ang_vel", "dof_vel"):
            value = getattr(states, attr, None)
            if value is not None:
                value[idx] = 0.0

    def _rand(self, n: int) -> Tensor:
        return torch.rand(n, device=self.device, generator=self.generator)

    def _apply_random(self, env_ids: Tensor, new_states: ResetState) -> None:
        """Random orientation + random joints within limits (deprecated path)."""
        self.is_getup_env[env_ids] = False
        mask = self._rand(len(env_ids)) < self.random_getup_prob
        if not mask.any():
            return
        idx = mask.nonzero(as_tuple=True)[0]
        self.is_getup_env[env_ids[idx]] = True
        quat = torch.randn(len(idx), 4, device=self.device, generator=self.generator)
        quat = quat / quat.norm(dim=-1, keepdim=True)  # xyzw, uniform on S3
        kinematic_info = self.robot_config.kinematic_info
        low = kinematic_info.dof_limits_lower.to(self.device)
        high = kinematic_info.dof_limits_upper.to(self.device)
        dof = low + torch.rand(
            len(idx), low.shape[0], device=self.device, generator=self.generator
        ) * (high - low)
        new_states.root_rot[idx] = quat
        new_states.dof_pos[idx] = dof
        self._zero_velocities(new_states, idx)

    def _apply_fall_and_recovery(
        self, env_ids: Tensor, new_states: ResetState, terminated: Tensor
    ) -> Tensor:
        """Crash replay first, then fall-init on the rest; both get the window."""
        n = len(env_ids)
        self.recovery_counter[env_ids] = 0

        # 1. Continue from the pose the robot died in (terminated envs only).
        rec_mask = torch.zeros(n, device=self.device, dtype=torch.bool)
        if self.recovery_episode_prob > 0.0:
            rec_mask = (self._rand(n) < self.recovery_episode_prob) & terminated
            if rec_mask.any():
                # The write overwrites state, so "keep the crash pose" means
                # writing the current pose back.
                cur = self.simulator.get_robot_state(env_ids[rec_mask])
                idx = rec_mask.nonzero(as_tuple=True)[0]
                new_states.root_pos[idx] = cur.root_pos
                new_states.root_rot[idx] = cur.root_rot
                new_states.dof_pos[idx] = cur.dof_pos
                self._zero_velocities(new_states, idx)
                self.recovery_counter[env_ids[rec_mask]] = self.recovery_steps

        # 2. Teleport to a settled pose from the bank.
        fall_mask = torch.zeros(n, device=self.device, dtype=torch.bool)
        if self.fall_init_prob > 0.0 and self.fall_states is not None:
            fall_mask = (self._rand(n) < self.fall_init_prob) & ~rec_mask
            if fall_mask.any():
                idx = fall_mask.nonzero(as_tuple=True)[0]
                pick = torch.randint(
                    0,
                    self.fall_states["root_z_rel"].shape[0],
                    (idx.shape[0],),
                    device=self.device,
                    generator=self.generator,
                )
                # Keep each env's own XY; the bank supplies orientation, joints
                # and the root height above the ground it settled on, so the
                # local ground height puts the robot on this floor.
                ground = self.terrain.get_ground_heights(
                    new_states.root_pos[idx, :2]
                ).squeeze(-1)
                new_states.root_pos[idx, 2] = ground + self.fall_states["root_z_rel"][pick]
                new_states.root_rot[idx] = self.fall_states["root_rot"][pick]
                new_states.dof_pos[idx] = self.fall_states["dof_pos"][pick]
                self._zero_velocities(new_states, idx)
                self.recovery_counter[env_ids[fall_mask]] = self.recovery_steps

        floor = fall_mask | rec_mask
        self.fall_reset_mask[:] = False
        self.fall_reset_mask[env_ids[floor]] = True
        return floor

    # ------------------------------------------------------------------
    # The bank
    # ------------------------------------------------------------------
    @torch.no_grad()
    def generate(
        self,
        default_pose: Callable[[Tensor], Any],
        *,
        save_state: Callable[[], Any],
        restore_state: Callable[[Any], None],
    ) -> None:
        """Build the bank by dropping every env (only with ``fall_init_prob``).

        ``default_pose(env_ids)`` returns ``(ResetState, ObjectState)`` for the
        default pose at a flat spawn (``ResetPose.default(.., sample_flat=True)``);
        ``save_state`` / ``restore_state`` bracket the physics so the env is
        unchanged afterwards.
        """
        if self.fall_init_prob <= 0.0:
            return
        num = self.num_envs
        all_ids = torch.arange(num, device=self.device)
        drop_h = float(getattr(self.robot_config, "default_root_height", 0.5))
        snapshot = save_state()
        try:
            new_states, new_object_states = default_pose(all_ids)
            q = torch.randn(num, 4, device=self.device, generator=self.generator)
            new_states.root_rot = q / q.norm(dim=-1, keepdim=True)
            # ADD the drop height rather than scaling the reset height: scaling
            # would double the terrain offset on non-flat terrain.
            new_states.root_pos[:, 2] = new_states.root_pos[:, 2] + drop_h
            for attr in ("root_vel", "root_ang_vel", "dof_vel"):
                value = getattr(new_states, attr, None)
                if value is not None:
                    setattr(new_states, attr, torch.zeros_like(value))
            self.simulator.reset_envs(new_states, new_object_states, all_ids)

            # A constant random PD target during the drop, so limbs land in
            # varied configurations rather than all in the default pose.
            width = self.action_stage.raw.shape[1]
            rand_action = (
                torch.rand(num, width, device=self.device, generator=self.generator)
                - 0.5
            )
            processed = self.action_stage._process(rand_action)
            for _ in range(self.fall_state_settle_steps):
                self.simulator.step(processed, markers_callback=None)

            state = self.simulator.get_robot_state()
            low = state.rigid_body_pos[:, :, 2].min(dim=1).values
            bank_ground = self.terrain.get_ground_heights(
                state.root_pos[:, :2]
            ).squeeze(-1)
            root_z_rel = state.root_pos[:, 2] - bank_ground

            # EVERY settled pose is banked (still-tumbling ones included: replay
            # zeroes velocities), except non-finite ones from a diverging settle.
            speed = (
                state.root_vel.norm(dim=-1)
                if state.root_vel is not None
                else torch.zeros(num, device=self.device)
            )
            finite = (
                torch.isfinite(root_z_rel)
                & torch.isfinite(state.root_rot).all(dim=-1)
                & torch.isfinite(state.dof_pos).all(dim=-1)
            )
            n_bad = int((~finite).sum())
            if n_bad:
                print(
                    f"[getup] dropped {n_bad}/{num} non-finite fall poses "
                    f"(unstable settle on this physics backend)",
                    flush=True,
                )
            if not bool(finite.any()):
                raise RuntimeError(
                    "fall-state generation produced no finite poses; the settle "
                    "is diverging on this physics backend"
                )
            keep = finite.nonzero(as_tuple=False).flatten()
            self.fall_states = {
                "root_z_rel": root_z_rel[keep].clone(),
                "root_rot": state.root_rot[keep].clone(),
                "dof_pos": state.dof_pos[keep].clone(),
            }
            below = state.root_pos[:, 2] - low
            print(
                f"[getup] fall-state bank: {len(keep)} poses after "
                f"{self.fall_state_settle_steps} settle steps "
                f"({self.fall_state_settle_steps * self.dt:.1f} s); root sits "
                f"{root_z_rel.min() * 100:.0f}-{root_z_rel.max() * 100:.0f} cm above "
                f"the ground it settled on (standing is {drop_h * 100:.0f} cm); "
                f"lowest body origin {below.min() * 100:.0f}-{below.max() * 100:.0f} "
                f"cm below the root; {int((speed >= 0.5).sum())} still moving, "
                f"{int((root_z_rel >= 0.6 * drop_h).sum())} landed upright",
                flush=True,
            )
        finally:
            restore_state(snapshot)

    # ------------------------------------------------------------------
    # Snapshot walk
    # ------------------------------------------------------------------
    def save_state(self) -> dict:
        return {
            "recovery_counter": self.recovery_counter.clone(),
            "is_getup_env": self.is_getup_env.clone(),
            "fall_reset_mask": self.fall_reset_mask.clone(),
        }

    def load_state(self, snapshot: dict) -> None:
        self.recovery_counter.copy_(snapshot["recovery_counter"])
        self.is_getup_env.copy_(snapshot["is_getup_env"])
        self.fall_reset_mask.copy_(snapshot["fall_reset_mask"])


__all__ = ["GetupResets"]
