# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Where each env's robot is placed when it resets.

:class:`SpawnPlacer` owns ``respawn_root_offset``: the root translation from
the frame the reset pose was expressed in (the reference clip's, or the
simulator's default pose) to the place on the terrain the env spawned at.
It samples that place (``sample_spawn``: a scene env spawns at its scene's
position, every other env at a random valid terrain location, both lifted
onto the terrain so no body starts below ground), applies the offset to the
pose and the scene objects about to be written (``move_to_spawn``), and
hands the tracking tasks the per-body offset that puts a reference pose into
the same frame (``ref_pose_offset``, read through
``PlacedReference.placement_offset`` by the controls, the mimic evaluator and
ADD; nothing outside the reset chain reads the raw offset).

The placer is also on the step walk (an ``Advancer``): with the motion
manager's ``realign_motion_with_humanoid_on_each_step`` the XY of every
env's offset is re-anchored on where its robot is now after every step
(``align_motion_with_humanoid``), so tracking compares local pose and
global orientation, never global XY. It reads the current manager through
the :class:`~.motion.ReferenceMotion` (the live shard switch replaces it)
and the robot's root from the simulator it holds (``get_root_state``), as
the recovery bank and the reset pose do.

On the snapshot walk the offset is saved and restored (the evaluator's
write-back). No ``reset_rows``: the reset chain writes it through
``sample_spawn`` in its pose phase.

Terrain sampling draws from the terrain's private generator; the parity
harness logs ``terrain.sample_valid_locations``, so the one call per reset
and its arguments are kept exactly (``max_distance`` is passed only when
``env_spacing`` is set).

Three placements of the fork ride on ``sample_spawn``:

- ``env_spacing`` (``EnvConfig.env_spacing``): random terrain spawns stay
  within that distance of the walkable-terrain centre.
- Rooms (``SimulatorConfig.rooms``): one room per env; a non-scene env
  always spawns at its own room's centre instead of a random location.
- Motion-support terrain (``terrain.motion_support_origins``): an elevated
  clip with a stamped support cell is anchored at that cell (offset = the
  cell anchor, z = the cell floor ``terrain.motion_support_floor_z``), and
  ``ref_pose_offset`` keeps the constant floor height for those clips instead
  of the max-below-body heuristic, which flips as feet cross box edges.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
from torch import Tensor

from protomotions.simulator.base_simulator.simulator_state import (
    ObjectState,
    ResetState,
    RobotState,
)


class SpawnPlacer:
    """The respawn offsets and everything that samples, applies or realigns them."""

    name = "spawn"

    def __init__(
        self,
        terrain,
        scene_lib,
        motion,
        simulator,
        ref_respawn_offset: float,
        skip_correct_terrain_height_on_flat: bool,
        num_envs: int,
        device: torch.device,
        env_spacing: Optional[float] = None,
    ):
        self.terrain = terrain
        self.scene_lib = scene_lib
        self._motion = motion
        self.simulator = simulator
        self.ref_respawn_offset = ref_respawn_offset
        # Skipping the height query is only safe on flat terrain, where the
        # correction is identically zero.
        self.skip_height_correction = (
            skip_correct_terrain_height_on_flat and terrain.is_flat()
        )
        self.num_envs = num_envs
        self.device = device
        self.respawn_root_offset = torch.zeros(
            num_envs, 3, dtype=torch.float, device=device
        )
        self.env_spacing = env_spacing
        # Lazily built constants (see room_centers / motion_support_anchors).
        self._room_centers: Optional[Tensor] = None
        self._support_anchors: Optional[Tuple[Tensor, Tensor]] = None

    @property
    def room_centers(self) -> Optional[Tensor]:
        """[num_envs, 2] room centres when ``SimulatorConfig.rooms`` is set, else None."""
        rooms = getattr(getattr(self.simulator, "config", None), "rooms", None)
        if rooms is None:
            return None
        if self._room_centers is None:
            from protomotions.components.terrains.rooms import room_centers

            self._room_centers = room_centers(
                self.terrain, self.num_envs, rooms.spacing, rooms.half_extent
            ).to(self.device)
        return self._room_centers

    def motion_support_anchors(self) -> Optional[Tuple[Tensor, Tensor]]:
        """Per-motion support-cell anchors ``(anchor_xy [M, 2], has_support [M])``
        from the terrain, or None without motion-support cells or motions."""
        support_origins = getattr(self.terrain, "motion_support_origins", None)
        if not support_origins or self._motion.motion_manager is None:
            return None
        if self._support_anchors is None:
            num_motions = self._motion.motion_lib.num_motions()
            anchor_xy = torch.zeros((num_motions, 2), device=self.device)
            has_support = torch.zeros(num_motions, dtype=torch.bool, device=self.device)
            for motion_id, (anchor_x, anchor_y) in support_origins.items():
                if motion_id < num_motions:
                    anchor_xy[motion_id, 0] = anchor_x
                    anchor_xy[motion_id, 1] = anchor_y
                    has_support[motion_id] = True
            self._support_anchors = (anchor_xy, has_support)
        return self._support_anchors

    def clear_motion_support_cache(self) -> None:
        """Drop the per-motion anchors (a new motion library was installed)."""
        self._support_anchors = None

    @property
    def motion_support_floor_z(self) -> float:
        return float(getattr(self.terrain, "motion_support_floor_z", 0.0))

    def scene_non_scene_mask(self, env_ids: Tensor) -> Tuple[Tensor, Tensor]:
        """``(scene_mask, non_scene_mask)`` over ``env_ids``: which envs spawn
        at a scene. For now either every env requires a scene or none does."""
        num_envs = len(env_ids)
        if self.scene_lib.num_scenes() > 0:
            scene_mask = torch.ones(num_envs, device=self.device, dtype=torch.bool)
            non_scene_mask = torch.zeros(num_envs, device=self.device, dtype=torch.bool)
        else:
            scene_mask = torch.zeros(num_envs, device=self.device, dtype=torch.bool)
            non_scene_mask = torch.ones(num_envs, device=self.device, dtype=torch.bool)
        return scene_mask, non_scene_mask

    def sample_spawn(
        self,
        env_ids: Tensor,
        ref_state: Optional[RobotState] = None,
        sample_flat: bool = False,
    ) -> None:
        """Sample a spawn location for ``env_ids`` and write their offsets.

        A scene env spawns at its scene's XY; every other env at a random
        valid terrain location (``sample_flat`` restricts it to the flat
        region). ``ref_state`` is the pose about to be spawned (None for the
        default pose at the origin): the XY offset is relative to its root,
        and the height correction lifts the whole body set so the body
        furthest below the terrain lands on it. During co-training scene
        groups use flat terrain, but at inference the resolved terrain may
        be complex (with negative heights that get normalised), so the
        correction applies to scene and non-scene envs alike unless the
        terrain is entirely flat. ``ref_respawn_offset`` is added on top.
        """
        respawn_offset = torch.zeros((len(env_ids), 3), device=self.device)

        scene_mask, non_scene_mask = self.scene_non_scene_mask(env_ids)

        if scene_mask.any():
            scene_pos = self.scene_lib.get_scene_positions(self.terrain, self.device)
            respawn_offset[scene_mask, :2] = scene_pos[env_ids[scene_mask], :2]

            # Scene envs also need terrain height correction: the object
            # playground is flat at height-field 0, but terrain normalisation
            # (shifting min height to z=0) can raise the playground above
            # world z=0. Without correction the agent spawns underground.
            if not self.skip_height_correction:
                if ref_state is not None:
                    rigid_body_pos = ref_state.rigid_body_pos[scene_mask].clone()
                    rigid_body_pos_spawned = rigid_body_pos + respawn_offset[
                        scene_mask
                    ].unsqueeze(1)
                else:
                    rigid_body_pos_spawned = respawn_offset[scene_mask].unsqueeze(1)

                terrain_heights = self.terrain.find_terrain_height_for_max_below_body(
                    rigid_body_pos_spawned
                )
                respawn_offset[scene_mask, 2] = terrain_heights

        # Motion-support envs: anchor the clip at its dedicated support cell
        # so the reference aligns exactly with the stamped support geometry.
        # The offset is the cell anchor itself (NOT offset by ref_root): the
        # boxes were stamped in motion-local coordinates anchored there. Only
        # reference resets (ref_state given), which run after the clips were
        # assigned, so the manager's motion ids are this reset's.
        support_mask = torch.zeros_like(non_scene_mask)
        anchors = self.motion_support_anchors() if ref_state is not None else None
        if anchors is not None:
            anchor_xy, has_support = anchors
            motion_ids = self._motion.motion_manager.motion_ids[env_ids]
            support_mask = non_scene_mask & has_support[motion_ids]
            if support_mask.any():
                respawn_offset[support_mask, :2] = anchor_xy[motion_ids[support_mask]]
                non_scene_mask = non_scene_mask & ~support_mask

        if non_scene_mask.any():
            num_non_scene = non_scene_mask.sum().item()
            rooms = self.room_centers
            if rooms is not None:
                # One room per env (SimulatorConfig.rooms): always its own.
                respawn_position_xy = rooms[env_ids[non_scene_mask]]
            elif self.env_spacing is not None:
                respawn_position_xy = self.terrain.sample_valid_locations(
                    num_envs=num_non_scene,
                    sample_flat=sample_flat,
                    max_distance=self.env_spacing,
                )
            else:
                respawn_position_xy = self.terrain.sample_valid_locations(
                    num_envs=num_non_scene, sample_flat=sample_flat
                )

            if ref_state is None:
                ref_root = torch.zeros((num_non_scene, 2), device=self.device)
            else:
                ref_root = ref_state.root_pos[non_scene_mask, :2]
            respawn_offset[non_scene_mask, :2] = respawn_position_xy - ref_root

            if not self.skip_height_correction:
                if ref_state is not None:
                    rigid_body_pos = ref_state.rigid_body_pos[non_scene_mask].clone()
                    rigid_body_pos_spawned = rigid_body_pos + respawn_offset[
                        non_scene_mask
                    ].unsqueeze(1)
                else:
                    rigid_body_pos_spawned = respawn_offset[non_scene_mask].unsqueeze(1)

                terrain_heights = self.terrain.find_terrain_height_for_max_below_body(
                    rigid_body_pos_spawned
                )
                respawn_offset[non_scene_mask, 2] = terrain_heights

        if support_mask.any():
            # Support cells share the clip's ground frame: the cell floor is
            # flat and the boxes reproduce the clip's elevations, so the only
            # z offset is the cell floor's world height. The max-below-body
            # heuristic must NOT be used: with matching geometry every foot has
            # near-zero clearance and a box-top tie-break would lift the robot
            # by a full box height.
            respawn_offset[support_mask, 2] = self.motion_support_floor_z

        respawn_offset[:, 2] += self.ref_respawn_offset

        self.respawn_root_offset[env_ids] = respawn_offset

    def move_to_spawn(
        self,
        env_ids: Tensor,
        new_states: ResetState,
        new_object_states: ObjectState,
    ) -> Tuple[ResetState, ObjectState]:
        """Translate the pose (and the scene objects) by the sampled offsets."""
        new_states.root_pos += self.respawn_root_offset[env_ids]
        if self.scene_lib.num_scenes() > 0:
            new_object_states.root_pos += self.respawn_root_offset[env_ids].unsqueeze(1)

        return new_states, new_object_states

    def ref_pose_offset(
        self, target_pos: Tensor, env_ids: Optional[Tensor] = None
    ) -> Tensor:
        """The per-body offset that puts a reference pose where the env spawned.

        Args:
            target_pos: Reference body positions [num_envs, num_bodies, 3]
                without the spawn offset applied.
            env_ids: Environment indices [num_envs]. If None, every env.

        Returns:
            Offset to add to ``target_pos`` [num_envs, num_bodies, 3]: every
            body shares the env's XY offset, and the Z offset that lifts the
            body furthest below the terrain onto it, so the rigid structure
            of the pose is preserved.
        """
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, dtype=torch.long, device=self.device)

        new_offset = torch.zeros_like(target_pos)
        new_offset[:, :, :2] = self.respawn_root_offset[env_ids, :2][:, None, :]

        if not self.skip_height_correction:
            target_pos_spawned = target_pos.clone() + new_offset
            z_offset = self.terrain.find_terrain_height_for_max_below_body(
                target_pos_spawned
            )
            # Clips anchored in support cells already match the terrain: their
            # z offset is the constant cell-floor height (the heuristic flips
            # discontinuously as feet cross box edges and bounces the pose).
            anchors = self.motion_support_anchors()
            if anchors is not None:
                _, has_support = anchors
                support_mask = has_support[self._motion.motion_manager.motion_ids[env_ids]]
                if support_mask.any():
                    z_offset = torch.where(
                        support_mask,
                        torch.full_like(z_offset, self.motion_support_floor_z),
                        z_offset,
                    )
            new_offset[:, :, 2] = z_offset.unsqueeze(1)

        return new_offset

    def align_motion_with_humanoid(self, env_ids: Tensor, root_pos: Tensor) -> None:
        """Re-anchor the XY offset of ``env_ids`` so the reference clip's
        current root lands on ``root_pos`` [len(env_ids), 3]."""
        ref_state = self._motion.motion_lib.get_motion_state(
            self._motion.motion_manager.motion_ids[env_ids],
            self._motion.motion_manager.motion_times[env_ids],
        )

        self.respawn_root_offset[env_ids, :2] = (
            root_pos[:, :2] - ref_state.rigid_body_pos[:, 0, :2]
        )

    def advance(self, state) -> None:
        """Re-anchor every env's clip on its robot after the step, when the
        current motion manager's config asks for it; otherwise nothing. Reads
        the simulator's root itself (the realignment's own read), not the
        state argument."""
        manager = self._motion.motion_manager
        if (
            manager is None
            or not manager.config.realign_motion_with_humanoid_on_each_step
        ):
            return
        env_ids = torch.arange(self.num_envs, device=self.device, dtype=torch.long)
        self.align_motion_with_humanoid(
            env_ids, self.simulator.get_root_state().root_pos
        )

    def save_state(self) -> dict:
        return {"respawn_root_offset": self.respawn_root_offset.clone()}

    def load_state(self, snapshot: dict) -> None:
        self.respawn_root_offset.copy_(snapshot["respawn_root_offset"])


__all__ = ["SpawnPlacer"]
