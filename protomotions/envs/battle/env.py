# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0

"""Two-character battle environment.

Paired-env layout: with ``2N`` envs, env ``i`` and env ``i + N`` form match
``i``. Both fighters are ordinary single-character ProtoMotions envs — all
observation kernels, PD action processing, and the motion manager keep
operating on flat batches — while :class:`BattleControl` supplies the fight
semantics and this subclass supplies the pairing glue, hooked into
upstream's phased ``BaseEnv``:

- ``reset``: match-atomic (resetting one side always resets the other) and
  the fall-state initialization curriculum, before the ``assign`` phase;
- the ``pose`` phase: arena-based paired spawning (:class:`BattleSpawnPlacer`,
  the env's spawn placer re-pointed at the arena) and the fall-init tumble /
  multi-robot DOF padding (:class:`BattleResetPose`);
- the ``advance`` phase: :class:`BattleSensing` reads the simulator's per-body
  NET contact forces and hands them to the control right before it advances
  (a control never holds the simulator; the partner-resolved contact matrix
  pairs bodies within one env only, so it cannot see the opponent);
- after ``step``: resets mirrored across partners. The per-match outcome
  telemetry (``battle/*`` extras) is the control's ``advance`` logging, and
  the match-end checks are its ``terminations()``.

Physics requirement: match partners are co-located in one arena, so cross-env
collisions must be enabled (``simulator.config.filter_env_collisions = False``
on the IsaacLab backend). Arenas are spaced far enough apart that fighters
from different matches can never touch; out-of-bounds ends the match well
before a fighter could reach a neighboring arena.

Action-timing note: both fighters' actions are part of one flat action tensor
applied in a single ``simulator.step`` call, so neither side observes the
other's action early — the paired-env layout gives IsaacLabASE's
"opponent actions applied first to eliminate timing bias" convention for free.
"""

import logging
from typing import Dict, Optional, Tuple

import torch
from torch import Tensor

from protomotions.envs.action.config import ActionConfig
from protomotions.envs.base_env.env import BaseEnv
from protomotions.envs.base_env.reset.pose import ResetPose
from protomotions.envs.base_env.reset.spawn import SpawnPlacer
from protomotions.envs.battle.control import BattleControl, BattleControlConfig
from protomotions.simulator.base_simulator.simulator_state import (
    ObjectState,
    ResetState,
    RobotState,
)

log = logging.getLogger(__name__)


def _battle_config(config) -> Tuple[str, BattleControlConfig]:
    for name, component in (config.control_components or {}).items():
        if isinstance(component, BattleControlConfig):
            return name, component
    raise ValueError(
        "BattleEnv requires a BattleControlConfig entry in config.control_components"
    )


def place_arena_grid(battle: BattleControlConfig, terrain, num_envs: int) -> None:
    """Fill ``battle.arena_origin`` from the terrain (its border cells are
    invalid spawn area) and refuse a grid that does not fit the terrain."""
    terrain_cfg = getattr(terrain, "config", None)
    if terrain_cfg is None:
        if battle.arena_origin is None:
            battle.arena_origin = 0.0
        return
    if battle.arena_origin is None:
        battle.arena_origin = float(getattr(terrain_cfg, "border_size", 0.0))
    num_matches = max(num_envs // 2, 1)
    required = BattleControl.arena_grid_extent(num_matches, battle.arena_spacing)
    extent_x = terrain_cfg.map_length * terrain_cfg.num_levels
    extent_y = terrain_cfg.map_width * terrain_cfg.num_terrains
    if required > min(extent_x, extent_y):
        raise ValueError(
            f"Arena grid needs {required:.0f}m but the terrain interior "
            f"is only {extent_x:.0f}x{extent_y:.0f}m. Increase "
            "terrain map_length/map_width (or num_levels/num_terrains) "
            f"to fit {num_matches} matches at "
            f"arena_spacing={battle.arena_spacing}."
        )


def net_body_contact_forces(simulator) -> Tensor:
    """Per-body NET contact forces [num_envs, B, 3] in common order.

    Isaac Lab only (single- and multi-robot simulators implement
    ``get_net_body_contact_forces``): cross-env collisions, which a battle
    needs, exist on no other backend.
    """
    get = getattr(simulator, "get_net_body_contact_forces", None)
    if get is None:
        raise NotImplementedError(
            f"{type(simulator).__name__} cannot host a battle: it reports no "
            "net per-body contact forces (Isaac Lab only)"
        )
    return get()


class BattleSensing:
    """Advance owner (before the controls): this step's per-body net contact
    forces into the battle control. Holds the simulator, as the env-side
    owners do; the control only ever sees the tensor."""

    name = "battle_sensing"

    def __init__(self, simulator, control: BattleControl):
        self.simulator = simulator
        self.control = control

    def advance(self, state) -> None:
        self.control.ingest_contact_forces(net_body_contact_forces(self.simulator))


class BattleSpawnPlacer(SpawnPlacer):
    """The env's spawn placer with arena sampling: resetting fighters land
    inside their match's arena (rejection-sampled away from the center and
    from the partner) instead of at a free terrain location. Adopted in
    place (``adopt``) so every holder of the placer — the reset pose, the
    placed reference, the snapshot and advance walks — sees the change."""

    battle: BattleControl

    @classmethod
    def adopt(cls, spawn: SpawnPlacer, battle: BattleControl) -> "BattleSpawnPlacer":
        spawn.__class__ = cls
        spawn.battle = battle
        return spawn

    def sample_spawn(
        self,
        env_ids: Tensor,
        ref_state: Optional[RobotState] = None,
        sample_flat: bool = False,
    ) -> None:
        control = self.battle
        spawn_xy = control.sample_spawn_positions(env_ids)
        spawn_xy = control.enforce_partner_separation(env_ids, spawn_xy)

        respawn_offset = torch.zeros((len(env_ids), 3), device=self.device)
        if ref_state is None:
            ref_root = torch.zeros((len(env_ids), 2), device=self.device)
        else:
            ref_root = ref_state.root_pos[:, :2]
        respawn_offset[:, :2] = spawn_xy - ref_root

        if not self.skip_height_correction:
            if ref_state is not None:
                rigid_body_pos_spawned = ref_state.rigid_body_pos.clone() + (
                    respawn_offset.unsqueeze(1)
                )
            else:
                rigid_body_pos_spawned = respawn_offset.unsqueeze(1)
            respawn_offset[:, 2] = self.terrain.find_terrain_height_for_max_below_body(
                rigid_body_pos_spawned
            )

        respawn_offset[:, 2] += self.ref_respawn_offset
        self.respawn_root_offset[env_ids] = respawn_offset


class BattleResetPose(ResetPose):
    """The env's reset pose with the battle's two additions, adopted in place:

    - fall-initialized envs (``BattleEnv.battle_fall_init_mask``) start their
      default pose tumbled: random orientation, dropped from above standing
      height (per-side stature), zero velocities (AmpGetupEnv lineage);
    - reference poses (ego-width, from the ego motion library) are DOF-padded
      to the multi-robot width (the simulator masks padded columns per block).
    """

    battle_env: "BattleEnv"

    @classmethod
    def adopt(cls, pose: ResetPose, env: "BattleEnv") -> "BattleResetPose":
        pose.__class__ = cls
        pose.battle_env = env
        return pose

    def default(
        self, env_ids: Tensor, sample_flat: bool = False
    ) -> Tuple[ResetState, ObjectState]:
        new_states, new_object_states = super().default(env_ids, sample_flat)
        env = self.battle_env
        fall_subset = env.battle_fall_init_mask[env_ids]
        if fall_subset.any():
            n_fall = int(fall_subset.sum())
            rand_quat = torch.nn.functional.normalize(
                torch.randn(n_fall, 4, device=self.device), dim=-1
            )
            new_states.root_rot[fall_subset] = rand_quat
            # Drop from above the (already respawn-offset) standing height so
            # the fighter settles into a fallen pose during the recovery
            # window. Per-side stature: the opponent block may be a
            # different robot (cross-morphology).
            new_states.root_pos[fall_subset, 2] = (
                new_states.root_pos[fall_subset, 2]
                + env.battle_control.default_root_height_pe[env_ids][fall_subset] * 0.5
            )
            new_states.root_vel[fall_subset] = 0.0
            new_states.root_ang_vel[fall_subset] = 0.0
        return new_states, new_object_states

    def reference(
        self,
        env_ids: Tensor,
        motion_ids: Tensor,
        motion_times: Tensor,
        sample_flat: bool = False,
    ) -> Tuple[ResetState, ObjectState]:
        states, obj_states = super().reference(
            env_ids, motion_ids, motion_times, sample_flat
        )
        width = self.default_reset_state.dof_pos.shape[1]
        if states.dof_pos is not None and states.dof_pos.shape[1] < width:
            pad = width - states.dof_pos.shape[1]
            states.dof_pos = torch.nn.functional.pad(states.dof_pos, (0, pad))
            states.dof_vel = torch.nn.functional.pad(states.dof_vel, (0, pad))
        return states, obj_states


class BattleEnv(BaseEnv):
    """BaseEnv with paired-match semantics for two-character battles."""

    def __init__(
        self,
        config,
        robot_config,
        device,
        terrain,
        simulator,
        scene_lib,
        motion_lib,
        *args,
        **kwargs,
    ):
        _, battle_cfg = _battle_config(config)
        # The control lays out the arena grid at construction but cannot see
        # the terrain: the origin (and the fit check) are settled here first.
        place_arena_grid(battle_cfg, terrain, simulator.num_envs)
        super().__init__(
            config, robot_config, device, terrain, simulator, scene_lib, motion_lib,
            *args, **kwargs,
        )

        if self.num_envs % 2 != 0:
            raise ValueError(
                f"BattleEnv requires an even number of envs (got {self.num_envs})"
            )
        self.num_matches = self.num_envs // 2

        name, _ = _battle_config(config)
        self.battle_control: BattleControl = self.control_manager.components[name]
        self.partner = self.battle_control.partner

        # Set by reset() before the pose phase; read by the tumble and handed
        # to the control (mark_fall_init) for its recovery window.
        self.battle_fall_init_mask = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )

        BattleSpawnPlacer.adopt(self._spawn, self.battle_control)
        BattleResetPose.adopt(self._pose, self)
        # Contacts reach the control right before it advances.
        self._battle_sensing = BattleSensing(simulator, self.battle_control)
        owners = list(self._advance_owners)
        owners.insert(owners.index(self._controls), self._battle_sensing)
        self._advance_owners = tuple(owners)

        self._wire_strike_masses()
        self._pd_pairs = self._adopt_pd_pairs()

    # ------------------------------------------------------------------
    # One-time wiring
    # ------------------------------------------------------------------
    def _wire_strike_masses(self) -> None:
        """Hand the control each family's per-body masses (KE damage model)."""
        control = self.battle_control
        sim = self.simulator
        try:
            if hasattr(sim, "get_body_masses_for"):
                masses = [sim.get_body_masses_for(False), sim.get_body_masses_for(True)]
            else:
                masses = [sim.get_body_masses().mean(dim=0)]
        except (NotImplementedError, AttributeError):
            if control.config.raw_health_damage:
                log.warning(
                    "Simulator exposes no body masses; KE damage uses unit "
                    "masses (pure speed^2)."
                )
                control.hit_state.set_strike_body_masses(
                    torch.ones_like(control.strike_body_ids, dtype=torch.float)
                )
            return
        control.set_family_strike_masses(masses)

    def _adopt_pd_pairs(self) -> Dict[str, Tensor]:
        """Per-family PD action scaling (rung 4), cross-morphology only.

        The action config may carry family-PAIR offset/scale tensors [2, D]
        (row 0 = ego family, row 1 = the arena's foreign body) or, from
        pre-rung-4 frozen configs, per-env [2N_train, D] block tensors.
        Either way they become LIVE per-env [2N, D] tensors sized to THIS
        run's env count, boot-filled with the ego family's rows (every arena
        starts as pure self-play), installed on the action stage and
        re-stamped per match by ``set_opponent_family``."""
        if not self.battle_control._cross_morph:
            return {}
        stage = self._action_stage
        action_cfg = stage.action_config
        if not isinstance(action_cfg, ActionConfig):
            return {}
        params = dict(action_cfg.params)
        pairs: Dict[str, Tensor] = {}
        for key in ("pd_action_offset", "pd_action_scale"):
            val = params.get(key)
            if not (torch.is_tensor(val) and val.dim() == 2 and val.shape[0] >= 2):
                continue
            if val.shape[0] == 2:
                pair = val.to(self.device)
            else:  # legacy per-env block layout: rows [0, N_train]
                pair = val[[0, val.shape[0] // 2]].to(self.device)
            pairs[key] = pair
            params[key] = pair[0].unsqueeze(0).expand(self.num_envs, -1).contiguous()
        if pairs:
            live = ActionConfig(fn=action_cfg.fn, params=params).to(self.device)
            stage.action_config = live
            stage.device_ready = True
        return pairs

    # ------------------------------------------------------------------
    # League hooks
    # ------------------------------------------------------------------
    def set_opponent_family(self, match_ids: Tensor, families: Tensor) -> None:
        """Re-point the battle tables and the opponent rows' PD action
        scaling of ``match_ids`` at ``families`` (0 = ego robot, 1 = the
        foreign body). The league flips the simulator's live articulation
        (``set_active_morphology``) and resets those matches right after."""
        match_ids = match_ids.to(self.device)
        families = families.to(self.device)
        if self._pd_pairs:
            params = self._action_stage.action_config.params
            for key, pair in self._pd_pairs.items():
                params[key][match_ids + self.num_matches] = pair[families]
        self.battle_control.set_opponent_family(match_ids, families)

    def refresh_default_reset_state(self) -> None:
        """Bust the cached default reset state after a morphology swap
        (the simulator's default poses are per-env by active family)."""
        self._pose.__dict__.pop("default_reset_state", None)

    # ------------------------------------------------------------------
    # Match-atomic resets
    # ------------------------------------------------------------------
    def _expand_to_match_pairs(self, env_ids: Tensor) -> Tensor:
        """Union env_ids with their partners so matches reset as a unit."""
        combined = torch.cat([env_ids, self.partner[env_ids]])
        return torch.unique(combined)

    def reset(
        self,
        env_ids=None,
        sample_flat=False,
        force_default_mask=None,
        disable_motion_resample=False,
    ):
        if env_ids is None:
            env_ids = self._all_env_ids()
        if isinstance(env_ids, list):
            env_ids = torch.tensor(env_ids, device=self.device, dtype=torch.long)
        if len(env_ids) == 0:
            return self.get_obs(), {}
        env_ids = env_ids.to(self.device)
        expanded = self._expand_to_match_pairs(env_ids)
        if force_default_mask is not None:
            # Re-align a caller's mask with the expanded (sorted) rows;
            # partners pulled in reset from a reference clip.
            aligned = torch.zeros(len(expanded), dtype=torch.bool, device=self.device)
            aligned[torch.searchsorted(expanded, env_ids)] = force_default_mask.to(
                self.device
            )
            force_default_mask = aligned
        env_ids = expanded

        # Fall-state initialization curriculum: a fraction of resets start
        # from a random tumbled pose rather than a reference clip, forcing
        # get-up skills to stay tactically live.
        control = self.battle_control
        fall_prob = control.config.fall_init_prob
        self.battle_fall_init_mask[env_ids] = (
            torch.rand(len(env_ids), device=self.device) < fall_prob
            if fall_prob > 0.0
            else False
        )
        fall_subset = self.battle_fall_init_mask[env_ids]
        control.mark_fall_init(env_ids, fall_subset)
        forced = fall_subset
        if control._cross_morph and hasattr(self.simulator, "get_active_opponent_mask"):
            # Mixed-morphology arenas: the motion lib belongs to the EGO
            # robot; envs currently hosting a FOREIGN body reset to
            # default/fall states (per-family motion libraries are the
            # follow-up). Ego-family opponents keep reference-state init.
            forced = forced | self.simulator.get_active_opponent_mask()[env_ids]
        if forced.any():
            force_default_mask = (
                forced.clone()
                if force_default_mask is None
                else force_default_mask | forced
            )
        return super().reset(
            env_ids,
            sample_flat=sample_flat,
            force_default_mask=force_default_mask,
            disable_motion_resample=disable_motion_resample,
        )

    # ------------------------------------------------------------------
    # Step: mirror resets across partners
    # ------------------------------------------------------------------
    def step(self, action: Tensor):
        obs, rew, reset_buf, terminate_buf, extras = super().step(action)
        # A match always resets as a unit: control-side conditions are
        # already symmetric; this also covers asymmetric sources (a
        # recipe's own terminations, the viewer's reset key). In place: the
        # returned tensors (and extras["terminate"]) are the episode owner's.
        partner = self.partner
        reset_buf.copy_(reset_buf | reset_buf[partner])
        terminate_buf.copy_(terminate_buf | terminate_buf[partner])
        return obs, rew, reset_buf, terminate_buf, extras


__all__ = [
    "BattleEnv",
    "BattleResetPose",
    "BattleSensing",
    "BattleSpawnPlacer",
    "net_body_contact_forces",
    "place_arena_grid",
]
