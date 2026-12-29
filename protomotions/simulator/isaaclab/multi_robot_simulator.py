# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0

"""Two-morphology Isaac Lab 3 simulator (MULTI_ROBOT_LEAGUE_PLAN Phase 3).

Block-partitioned for paired battle envs: side A (ego block, envs
``[0..N)``) runs ``robot_config``; side B (opponent block, ``[N..2N)``)
runs ``simulator_config.opponent_robot_config``. PhysX articulation views
must be homogeneous, so BOTH robots are spawned in EVERY env (Isaac Lab
clones prims per env) and each env's inactive twin is parked far below
the arena — re-parked on every reset so free-fall drift stays bounded.

Tensor contract to the env: state getters return zero-padded common-order
tensors ``[num_envs, max(num_bodies), ...]`` / ``[num_envs, max(num_dofs)]``;
``step()`` takes ``[num_envs, max(num_actions)]`` and routes each block's
leading columns to its own articulation with its own DataConversionMapping
and PD gains. With identical robot configs on both sides the padding is a
no-op and this reduces to the single-robot behavior (validation rung 1).

Contacts. Upstream's partner-resolved contact matrix
(``get_contact_forces``, ``contact_layout``) is robot A's, as in the
single-robot simulator: rows of envs where robot B is live read the parked
twin (zeros). Battle hit detection needs what that matrix cannot give — the
force between the two fighters, which live in two different envs — so this
simulator also reports each body's NET contact force
(:meth:`get_net_body_contact_forces`, both robots, padded common order),
from an unfiltered net read of a PhysX contact view per robot (Newton: one
unfiltered contact sensor per body). :func:`isaaclab_net_body_contact_forces`
is the same read for the single-robot :class:`IsaacLabSimulator`.

Isaac Lab 3 notes: asset data are warp arrays (``wp.to_torch``); roots are
written as link pose + COM velocity (the parent's convention); joint names
go through ``build_isaaclab_joint_name_map`` (Lab 3's MJCF importer renames
multi-axis joints); robot B's USD is converted from its MJCF exactly like
robot A's. The rotvec D6 adapter (``_dof_euler_to_rotvec``) is robot A's
only; robot B writes Euler DOFs as configured.
"""

import logging
from typing import Dict, List, Optional

import torch
import warp as wp

from protomotions.robot_configs.base import ControlType
from protomotions.simulator.base_simulator.contacts import ContactLayout
from protomotions.simulator.base_simulator.simulator import (
    convert_linear_velocity_reference,
)
from protomotions.simulator.base_simulator.simulator_state import (
    DataConversionMapping,
    ObjectState,
    ResetState,
    RobotState,
    RootOnlyState,
    StateConversion,
)
from protomotions.simulator.isaaclab.simulator import IsaacLabSimulator
from protomotions.simulator.isaaclab.utils.actuator_groups import (
    build_isaaclab_joint_name_map,
    resolve_actuator_specs_for_control_type,
)
from protomotions.simulator.isaaclab.utils.scene import SceneCfg

log = logging.getLogger(__name__)

TWIN_PARK_Z = -50.0
ROBOT_B_PRIM_ROOT = "/World/envs/env_.*/Robot_B"
_NEWTON_BACKENDS = ("newton", "newton_mjwarp")


def _to_torch(x) -> torch.Tensor:
    return x if torch.is_tensor(x) else wp.to_torch(x)


def _contact_body_names(robot_config) -> List[str]:
    """The robot's contact bodies, expanded like the simulator's ContactLayout."""
    if not robot_config.contact_bodies:
        return []
    return list(
        ContactLayout.build(
            robot_config.kinematic_info.body_names,
            0,
            0,
            contact_bodies=robot_config.contact_bodies,
        ).body_index
    )


def _robot_usd_path(config, robot_config) -> str:
    """Robot USD the same way SceneCfg resolves robot A's (Lab 3 conversion)."""
    from protomotions.simulator.isaaclab.utils.mjcf_to_usd import (
        convert_robot_mjcf_to_usd,
    )
    from protomotions.simulator.isaaclab.utils.scene import (
        _resolve_robot_asset_file,
    )

    lab3_usd = getattr(robot_config.asset, "lab3_usd_asset_file_name", None)
    if lab3_usd:
        path = _resolve_robot_asset_file(robot_config, lab3_usd)
    else:
        path = convert_robot_mjcf_to_usd(robot_config.asset)
    if getattr(config, "physics_backend", "physx") in _NEWTON_BACKENDS:
        from protomotions.simulator.isaaclab.utils.collision_baking import (
            ensure_baked_collision_usd,
        )

        path = str(ensure_baked_collision_usd(original_path=path, approximation="convexHull"))
    return str(path)


class MultiRobotSceneCfg(SceneCfg):
    """SceneCfg with a second articulation (``robot_b``) per env."""

    def __init__(self, config, robot_config, opponent_robot_config, **kwargs):
        super().__init__(config, robot_config, **kwargs)
        import isaaclab.sim as sim_utils
        from isaaclab.actuators import IdealPDActuatorCfg, ImplicitActuatorCfg
        from isaaclab.assets import ArticulationCfg
        from isaaclab.sensors import ContactSensorCfg

        from protomotions.simulator.isaaclab.utils.usd_body_paths import (
            resolve_robot_prim_paths,
        )

        opp = opponent_robot_config
        newton_backend = getattr(config, "physics_backend", "physx") in _NEWTON_BACKENDS
        ActuatorConfig = (
            ImplicitActuatorCfg
            if opp.control.control_type == ControlType.BUILT_IN_PD and not newton_backend
            else IdealPDActuatorCfg
        )
        joint_names = build_isaaclab_joint_name_map(opp.kinematic_info)
        control_info = {
            joint_names.semantic_to_backend[name]: info
            for name, info in opp.control.control_info.items()
        }
        actuators = {}
        for group in resolve_actuator_specs_for_control_type(
            control_info, opp.control.control_type
        ):
            actuators[group.name] = ActuatorConfig(
                joint_names_expr=list(group.joint_names_expr), **group.params
            )

        usd_path = _robot_usd_path(config, opp)
        contact_names = _contact_body_names(opp)
        root_prim_path, body_prim_paths = resolve_robot_prim_paths(
            usd_path, contact_names
        )
        activate_contact_sensors = bool(contact_names)
        from protomotions.simulator.isaaclab.utils.mjcf_to_usd import physx_variants

        spawn = sim_utils.UsdFileCfg(
            usd_path=usd_path,
            variants=physx_variants(usd_path),
            activate_contact_sensors=activate_contact_sensors,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=opp.asset.disable_gravity,
                retain_accelerations=False,
                linear_damping=opp.asset.linear_damping,
                angular_damping=opp.asset.angular_damping,
                max_linear_velocity=opp.asset.max_linear_velocity,
                max_angular_velocity=opp.asset.max_angular_velocity,
                max_depenetration_velocity=config.sim.physx.max_depenetration_velocity,
            ),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=opp.asset.self_collisions,
                solver_position_iteration_count=config.sim.physx.num_position_iterations,
                solver_velocity_iteration_count=config.sim.physx.num_velocity_iterations,
            ),
            collision_props=sim_utils.CollisionPropertiesCfg(
                contact_offset=config.sim.physx.contact_offset,
                rest_offset=config.sim.physx.rest_offset,
            ),
            visual_material=None,
        )
        default_joint_pos = (
            {
                joint_names.semantic_to_backend[name]: float(opp.default_dof_pos[i])
                for i, name in enumerate(opp.kinematic_info.dof_names)
            }
            if opp.default_dof_pos is not None
            else {".*": 0.0}
        )
        # Spawn offset keeps the twins from interpenetrating before the
        # first reset parks/places them.
        self.robot_b = ArticulationCfg(
            prim_path=ROBOT_B_PRIM_ROOT,
            articulation_root_prim_path=root_prim_path,
            spawn=spawn,
            init_state=ArticulationCfg.InitialStateCfg(
                pos=(1.5, 0.0, 0.0),
                joint_pos=default_joint_pos,
                joint_vel={".*": 0.0},
            ),
            actuators=actuators,
        )

        if activate_contact_sensors and newton_backend:
            # Newton: no PhysX many-to-many view; one unfiltered per-body net
            # force sensor (as SceneCfg does for robot A). The attr prefix
            # keeps same-named bodies of the two robots apart.
            for body_name in contact_names:
                setattr(
                    self,
                    f"contact_sensor_b_{body_name}",
                    ContactSensorCfg(
                        prim_path=f"{ROBOT_B_PRIM_ROOT}/{body_prim_paths[body_name]}",
                        filter_prim_paths_expr=[],
                        history_length=1,
                    ),
                )


def _physx_net_contact_view(simulator, robot_prim: str, body_prim_paths: Dict[str, str], body_names):
    """A PhysX rigid contact view over ``body_names`` of ``robot_prim`` in every
    env (env-major, then ``body_names`` order), filtered on the terrain only:
    the view is read for its UNFILTERED net force (``get_net_contact_forces``),
    the filter just has to exist."""
    from isaaclab_physx.physics import PhysxManager

    sources, filters = [], []
    for env_path in simulator._scene.env_prim_paths:
        for name in body_names:
            sources.append(f"{env_path}/{robot_prim}/{body_prim_paths[name]}")
            filters.append(["/World/ground/terrain/mesh"])
    return PhysxManager.get_physics_sim_view().create_rigid_contact_view(
        sources, filter_patterns=filters
    )


def _scatter_rows(rows: torch.Tensor, body_ids, num_envs: int, width: int, device):
    """[num_envs, R, 3] rows -> [num_envs, width, 3] at common ``body_ids``."""
    out = torch.zeros(num_envs, width, 3, device=device)
    out[:, torch.as_tensor(body_ids, dtype=torch.long, device=device)] = rows.to(device)
    return out


def isaaclab_net_body_contact_forces(simulator: IsaacLabSimulator) -> torch.Tensor:
    """Per-body NET contact force of robot A [num_envs, num_bodies, 3], common
    order, world frame, N; zeros for bodies outside ``robot.contact_bodies``.

    The net force sums every contact on the body — terrain, self, scene and
    ANOTHER ENV'S ROBOT (battle partners live in two envs) — which the
    partner-resolved ``get_contact_forces`` matrix cannot express. PhysX: the
    unfiltered net read of the simulator's own contact view; Newton: the
    per-body net sensors (``_contact_sensor_map``). Raises when the robot
    declares no contact bodies.
    """
    if not simulator.contacts_enabled:
        raise ValueError(
            "net body contact forces need robot.contact_bodies (none declared)"
        )
    layout = simulator.contact_layout
    num_envs = simulator.num_envs
    rows = len(layout.body_index)
    width = simulator._num_bodies
    if getattr(simulator, "_newton_backend", False):
        net = torch.stack(
            [
                _to_torch(simulator._contact_sensor_map[name].data.net_forces_w)[:, 0, :]
                for name in layout.body_index
            ],
            dim=1,
        )
    else:
        raw = simulator._contact_matrix_view.get_net_contact_forces(
            dt=simulator._sim.get_physics_dt()
        )
        net = _to_torch(raw).reshape(num_envs, rows, 3)
    return _scatter_rows(net, layout.common_body_ids, num_envs, width, simulator.device)


class MultiRobotIsaacLabSimulator(IsaacLabSimulator):
    """Isaac Lab 3 simulator hosting two robot morphologies in paired blocks."""

    def __init__(self, config, robot_config, **kwargs):
        opp_config = getattr(config, "opponent_robot_config", None)
        if opp_config is None:
            raise ValueError(
                "MultiRobotIsaacLabSimulator requires "
                "simulator_config.opponent_robot_config"
            )
        self.opp_robot_config = opp_config
        super().__init__(config=config, robot_config=robot_config, **kwargs)
        # Before the env reads the padded widths; the base class builds the
        # simulation later (_initialize_with_markers -> _create_simulation).
        self._init_active_morphology()

        if self._pad_actions != self._na_a:
            # Action buffers were allocated at side A's width; the padded
            # contract is [num_envs, max_actions].
            for name in ("_common_actions", "_previous_actions", "_prev_prev_actions"):
                setattr(
                    self,
                    name,
                    torch.zeros(
                        self.num_envs, self._pad_actions,
                        device=self.device, dtype=torch.float,
                    ),
                )

        if self._domain_randomization:
            raise NotImplementedError(
                "Domain randomization is not supported by the multi-robot "
                "simulator yet (single root view assumptions)"
            )
        if self.config.pd_target_max_accel is not None and self._pad_actions != self._na_a:
            log.warning(
                "pd_target_max_accel with padded multi-robot actions clamps the "
                "padded columns too (harmless: they are never applied)"
            )

    def _robot_b_body_prim_paths(self) -> Dict[str, str]:
        """Robot B's contact bodies as USD-relative prim paths. Looked up here,
        not kept on the scene cfg: InteractiveScene takes every attribute of
        that cfg for an asset."""
        from protomotions.simulator.isaaclab.utils.usd_body_paths import (
            resolve_robot_prim_paths,
        )

        _, paths = resolve_robot_prim_paths(
            self._scene.cfg.robot_b.spawn.usd_path,
            _contact_body_names(self.opp_robot_config),
        )
        return dict(paths)

    def _refresh_active_rows(self) -> None:
        self._rows_a = (~self._active_b).nonzero(as_tuple=False).flatten()
        self._rows_b = self._active_b.nonzero(as_tuple=False).flatten()

    def set_active_morphology(self, env_ids: torch.Tensor, use_b: torch.Tensor) -> None:
        """Flip which articulation is live in the given OPPONENT-half envs.

        Called by the league when an arena's sampled opponent changes
        family; the caller resets those envs immediately after, so only the
        newly-INACTIVE twin needs parking here."""
        if (env_ids < self._half).any():
            raise ValueError("ego-half envs host the ego robot permanently")
        changed = self._active_b[env_ids] != use_b
        if not changed.any():
            return
        ids = env_ids[changed]
        self._active_b[ids] = use_b[changed]
        self._refresh_active_rows()
        now_b = self._active_b[ids]
        self._park_twin_rows(self._robot, ids[now_b], TWIN_PARK_Z)
        self._park_twin_rows(self._robot_b, ids[~now_b], TWIN_PARK_Z - 10.0)
        self._invalidate_state_cache()

    def get_active_opponent_mask(self) -> torch.Tensor:
        """[num_envs] bool: True where robot B is the live articulation."""
        return self._active_b.clone()

    def get_body_masses_for(self, family_b: bool) -> torch.Tensor:
        """Common-order body masses [nb] for one robot family."""
        if family_b:
            masses = _to_torch(self._robot_b.data.default_mass).to(self.device)
            return masses[0][self.data_conversion_b.body_convert_to_common]
        masses = _to_torch(self._robot.data.default_mass).to(self.device)
        return masses[0][self.data_conversion.body_convert_to_common]

    # ------------------------------------------------------------------
    # Scene / views
    # ------------------------------------------------------------------
    def _get_scene_cfg(self):
        if self.scene_lib.num_scenes() > 0:
            raise NotImplementedError(
                "Scene objects are not supported by the multi-robot simulator yet"
            )
        return MultiRobotSceneCfg(
            config=self.config,
            robot_config=self.robot_config,
            opponent_robot_config=self.opp_robot_config,
            num_envs=self.config.num_envs,
            env_spacing=getattr(self.config, "env_spacing", 2.0),
            scene_cfgs=None,
            terrain=self.terrain,
            projectile_config=self._proj_config,
            replicate_physics=False,  # two distinct articulations per env
            filter_collisions=self.config.filter_env_collisions,
        )

    def _init_active_morphology(self) -> None:
        ki_a = self.robot_config.kinematic_info
        ki_b = self.opp_robot_config.kinematic_info
        self._nb_a, self._nb_b = ki_a.num_bodies, ki_b.num_bodies
        self._nd_a, self._nd_b = ki_a.num_dofs, ki_b.num_dofs
        self._na_a = self.robot_config.number_of_actions
        self._na_b = self.opp_robot_config.number_of_actions
        self._pad_bodies = max(self._nb_a, self._nb_b)
        self._pad_dofs = max(self._nd_a, self._nd_b)
        self._pad_actions = max(self._na_a, self._na_b)
        # Env-facing state widths: envs allocating sim-state-shaped buffers
        # (state history, action buffers) must use the PADDED dims, not the
        # ego robot's (BaseEnv reads these via getattr with ego fallbacks).
        self.state_num_bodies = self._pad_bodies
        self.state_num_dofs = self._pad_dofs
        self.state_action_dim = self._pad_actions

        if self.num_envs % 2 != 0:
            raise ValueError("Multi-robot battle envs must come in pairs")
        self._half = self.num_envs // 2
        # Per-env active morphology (MULTI_ROBOT_LEAGUE_PLAN rung 4): robot B
        # is active only where the league assigned an opponent of that
        # family. Boot state: robot A everywhere (pure self-play) — the ego
        # half [0..N) is A permanently; the opponent half flips per match
        # via set_active_morphology().
        self._active_b = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._refresh_active_rows()

    def _create_simulation(self) -> None:
        super()._create_simulation()
        self._robot_b = self._scene["robot_b"]
        self._contact_names_b = _contact_body_names(self.opp_robot_config)
        self._contact_sensor_map_b = {}
        self._contact_view_b = None
        if self._contact_names_b:
            if self._newton_backend:
                for name in self._contact_names_b:
                    self._contact_sensor_map_b[name] = self._scene[
                        f"contact_sensor_b_{name}"
                    ]
            else:
                self._contact_view_b = _physx_net_contact_view(
                    self,
                    "Robot_B",
                    self._robot_b_body_prim_paths(),
                    self._contact_names_b,
                )
        self._park_inactive_twins()

    def _park_inactive_twins(self) -> None:
        """Teleport each env's inactive articulation far below the arena.

        Robot A instances in the opponent block and robot B instances in the
        ego block never fight; they sit at TWIN_PARK_Z (staggered so the two
        parked shelves cannot interpenetrate) with zeroed velocities.
        """
        self._park_twin_rows(self._robot, self._rows_b, TWIN_PARK_Z)
        self._park_twin_rows(self._robot_b, self._rows_a, TWIN_PARK_Z - 10.0)

    def _park_twin_rows(self, robot, rows: torch.Tensor, park_z: float) -> None:
        if rows.numel() == 0:
            return
        pos = _to_torch(robot.data.root_pos_w)[rows].clone()
        quat = _to_torch(robot.data.root_quat_w)[rows].clone()
        pos[:, 2] = park_z
        robot.write_root_link_pose_to_sim_index(
            root_pose=torch.cat((pos, quat), dim=-1), env_ids=rows
        )
        robot.write_root_com_velocity_to_sim_index(
            root_velocity=torch.zeros(rows.numel(), 6, device=self.device),
            env_ids=rows,
        )
        num_dofs = _to_torch(robot.data.joint_pos).shape[1]
        zeros = torch.zeros(rows.numel(), num_dofs, device=self.device)
        robot.set_joint_position_target(zeros, joint_ids=None, env_ids=rows)
        robot.write_joint_state_to_sim(zeros, zeros.clone(), None, rows)

    # ------------------------------------------------------------------
    # Conversion mappings / gains for side B
    # ------------------------------------------------------------------
    def _finalize_setup(self) -> None:
        super()._finalize_setup()  # side A: gains, data_conversion, verify

        ki_b = self.opp_robot_config.kinematic_info
        sim_body_names = list(self._robot_b.body_names)
        names_b = build_isaaclab_joint_name_map(ki_b)
        sim_dof_names = [
            names_b.backend_to_semantic[name] for name in self._robot_b.joint_names
        ]
        self.data_conversion_b = DataConversionMapping(
            body_convert_to_common=torch.tensor(
                [sim_body_names.index(n) for n in ki_b.body_names],
                dtype=torch.long, device=self.device,
            ),
            body_convert_to_sim=torch.tensor(
                [ki_b.body_names.index(n) for n in sim_body_names],
                dtype=torch.long, device=self.device,
            ),
            dof_convert_to_sim=torch.tensor(
                [ki_b.dof_names.index(n) for n in sim_dof_names],
                dtype=torch.long, device=self.device,
            ),
            dof_convert_to_common=torch.tensor(
                [sim_dof_names.index(n) for n in ki_b.dof_names],
                dtype=torch.long, device=self.device,
            ),
            sim_w_last=self.config.w_last,
        )
        self._verify_joint_limits_b()

    def _verify_joint_limits_b(self) -> None:
        ki_b = self.opp_robot_config.kinematic_info
        limits = _to_torch(self._robot_b.data.joint_pos_limits)[0].to(self.device)
        lower = limits[:, 0][self.data_conversion_b.dof_convert_to_common]
        upper = limits[:, 1][self.data_conversion_b.dof_convert_to_common]
        max_diff = torch.maximum(
            (lower - ki_b.dof_limits_lower.to(self.device)).abs().max(),
            (upper - ki_b.dof_limits_upper.to(self.device)).abs().max(),
        )
        if max_diff > 1e-5:
            raise ValueError(f"Side-B joint limits disagree with MJCF by {max_diff:.2e}")

    # ------------------------------------------------------------------
    # Padded per-block state getters
    # ------------------------------------------------------------------
    def _pad_cat(self, a: torch.Tensor, b: torch.Tensor, width: int) -> torch.Tensor:
        """Scatter per-family tensors into env order, zero-padding dim 1.

        ``a`` rows correspond to self._rows_a, ``b`` to self._rows_b (the
        getters take rows in that order). With contiguous blocks this
        reduces to the original block cat."""

        def pad(t):
            if t.dim() < 2 or t.shape[1] == width:
                return t
            shape = list(t.shape)
            shape[1] = width - t.shape[1]
            return torch.cat([t, torch.zeros(shape, device=t.device, dtype=t.dtype)], dim=1)

        a, b = pad(a), pad(b)
        out = torch.zeros((self.num_envs,) + tuple(a.shape[1:]), device=a.device, dtype=a.dtype)
        out[self._rows_a] = a
        out[self._rows_b] = b
        return out

    @staticmethod
    def _rows(t, rows: torch.Tensor) -> torch.Tensor:
        return _to_torch(t).clone()[rows]

    @staticmethod
    def _fit_width(t: torch.Tensor, width: int) -> torch.Tensor:
        """Slice or zero-pad dim 1 to ``width`` (reset states arrive at the
        padded width; an ego-width tensor pads with zeros for the wider side)."""
        if t.shape[1] == width:
            return t
        if t.shape[1] > width:
            return t[:, :width]
        pad = torch.zeros(t.shape[0], width - t.shape[1], device=t.device, dtype=t.dtype)
        return torch.cat([t, pad], dim=1)

    def _sides(self):
        return (
            (self._robot, self._rows_a, self.data_conversion, self._nb_a),
            (self._robot_b, self._rows_b, self.data_conversion_b, self._nb_b),
        )

    def get_root_state(self, env_ids: Optional[torch.Tensor] = None) -> RootOnlyState:
        # Full-batch reads are memoized per physics step, as the parent's are
        # (the state only changes when physics steps or a reset/park writes).
        return self._cached_state("mr_root_state", self._get_root_state_uncached, env_ids)

    def _get_root_state_uncached(self, env_ids: Optional[torch.Tensor] = None):
        states = []
        for robot, rows, conv, _nb in self._sides():
            states.append(
                RootOnlyState(
                    root_pos=self._rows(robot.data.root_pos_w, rows),
                    root_rot=self._rows(robot.data.root_quat_w, rows),
                    root_vel=self._rows(robot.data.root_link_lin_vel_w, rows),
                    root_ang_vel=self._rows(robot.data.root_ang_vel_w, rows),
                    state_conversion=StateConversion.SIMULATOR,
                ).convert_to_common(conv)
            )
        a, b = states
        merged = RootOnlyState(
            root_pos=self._pad_cat(a.root_pos, b.root_pos, 3),
            root_rot=self._pad_cat(a.root_rot, b.root_rot, 4),
            root_vel=self._pad_cat(a.root_vel, b.root_vel, 3),
            root_ang_vel=self._pad_cat(a.root_ang_vel, b.root_ang_vel, 3),
            state_conversion=StateConversion.COMMON,
        )
        return merged[env_ids] if env_ids is not None else merged

    def get_bodies_state(self, env_ids: Optional[torch.Tensor] = None) -> RobotState:
        # Full-batch reads are memoized per physics step, as the parent's are
        # (the state only changes when physics steps or a reset/park writes).
        return self._cached_state("mr_bodies_state", self._get_bodies_state_uncached, env_ids)

    def _get_bodies_state_uncached(self, env_ids: Optional[torch.Tensor] = None):
        states = []
        for robot, rows, conv, nb in self._sides():
            # Link-origin velocities, as the single-robot simulator reads them.
            states.append(
                RobotState(
                    rigid_body_pos=self._rows(robot.data.body_pos_w, rows).view(-1, nb, 3),
                    rigid_body_rot=self._rows(robot.data.body_quat_w, rows).view(-1, nb, 4),
                    rigid_body_vel=self._rows(robot.data.body_link_lin_vel_w, rows).view(
                        -1, nb, 3
                    ),
                    rigid_body_ang_vel=self._rows(robot.data.body_ang_vel_w, rows).view(
                        -1, nb, 3
                    ),
                    state_conversion=StateConversion.SIMULATOR,
                ).convert_to_common(conv)
            )
        a, b = states
        p = self._pad_bodies
        merged = RobotState(
            rigid_body_pos=self._pad_cat(a.rigid_body_pos, b.rigid_body_pos, p),
            rigid_body_rot=self._pad_cat(a.rigid_body_rot, b.rigid_body_rot, p),
            rigid_body_vel=self._pad_cat(a.rigid_body_vel, b.rigid_body_vel, p),
            rigid_body_ang_vel=self._pad_cat(a.rigid_body_ang_vel, b.rigid_body_ang_vel, p),
            state_conversion=StateConversion.COMMON,
        )
        return merged[env_ids] if env_ids is not None else merged

    def get_dof_state(self, env_ids: Optional[torch.Tensor] = None) -> RobotState:
        # Full-batch reads are memoized per physics step, as the parent's are
        # (the state only changes when physics steps or a reset/park writes).
        return self._cached_state("mr_dof_state", self._get_dof_state_uncached, env_ids)

    def _get_dof_state_uncached(self, env_ids: Optional[torch.Tensor] = None):
        states = []
        for idx, (robot, rows, conv, _nb) in enumerate(self._sides()):
            dof_pos = self._rows(robot.data.joint_pos, rows)
            dof_vel = self._rows(robot.data.joint_vel, rows)
            if idx == 0:
                # rotvec-parametrized D6 triplets (robot A's adapter; no-op
                # unless enabled) -> framework euler convention
                dof_pos = self._dof_rotvec_to_euler(dof_pos)
                dof_vel = self._dof_vel_omega_to_euler(dof_vel, dof_pos)
            states.append(
                RobotState(
                    dof_pos=dof_pos,
                    dof_vel=dof_vel,
                    state_conversion=StateConversion.SIMULATOR,
                ).convert_to_common(conv)
            )
        a, b = states
        merged = RobotState(
            dof_pos=self._pad_cat(a.dof_pos, b.dof_pos, self._pad_dofs),
            dof_vel=self._pad_cat(a.dof_vel, b.dof_vel, self._pad_dofs),
            state_conversion=StateConversion.COMMON,
        )
        return merged[env_ids] if env_ids is not None else merged

    def get_dof_forces(self, env_ids: Optional[torch.Tensor] = None) -> RobotState:
        # Full-batch reads are memoized per physics step, as the parent's are
        # (the state only changes when physics steps or a reset/park writes).
        return self._cached_state("mr_dof_forces", self._get_dof_forces_uncached, env_ids)

    def _get_dof_forces_uncached(self, env_ids: Optional[torch.Tensor] = None):
        states = []
        for robot, rows, conv, _nb in self._sides():
            states.append(
                RobotState(
                    dof_forces=self._rows(robot.data.applied_torque, rows),
                    state_conversion=StateConversion.SIMULATOR,
                ).convert_to_common(conv)
            )
        a, b = states
        merged = RobotState(
            dof_forces=self._pad_cat(a.dof_forces, b.dof_forces, self._pad_dofs),
            state_conversion=StateConversion.COMMON,
        )
        return merged[env_ids] if env_ids is not None else merged

    def get_net_body_contact_forces(self) -> torch.Tensor:
        """Per-body NET contact force [num_envs, max(num_bodies), 3], common
        order per env's live robot, zero rows for bodies without contact
        reporting. See the module docstring."""
        a = isaaclab_net_body_contact_forces(self)  # robot A in every env
        b = torch.zeros(self.num_envs, self._nb_b, 3, device=self.device)
        names_b = self._contact_names_b
        if names_b:
            if self._newton_backend:
                net = torch.stack(
                    [
                        _to_torch(self._contact_sensor_map_b[n].data.net_forces_w)[:, 0, :]
                        for n in names_b
                    ],
                    dim=1,
                )
            else:
                raw = self._contact_view_b.get_net_contact_forces(
                    dt=self._sim.get_physics_dt()
                )
                net = _to_torch(raw).reshape(self.num_envs, len(names_b), 3)
            ids_b = [self.opp_robot_config.kinematic_info.body_names.index(n) for n in names_b]
            b = _scatter_rows(net, ids_b, self.num_envs, self._nb_b, self.device)
        return self._pad_cat(a[self._rows_a], b[self._rows_b], self._pad_bodies)

    def get_body_masses(self) -> torch.Tensor:
        a = _to_torch(self._robot.data.default_mass).to(self.device)[self._rows_a][
            :, self.data_conversion.body_convert_to_common
        ]
        b = _to_torch(self._robot_b.data.default_mass).to(self.device)[self._rows_b][
            :, self.data_conversion_b.body_convert_to_common
        ]
        return self._pad_cat(a, b, self._pad_bodies)

    def get_num_actors_per_env(self) -> int:
        return 2

    def get_default_robot_reset_state(self) -> ResetState:
        """Per-side default pose: block A rows carry robot A's default pose
        and stance height, block B rows robot B's (dof width padded)."""
        state = super().get_default_robot_reset_state()  # family A everywhere
        state.dof_pos = self._fit_width(state.dof_pos, self._pad_dofs)
        state.dof_vel = self._fit_width(state.dof_vel, self._pad_dofs)
        rows_b = self._rows_b
        if rows_b.numel() > 0:
            opp = self.opp_robot_config
            dof_b = opp.default_dof_pos.to(self.device)
            state.dof_pos[rows_b, : dof_b.shape[0]] = dof_b.unsqueeze(0)
            state.dof_pos[rows_b, dof_b.shape[0]:] = 0.0
            state.root_pos[rows_b, 2] = opp.default_root_height
        return state

    # ------------------------------------------------------------------
    # Actions: per-block routing
    # ------------------------------------------------------------------
    def _apply_control(self) -> None:
        if self.control_type != ControlType.BUILT_IN_PD:
            raise NotImplementedError(
                f"Multi-robot simulator supports BUILT_IN_PD only, got "
                f"{self.control_type}"
            )
        targets = self._get_actions_for_physics_step()
        ta = targets[self._rows_a][:, : self._nd_a][:, self.data_conversion.dof_convert_to_sim]
        ta = self._dof_euler_to_rotvec(ta)
        self._robot.set_joint_position_target(ta.detach(), joint_ids=None, env_ids=self._rows_a)
        if self._rows_b.numel() > 0:
            tb = targets[self._rows_b][:, : self._nd_b][
                :, self.data_conversion_b.dof_convert_to_sim
            ]
            self._robot_b.set_joint_position_target(
                tb.detach(), joint_ids=None, env_ids=self._rows_b
            )
        self._advance_action_latency()

    # ------------------------------------------------------------------
    # Resets: per-block writes + twin re-parking
    # ------------------------------------------------------------------
    def _write_side(self, robot, side: ResetState, ids: torch.Tensor, rotvec: bool) -> None:
        """Write a SIM-order reset state to one articulation (the parent's
        link-pose + COM-velocity convention)."""
        from protomotions.utils.rotations import quat_rotate

        com_b = _to_torch(robot.data.body_com_pos_b)[:, 0][ids]
        com_w = quat_rotate(side.root_rot, com_b, w_last=True)
        com_velocity = convert_linear_velocity_reference(
            side.root_vel, side.root_ang_vel, torch.zeros_like(com_w), com_w
        )
        robot.write_root_link_pose_to_sim_index(
            root_pose=torch.cat((side.root_pos, side.root_rot), dim=-1), env_ids=ids
        )
        robot.write_root_com_velocity_to_sim_index(
            root_velocity=torch.cat((com_velocity, side.root_ang_vel), dim=-1),
            env_ids=ids,
        )
        dof_pos, dof_vel = side.dof_pos, side.dof_vel
        if rotvec:
            dof_vel = self._dof_vel_euler_to_omega(dof_vel, dof_pos)
            dof_pos = self._dof_euler_to_rotvec(dof_pos)
        robot.set_joint_position_target(dof_pos.detach(), joint_ids=None, env_ids=ids)
        robot.write_joint_state_to_sim(dof_pos.detach(), dof_vel.detach(), None, ids)

    def reset_envs(
        self,
        new_states: ResetState,
        new_object_states: Optional[ObjectState] = None,
        env_ids: Optional[torch.Tensor] = None,
    ) -> None:
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device)
        if new_object_states is not None and self.scene_lib.num_objects_per_scene > 0:
            raise NotImplementedError("Scene objects unsupported (multi-robot)")

        self._common_actions[env_ids] = 0.0
        self._previous_actions[env_ids] = 0.0
        self._prev_prev_actions[env_ids] = 0.0
        self._sampled_action_latency_ms[env_ids] = 0.0
        self._action_latency_elapsed_ms[env_ids] = 0.0
        self._steps_since_reset[env_ids] = 0

        in_a = ~self._active_b[env_ids]
        for robot, conv, nd, ids, sel, rotvec in (
            (self._robot, self.data_conversion, self._nd_a, env_ids[in_a], in_a, True),
            (self._robot_b, self.data_conversion_b, self._nd_b, env_ids[~in_a], ~in_a, False),
        ):
            if ids.numel() == 0:
                continue
            side = ResetState(
                root_pos=new_states.root_pos[sel],
                root_rot=new_states.root_rot[sel],
                root_vel=new_states.root_vel[sel],
                root_ang_vel=new_states.root_ang_vel[sel],
                dof_pos=self._fit_width(new_states.dof_pos[sel], nd),
                dof_vel=self._fit_width(new_states.dof_vel[sel], nd),
                state_conversion=new_states.state_conversion,
            )
            if rotvec:
                # Robot A's hinge-branch wrap (the parent's reset does it;
                # its limit tables are robot A's).
                self._canonicalize_reset_dof_pos(side)
            side = side.convert_to_sim(conv)
            self._write_side(robot, side, ids, rotvec)

        # Re-park the reset envs' inactive twins: bounds free-fall drift.
        self._park_twin_rows(self._robot, env_ids[~in_a], TWIN_PARK_Z)
        self._park_twin_rows(self._robot_b, env_ids[in_a], TWIN_PARK_Z - 10.0)
        # Push written state into the sim (as the parent does) and drop the
        # memoized state reads.
        self._scene.write_data_to_sim()
        self._sim.forward()
        self._invalidate_state_cache()
        if self.contacts_enabled:
            self._contact_forces[env_ids] = 0

        if self._push_enabled:
            self._simulation_time[env_ids] = 0.0
            self._schedule_push(env_ids)
        self._reset_projectiles(env_ids)


__all__ = [
    "MultiRobotSceneCfg",
    "MultiRobotIsaacLabSimulator",
    "isaaclab_net_body_contact_forces",
]
