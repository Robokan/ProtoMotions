# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import logging
from pathlib import Path
from typing import Optional
from protomotions.components.terrains.terrain import Terrain
from protomotions.robot_configs.base import RobotConfig
import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.actuators import ImplicitActuatorCfg, IdealPDActuatorCfg
from isaaclab.utils.configclass import configclass
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.terrains.terrain_importer_cfg import TerrainImporterCfg
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR
from protomotions.simulator.isaaclab.utils.usd_utils import TrimeshTerrainImporter
from protomotions.simulator.isaaclab.utils.actuator_groups import (
    build_isaaclab_joint_name_map,
    resolve_actuator_specs_for_control_type,
)
from protomotions.simulator.isaaclab.utils.mjcf_to_usd import (
    convert_robot_mjcf_to_usd,
    physx_variants,
)
from protomotions.simulator.isaaclab.utils.usd_body_paths import (
    has_editable_colliders,
    resolve_robot_prim_paths,
)
from protomotions.simulator.isaaclab.config import IsaacLabSimulatorConfig
from protomotions.simulator.base_simulator.config import ProjectileConfig
from protomotions.robot_configs.base import ControlType
from protomotions.assets import resolve_asset_root
from protomotions.simulator.base_simulator.contacts import ContactLayout


@configclass
class TrimeshTerrainImporterCfg(TerrainImporterCfg):
    class_type: type = TrimeshTerrainImporter

    terrain_type: str = "trimesh"
    terrain_vertices: list = None
    terrain_faces: list = None


_ROBOT_PRIM_ROOT = "/World/envs/env_.*/Robot"
_NEWTON_BACKENDS = ("newton", "newton_mjwarp")

log = logging.getLogger(__name__)


def _resolve_robot_asset_file(robot_config: RobotConfig, file_name: str) -> str:
    """Absolute path of a robot-asset-relative file (prebuilt/variant USDs)."""
    path = Path(file_name).expanduser()
    if not path.is_absolute():
        path = resolve_asset_root(robot_config.asset.asset_root) / path
    return str(path.resolve())


def robot_collision_props(usd_path: str, physx, collision_enabled=None):
    """Spawn-time collider settings for a robot USD, or None if none can apply.

    The colliders of the prebuilt robots (go2, Atlas) are instanced, so the
    configured offsets have never reached them: every policy trained on them
    learned with the offsets PhysX derives from each shape's size. Say so once
    instead of handing Isaac Lab settings it warns about and drops.
    """
    if not has_editable_colliders(usd_path):
        log.info(
            "%s: all colliders are instanced; PhysX keeps its own contact/rest "
            "offsets (configured contact_offset=%s, rest_offset=%s%s not applied).",
            Path(usd_path).name,
            physx.contact_offset,
            physx.rest_offset,
            "" if collision_enabled is None else f", collision_enabled={collision_enabled}",
        )
        return None
    return sim_utils.CollisionPropertiesCfg(
        contact_offset=physx.contact_offset,
        rest_offset=physx.rest_offset,
        collision_enabled=collision_enabled,
    )


def _onboard_camera_cfg(name, cam, robot_config, body_prim_paths):
    """An OnboardCameraConfig as an Isaac Lab camera sensor.

    Parented to the body prim, so it rides the robot with no per-step pose
    bookkeeping of our own. Isaac Lab 3 dropped the separate TiledCamera --
    CameraCfg is batched -- so this imports whichever the installed version
    has.
    """
    import math

    try:
        from isaaclab.sensors import TiledCameraCfg as _CameraCfg
    except ImportError:
        from isaaclab.sensors import CameraCfg as _CameraCfg

    body_name = cam.body_name or robot_config.anchor_body_name
    body_path = f"{_ROBOT_PRIM_ROOT}/{body_prim_paths[body_name]}"

    # "world" convention: the camera looks along the parent body's +X with +Z
    # up, which for a robot is straight ahead and level -- so an identity
    # rotation is already a forward-facing camera and the two angles below are
    # departures from it. Quaternions are (x, y, z, w), Isaac Lab's order for
    # an offset. Pitch about +Y tips the view down; yaw about +Z swings it to
    # the left.
    pitch = math.radians(cam.pitch_deg) / 2.0
    yaw = math.radians(cam.yaw_deg) / 2.0
    qp = (0.0, math.sin(pitch), 0.0, math.cos(pitch))
    qy = (0.0, 0.0, math.sin(yaw), math.cos(yaw))
    rot = (
        qy[3] * qp[0] + qy[0] * qp[3] + qy[1] * qp[2] - qy[2] * qp[1],
        qy[3] * qp[1] - qy[0] * qp[2] + qy[1] * qp[3] + qy[2] * qp[0],
        qy[3] * qp[2] + qy[0] * qp[1] - qy[1] * qp[0] + qy[2] * qp[3],
        qy[3] * qp[3] - qy[0] * qp[0] - qy[1] * qp[1] - qy[2] * qp[2],
    )

    # Field of view is set through the aperture, the way a real lens does it:
    # hfov = 2 atan(aperture / 2f). Isaac Lab derives the vertical aperture
    # from the image aspect ratio, so a square image sees the same angle both
    # ways.
    focal_length = 24.0
    aperture = 2.0 * focal_length * math.tan(math.radians(cam.horizontal_fov_deg) / 2.0)

    return _CameraCfg(
        prim_path=f"{body_path}/{name}",
        offset=_CameraCfg.OffsetCfg(pos=tuple(cam.pos), rot=rot, convention="world"),
        data_types=list(cam.data_types),
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=focal_length,
            horizontal_aperture=aperture,
            clipping_range=tuple(cam.near_far),
        ),
        width=cam.width,
        height=cam.height,
        update_period=cam.update_period,
    )


@configclass
class SceneCfg(InteractiveSceneCfg):
    """Configuration for a cart-pole scene."""

    def __init__(
        self,
        config: IsaacLabSimulatorConfig,
        robot_config: RobotConfig,
        terrain: Optional[Terrain] = None,
        scene_cfgs=None,
        projectile_config: Optional[ProjectileConfig] = None,
        pretty=False,
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)

        activate_contact_sensors = bool(robot_config.contact_bodies)

        # lights
        if True:  # pretty:
            # This is way prettier, but also slower to render
            self.light = AssetBaseCfg(
                prim_path="/World/Light",
                spawn=sim_utils.DomeLightCfg(
                    intensity=750.0,
                    texture_file=f"{ISAAC_NUCLEUS_DIR}/Materials/Textures/Skies/PolyHaven/kloofendal_43d_clear_puresky_4k.hdr",
                ),
            )
        else:
            self.light = AssetBaseCfg(
                prim_path="/World/Light",
                spawn=sim_utils.DomeLightCfg(
                    intensity=3000.0, color=(0.75, 0.75, 0.75)
                ),
            )

        if scene_cfgs is not None:
            for obj_idx, obj_configs in enumerate(scene_cfgs):
                spawn_cfg = sim_utils.MultiAssetSpawnerCfg(
                    activate_contact_sensors=activate_contact_sensors,
                    assets_cfg=obj_configs,
                    random_choice=False,
                )
                # Rigid Object
                object = RigidObjectCfg(
                    prim_path=f"/World/envs/env_.*/Object_{obj_idx}",
                    spawn=spawn_cfg,
                    init_state=RigidObjectCfg.InitialStateCfg(),
                )
                setattr(self, f"object_{obj_idx}", object)

        # Projectile rigid objects (always created, independent of scene objects)
        if projectile_config is not None:
            proj_sizes = projectile_config.get_sizes()
            for proj_idx in range(projectile_config.num_projectiles):
                s = proj_sizes[proj_idx]
                proj_cfg = RigidObjectCfg(
                    prim_path=f"/World/envs/env_.*/Projectile_{proj_idx}",
                    spawn=sim_utils.CuboidCfg(
                        size=(s * 2, s * 2, s * 2),
                        rigid_props=sim_utils.RigidBodyPropertiesCfg(
                            kinematic_enabled=False,
                            enable_gyroscopic_forces=True,
                        ),
                        mass_props=sim_utils.MassPropertiesCfg(
                            density=projectile_config.density
                        ),
                        collision_props=sim_utils.CollisionPropertiesCfg(
                            contact_offset=0.02,
                            rest_offset=0.0,
                        ),
                        visual_material=sim_utils.PreviewSurfaceCfg(
                            diffuse_color=(0.8, 0.1, 0.1)
                        ),
                    ),
                    init_state=RigidObjectCfg.InitialStateCfg(
                        pos=(
                            float(proj_idx),
                            float(proj_idx),
                            projectile_config.hidden_z_for_index(proj_idx),
                        )
                    ),
                )
                setattr(self, f"projectile_{proj_idx}", proj_cfg)

        actuators = {}
        # Newton (Lab 3) cannot use IMPLICIT PD. Newton drives a joint from
        # joint_target_ke/kd only when its joint_target_mode is POSITION, and
        # MuJoCo builds its actuator array at model FINALIZE -- our own Newton
        # engine therefore sets the mode on the builder beforehand
        # (simulator/newton/simulator.py::_set_builder_dof_properties). Lab 3
        # binds ke/kd (a read-back shows the configured 40/5) but leaves the
        # mode at NONE/EFFORT and offers no pre-finalize hook, so the gains sit
        # inert: measured, joints missed the commanded default pose by 0.68 rad
        # mean / 3.78 rad worst while burning 26 Nm -- the legs flop. Setting
        # the mode after finalize does NOT help (verified). Explicit PD has Lab
        # compute the torque and Newton apply it: 0.097 rad / 3.4 Nm, matching
        # PhysX's 0.069 / 2.0.
        newton_backend = getattr(config, "physics_backend", "physx") in _NEWTON_BACKENDS
        ActuatorConfig = (
            ImplicitActuatorCfg
            if robot_config.control.control_type == ControlType.BUILT_IN_PD
            and not newton_backend
            else IdealPDActuatorCfg
        )
        joint_names = build_isaaclab_joint_name_map(robot_config.kinematic_info)
        isaaclab_control_info = {
            joint_names.semantic_to_backend[name]: control_info
            for name, control_info in robot_config.control.control_info.items()
        }
        actuator_groups = resolve_actuator_specs_for_control_type(
            isaaclab_control_info, robot_config.control.control_type
        )
        for actuator_group in actuator_groups:
            actuators[actuator_group.name] = ActuatorConfig(
                joint_names_expr=list(actuator_group.joint_names_expr),
                **actuator_group.params,
            )

        # Derive USD from the robot MJCF via IsaacLab 3 MjcfConverter, unless
        # the robot ships a prebuilt Lab 3 USD (fork: lab3_usd_asset_file_name).
        lab3_usd = getattr(robot_config.asset, "lab3_usd_asset_file_name", None)
        if lab3_usd:
            robot_usd_path = _resolve_robot_asset_file(robot_config, lab3_usd)
        else:
            robot_usd_path = convert_robot_mjcf_to_usd(robot_config.asset)
        opponent_usd = getattr(robot_config.asset, "opponent_usd_asset_file_name", None)
        opponent_usd_path = (
            _resolve_robot_asset_file(robot_config, opponent_usd)
            if opponent_usd
            else None
        )
        if newton_backend:
            # Same recipe our own Newton engine uses before finalize
            # (simulator/newton/simulator.py: approximate_meshes
            # "convex_hull"). MuJoCo-Warp generating contacts against raw
            # meshes diverges: Atlas (118 mesh collision geoms) blew up to
            # 3e13 by step 3, while shape-based ANYmal was fine. Baking
            # convexHull collision into the USD is the USD-side equivalent.
            from protomotions.simulator.isaaclab.utils.collision_baking import (
                ensure_baked_collision_usd,
            )

            robot_usd_path = str(
                ensure_baked_collision_usd(
                    original_path=robot_usd_path, approximation="convexHull"
                )
            )
            if opponent_usd_path is not None:
                opponent_usd_path = str(
                    ensure_baked_collision_usd(
                        original_path=opponent_usd_path, approximation="convexHull"
                    )
                )
        # contact_bodies may be "all" or glob selectors; expand like the
        # simulator's ContactLayout so names match its rows.
        contact_body_names = (
            list(
                ContactLayout.build(
                    robot_config.kinematic_info.body_names,
                    0,
                    0,
                    contact_bodies=robot_config.contact_bodies,
                ).body_index
            )
            if activate_contact_sensors
            else []
        )
        # Onboard cameras hang off a body too, and that body is often not
        # one of the contact bodies -- resolve both sets in one pass.
        camera_body_names = [
            cam.body_name or robot_config.anchor_body_name
            for cam in (getattr(config, "onboard_cameras", None) or {}).values()
        ]
        articulation_root_prim_path, body_prim_paths = resolve_robot_prim_paths(
            robot_usd_path,
            list(dict.fromkeys(contact_body_names + camera_body_names)),
        )

        # Robots that opt out (override_visual_material=False, or go2-training's
        # apply_default_visual_material=False) keep their authored look.
        keep_authored_look = not (
            getattr(robot_config.asset, "override_visual_material", True)
            and getattr(robot_config.asset, "apply_default_visual_material", True)
        )
        visual_material = (
            None
            if keep_authored_look
            else sim_utils.PreviewSurfaceCfg(diffuse_color=(0.9, 0.9, 0.9), metallic=0.5)
        )

        def _robot_usd_cfg(usd_path, visual_material):
            return sim_utils.UsdFileCfg(
                usd_path=usd_path,
                variants=None if newton_backend else physx_variants(usd_path),
                activate_contact_sensors=activate_contact_sensors,
                rigid_props=sim_utils.RigidBodyPropertiesCfg(
                    disable_gravity=robot_config.asset.disable_gravity,
                    retain_accelerations=False,
                    linear_damping=robot_config.asset.linear_damping,
                    angular_damping=robot_config.asset.angular_damping,
                    max_linear_velocity=robot_config.asset.max_linear_velocity,
                    max_angular_velocity=robot_config.asset.max_angular_velocity,
                    max_depenetration_velocity=config.sim.physx.max_depenetration_velocity,
                ),
                articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                    enabled_self_collisions=robot_config.asset.self_collisions,
                    solver_position_iteration_count=config.sim.physx.num_position_iterations,
                    solver_velocity_iteration_count=config.sim.physx.num_velocity_iterations,
                ),
                collision_props=robot_collision_props(
                    usd_path,
                    config.sim.physx,
                    collision_enabled=getattr(
                        robot_config.asset, "collision_enabled", None
                    ),
                ),
                visual_material=visual_material,
            )

        if opponent_usd_path is not None:
            # Paired battle envs: ego half (envs 0..N/2-1) uses the base USD,
            # opponent half uses the variant, so fighters are tellable apart.
            # A per-env list plus the forced sequential clone strategy
            # (IsaacLabSimulator) makes the split exact. Requires
            # replicate_physics off (viewer-scale env counts only). No material
            # override -- the different USD colors are the whole point. The
            # variant must share the base USD's prim layout (body paths and
            # articulation root are resolved from the base USD).
            half = self.num_envs // 2
            robot_spawn = sim_utils.MultiAssetSpawnerCfg(
                assets_cfg=(
                    [_robot_usd_cfg(robot_usd_path, None)] * half
                    + [_robot_usd_cfg(opponent_usd_path, None)]
                    * (self.num_envs - half)
                ),
                random_choice=False,
                activate_contact_sensors=activate_contact_sensors,
            )
        else:
            robot_spawn = _robot_usd_cfg(robot_usd_path, visual_material)

        default_joint_pos = (
            {
                joint_names.semantic_to_backend[name]: float(
                    robot_config.default_dof_pos[i]
                )
                for i, name in enumerate(robot_config.kinematic_info.dof_names)
            }
            if robot_config.default_dof_pos is not None
            else {".*": 0.0}
        )

        # articulation
        self.robot = ArticulationCfg(
            prim_path=_ROBOT_PRIM_ROOT,
            articulation_root_prim_path=articulation_root_prim_path,
            spawn=robot_spawn,
            # Height comes from write_root_state at reset. Do not lift the
            # spawned USD prim: the converted USD's articulation root is
            # already at the asset origin (sanitize_converted_mjcf_usd), and
            # raising the prim before the first reset shoves the robot up.
            init_state=ArticulationCfg.InitialStateCfg(
                pos=(0.0, 0.0, 0.0),
                joint_pos=default_joint_pos,
                joint_vel={".*": 0.0},
            ),
            actuators=actuators,
        )

        # Apply disable_gravity setting for all robot types if specified
        if (
            hasattr(robot_config.asset, "disable_gravity")
            and robot_config.asset.disable_gravity
        ):
            # Only modify disable_gravity field, keeping all other settings
            if isinstance(self.robot.spawn, sim_utils.MultiAssetSpawnerCfg):
                pass  # each UsdFileCfg was already built from asset.disable_gravity
            else:
                new_rigid_props = self.robot.spawn.rigid_props.replace(
                    disable_gravity=True
                )
                self.robot.spawn = self.robot.spawn.replace(
                    rigid_props=new_rigid_props
                )

        if activate_contact_sensors and newton_backend:
            # Fork: Lab 3 + Newton physics. The PhysX contact-matrix view the
            # simulator builds does not exist under Newton, so fall back to one
            # per-body ContactSensor reporting the body's NET force; the
            # simulator folds it into the "terrain" partner column. Lab 3's
            # Newton contact sensor resolves each filter entry to a BODY label;
            # the ground plane is not a body there, so a ground filter fails
            # initialization outright -- hence unfiltered.
            for body_name in contact_body_names:
                setattr(
                    self,
                    f"contact_sensor_{body_name}",
                    ContactSensorCfg(
                        prim_path=f"{_ROBOT_PRIM_ROOT}/{body_prim_paths[body_name]}",
                        filter_prim_paths_expr=[],
                        history_length=1,
                    ),
                )

        for cam_name, cam in (getattr(config, "onboard_cameras", None) or {}).items():
            setattr(
                self,
                cam_name,
                _onboard_camera_cfg(cam_name, cam, robot_config, body_prim_paths),
            )

        if terrain is not None:
            terrain_physics_material = sim_utils.RigidBodyMaterialCfg(
                friction_combine_mode=terrain.sim_config.combine_mode.value,
                restitution_combine_mode=terrain.sim_config.combine_mode.value,
                static_friction=terrain.sim_config.static_friction,
                dynamic_friction=terrain.sim_config.dynamic_friction,
                restitution=terrain.sim_config.restitution,
            )
            terrain_visual_material = sim_utils.MdlFileCfg(
                mdl_path="{NVIDIA_NUCLEUS_DIR}/Materials/Base/Architecture/Shingles_01.mdl",
                project_uvw=True,
            )

            vertices = terrain.vertices
            height_offset = terrain.sim_config.height_offset
            vertices[..., 2] += height_offset

            self.terrain = TrimeshTerrainImporterCfg(
                prim_path="/World/ground",
                # Pass the mesh data instead of the mesh object
                terrain_vertices=vertices.tolist(),
                terrain_faces=terrain.triangles,
                collision_group=-1,
                visual_material=terrain_visual_material,
                physics_material=terrain_physics_material,
            )
        else:
            self.terrain = None

        rooms = getattr(config, "rooms", None)
        if rooms is not None and terrain is not None:
            self._add_rooms(rooms, terrain, config.num_envs)

    def _add_rooms(self, rooms, terrain, num_envs: int) -> None:
        """A room per env at its grid centre, plus props along its edges.

        Visual only: every collider in them is switched off, so physics is
        still the terrain the policy was trained on. Props start in the band
        just outside the usable floor; Replicator moves them later.
        """
        import random

        from isaaclab.utils import assets
        from protomotions.components.terrains.rooms import room_centers

        def expand(path: str) -> str:
            return path.format(
                ISAAC_NUCLEUS_DIR=assets.ISAAC_NUCLEUS_DIR,
                NVIDIA_NUCLEUS_DIR=assets.NVIDIA_NUCLEUS_DIR,
            )

        visual = sim_utils.CollisionPropertiesCfg(collision_enabled=False)
        centers = room_centers(terrain, num_envs, rooms.spacing, rooms.half_extent)
        rng = random.Random(0)
        hx, hy = rooms.half_extent
        for i, (cx, cy) in enumerate(centers.tolist()):
            setattr(
                self,
                f"room_{i}",
                AssetBaseCfg(
                    prim_path=f"/World/Rooms/room_{i}",
                    spawn=sim_utils.UsdFileCfg(
                        usd_path=expand(rooms.usd_path), collision_props=visual
                    ),
                    init_state=AssetBaseCfg.InitialStateCfg(
                        pos=(
                            cx - rooms.floor_center[0],
                            cy - rooms.floor_center[1],
                            rooms.z_offset,
                        )
                    ),
                ),
            )
            for j in range(rooms.props_per_room if rooms.props else 0):
                side = j % 4
                along = rng.uniform(-1.0, 1.0)
                out = rng.uniform(0.1, rooms.prop_band)
                if side < 2:
                    x = cx + (1 if side == 0 else -1) * (hx + out)
                    y = cy + along * hy
                else:
                    x = cx + along * hx
                    y = cy + (1 if side == 2 else -1) * (hy + out)
                setattr(
                    self,
                    f"room_{i}_prop_{j}",
                    AssetBaseCfg(
                        prim_path=f"/World/RoomProps/room_{i}/prop_{j}",
                        spawn=sim_utils.UsdFileCfg(
                            usd_path=expand(rng.choice(rooms.props)),
                            collision_props=visual,
                        ),
                        init_state=AssetBaseCfg.InitialStateCfg(
                            pos=(x, y, rooms.z_offset)
                        ),
                    ),
                )
