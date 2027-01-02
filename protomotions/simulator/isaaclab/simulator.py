# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import logging
import os

import torch
import warp as wp

import isaaclab.sim as sim_utils

log = logging.getLogger(__name__)
from isaaclab.scene import InteractiveScene
from isaaclab.sim import SimulationContext
from isaaclab_physx.physics import PhysxCfg
from isaaclab.markers import VisualizationMarkers as IsaacLabVisualizationMarkers
from isaaclab.markers import VisualizationMarkersCfg as IsaacLabVisualizationMarkersCfg
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR

from protomotions.components.terrains.terrain import Terrain
from protomotions.components.scene_lib import (
    SceneLib,
    MeshSceneObject,
    BoxSceneObject,
    SphereSceneObject,
    CylinderSceneObject,
)
from pathlib import Path
import numpy as np
from typing import Dict, List, Any, Optional, Tuple
from protomotions.simulator.isaaclab.utils.scene import SceneCfg
from protomotions.simulator.isaaclab.utils.actuator_groups import (
    build_isaaclab_joint_name_map,
)
from protomotions.simulator.isaaclab.config import (
    IsaacLabSimulatorConfig,
    ProtoMotionsIsaacLabMarkers,
    physx_max_partitions,
)
from protomotions.simulator.isaaclab.utils.collision_baking import (
    ensure_baked_collision_usd,
)
from protomotions.simulator.isaaclab.utils.materials import set_material_friction
from protomotions.simulator.base_simulator.simulator import (
    Simulator,
    convert_linear_velocity_reference,
)
from protomotions.simulator.base_simulator.utils import get_friction_bucket_count
from protomotions.simulator.base_simulator.config import (
    MarkerState,
    VisualizationMarkerConfig,
    SimBodyOrdering,
    ProjectileConfig,
)
from protomotions.simulator.base_simulator.simulator_state import (
    RobotState,
    RootOnlyState,
    StateConversion,
    ObjectState,
    ResetState,
)


def _force_sequential_cloning() -> None:
    """Make IsaacLab assign scene ``i``'s object to env ``i`` instead of drawing at random.

    This gives the exact mapping only when every scene has one object. Each object
    slot is spawned as its own group, and IsaacLab 3 enumerates combinations of the
    groups' prototypes with the last group varying fastest, so with two objects per
    scene env ``i`` gets combination ``(i // N, i % N)`` for ``N`` scenes: the last
    slot is right, but every earlier slot holds scene 0's object in every env. That
    is still better than the random default, which scrambles every slot.

    IsaacLab 3 picks which spawn prototype each env receives via a pluggable strategy,
    and the default is ``random`` -- uniform sampling WITH REPLACEMENT. IsaacLab 2 used a
    plain round-robin, which for one-prototype-per-env is the identity map ProtoMotions
    relies on: env i must receive scene i's furniture, because env i is tracking the motion
    authored against it. Under the random default the furniture is scrambled -- several envs
    get the same mesh and others get none -- while positions, physics properties and the
    motion are still applied per env index. The result looks like a plausible scene
    containing the wrong object, and nothing warns.

    ``InteractiveScene`` builds its own ``CloneCfg`` and offers no injection point. Patching
    ``CloneCfg`` does not work either: ``configclass`` turns the default into a
    ``default_factory`` closure captured at class-creation time, so neither the class
    attribute nor the field default is consulted afterwards. What ``InteractiveScene`` does
    do is call ``cloner.ReplicateSession(...)`` by module-attribute lookup at call time --
    so wrapping that class is the one hook that takes effect.
    """
    try:
        import isaaclab.cloner as _cloner
        from isaaclab.cloner.cloner_strategies import sequential
    except ImportError:  # pragma: no cover - older IsaacLab has no pluggable strategy
        return

    session_cls = _cloner.ReplicateSession
    if getattr(session_cls, "_protomotions_sequential", False):
        return

    class _SequentialReplicateSession(session_cls):
        _protomotions_sequential = True

        def __init__(self, *args, **kwargs):
            kwargs["clone_strategy"] = sequential
            super().__init__(*args, **kwargs)

    _cloner.ReplicateSession = _SequentialReplicateSession
    log.info(
        "Forced IsaacLab clone strategy to 'sequential' (IsaacLab 3 defaults to 'random')."
    )


def _guard_se2keyboard_del(cls) -> None:
    """Make Se2Keyboard.__del__ survive a failed __init__.

    IsaacLab's destructor calls ``self._input.unsubscribe_to_keyboard_events``
    with no guard (se2_keyboard.py:79). If __init__ raised before assigning
    ``_input`` -- which happens whenever no omni app window exists yet -- the
    destructor throws AttributeError at GC time, once per abandoned object.
    Python prints those as "Exception ignored in __del__", so they are noise
    rather than failures, but they look exactly like a crash in the log.

    Applied once per class; idempotent.
    """
    if getattr(cls, "_protomotions_del_guarded", False):
        return
    original = cls.__del__

    def _safe_del(self):
        try:
            original(self)
        except Exception:
            pass  # half-built object; nothing to unsubscribe

    cls.__del__ = _safe_del
    cls._protomotions_del_guarded = True


_NEWTON_BACKENDS = ("newton", "newton_mjwarp")


class IsaacLabSimulator(Simulator):
    config: IsaacLabSimulatorConfig

    # =====================================================
    # Group 1: Initialization & Configuration
    # =====================================================
    def __init__(
        self,
        config: IsaacLabSimulatorConfig,
        robot_config,
        terrain: Terrain,
        device: torch.device,
        simulation_app: Any,
        scene_lib: SceneLib,
        custom_key_handlers: Optional[Dict[str, callable]] = None,
    ) -> None:
        """
        Initialize the IsaacLabSimulator shell.

        Parameters:
            config (SimulatorConfig): The configuration dictionary.
            robot_config (RobotConfig): The robot configuration.
            terrain (Terrain): Terrain data for simulation.
            device (torch.device): Device to use for computation.
            simulation_app (Any): The simulation application instance.
            scene_lib (SceneLib): Scene library (always provided, can be empty).
        """
        # Isaac Lab 3 is xyzw. Force it UNCONDITIONALLY: the config may be a
        # frozen pickle from a run trained on Isaac Lab 2 (wxyz), and a pickled
        # w_last=False would write every root quaternion in the wrong order --
        # 180-degree flips, robots spawning upside down. Must be set before
        # Simulator.__init__ builds StateConversion.
        config.w_last = True

        super().__init__(
            config=config,
            robot_config=robot_config,
            scene_lib=scene_lib,
            terrain=terrain,
            device=device,
        )

        self._register_custom_user_interface_keys(custom_key_handlers or {})

        sim_kwargs = {
            "device": str(device),
            "dt": 1.0 / self.config.sim.fps,
            "render_interval": self.decimation,
        }
        # Fork: Isaac Lab 3 can run Newton (MJWarp) instead of PhysX
        # (IsaacLabSimulatorConfig.physics_backend / --physics newton).
        self._newton_backend = (
            getattr(self.config, "physics_backend", "physx") in _NEWTON_BACKENDS
        )
        if self._newton_backend:
            # Official Lab 3 switch: SimulationCfg(physics=NewtonCfg()).
            # ProtoMotions terrain is a trimesh plane; MuJoCo contact gen
            # rejects that mesh. Newton's own pipeline handles it.
            from isaaclab_newton.physics import (
                MJWarpSolverCfg,
                NewtonCfg,
                NewtonShapeCfg,
            )

            # MJWarp PRE-ALLOCATES a fixed contact buffer and silently DROPS
            # every contact past it ("Number of Newton contacts (101993)
            # exceeded MJWarp limit (98304). Increase nconmax." in our logs).
            # Dropped contacts let bodies interpenetrate and the solver
            # diverges: Atlas (118 mesh geoms) reached 3e13 in 3 steps, ANYmal
            # NaN'd once enough robots piled into contact.
            #
            # Raise ONLY nconmax. njmax sizes the constraint Jacobian, which is
            # roughly njmax x total_DOFs, so scaling it by env count asks for a
            # single tens-of-GB allocation that fails with ~7 GB still free --
            # it reads as an OOM but is really one oversized request.
            # 64/env, just above the ~50 measured (the overflow was
            # 101993 against the 48/env default). Contact memory is
            # NOT linear -- each contact carries Jacobian rows sized by
            # DOF count, so 96/env asked for a single 8.05 GB array and
            # failed with the card half empty (24 GB). On unified-memory
            # boxes (DGX Spark) that ceiling doesn't apply -- raise via
            # PROTOMOTIONS_NEWTON_NCONMAX_PER_ENV.
            nconmax_per_env = int(
                os.environ.get("PROTOMOTIONS_NEWTON_NCONMAX_PER_ENV", "64")
            )
            # njmax is PER WORLD (unlike nconmax above): the Lab 3 default of
            # 300 overflows on Atlas ("nefc overflow - please increase njmax
            # to 420"), and dropped constraint rows destabilize the solver the
            # same way dropped contacts do (terrain obs at 5e13 by step 3).
            # Raising the per-world value is cheap -- this is NOT the
            # env-count scaling the warning above forbids.
            njmax = int(os.environ.get("PROTOMOTIONS_NEWTON_NJMAX", "512"))
            sim_kwargs["physics"] = NewtonCfg(
                solver_cfg=MJWarpSolverCfg(
                    use_mujoco_contacts=False,
                    nconmax=nconmax_per_env * self.config.num_envs,
                    njmax=njmax,
                ),
                default_shape_cfg=NewtonShapeCfg(margin=0.01),
            )
            log.info(
                "Isaac Lab physics backend: Newton (MJWarp, Newton contacts, "
                f"nconmax={nconmax_per_env}/env x {self.config.num_envs} envs, "
                f"njmax={njmax}/world)"
            )
        else:
            sim_kwargs["physics"] = PhysxCfg(
                solver_type=self.config.sim.physx.solver_type,
                max_position_iteration_count=self.config.sim.physx.num_position_iterations,
                max_velocity_iteration_count=self.config.sim.physx.num_velocity_iterations,
                bounce_threshold_velocity=self.config.sim.physx.bounce_threshold_velocity,
                gpu_max_rigid_contact_count=self.config.sim.physx.gpu_max_rigid_contact_count,
                gpu_found_lost_pairs_capacity=self.config.sim.physx.gpu_found_lost_pairs_capacity,
                gpu_found_lost_aggregate_pairs_capacity=self.config.sim.physx.gpu_found_lost_aggregate_pairs_capacity,
                gpu_max_rigid_patch_count=self.config.sim.physx.gpu_max_rigid_patch_count,
                gpu_collision_stack_size=self.config.sim.physx.gpu_collision_stack_size,
                gpu_max_num_partitions=physx_max_partitions(
                    max(
                        cfg.kinematic_info.num_bodies
                        # A battle's second robot, when there is one.
                        for cfg in (
                            self.robot_config,
                            getattr(self, "opp_robot_config", None),
                        )
                        if cfg is not None
                    )
                ),
            )
            log.info("Isaac Lab physics backend: PhysX")
        # Lab 3 Kit viewport needs an explicit visualizer + camera. Without
        # this the window opens but looks at an empty default view.
        # Headless Kit has no omni.kit.viewport -- skip or SimulationContext
        # raises during visualizer init.
        if not self.headless:
            try:
                from isaaclab_visualizers.kit import KitVisualizerCfg

                sim_kwargs["visualizer_cfgs"] = [
                    KitVisualizerCfg(
                        eye=(3.0, -5.0, 2.0),
                        lookat=(0.0, 0.0, 0.6),
                    )
                ]
            except ImportError:
                pass

        sim_cfg = sim_utils.SimulationCfg(**sim_kwargs)
        self._simulation_app = simulation_app
        self._sim = SimulationContext(sim_cfg)
        self._sim.set_camera_view([2.5, 0.0, 4.0], [0.0, 0.0, 2.0])

        # PerspectiveViewer imports Replicator, which is optional in headless mode.
        if not self.headless:
            import omni.kit.app

            self._perspective_view_failed = False
            ext_mgr = omni.kit.app.get_app().get_extension_manager()
            ext_mgr.set_extension_enabled_immediate("omni.replicator.core", True)

        # Scene construction below needs _proj_config before _init_projectiles runs.
        self._resolve_proj_config()

        scene_cfg = self._get_scene_cfg()

        # IsaacLab 3 defaults to a RANDOM clone strategy that scrambles which furniture
        # each env receives; force sequential so env i gets scene i's object.
        _force_sequential_cloning()
        self._scene = InteractiveScene(scene_cfg)
        if not self.headless:
            self._setup_keyboard()
        print("[INFO]: Setup complete...")

    def _create_simulation(self) -> None:
        """Create the IsaacLab simulation environment.

        Called by base class _initialize_with_markers() after visualization markers
        are set. Completes scene setup and resets simulation.
        """
        self._robot = self._scene["robot"]
        self._object = []
        if self.scene_lib.num_scenes() > 0:
            for obj_idx in range(self.scene_lib.num_objects_per_scene):
                self._object.append(self._scene[f"object_{obj_idx}"])
        # Retrieve projectile rigid objects from scene
        self._projectile_objects = []
        for proj_idx in range(self._proj_config.num_projectiles):
            self._projectile_objects.append(self._scene[f"projectile_{proj_idx}"])

        if self._visualization_markers:
            self._build_markers(self._visualization_markers)
        self._sim.reset()
        # Lab 3 fabric/Kit does not show articulations until state is flushed
        # and kinematics are forwarded.
        self._scene.write_data_to_sim()
        self._sim.forward()
        if self.contacts_enabled:
            if self._newton_backend:
                self._create_newton_contact_sensors()
            else:
                self._create_contact_matrix_view()
        self._setup_room_randomizers()

        if os.environ.get("PROTOMOTIONS_DEBUG_ACTUATORS"):
            # Read the gains BACK out of the simulator. Implicit actuators are
            # a PhysX concept; a backend that ignores ImplicitActuatorCfg
            # leaves stiffness/damping at zero and the robot's legs go limp
            # while every config file still reads 40/5.
            data = self._robot.data
            names = list(self._robot.joint_names)
            for label, attr in (
                ("stiffness", "joint_stiffness"),
                ("damping", "joint_damping"),
                ("effort_limit", "joint_effort_limits"),
                ("velocity_limit", "joint_velocity_limits"),
            ):
                t = getattr(data, attr, None)
                if t is None:
                    print(f"[actuator-probe] {label}: attribute {attr} MISSING")
                    continue
                t = t if torch.is_tensor(t) else wp.to_torch(t)
                row = t[0].flatten()
                pairs = ", ".join(
                    f"{n}={row[i].item():.4g}" for i, n in enumerate(names[:4])
                )
                print(f"[actuator-probe] {label}: {pairs} | min {row.min():.4g} "
                      f"max {row.max():.4g}", flush=True)

            # Hold test: command the default pose and step. Correct gains mean
            # nothing if the TARGETS never reach the solver -- the legs then
            # flop under gravity while every config still reads 40/5.
            try:
                default = wp.to_torch(self._robot.data.default_joint_pos).clone()
                self._robot.set_joint_position_target(default)
                self._scene.write_data_to_sim()
                for _ in range(60):
                    self._sim.step(render=False)
                    self._scene.update(self._sim.get_physics_dt())
                    self._robot.set_joint_position_target(default)
                    self._scene.write_data_to_sim()
                err = (wp.to_torch(self._robot.data.joint_pos) - default).abs()
                verdict = (
                    "TRACKING" if err.mean() < 0.15
                    else "NOT TRACKING -- targets are not reaching the solver"
                )
                print(f"[actuator-probe] HOLD TEST after 60 steps: mean |q - "
                      f"target| = {err.mean():.4f} rad, max = {err.max():.4f} rad "
                      f"({verdict})", flush=True)
                print(f"[actuator-probe] applied_torque: "
                      f"mean |tau| = {wp.to_torch(self._robot.data.applied_torque).abs().mean():.4f} "
                      f"Nm (zero means no actuation)", flush=True)
            except Exception as exc:  # probe must never break a real run
                print(f"[actuator-probe] hold test failed: {exc!r}", flush=True)

    def _create_contact_matrix_view(self) -> None:
        """Create one current-only PhysX view with explicit per-environment pairs."""
        from isaaclab_physx.physics import PhysxManager
        from protomotions.simulator.isaaclab.utils.contact_matrix import (
            contact_view_patterns,
        )
        from protomotions.simulator.isaaclab.utils.usd_body_paths import (
            resolve_body_prim_paths,
        )

        spawn = self._scene.cfg.robot.spawn
        # A MultiAssetSpawnerCfg (opponent-variant USD) has no usd_path of its
        # own; its variants share the base USD's prim layout.
        usd_path = getattr(spawn, "usd_path", None) or spawn.assets_cfg[0].usd_path
        body_paths = resolve_body_prim_paths(usd_path, self._body_names)
        sources, filters = contact_view_patterns(
            self.contact_layout, body_paths, self._scene.env_prim_paths
        )
        self._contact_matrix_view = (
            PhysxManager.get_physics_sim_view().create_rigid_contact_view(
                sources, filter_patterns=filters
            )
        )
        actual = (
            self._contact_matrix_view.sensor_count,
            self._contact_matrix_view.filter_count,
        )
        expected = (len(sources), len(self.contact_layout.partner_index))
        if actual != expected:
            raise ValueError(f"PhysX contact view axes {actual} != {expected}")

    def _create_newton_contact_sensors(self) -> None:
        """Per-body net-force sensors for the Lab 3 Newton backend (fork).

        The PhysX many-to-many contact view does not exist under Newton, so
        SceneCfg spawns one unfiltered ContactSensor per contact body and
        _get_simulator_contact_forces folds each body's NET force into the
        "terrain" partner column (zeros elsewhere). That is the same signal
        the fork's foot-contact observations consumed before upstream's
        contact matrix; partner-resolved queries are not available here.
        """
        self._contact_sensor_map = {}
        for body_name in self.contact_layout.body_index:
            key = f"contact_sensor_{body_name}"
            if key not in self._scene.keys():
                raise ValueError(
                    f"Newton backend: no contact sensor spawned for {body_name!r} "
                    "(robot.contact_bodies must name it)"
                )
            self._contact_sensor_map[body_name] = self._scene[key]
        log.warning(
            "Isaac Lab Newton backend: contact matrix reports per-body NET force "
            "in the 'terrain' column only (no partner resolution)."
        )

    def _get_scene_cfg(self) -> SceneCfg:
        """
        Construct and return the scene configuration from the current config, scene library, and terrain.

        Returns:
            SceneCfg: The constructed scene configuration.
        """
        scene_cfgs = None
        if self.scene_lib.num_scenes() > 0:
            scene_cfgs, self._initial_scene_pos = self._preprocess_object_playground()

        scene_cfg = SceneCfg(
            config=self.config,
            robot_config=self.robot_config,
            num_envs=self.config.num_envs,
            env_spacing=getattr(self.config, "env_spacing", 2.0),
            scene_cfgs=scene_cfgs,
            terrain=self.terrain,
            projectile_config=self._proj_config,
            # Physics replication must be off when envs differ: scene objects,
            # or a distinct opponent-half robot USD (viewer exhibitions).
            replicate_physics=(
                scene_cfgs is None
                and getattr(
                    self.robot_config.asset, "opponent_usd_asset_file_name", None
                )
                is None
            ),
            filter_collisions=self.config.filter_env_collisions,
        )
        return scene_cfg

    def _preprocess_object_playground(self) -> Tuple[List[Any], torch.Tensor]:
        """
        Process and build the object playground from the scene library.

        Returns:
            Tuple[List[Any], torch.Tensor]: A tuple containing the object configurations and the initial object positions.
        """
        print("=========== Building object playground")

        self._baked_path_cache: Dict[str, Path] = {}

        # Spawn objects at origin (actual positions set via reset_envs later)
        initial_obj_pos = torch.zeros(
            (self.num_envs, self.scene_lib.num_objects_per_scene, 7),
            device=self.device,
            dtype=torch.float,
        )
        # Set identity quaternions (xyzw format for IsaacLab 3)
        initial_obj_pos[..., 6] = 1.0  # w=1 for identity quaternion

        # Build object configurations for IsaacLab
        objects_cfgs = []
        for _ in range(self.scene_lib.num_objects_per_scene):
            objects_cfgs.append([])

        for env_id, scene in enumerate(self.scene_lib.scenes):
            for obj_idx, obj in enumerate(scene.objects):
                object_options = self._get_object_options_for_randomized_asset(
                    obj, env_id=env_id
                )
                # Common properties based on object options
                rigid_props = sim_utils.RigidBodyPropertiesCfg(
                    kinematic_enabled=object_options.fix_base_link,
                )
                collision_props = sim_utils.CollisionPropertiesCfg(
                    contact_offset=0.002,
                    rest_offset=0.0,
                )

                # Resolve color: use object option if set, else per-type default
                obj_color = (
                    object_options.color if object_options.color is not None else None
                )

                # Handle different object types
                if isinstance(obj, MeshSceneObject):
                    asset_path = Path(obj.object_path).expanduser()
                    if not asset_path.is_absolute():
                        asset_path = Path(__file__).resolve().parents[3] / asset_path
                    asset_path = asset_path.resolve()
                    mass_props = self._mass_props_from_options(object_options)

                    # Pre-bake collision approximation into the USD asset
                    approx = self.scene_lib.config.mesh_collision_approximation
                    if approx is not None:
                        cache_key = str(asset_path)
                        if cache_key not in self._baked_path_cache:
                            self._baked_path_cache[cache_key] = (
                                ensure_baked_collision_usd(
                                    original_path=cache_key,
                                    approximation=approx,
                                    max_convex_hulls=self.scene_lib.config.mesh_collision_max_convex_hulls,
                                    hull_vertex_limit=self.scene_lib.config.mesh_collision_hull_vertex_limit,
                                    voxel_resolution=self.scene_lib.config.mesh_collision_voxel_resolution,
                                )
                            )
                        asset_path = self._baked_path_cache[cache_key]

                    spawn_cfg = sim_utils.UsdFileCfg(
                        usd_path=str(asset_path),
                        scale=obj.scale,
                        rigid_props=rigid_props,
                        mass_props=mass_props,
                        collision_props=collision_props,
                        visual_material=sim_utils.PreviewSurfaceCfg(
                            diffuse_color=obj_color or (0.2, 0.7, 0.3),
                            metallic=0.2,
                        ),
                    )
                elif isinstance(obj, BoxSceneObject):
                    mass_props = self._mass_props_from_options(object_options)
                    spawn_cfg = sim_utils.CuboidCfg(
                        size=(obj.width, obj.depth, obj.height),
                        visual_material=sim_utils.PreviewSurfaceCfg(
                            diffuse_color=obj_color or (0.8, 0.3, 0.3),
                            metallic=0.2,
                        ),
                        rigid_props=rigid_props,
                        mass_props=mass_props,
                        collision_props=collision_props,
                    )
                elif isinstance(obj, SphereSceneObject):
                    mass_props = self._mass_props_from_options(object_options)
                    spawn_cfg = sim_utils.SphereCfg(
                        radius=obj.radius,
                        visual_material=sim_utils.PreviewSurfaceCfg(
                            diffuse_color=obj_color or (0.3, 0.3, 0.8),
                            metallic=0.2,
                        ),
                        rigid_props=rigid_props,
                        mass_props=mass_props,
                        collision_props=collision_props,
                    )
                elif isinstance(obj, CylinderSceneObject):
                    mass_props = self._mass_props_from_options(object_options)
                    spawn_cfg = sim_utils.CylinderCfg(
                        radius=obj.radius,
                        height=obj.height,
                        visual_material=sim_utils.PreviewSurfaceCfg(
                            diffuse_color=obj_color or (0.3, 0.8, 0.3),
                            metallic=0.2,
                        ),
                        rigid_props=rigid_props,
                        mass_props=mass_props,
                        collision_props=collision_props,
                    )
                else:
                    raise ValueError(f"Unsupported object type: {type(obj)}")

                objects_cfgs[obj_idx].append(spawn_cfg)

        return objects_cfgs, initial_obj_pos

    @staticmethod
    def _mass_props_from_options(options):
        """Build ``MassPropertiesCfg`` from :class:`ObjectOptions`.

        If ``options.mass`` is set, use explicit mass (density disabled).
        Otherwise use ``options.density`` (always set by ObjectOptions).
        """
        if options.mass is not None:
            return sim_utils.MassPropertiesCfg(mass=options.mass, density=-1)
        return sim_utils.MassPropertiesCfg(mass=-1, density=options.density)

    def _ensure_omni_appwindow(self) -> bool:
        """Make ``omni.appwindow`` importable.

        Isaac Sim 6 keeps it as a Kit extension. ``import omni`` does not
        load it, and Lab 3's experience file does not always enable it
        before scene construction.
        """
        try:
            import omni.appwindow  # noqa: F401

            return True
        except ImportError:
            pass
        try:
            import omni.kit.app

            ext_manager = omni.kit.app.get_app().get_extension_manager()
            if not ext_manager.is_extension_enabled("omni.appwindow"):
                ext_manager.set_extension_enabled_immediate("omni.appwindow", True)
            app = getattr(self, "_simulation_app", None)
            if app is not None:
                app.update()
            import omni.appwindow  # noqa: F401

            return True
        except Exception as exc:
            log.warning("Could not enable omni.appwindow: %s", exc)
            return False

    def _create_keyboard_interface(self):
        """Build an Isaac Lab Se2Keyboard, across Lab 2.x and 3.x APIs."""
        from isaaclab.devices.keyboard.se2_keyboard import Se2Keyboard

        self._ensure_omni_appwindow()

        # Se2Keyboard.__init__ dies at get_default_app_window() when no app
        # window exists yet (env_kinematic_playback sets up the keyboard
        # earlier in boot than the inference viewer does). Each failed
        # construction leaks a half-built object whose __del__ spams
        # AttributeError('_input') at teardown -- so check the window FIRST
        # and fail with the real reason instead of construct-and-swallow.
        import omni.appwindow

        if omni.appwindow.get_default_app_window() is None:
            raise RuntimeError(
                "no default omni app window yet -- keyboard unavailable at "
                "this point in boot (windowed viewers get it after the first "
                "render; headless never does)"
            )

        # Se2Keyboard.__del__ unconditionally touches self._input, which does
        # not exist if __init__ raised -- so every failed construction spams
        # AttributeError('_input') at GC time. Guard the destructor once, so a
        # failure here can never produce that noise again.
        _guard_se2keyboard_del(Se2Keyboard)

        # Pick the constructor form by INSPECTION rather than trying each and
        # swallowing the failures. The old construct-and-swallow ladder tried
        # three signatures in sequence; on Lab 2.x the first two always failed,
        # leaking two half-built objects and printing the traceback twice
        # before the working call was reached.
        import inspect

        params = inspect.signature(Se2Keyboard.__init__).parameters
        if "cfg" in params:
            from isaaclab.devices.keyboard.se2_keyboard_cfg import Se2KeyboardCfg

            cfg_fields = inspect.signature(Se2KeyboardCfg).parameters
            if "sim_device" in cfg_fields:
                return Se2Keyboard(cfg=Se2KeyboardCfg(sim_device=str(self.device)))
            return Se2Keyboard(cfg=Se2KeyboardCfg())

        if "v_x_sensitivity" in params:
            return Se2Keyboard(
                v_x_sensitivity=0.8, v_y_sensitivity=0.4, omega_z_sensitivity=1.0
            )
        return Se2Keyboard()

    def _setup_keyboard(self) -> None:
        """Set up keyboard callbacks for control using the Se2Keyboard interface."""
        try:
            self.keyboard_interface = self._create_keyboard_interface()
        except Exception as exc:
            # Windowed viewers that construct the sim before the first render
            # (env_kinematic_playback) have no app window yet -- retry once
            # per render until it appears instead of giving up for the run.
            self._keyboard_retry_pending = not self.headless
            log.warning(
                "IsaacLab keyboard setup failed (%s).%s",
                exc,
                " Will retry once the app window exists."
                if getattr(self, "_keyboard_retry_pending", False)
                else " Viewer will run without hotkeys.",
            )
            self.keyboard_interface = None
            return

        self.user_interface.add_registration_callback(
            self._register_user_interface_key_callback,
            replay_existing=True,
        )
        # Camera-env cycling (record.py) is only wired for the IsaacLab viewer.
        self.user_interface.register_key(
            "EQUAL",
            owner="simulator",
            description="Focus camera on next environment",
            on_press=self._next_camera_env,
        )
        self.user_interface.register_key(
            "MINUS",
            owner="simulator",
            description="Focus camera on previous environment",
            on_press=self._prev_camera_env,
        )

    def _register_custom_user_interface_keys(
        self, handlers: Dict[str, callable]
    ) -> None:
        for key_name, handler in handlers.items():
            self.user_interface.register_key(
                key_name,
                owner="simulator.custom",
                description=f"Custom simulator key handler for {key_name}",
                on_press=handler,
            )

    def _register_user_interface_key_callback(self, handle) -> None:
        key_name = handle.key
        callback_key = self._isaaclab_callback_key(key_name)

        release_callback = getattr(
            self.keyboard_interface, "add_release_callback", None
        )

        def callback(*args, key_name=key_name, pressed=True):
            has_backend_state = bool(args) or release_callback is not None
            if args:
                pressed = self._isaaclab_event_is_pressed(args[0], default=pressed)
            self.user_interface.handle_key_event(key_name, pressed=pressed)
            if pressed and not has_backend_state:
                # Older IsaacLab keyboard callbacks are press-only. Pulse-release so
                # one-shot bindings work without leaving KeyBinding.down() stuck.
                self.user_interface.handle_key_event(key_name, pressed=False)

        try:
            self.keyboard_interface.add_callback(callback_key, callback)
            if release_callback is not None:
                release_callback(
                    callback_key,
                    lambda *args, key_name=key_name: callback(
                        *args, key_name=key_name, pressed=False
                    ),
                )
        except Exception as e:
            raise RuntimeError(
                f"Failed to register IsaacLab key '{key_name}' " f"as '{callback_key}'"
            ) from e

    @staticmethod
    def _isaaclab_event_is_pressed(event, *, default: bool) -> bool:
        event_type = getattr(event, "type", None)
        if event_type is not None:
            name = getattr(event_type, "name", str(event_type)).upper()
            if "RELEASE" in name:
                return False
            if "PRESS" in name:
                return True
        value = getattr(event, "value", None)
        if value is not None:
            return bool(value)
        if isinstance(event, bool):
            return event
        return default

    @staticmethod
    def _isaaclab_callback_key(key_name: str) -> str:
        if len(key_name) == 1 and key_name.isdigit():
            return f"NUMPAD_{key_name}"
        return key_name

    # =====================================================
    # Group 2: Environment Setup & Configuration
    # =====================================================
    def _finalize_setup(self) -> None:
        """
        Configure initial environment settings when the simulation is ready.
        This includes setting up joint limits and initializing state tensors.
        """
        super()._finalize_setup()

        # Update initial object positions
        if self.scene_lib.num_scenes() > 0:
            objects_start_pos = torch.zeros(
                (self.num_envs, 13), device=self.device, dtype=torch.float
            )
            for obj_idx, object in enumerate(self._object):
                objects_start_pos[:, :7] = self._initial_scene_pos[:, obj_idx, :]
                object.write_root_state_to_sim(objects_start_pos)

        self._apply_domain_randomization_if_needed()

    def _apply_domain_randomization_if_needed(self) -> None:
        all_env_ids = torch.arange(self.config.num_envs, dtype=torch.int)
        if self._newton_backend:
            # Fork: the Lab 3 Newton backend has no PhysX material/COM view.
            # Default friction and friction/COM randomization are skipped;
            # body-mass randomization uses the backend-agnostic articulation API.
            for term in ("friction", "center_of_mass"):
                if (
                    self._domain_randomization is not None
                    and term in self._domain_randomization
                ):
                    log.warning(
                        "Skipping %s domain randomization: no PhysX view "
                        "(Isaac Lab Newton backend).",
                        term,
                    )
            self._apply_body_mass_randomization()
            self._apply_scene_object_properties_after_spawn(all_env_ids)
            return
        materials = wp.to_torch(self._robot.root_view.get_material_properties()).clone()
        set_material_friction(
            materials,
            static_friction=self.config.default_robot_friction,
            dynamic_friction=self.config.default_robot_friction,
        )

        if (
            self._domain_randomization is not None
            and "friction" in self._domain_randomization
        ):
            # Adapted from IsaacLab 3.0 isaaclab.envs.mdp.events.randomize_rigid_body_material
            num_shapes_per_body = []
            for link_path in self._robot.root_view.link_paths[0]:
                link_view = self._robot._physics_sim_view.create_rigid_body_view(
                    link_path
                )
                num_shapes_per_body.append(link_view.max_shapes)
            # ensure the parsing is correct
            num_shapes = sum(num_shapes_per_body)
            expected_shapes = self._robot.root_view.max_shapes
            if num_shapes != expected_shapes:
                raise ValueError(
                    "Randomization term 'randomize_rigid_body_material' failed to parse the number of shapes per body."
                    f" Expected total shapes: {expected_shapes}, but got: {num_shapes}."
                )

            body_names = [
                self.robot_config.kinematic_info.body_names[
                    self._domain_randomization["friction"]["body_indices"][idx]
                ]
                for idx in range(
                    len(self._domain_randomization["friction"]["body_indices"])
                )
            ]
            isaaclab_body_ids, _ = self._robot.find_bodies(
                body_names, preserve_order=True
            )
            friction_dr = self._domain_randomization["friction"]
            num_buckets = get_friction_bucket_count(friction_dr)
            static_friction = friction_dr.get("static_friction")
            dynamic_friction = friction_dr.get("dynamic_friction")
            restitution = friction_dr.get("restitution")
            for idx in range(
                len(self._domain_randomization["friction"]["body_indices"])
            ):
                # bodies may span multiple "shapes" in the physx view, so we need to assign the materials to the correct shapes
                start_idx = sum(num_shapes_per_body[: isaaclab_body_ids[idx]])
                end_idx = start_idx + num_shapes_per_body[isaaclab_body_ids[idx]]

                if num_buckets == 0:
                    continue
                bucket_ids = torch.randint(0, num_buckets, (self.num_envs,))
                static_values = (
                    static_friction[bucket_ids, idx].unsqueeze(-1)
                    if static_friction is not None
                    else None
                )
                dynamic_values = (
                    dynamic_friction[bucket_ids, idx].unsqueeze(-1)
                    if dynamic_friction is not None
                    else None
                )
                # assign the new materials
                # material samples are of shape: num_env_ids x total_num_shapes x 3
                if static_values is not None:
                    set_material_friction(
                        materials[:, start_idx:end_idx],
                        static_friction=static_values,
                        dynamic_friction=dynamic_values,
                    )
                elif dynamic_values is not None:
                    materials[:, start_idx:end_idx, 1] = dynamic_values
                if restitution is not None:
                    materials[:, start_idx:end_idx, 2] = restitution[
                        bucket_ids, idx
                    ].unsqueeze(-1)

        self._robot.root_view.set_material_properties(
            wp.from_torch(materials, dtype=wp.float32),
            wp.from_torch(all_env_ids, dtype=wp.int32),
        )

        if (
            self._domain_randomization is not None
            and "center_of_mass" in self._domain_randomization
        ):
            # get the current com of the bodies (num_assets, num_bodies)
            coms = wp.to_torch(self._robot.root_view.get_coms()).clone()

            # Randomize the com in range
            coms[
                :, self._domain_randomization["center_of_mass"]["body_indices"], :3
            ] += self._domain_randomization["center_of_mass"]["com"].to(coms.device)

            # Use the articulation API so cached COM offsets are invalidated.
            # Root link/COM velocity conversion depends on these offsets.
            self._robot.set_coms_index(
                coms=coms.to(self.device),
                env_ids=all_env_ids.to(self.device),
            )

        self._apply_body_mass_randomization()
        self._apply_scene_object_properties_after_spawn(all_env_ids)

    def _apply_body_mass_randomization(self) -> None:
        if (
            self._domain_randomization is not None
            and "body_mass" in self._domain_randomization
        ):
            body_mass = self._domain_randomization["body_mass"]
            body_names = [
                self.robot_config.kinematic_info.body_names[body_idx]
                for body_idx in body_mass["body_indices"]
            ]
            isaaclab_body_ids, _ = self._robot.find_bodies(
                body_names, preserve_order=True
            )
            body_ids = torch.tensor(
                isaaclab_body_ids, dtype=torch.int32, device=self.device
            )
            env_ids = torch.arange(self.num_envs, dtype=torch.int32, device=self.device)
            num_buckets = body_mass["mass"].shape[0]
            bucket_ids = torch.randint(
                0, num_buckets, (self.num_envs,), device=self.device
            )
            masses = body_mass["mass"].to(self.device)[bucket_ids]
            self._robot.set_masses_index(
                masses=masses, body_ids=body_ids, env_ids=env_ids
            )

            default_mass = self._robot.data.default_mass.torch
            default_inertia = self._robot.data.default_inertia.torch
            ratios = masses / default_mass[env_ids[:, None], body_ids]
            inertias = default_inertia[env_ids[:, None], body_ids] * ratios[..., None]
            self._robot.set_inertias_index(
                inertias=inertias, body_ids=body_ids, env_ids=env_ids
            )

    def _apply_scene_object_properties_after_spawn(
        self, all_env_ids: torch.Tensor
    ) -> None:
        """Apply scene object properties that require live PhysX views.

        IsaacLab USD spawners do not accept per-asset physics materials, so this
        runtime path is the source of truth for scene object material overrides.
        """
        if self.scene_lib.num_scenes() == 0:
            return
        object_dr = (
            self._domain_randomization.get("object_assets")
            if self._domain_randomization is not None
            else None
        )
        apply_center_of_mass = (
            object_dr is not None and object_dr.get("center_of_mass") is not None
        )

        for obj_idx, object_view in enumerate(self._object):
            materials = None
            coms = (
                wp.to_torch(object_view.root_view.get_coms()).clone()
                if apply_center_of_mass
                else None
            )
            for env_id, scene in enumerate(self.scene_lib.scenes):
                object_options = self._get_object_options_for_randomized_asset(
                    scene.objects[obj_idx], env_id=env_id
                )
                material_kwargs = object_options.physics_material_kwargs()
                if material_kwargs:
                    if materials is None:
                        materials = (
                            wp.to_torch(object_view.root_view.get_material_properties())
                            .clone()
                            .to("cpu")
                        )
                    if "static_friction" in material_kwargs:
                        materials[env_id, :, 0] = material_kwargs["static_friction"]
                    if "dynamic_friction" in material_kwargs:
                        materials[env_id, :, 1] = material_kwargs["dynamic_friction"]
                    if "restitution" in material_kwargs:
                        materials[env_id, :, 2] = material_kwargs["restitution"]

                if not apply_center_of_mass:
                    continue
                center_of_mass = self._get_object_center_of_mass_for_randomized_asset(
                    scene.objects[obj_idx], env_id=env_id
                )
                if center_of_mass is None:
                    continue

                center_of_mass = center_of_mass.to(coms.device)
                if coms.ndim == 2:
                    coms[env_id, :3] = center_of_mass
                else:
                    coms[env_id, 0, :3] = center_of_mass

            if materials is not None:
                object_view.root_view.set_material_properties(
                    wp.from_torch(materials, dtype=wp.float32),
                    wp.from_torch(all_env_ids, dtype=wp.int32),
                )
            if apply_center_of_mass:
                object_view.root_view.set_coms(
                    wp.from_torch(coms, dtype=wp.float32),
                    wp.from_torch(all_env_ids, dtype=wp.int32),
                )

    # =====================================================
    # Group 3: Simulation Steps & State Management
    # =====================================================
    def _physics_step(self) -> None:
        """
        Advance the simulation by stepping for a number of iterations equal to the decimation factor.
        """
        for idx in range(self.decimation):
            self._apply_control()
            self._scene.write_data_to_sim()
            self._sim.step(render=False)
            # Onboard cameras are RTX render products: they only refresh on a
            # render, so a headless data-generation run has to render too even
            # though nobody is watching.
            if (idx + 1) % self.decimation == 0 and (
                not self.headless or getattr(self.config, "onboard_cameras", None)
            ):
                self._sim.render()
            self._scene.update(dt=self._sim.get_physics_dt())

    def flush_contact_cache(self) -> None:
        """Move every env out of contact and simulate one physics substep there.

        PhysX remembers each link/ground contact from the last simulated
        substep, and writing a new root pose and joint state does not clear
        that memory. After evaluation every env is written back to its saved
        pre-evaluation state; a robot that was still walking when evaluation
        ended is teleported into its saved mid-stride pose, and the first
        substep can resolve the old contacts against the new pose and launch
        it. Teleporting away alone is not enough: PhysX only drops a contact
        after simulating a substep in which the bodies no longer touch. So every
        robot goes 50 m underground and its scene objects 20 m further down,
        one substep runs there, and the caller then overwrites all robot and
        object state, so these poses never reach training.

        Measured with the real evaluator at 8192 envs: an Agile tracker had 47
        launches among 177,564 robots still walking when evaluation ended
        (link speeds up to 4.5e15 m/s, occasionally a non-finite velocity that
        crashed the run) and 0 of 177,386 with the flush; the G1 bones-deploy
        tracker had 4 of 57,758 (up to 63 m/s) and 0 of 57,955 with it. The
        flush costs about 0.1 s per evaluation.
        """
        self._move_all_envs_out_of_contact(hide_z=-50.0, object_drop=20.0)
        self._scene.write_data_to_sim()
        self._sim.step(render=False)
        self._scene.update(dt=self._sim.get_physics_dt())
        self._invalidate_state_cache()

    # -----------------------------------------------------------------
    # Euler<->rotvec adapter for MJCF 3-hinge triplets (see
    # ControlConfig.hinge_triplet_rotvec_adapter). The Lab importer collapses
    # each <Body>_x/_y/_z hinge stack into ONE PhysX D6 joint whose 3
    # rotational dofs are a ROTATION VECTOR -- measured: writing (0.4,0.5,0.6)
    # to LeftArm matches R.from_rotvec exactly (0.000 deg) and no euler order,
    # while MuJoCo/Newton compose Rx*Ry*Rz. Everything framework-side (corpora
    # dps, action scaling arcs, Newton) speaks euler XYZ, so convert at the
    # wire: writes euler->rotvec, reads rotvec->euler.
    # -----------------------------------------------------------------
    def _rotvec_triplets(self) -> Optional[torch.Tensor]:
        """[G, 3] sim-order dof indices of each 3-hinge triplet, or None."""
        if hasattr(self, "_rotvec_triplets_cache"):
            return self._rotvec_triplets_cache
        self._rotvec_triplets_cache = None
        if getattr(self.robot_config.control, "hinge_triplet_rotvec_adapter", False):
            common_names = list(self.robot_config.kinematic_info.dof_names)
            common_idx = {n: i for i, n in enumerate(common_names)}
            # sim slot of common dof j: inverse of dof_convert_to_sim
            # (sim_vec = common_vec[dof_convert_to_sim]).
            to_sim = self.data_conversion.dof_convert_to_sim
            inv = torch.empty_like(to_sim)
            inv[to_sim] = torch.arange(len(to_sim), device=to_sim.device)
            groups = []
            for body in self.robot_config.kinematic_info.body_names:
                names = [f"{body}_{ax}" for ax in "xyz"]
                if all(n in common_idx for n in names):
                    groups.append([int(inv[common_idx[n]]) for n in names])
            if groups:
                self._rotvec_triplets_cache = torch.tensor(
                    groups, dtype=torch.long, device=self.device
                )
        return self._rotvec_triplets_cache

    @staticmethod
    def _triplet_quats(e: torch.Tensor) -> torch.Tensor:
        """Intrinsic-XYZ euler [..., 3] -> quaternion [..., 4] xyzw."""
        ha, hb, hc = e[..., 0] / 2, e[..., 1] / 2, e[..., 2] / 2
        ca, sa = torch.cos(ha), torch.sin(ha)
        cb, sb = torch.cos(hb), torch.sin(hb)
        cc, sc = torch.cos(hc), torch.sin(hc)
        # q = qx(a) * qy(b) * qz(c)
        w = ca * cb * cc - sa * sb * sc
        x = sa * cb * cc + ca * sb * sc
        y = ca * sb * cc - sa * cb * sc
        z = ca * cb * sc + sa * sb * cc
        return torch.stack([x, y, z, w], dim=-1)

    def _dof_euler_to_rotvec(self, dof_sim: torch.Tensor) -> torch.Tensor:
        trip = self._rotvec_triplets()
        if trip is None:
            return dof_sim
        out = dof_sim.clone()
        e = dof_sim[..., trip]  # [N, G, 3]
        q = self._triplet_quats(e)
        v, w = q[..., :3], q[..., 3]
        norm = v.norm(dim=-1).clamp_min(1e-12)
        angle = 2.0 * torch.atan2(norm, w)
        # keep the short branch: angle in (-pi, pi]
        angle = torch.where(angle > torch.pi, angle - 2.0 * torch.pi, angle)
        out[..., trip] = v / norm.unsqueeze(-1) * angle.unsqueeze(-1)
        return out

    def _dof_rotvec_to_euler(self, dof_sim: torch.Tensor) -> torch.Tensor:
        trip = self._rotvec_triplets()
        if trip is None:
            return dof_sim
        out = dof_sim.clone()
        r = dof_sim[..., trip]  # [N, G, 3]
        angle = r.norm(dim=-1).clamp_min(1e-12)
        axis = r / angle.unsqueeze(-1)
        ca, sa = torch.cos(angle), torch.sin(angle)
        omc = 1.0 - ca
        x, y, z = axis[..., 0], axis[..., 1], axis[..., 2]
        # rotation matrix entries needed for intrinsic-XYZ extraction
        r00 = ca + x * x * omc
        r01 = x * y * omc - z * sa
        r02 = x * z * omc + y * sa
        r12 = y * z * omc - x * sa
        r22 = ca + z * z * omc
        b = torch.asin(r02.clamp(-1.0, 1.0))
        a = torch.atan2(-r12, r22)
        c = torch.atan2(-r01, r00)
        out[..., trip] = torch.stack([a, b, c], dim=-1)
        return out

    def _dof_vel_euler_to_omega(
        self, vel_sim: torch.Tensor, pos_sim_euler: torch.Tensor
    ) -> torch.Tensor:
        """Euler XYZ rates -> angular velocity components per triplet.
        omega = a_dot*ex + Rx(a)*ey*b_dot + Rx(a)Ry(b)*ez*c_dot."""
        trip = self._rotvec_triplets()
        if trip is None:
            return vel_sim
        out = vel_sim.clone()
        e = pos_sim_euler[..., trip]
        d = vel_sim[..., trip]
        sa, ca = torch.sin(e[..., 0]), torch.cos(e[..., 0])
        sb, cb = torch.sin(e[..., 1]), torch.cos(e[..., 1])
        w1 = d[..., 0] + sb * d[..., 2]
        w2 = ca * d[..., 1] - sa * cb * d[..., 2]
        w3 = sa * d[..., 1] + ca * cb * d[..., 2]
        out[..., trip] = torch.stack([w1, w2, w3], dim=-1)
        return out

    def _dof_vel_omega_to_euler(
        self, vel_sim: torch.Tensor, pos_sim_euler: torch.Tensor
    ) -> torch.Tensor:
        trip = self._rotvec_triplets()
        if trip is None:
            return vel_sim
        out = vel_sim.clone()
        e = pos_sim_euler[..., trip]
        w = vel_sim[..., trip]
        sa, ca = torch.sin(e[..., 0]), torch.cos(e[..., 0])
        sb, cb = torch.sin(e[..., 1]), torch.cos(e[..., 1])
        cb = torch.where(cb.abs() < 1e-4, torch.full_like(cb, 1e-4), cb)
        b_dot = ca * w[..., 1] + sa * w[..., 2]
        c_dot = (-sa * w[..., 1] + ca * w[..., 2]) / cb
        a_dot = w[..., 0] - sb * c_dot
        out[..., trip] = torch.stack([a_dot, b_dot, c_dot], dim=-1)
        return out

    def _apply_simulator_pd_targets(self, pd_targets: torch.Tensor) -> None:
        """Applies PD position targets using IsaacLab's internal PD controller."""
        pd_targets = self._dof_euler_to_rotvec(pd_targets)
        self._robot.set_joint_position_target(pd_targets.detach(), joint_ids=None)

    def _apply_simulator_torques(self, torques: torch.Tensor) -> None:
        """Applies torques to the robot DOFs."""
        self._robot.set_joint_effort_target(torques.detach(), joint_ids=None)

    def _set_simulator_env_state(
        self,
        new_states: ResetState,
        new_object_states: ObjectState = None,
        env_ids: torch.Tensor = None,
    ) -> None:
        """
        Apply the provided state to the simulation by writing root and joint states.

        Parameters:
            new_states (ResetState): The new simulation state.
            new_object_states (ObjectState): The new object state.
            env_ids (torch.Tensor): Specific environment IDs to update.
        """
        from protomotions.utils.rotations import quat_rotate

        # The pinned IsaacLab link-velocity writer updates its cache with COM
        # velocity but sends the unconverted link velocity to PhysX. Convert
        # explicitly and use the COM writer (also correct on newer IsaacLab).
        # Write pose first: the velocity writer uses it to refresh link caches.
        com_b = wp.to_torch(self._robot.data.body_com_pos_b)[:, 0]
        if env_ids is not None:
            com_b = com_b[env_ids]
        com_w = quat_rotate(new_states.root_rot, com_b, w_last=True)
        com_velocity = convert_linear_velocity_reference(
            new_states.root_vel,
            new_states.root_ang_vel,
            torch.zeros_like(com_w),
            com_w,
        )
        self._robot.write_root_link_pose_to_sim_index(
            root_pose=torch.cat((new_states.root_pos, new_states.root_rot), dim=-1),
            env_ids=env_ids,
        )
        self._robot.write_root_com_velocity_to_sim_index(
            root_velocity=torch.cat((com_velocity, new_states.root_ang_vel), dim=-1),
            env_ids=env_ids,
        )
        # rotvec-parametrized D6 triplets (fork adapter; no-op unless enabled)
        dof_pos = self._dof_euler_to_rotvec(new_states.dof_pos)
        dof_vel = self._dof_vel_euler_to_omega(new_states.dof_vel, new_states.dof_pos)
        self._robot.set_joint_position_target(
            dof_pos.detach(), joint_ids=None, env_ids=env_ids
        )
        self._robot.write_joint_state_to_sim(
            dof_pos.detach(), dof_vel.detach(), None, env_ids
        )
        if new_object_states is not None and len(self._object) > 0:
            init_object_root_state = torch.cat(
                [
                    new_object_states.root_pos,
                    new_object_states.root_rot,
                    new_object_states.root_vel,
                    new_object_states.root_ang_vel,
                ],
                dim=-1,
            ).reshape(len(env_ids), self.scene_lib.num_objects_per_scene, 13)
            for object_idx in range(len(self._object)):
                self._object[object_idx].write_root_state_to_sim(
                    init_object_root_state[:, object_idx], env_ids
                )
        # Push written state into the sim so the Kit viewport can see it.
        # Kinematic playback never calls sim.step(), so this flush is required.
        self._scene.write_data_to_sim()
        self._sim.forward()

    # =====================================================
    # Group 4: State Getters
    # =====================================================
    def _get_sim_body_ordering(self) -> SimBodyOrdering:
        """
        Obtain the ordering of body and degree-of-freedom names.

        Returns:
            SimBodyOrdering: An object containing the body names and DOF names.
        """
        joint_names = build_isaaclab_joint_name_map(self.robot_config.kinematic_info)
        try:
            semantic_joint_names = [
                joint_names.backend_to_semantic[name]
                for name in self._robot.joint_names
            ]
        except KeyError as error:
            raise ValueError(
                f"Unexpected IsaacLab joint name: {error.args[0]}"
            ) from error

        return SimBodyOrdering(
            body_names=self._robot.body_names,
            dof_names=semantic_joint_names,
        )

    def get_net_body_contact_forces(self) -> torch.Tensor:
        """Per-body NET contact force [num_envs, num_bodies, 3], common order,
        world frame, N; zeros for bodies outside ``robot.contact_bodies``.

        Unlike the partner-resolved ``get_contact_forces`` matrix this sums
        every contact on a body, including another env's robot (battle
        partners live in two envs). Raises when no contact bodies are declared.
        """
        from protomotions.simulator.isaaclab.multi_robot_simulator import (
            isaaclab_net_body_contact_forces,
        )

        return isaaclab_net_body_contact_forces(self)

    def get_body_masses(self) -> torch.Tensor:
        """Per-body masses [num_envs, num_bodies] in COMMON body ordering."""
        masses = wp.to_torch(self._robot.data.default_mass).to(self.device)
        return masses[:, self.data_conversion.body_convert_to_common]

    def _get_simulator_bodies_state(
        self, env_ids: Optional[torch.Tensor] = None
    ) -> RobotState:
        """
        Retrieve link-origin body velocities in world axes without another shift.

        IsaacLab 12.0.0 / IsaacSim 6.0.0.1 / PhysX was measured with a rotating
        two-link fixture at dt=0.001: raw body_lin_vel_w is COM-referenced for
        root and child (pose-derivative errors 0.232 and 0.271 m/s), while
        body_link_lin_vel_w is already origin-referenced (below 0.0024 and
        0.0012 m/s). Applying a second COM shift would corrupt these reads.

        Parameters:
            env_ids (Optional[torch.Tensor]): Restrict state retrieval to specific environments if provided.

        Returns:
            RobotState: The state of the bodies.
        """
        isaacsim_bodies_positions = wp.to_torch(self._robot.data.body_pos_w).clone()
        isaacsim_bodies_rotations = wp.to_torch(self._robot.data.body_quat_w).clone()
        # Declared reference: link origin for every body; no conversion.
        isaacsim_bodies_velocities = wp.to_torch(
            self._robot.data.body_link_lin_vel_w
        ).clone()
        isaacsim_bodies_ang_velocities = wp.to_torch(
            self._robot.data.body_ang_vel_w
        ).clone()

        isaacsim_bodies_positions = isaacsim_bodies_positions.view(
            self.num_envs, self._num_bodies, 3
        )
        isaacsim_bodies_rotations = isaacsim_bodies_rotations.view(
            self.num_envs, self._num_bodies, 4
        )
        isaacsim_bodies_velocities = isaacsim_bodies_velocities.view(
            self.num_envs, self._num_bodies, 3
        )
        isaacsim_bodies_ang_velocities = isaacsim_bodies_ang_velocities.view(
            self.num_envs, self._num_bodies, 3
        )
        if env_ids is not None:
            isaacsim_bodies_positions = isaacsim_bodies_positions[env_ids]
            isaacsim_bodies_rotations = isaacsim_bodies_rotations[env_ids]
            isaacsim_bodies_velocities = isaacsim_bodies_velocities[env_ids]
            isaacsim_bodies_ang_velocities = isaacsim_bodies_ang_velocities[env_ids]
        return RobotState(
            rigid_body_pos=isaacsim_bodies_positions,
            rigid_body_rot=isaacsim_bodies_rotations,
            rigid_body_vel=isaacsim_bodies_velocities,
            rigid_body_ang_vel=isaacsim_bodies_ang_velocities,
            state_conversion=StateConversion.SIMULATOR,
        )

    def _get_simulator_dof_forces(
        self, env_ids: Optional[torch.Tensor] = None
    ) -> RobotState:
        """
        Retrieve applied torque forces for the robot's degrees of freedom.

        Parameters:
            env_ids (Optional[torch.Tensor]): Restrict query to specific environments if provided.

        Returns:
            torch.Tensor: The DOF forces.
        """
        isaacsim_dof_forces = wp.to_torch(self._robot.data.applied_torque).clone()
        if env_ids is not None:
            isaacsim_dof_forces = isaacsim_dof_forces[env_ids]
        return RobotState(
            dof_forces=isaacsim_dof_forces, state_conversion=StateConversion.SIMULATOR
        )

    def _get_simulator_dof_state(
        self, env_ids: Optional[torch.Tensor] = None
    ) -> RobotState:
        """
        Retrieve the state (positions and velocities) of the robot's DOFs.

        Parameters:
            env_ids (Optional[torch.Tensor]): Restrict state retrieval to specific environments if provided.

        Returns:
            RobotState: The DOF state.
        """
        isaacsim_dof_pos = wp.to_torch(self._robot.data.joint_pos).clone()
        isaacsim_dof_vel = wp.to_torch(self._robot.data.joint_vel).clone()
        if env_ids is not None:
            isaacsim_dof_pos = isaacsim_dof_pos[env_ids]
            isaacsim_dof_vel = isaacsim_dof_vel[env_ids]
        # rotvec-parametrized D6 triplets -> framework euler convention
        euler_pos = self._dof_rotvec_to_euler(isaacsim_dof_pos)
        isaacsim_dof_vel = self._dof_vel_omega_to_euler(isaacsim_dof_vel, euler_pos)
        return RobotState(
            dof_pos=euler_pos,
            dof_vel=isaacsim_dof_vel,
            state_conversion=StateConversion.SIMULATOR,
        )

    def _get_simulator_dof_limits_for_verification(
        self,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Retrieve DOF limits from IsaacLab's internal API for verification purposes only.

        Returns:
            Tuple[torch.Tensor, torch.Tensor]: A tuple of (lower_limits, upper_limits)
                                              in IsaacLab's DOF ordering.
        """
        # Extract limits from the robot data
        dof_limits = wp.to_torch(self._robot.data.joint_pos_limits).clone()
        # IsaacLab stores limits as [num_envs, num_dofs, 2], we take from first env
        return dof_limits[0, :, 0].to(self.device), dof_limits[0, :, 1].to(self.device)

    def _get_simulator_contact_forces(self) -> torch.Tensor:
        if self._newton_backend:
            return self._get_newton_net_contact_forces()
        # The native view contains environment-major, common-order source links.
        # It reports impulse/dt: use physics dt, not the decimated control dt.
        forces = wp.to_torch(
            self._contact_matrix_view.get_contact_force_matrix(
                dt=self._sim.get_physics_dt()
            )
        )
        return forces.reshape(
            self.num_envs,
            len(self.contact_layout.body_index),
            len(self.contact_layout.partner_index),
            3,
        ).clone()

    def _get_newton_net_contact_forces(self) -> torch.Tensor:
        """Per-body NET force in the "terrain" column (Lab 3 Newton fallback)."""
        layout = self.contact_layout
        forces = torch.zeros(
            self.num_envs,
            len(layout.body_index),
            len(layout.partner_index),
            3,
            device=self.device,
        )
        column = layout.partner_index.get("terrain")
        if column is None:
            return forces
        for body_name, row in layout.body_index.items():
            net = self._contact_sensor_map[body_name].data.net_forces_w
            net = net if torch.is_tensor(net) else wp.to_torch(net)
            forces[:, row, column] = net[:, 0, :].to(self.device)
        return forces

    def _get_simulator_root_state(
        self, env_ids: Optional[torch.Tensor] = None
    ) -> RootOnlyState:
        """
        Retrieve the root state (position, rotation, velocity) of the robot.

        Parameters:
            env_ids (Optional[torch.Tensor]): Specific environments to query.

        Returns:
            RootOnlyState: The robot's root state.
        """
        isaacsim_root_pos = wp.to_torch(self._robot.data.root_pos_w).clone()
        isaacsim_root_rot = wp.to_torch(self._robot.data.root_quat_w).clone()
        isaacsim_root_vel = wp.to_torch(self._robot.data.root_link_lin_vel_w).clone()
        isaacsim_root_ang_vel = wp.to_torch(self._robot.data.root_ang_vel_w).clone()
        if env_ids is not None:
            isaacsim_root_pos = isaacsim_root_pos[env_ids]
            isaacsim_root_rot = isaacsim_root_rot[env_ids]
            isaacsim_root_vel = isaacsim_root_vel[env_ids]
            isaacsim_root_ang_vel = isaacsim_root_ang_vel[env_ids]
        return RootOnlyState(
            root_pos=isaacsim_root_pos,
            root_rot=isaacsim_root_rot,
            root_vel=isaacsim_root_vel,
            root_ang_vel=isaacsim_root_ang_vel,
            state_conversion=StateConversion.SIMULATOR,
        )

    def _get_simulator_object_root_state(
        self, env_ids: Optional[torch.Tensor] = None
    ) -> ObjectState:
        """
        Retrieve the combined root state for all simulation objects.

        Parameters:
            env_ids (Optional[torch.Tensor]): Specific environments to query.

        Returns:
            ObjectState: The objects' root state.
        """
        isaacsim_root_pos = []
        isaacsim_root_rot = []
        isaacsim_root_vel = []
        isaacsim_root_ang_vel = []
        for obj_idx in range(len(self._object)):
            isaacsim_root_pos.append(
                wp.to_torch(self._object[obj_idx].data.root_pos_w).clone()
            )
            isaacsim_root_rot.append(
                wp.to_torch(self._object[obj_idx].data.root_quat_w).clone()
            )
            isaacsim_root_vel.append(
                wp.to_torch(self._object[obj_idx].data.root_lin_vel_w).clone()
            )
            isaacsim_root_ang_vel.append(
                wp.to_torch(self._object[obj_idx].data.root_ang_vel_w).clone()
            )
        isaacsim_root_pos = torch.stack(isaacsim_root_pos, dim=1)
        isaacsim_root_rot = torch.stack(isaacsim_root_rot, dim=1)
        isaacsim_root_vel = torch.stack(isaacsim_root_vel, dim=1)
        isaacsim_root_ang_vel = torch.stack(isaacsim_root_ang_vel, dim=1)
        if env_ids is not None:
            isaacsim_root_pos = isaacsim_root_pos[env_ids]
            isaacsim_root_rot = isaacsim_root_rot[env_ids]
            isaacsim_root_vel = isaacsim_root_vel[env_ids]
            isaacsim_root_ang_vel = isaacsim_root_ang_vel[env_ids]
        return ObjectState(
            root_pos=isaacsim_root_pos,
            root_rot=isaacsim_root_rot,
            root_vel=isaacsim_root_vel,
            root_ang_vel=isaacsim_root_ang_vel,
            state_conversion=StateConversion.SIMULATOR,
        )

    def get_num_actors_per_env(self) -> int:
        """
        Compute and return the number of actor instances per environment.

        Returns:
            int: Number of actors per environment.
        """
        root_pos = wp.to_torch(self._robot.data.root_pos_w)
        return root_pos.shape[0] // self.num_envs

    # =====================================================
    # Group 5: Control & Computation Methods
    # =====================================================

    def _apply_root_velocity_impulse(
        self,
        linear_velocity: torch.Tensor,
        angular_velocity: torch.Tensor,
        env_ids: torch.Tensor,
    ) -> None:
        """Add world-axis deltas to the root's origin and angular velocities."""
        from protomotions.utils.rotations import quat_rotate

        root_rot = wp.to_torch(self._robot.data.root_quat_w)[env_ids]
        com_b = wp.to_torch(self._robot.data.body_com_pos_b)[env_ids, 0]
        com_w = quat_rotate(root_rot, com_b, w_last=True)
        new_vel = wp.to_torch(self._robot.data.root_com_vel_w)[env_ids].clone()
        new_vel[:, :3] += convert_linear_velocity_reference(
            linear_velocity,
            angular_velocity,
            torch.zeros_like(com_w),
            com_w,
        )
        new_vel[:, 3:6] += angular_velocity
        self._robot.write_root_com_velocity_to_sim_index(
            root_velocity=new_vel, env_ids=env_ids
        )

    # =====================================================
    # Projectile Implementation
    # =====================================================
    def _get_projectile_positions_rotations(self) -> tuple:
        """Return projectile (positions, rotations_xyzw) from IsaacLab rigid objects."""
        n_proj = self._proj_config.num_projectiles
        pos_list = []
        rot_list = []
        for pid in range(n_proj):
            state = wp.to_torch(self._projectile_objects[pid].data.root_state_w)
            pos_list.append(state[:, 0:3])
            # IsaacLab 3 uses xyzw natively — no conversion needed
            rot_list.append(state[:, 3:7])
        return torch.stack(pos_list, dim=1), torch.stack(rot_list, dim=1)

    def _create_projectiles(self, config: ProjectileConfig) -> None:
        """Projectile objects are created via SceneCfg during __init__."""
        # Already created via SceneCfg -> projectile_{idx} RigidObjectCfg entries
        pass

    def _set_projectile_root_states(
        self,
        proj_indices: torch.Tensor,
        positions: torch.Tensor,
        rotations_xyzw: torch.Tensor,
        velocities: torch.Tensor,
        ang_velocities: torch.Tensor,
        env_ids: torch.Tensor,
    ) -> None:
        """Set root state for specific projectiles via per-object write API."""
        # IsaacLab 3 uses xyzw natively — no conversion needed
        # Keep hidden projectiles in distinct world-space slots. A throw has
        # z > hide_z and therefore keeps its requested position.
        positions = positions.clone()
        hidden_mask = positions[:, 2] <= self._proj_config.hide_z
        if hidden_mask.any():
            hidden_env_offsets = env_ids[hidden_mask].to(positions.dtype)
            positions[hidden_mask, 0] = hidden_env_offsets
            positions[hidden_mask, 1] = hidden_env_offsets
        for pid in proj_indices.unique():
            mask = proj_indices == pid
            eids = env_ids[mask]
            state = torch.cat(
                [
                    positions[mask],
                    rotations_xyzw[mask],
                    velocities[mask],
                    ang_velocities[mask],
                ],
                dim=-1,
            )
            obj = self._projectile_objects[pid.item()]
            if self._newton_backend and hasattr(obj, "write_root_pose_to_sim_index"):
                # Lab 3's Newton RigidObject.write_root_state_to_sim forwards
                # positionally into the keyword-only
                # write_root_link_pose_to_sim_index and raises TypeError; drive
                # the index variants directly.
                obj.write_root_pose_to_sim_index(root_pose=state[:, :7], env_ids=eids)
                obj.write_root_velocity_to_sim_index(
                    root_velocity=state[:, 7:], env_ids=eids
                )
            else:
                obj.write_root_state_to_sim(state, env_ids=eids)

    # =====================================================
    # Group 6: Rendering & Visualization
    # =====================================================
    def _setup_room_randomizers(self) -> None:
        """One Replicator graph per room, fired on demand by randomize_rooms.

        Relative, so it holds for whatever lights the room USD authors:
        exposure +-1 stop and a colour temperature for every light in the
        room, and each prop a new spot along its wall and a new yaw.
        """
        rooms = getattr(self.config, "rooms", None)
        self._room_events: List[str] = []
        if rooms is None:
            return
        # A DistantLight lights the whole world, not its room: one per copy
        # would stack N-fold on every room. The scene's dome light stays.
        import omni.usd
        from pxr import Usd, UsdGeom

        stage = omni.usd.get_context().get_stage()
        rooms_root = stage.GetPrimAtPath("/World/Rooms")
        if rooms_root.IsValid():
            for prim in Usd.PrimRange(rooms_root):
                if prim.GetTypeName() in ("DistantLight", "DomeLight"):
                    UsdGeom.Imageable(prim).MakeInvisible()
        if not rooms.randomize:
            return
        import omni.replicator.core as rep

        from protomotions.components.terrains.rooms import room_centers

        centers = room_centers(
            self.terrain, self.num_envs, rooms.spacing, rooms.half_extent
        ).tolist()
        hx, hy = rooms.half_extent
        band = rooms.prop_band
        z = rooms.z_offset
        light_types = ["SphereLight", "RectLight", "DiskLight", "CylinderLight"]
        for i, (cx, cy) in enumerate(centers):
            event = f"protomotions_room_{i}"
            with rep.trigger.on_custom_event(event_name=event):
                lights = rep.get.prims(
                    path_pattern=f"/World/Rooms/room_{i}/", prim_types=light_types
                )
                with lights:
                    rep.modify.attribute("inputs:exposure", rep.distribution.uniform(-1.0, 1.0))
                    rep.modify.attribute("inputs:enableColorTemperature", True)
                    rep.modify.attribute(
                        "inputs:colorTemperature", rep.distribution.uniform(3500.0, 7500.0)
                    )
                for j in range(rooms.props_per_room if rooms.props else 0):
                    side = j % 4
                    if side < 2:
                        sx = 1 if side == 0 else -1
                        lo = (cx + sx * (hx + 0.1), cy - hy, z)
                        hi = (cx + sx * (hx + band), cy + hy, z)
                    else:
                        sy = 1 if side == 2 else -1
                        lo = (cx - hx, cy + sy * (hy + 0.1), z)
                        hi = (cx + hx, cy + sy * (hy + band), z)
                    lo, hi = tuple(map(min, lo, hi)), tuple(map(max, lo, hi))
                    prop = rep.get.prim_at_path(f"/World/RoomProps/room_{i}/prop_{j}")
                    with prop:
                        rep.modify.pose(
                            position=rep.distribution.uniform(lo, hi),
                            rotation=rep.distribution.uniform((0, 0, -180), (0, 0, 180)),
                        )
            self._room_events.append(event)
        # Start every room already randomized.
        self.randomize_rooms(torch.arange(self.num_envs))

    def randomize_rooms(self, env_ids) -> None:
        """Re-randomize these envs' rooms (applied on the next render)."""
        events = getattr(self, "_room_events", None)
        if not events:
            return
        import omni.replicator.core as rep

        for i in torch.as_tensor(env_ids).flatten().tolist():
            if 0 <= i < len(events):
                rep.utils.send_og_event(event_name=events[i])

    def get_camera_images(self, data_type: str = "rgb") -> Dict[str, torch.Tensor]:
        """Latest frame from each onboard camera, keyed by camera name.

        Shape is [num_envs, H, W, C] -- uint8 for rgb. Empty when the
        experiment configured no cameras. The tensors are the sensor's own
        buffers; clone before holding on to one across a step.
        """
        images = {}
        for name in getattr(self.config, "onboard_cameras", {}) or {}:
            sensor = self._scene[name]
            output = sensor.data.output
            if data_type in output:
                frames = output[data_type]
                # Lab 3 hands back a warp ProxyArray; its .torch is the
                # zero-copy tensor this method promises. Tensor methods on the
                # proxy itself only work through a deprecation bridge.
                images[name] = getattr(frames, "torch", frames)
        return images

    def render(self) -> None:
        """
        Render the simulation view. Initializes or updates the camera if the simulator is not in headless mode.
        """
        if getattr(self, "_keyboard_retry_pending", False):
            import omni.appwindow

            if omni.appwindow.get_default_app_window() is not None:
                self._keyboard_retry_pending = False
                self._setup_keyboard()
                if self.keyboard_interface is not None:
                    log.info("IsaacLab keyboard attached on retry; hotkeys live.")

        if not self.headless and not self._perspective_view_failed:
            try:
                if not hasattr(self, "_perspective_view"):
                    from protomotions.simulator.isaaclab.utils.perspective_viewer import (
                        PerspectiveViewer,
                    )

                    self._perspective_view = PerspectiveViewer()
                    self._init_camera()
                else:
                    self._update_camera()
            except Exception as e:
                log.warning(
                    "PerspectiveViewer unavailable, using default viewport: %s", e
                )
                self._perspective_view_failed = True
        super().render()

    def _init_camera(self) -> None:
        """
        Initialize the camera view based on the current simulation root state.
        """
        self._cam_prev_char_pos = (
            self._get_simulator_root_state(0).root_pos.cpu().numpy()
        )
        # Spawn on the +Y side: the scene's distant light shines from +Y, so
        # this puts the camera sun-at-back (characters lit, not silhouetted).
        pos = self._cam_prev_char_pos + np.array([0, 5, 1])
        self._perspective_view.set_camera_view(
            pos, self._cam_prev_char_pos + np.array([0, 0, 0.2])
        )

    def _current_camera_eye(self):
        return self._perspective_view.get_camera_state()

    def _current_camera_target(self):
        pos = (
            self._get_simulator_root_state(self._camera_target["env"])
            .root_pos.cpu()
            .numpy()
            .copy()
        )
        pos[2] = self.robot_config.default_root_height + 0.2
        return pos

    def _update_camera(self) -> None:
        """
        Update the camera view based on the target's position and current camera movement.
        """
        if self._camera_target["element"] == 0:
            char_root_pos = (
                self._get_simulator_root_state(self._camera_target["env"])
                .root_pos.cpu()
                .numpy()
                .copy()
            )
            # Fix the tracked height to the robot's nominal standing height so
            # the camera follows in x/y only and doesn't bounce with the body.
            char_root_pos[2] = self.robot_config.default_root_height
            height_offset = 0.2
        else:
            in_scene_object_id = self._camera_target["element"] - 1
            char_root_pos = (
                self._get_simulator_object_root_state(self._camera_target["env"])
                .root_pos[in_scene_object_id]
                .cpu()
                .numpy()
            )
            height_offset = 0

        orbit = self._orbit_camera_pose(
            [char_root_pos[0], char_root_pos[1], char_root_pos[2] + height_offset]
        )
        if orbit is None:
            # Tracking AND following both off: release the camera so the mouse
            # owns it completely. Writing anything here (including the old
            # drag-along) would defeat turning them off.
            self._cam_prev_char_pos = char_root_pos
            return
        new_cam_pos, new_cam_target = orbit
        self._perspective_view.set_camera_view(new_cam_pos, new_cam_target)
        self._cam_prev_char_pos = char_root_pos

    def _write_viewport_to_file(self, file_name: str) -> None:
        """
        Capture the current viewport and save it to the specified file.

        Parameters:
            file_name (str): The filename for the saved image.
        """
        from omni.kit.viewport.utility import (
            get_active_viewport,
            capture_viewport_to_file,
        )

        vp_api = get_active_viewport()
        capture_viewport_to_file(vp_api, file_name)

    def grab_rgb_frame(self, resolution=(960, 540)):
        """Synchronously return the perspective camera's current RGB as an
        HxWx3 uint8 numpy array (or None if not ready).

        Uses a Replicator ``rgb`` annotator on a render product bound to the
        viewer camera — the same mechanism IsaacLab's Camera sensors use — so
        it works with offscreen rendering (``enable_cameras``) and needs no
        display or viewport window (unlike ``capture_viewport_to_file``, which
        does not write under the headless.rendering Kit experience). Lazily
        created on first call; the perspective camera must already exist (it is
        created by ``render()`` once the sim is non-headless).
        """
        import numpy as np

        if getattr(self, "_rec_annotator", None) is None:
            import omni.replicator.core as rep

            view = getattr(self, "_perspective_view", None)
            camera_path = (
                view._camera_prim_path() if view is not None else "/OmniverseKit_Persp"
            )
            self._rec_render_product = rep.create.render_product(
                camera_path, resolution
            )
            self._rec_annotator = rep.AnnotatorRegistry.get_annotator("rgb")
            self._rec_annotator.attach(self._rec_render_product)
            # Prime: the annotator only populates after a render.
            self._sim.render()

        data = self._rec_annotator.get_data()
        arr = np.asarray(data)
        if arr.size == 0 or arr.ndim < 2:
            return None
        if arr.ndim == 3 and arr.shape[-1] == 4:
            arr = arr[..., :3]
        return np.ascontiguousarray(arr, dtype=np.uint8)

    def is_simulation_running(self) -> bool:
        """
        Check if the simulation is running.

        Also returns False once the Isaac Sim window is closed (app shutdown
        requested), so playback loops exit cleanly instead of hanging.
        """
        return self._simulation_running and self._simulation_app.is_running()

    def close(self) -> None:
        """
        Close the simulation application and perform cleanup.
        """
        super().close()
        self._simulation_app.close()

    def _build_markers(
        self, visualization_markers: Dict[str, VisualizationMarkerConfig]
    ) -> None:
        """Build and configure visualization markers.

        Args:
            visualization_markers (Dict[str, VisualizationMarkerConfig]): Dictionary mapping marker names to their configurations
        """
        self._visualization_markers: Dict[str, ProtoMotionsIsaacLabMarkers] = {}
        if visualization_markers is None:
            return

        for marker_name, markers_cfg in visualization_markers.items():
            if markers_cfg.type == "sphere":
                marker_obj_cfg = IsaacLabVisualizationMarkersCfg(
                    prim_path=f"/Visuals/{marker_name}",
                    markers={
                        "marker": sim_utils.SphereCfg(
                            radius=1,
                            visual_material=sim_utils.PreviewSurfaceCfg(
                                diffuse_color=(
                                    markers_cfg.color[0],
                                    markers_cfg.color[1],
                                    markers_cfg.color[2],
                                )
                            ),
                        ),
                    },
                )
            elif markers_cfg.type == "arrow":
                marker_obj_cfg = IsaacLabVisualizationMarkersCfg(
                    prim_path=f"/Visuals/{marker_name}",
                    markers={
                        "marker": sim_utils.UsdFileCfg(
                            usd_path=f"{ISAAC_NUCLEUS_DIR}/Props/UIElements/arrow_x.usd",
                            scale=(1.0, 1.0, 1.0),
                            visual_material=sim_utils.PreviewSurfaceCfg(
                                diffuse_color=(
                                    markers_cfg.color[0],
                                    markers_cfg.color[1],
                                    markers_cfg.color[2],
                                ),
                                opacity=0.5,
                            ),
                        ),
                    },
                )
            elif markers_cfg.type == "usd":
                # Original-asset markers (e.g. the IsaacLabASE game-controller
                # direction/turn indicators). The USD carries its own
                # materials; no color/material override is applied.
                import os as _os

                _assets_root = _os.path.join(
                    _os.path.dirname(_os.path.dirname(_os.path.dirname(
                        _os.path.abspath(__file__)
                    ))),
                    "data", "assets",
                )
                marker_obj_cfg = IsaacLabVisualizationMarkersCfg(
                    prim_path=f"/Visuals/{marker_name}",
                    markers={
                        "marker": sim_utils.UsdFileCfg(
                            usd_path=_os.path.join(
                                _assets_root, markers_cfg.usd_path
                            ),
                            scale=(1.0, 1.0, 1.0),
                        ),
                    },
                )
            else:
                raise ValueError(f"Marker type {markers_cfg.type} not supported")

            marker_scale = []
            for i, marker in enumerate(markers_cfg.markers):
                if markers_cfg.type == "sphere":
                    if marker.scale is not None:
                        scale = marker.scale
                    elif marker.size == "tiny":
                        scale = 0.007
                    elif marker.size == "small":
                        scale = 0.01
                    elif marker.size == "large":
                        scale = 0.08
                    elif marker.size == "huge":
                        # Was silently the "regular" 0.05 (5 cm ball).
                        scale = 0.12
                    else:
                        scale = 0.05
                    marker_scale.append([scale, scale, scale])
                elif markers_cfg.type == "arrow":
                    if marker.scale is not None:
                        scale = marker.scale
                    elif marker.size == "small":
                        scale = 0.1
                    else:
                        scale = 0.5
                    marker_scale.append([scale, 0.2 * scale, 0.2 * scale])
                elif markers_cfg.type == "usd":
                    # Original assets render at their authored size (the
                    # IsaacLabASE game markers used scale=(1,1,1)).
                    scale = marker.scale if marker.scale is not None else 1.0
                    marker_scale.append([scale, scale, scale])

            if len(marker_scale) == 0:
                # A typed branch above must have matched; an empty scale list
                # here means an unhandled marker type silently vanishing --
                # which surfaces later as an assert in _update_simulator_markers
                # ("not defined at instantiation"). Fail loudly instead.
                raise ValueError(
                    f"Marker '{marker_name}' (type={markers_cfg.type}) produced "
                    "no scale entries -- unhandled type in _build_markers"
                )

            if markers_cfg.type == "sphere" and getattr(markers_cfg, "cast_shadows", False):
                # One real prim per env: instancer markers cast no shadows
                # under RTX. Opt-in, viewer-scale only.
                from protomotions.simulator.isaaclab.utils.shadowed_markers import (  # noqa: PLC0415
                    ShadowedSphereMarkers,
                )

                marker_impl = ShadowedSphereMarkers(
                    prim_path=f"/Visuals/{marker_name}",
                    num_envs=self.num_envs,
                    color=markers_cfg.color,
                )
            else:
                marker_impl = IsaacLabVisualizationMarkers(marker_obj_cfg)
            self._visualization_markers[marker_name] = ProtoMotionsIsaacLabMarkers(
                marker=marker_impl,
                scale=torch.tensor(marker_scale, device=self.device).repeat(
                    self.num_envs, 1
                ),
            )

    def _update_simulator_markers(
        self, markers_state: Optional[Dict[str, MarkerState]] = None
    ) -> None:
        """Update the visualization markers with new state information.

        Args:
            markers_state (Dict[str, MarkerState]): Dictionary mapping marker names to their state (translation and orientation)
        """
        if markers_state is None:
            return

        for marker_name, markers_state_item in markers_state.items():
            if markers_state_item.translation.numel() == 0:
                continue
            assert (
                marker_name in self._visualization_markers
            ), f"Marker {marker_name} passed to update_markers but not defined at instantiation"
            marker_dict = self._visualization_markers[marker_name]
            marker_dict.marker.visualize(
                # reshape, not view: a component may hand over a slice.
                translations=markers_state_item.translation.reshape(-1, 3),
                orientations=markers_state_item.orientation.reshape(-1, 4),
                scales=marker_dict.scale,
            )
