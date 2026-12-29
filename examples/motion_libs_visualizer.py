# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Motion Visualizer with Smoothness Metrics
# Supports normalized jerk, oscillation index, and purposeful jerk metrics
# Uses threshold-based highlighting similar to the original visualizer

from typing import Dict, List
import argparse
import time
from dataclasses import dataclass
from pathlib import Path

# registered_robot_names() only globs the robot_configs directory; it does not
# import RobotConfig or torch, so it is safe to use here before the simulator.
from protomotions.launch.startup import run_reporting_failures  # noqa: E402
from protomotions.robot_configs.factory import registered_robot_names

FPS = 30

# Parse arguments first (argparse is safe, doesn't import torch)
parser = argparse.ArgumentParser(
    description="Motion Visualizer with Smoothness Metrics"
)
parser.add_argument(
    "--motion_files",
    type=str,
    nargs="+",
    required=True,
    help="Paths to MotionLib .pt files (e.g., predicted_motion_lib.pt motion_lib.pt). Each file will be displayed in a separate environment.",
)
parser.add_argument(
    "--simulator",
    type=str,
    choices=["isaacgym", "isaaclab", "newton"],
    default="isaacgym",
    help="Simulator to use (isaacgym, isaaclab, newton)",
)
parser.add_argument(
    "--robot",
    type=str,
    choices=registered_robot_names(),
    default="g1",
    help="Robot to load (any registered robot)",
)
parser.add_argument("--headless", action="store_true", help="Run in headless mode")
parser.add_argument(
    "--snapshot-dir", default=None,
    help="Debug: offscreen-render and dump RGB frames here (works "
    "headless; frames at display steps 30/60/120).")
parser.add_argument(
    "--overlay-character",
    default=None,
    help="Path to a rigged character USD (UsdSkel). Drives its skeleton "
    "from the played motion each frame (SKINNED_OVERLAY_PLAN Phase B "
    "validation: capsules + skinned character side by side).",
)
parser.add_argument(
    "--overlay-root-only",
    action="store_true",
    help="Overlay phase 1: do not drive any character joints — the character "
    "keeps its authored pose and rigidly follows the SOMA root (position + "
    "orientation, pivoting about the character hip).",
)
parser.add_argument(
    "--overlay-drive",
    default="",
    help="Comma-separated robot bodies to drive on the overlay character "
    "(on top of --overlay-root-only), e.g. 'Spine1,LeftLeg,RightLeg'. "
    "Undriven joints hold the bind pose.",
)
parser.add_argument(
    "--overlay-limb-match",
    action="store_true",
    help="Rescale each character bone's length so joint-to-joint distances "
    "match the robot's T-pose skeleton (mesh stretches via skinning).",
)
parser.add_argument(
    "--overlay-skeleton",
    default="cc",
    choices=["cc", "ue", "identity"],
    help="Character rig family: 'cc' (Reallusion/CC, e.g. construction "
    "worker) or 'ue' (Epic UE5 skeleton, e.g. red samurai).",
)
parser.add_argument(
    "--overlay-head-shift",
    type=float,
    default=0.0,
    help="Cosmetic forward(+)/backward(-) shift of the character head joint "
    "in meters, to line the skull mesh up with the SOMA head capsule "
    "(requires --overlay-limb-match).",
)
parser.add_argument(
    "--overlay-fists",
    action="store_true",
    help="Curl the character's fingers into fists (static pose).",
)
parser.add_argument(
    "--overlay-offset",
    type=float,
    default=1.5,
    help="World-Y separation between robot and overlay character in meters "
    "(0 = character directly on the robot).",
)
parser.add_argument(
    "--weighted-random",
    action="store_true",
    help="Pick the next motion by weighted random draw using the library's "
    "sampling weights (torch.multinomial, same as training) instead of "
    "sequential order — playback then mirrors the training distribution "
    "(e.g. 4x-weighted Reallusion clips appear 4x as often).",
)
parser.add_argument(
    "--markers",
    action="store_true",
    help="Enable joint/contact visualization markers (can stall IsaacLab point-instancers)",
)
parser.add_argument(
    "--cpu-only",
    action="store_true",
    default=False,
    help="Use CPU only for simulation (experimental, GPU is default)",
)
parser.add_argument(
    "--playback_speed",
    type=float,
    default=1.0,
    help="Playback speed multiplier (1.0 = normal speed)",
)
parser.add_argument(
    "--smoothness_threshold",
    type=float,
    default=6500.0,
    help="Smoothness threshold to highlight bodies (higher values = less smooth). FPS-invariant metric.",
)
parser.add_argument(
    "--metric",
    type=str,
    choices=["nj", "oi", "pj"],
    default="nj",
    help="Smoothness metric: 'nj' for normalized jerk, 'oi' for oscillation index, 'pj' for purposeful jerk",
)
parser.add_argument(
    "--use-data-vel",
    action="store_true",
    help="Use stored rigid_body_vel from motion data instead of computing velocities via finite differences (default: False, use finite differences)",
)
parser.add_argument(
    "--window_sec",
    type=float,
    default=0.4,
    help="Sliding window length in seconds for computing smoothness metrics",
)
parser.add_argument(
    "--origin_xy",
    type=float,
    nargs=2,
    default=[0.0, 0.0],
    help="Target x,y position to move all motions to (default: 0.0 0.0)",
)
parser.add_argument(
    "--loops_per_motion",
    type=int,
    default=1,
    help="Play each motion this many times, then auto-advance to the next "
    "motion in the library (cycles through the whole lib).",
)
parser.add_argument(
    "--support-manifest",
    type=str,
    default=None,
    help="Support-geometry manifest YAML (from scan_clip_support_geometry). "
    "Builds real terrain with each flagged clip's platforms/steps stamped "
    "into dedicated cells and plays those clips ON their geometry. Motions "
    "keep their raw capture coordinates in this mode (the boxes are stamped "
    "in the same frame), so --origin_xy is ignored.",
)
args = parser.parse_args()

# The samurai robot IS the rigged character's skeleton: skin it by default
# (identity mapping, character directly on the robot). Key 6 toggles it.
if args.robot == "samurai" and args.overlay_character is None:
    args.overlay_character = (
        "protomotions/data/assets/overlay/red_samurai.usd")
    args.overlay_skeleton = "ue"
    args.overlay_root_only = True
elif args.robot in ("utahraptor", "raptor", "tiger"):
    # fbx2robot creatures: the character USD shares the robot's skeleton,
    # so the overlay map is the identity (derived from kinematic info).
    #
    # This runs even when --overlay-character was given EXPLICITLY. It used to
    # be gated on `overlay_character is None`, so naming the file by hand --
    # which you must do to pick e.g. the black raptor -- silently left
    # overlay_skeleton at its "cc" default. That is the Reallusion HUMANOID
    # map, which matches no bone on a quadruped, so every body went undriven
    # and the mesh stood frozen while the robot moved. inference_agent.py
    # always applied identity for creatures; this file did not.
    if args.overlay_character is None:
        args.overlay_character = (
            f"protomotions/data/assets/overlay/{args.robot}.usd")
    if args.overlay_skeleton == "cc":          # i.e. left at the default
        args.overlay_skeleton = "identity"
    args.overlay_root_only = True
    if not args.overlay_drive.strip():
        args.overlay_drive = "all"
    args.overlay_offset = 0.0

# Import simulator before torch - isaacgym/isaaclab must be imported before torch
# This also returns AppLauncher if using isaaclab, None otherwise
from protomotions.utils.simulator_imports import import_simulator_before_torch  # noqa: E402

AppLauncher = import_simulator_before_torch(args.simulator)

# Now safe to import everything else including torch
import torch  # noqa: E402
from protomotions.utils.hydra_replacement import get_class  # noqa: E402

from protomotions.simulator.base_simulator.config import (  # noqa: E402
    VisualizationMarkerConfig,
    MarkerConfig,
    MarkerState,
)
from protomotions.simulator.base_simulator.simulator_state import (  # noqa: E402
    RobotState,
    StateConversion,
)
from protomotions.simulator.factory import simulator_config  # noqa: E402
from protomotions.robot_configs.factory import robot_config  # noqa: E402
from protomotions.robot_configs.base import ControlType  # noqa: E402
from protomotions.components.motion_lib import MotionLib  # noqa: E402
from protomotions.components.scene_lib import (  # noqa: E402
    SceneLib,
    MeshSceneObject,
    Scene,
    ObjectOptions,
    SceneLibConfig,
    ReplicationMethod,
    SubsetMethod,
)
import os  # noqa: E402


@dataclass
class RobotSpec:
    """Robot specification with joint/body names for visualization"""

    # Body names to visualize (these are the rigid body names, not joint names)
    viz_bodies: List[str]


# Define robot specifications
# No robot needs visualization bodies here; build one empty spec per registered
# robot so a new robot works without editing this file.
ROBOT_SPECS = {name: RobotSpec(viz_bodies=[]) for name in registered_robot_names()}

# ----- Smoothness Metrics Implementation -----
def _diff(x, dt):
    """Compute finite difference with given time step"""
    return (x[1:] - x[:-1]) / dt


def normalized_jerk_from_vel(vel, dt, eps=0.1):
    """
    Compute normalized jerk from velocity trajectory.
    Args:
        vel: [T, N, 3] velocity trajectory
        dt: time step
    Returns:
        per_body_nj: [N] normalized jerk per body
        mean_nj: scalar mean normalized jerk

        --smoothness_threshold 6500.0 --window_sec 0.4 (using finite differences, which is default) seems to be good qualitative measures
        Uses T^5 for dimensionless, FPS-invariant normalization.
    """
    a = _diff(vel, dt)  # [T-1, N, 3]
    j = _diff(a, dt)  # [T-2, N, 3]

    speed = torch.linalg.norm(vel, dim=-1)  # [T, N]
    jnorm2 = torch.linalg.norm(j, dim=-1) ** 2  # [T-2, N]

    T_tot = vel.shape[0] * dt
    L = (speed * dt).sum(dim=0).clamp_min(eps)  # [N] - path length per body
    int_j2 = (jnorm2 * dt).sum(dim=0)  # [N] - integrated squared jerk
    # Using T^5 (not T^3) for dimensionless, FPS-invariant normalization
    nj = (T_tot**5 * int_j2) / (L**2 + eps)  # [N] - normalized jerk
    return nj, nj.mean()


def oscillation_index_from_vel(vel, dt, eps=0.001):
    """
    Compute oscillation index from velocity trajectory.
    Args:
        vel: [T, N, 3] velocity trajectory
        dt: time step
    Returns:
        per_body_oi: [N] oscillation index per body (0-2, higher = more oscillatory)
        mean_oi: scalar mean oscillation index

        threshold 1.2 (slightly larger than 1) seems meaningful
    """
    a = _diff(vel, dt)  # [T-1, N, 3]
    a1, a2 = a[:-1], a[1:]  # [T-2, N, 3]

    fps = 1.0 / dt
    a1 = a1 / fps
    a2 = a2 / fps

    num = (a1 * a2).sum(-1)  # [T-2, N]
    den = (torch.linalg.norm(a1, dim=-1) * torch.linalg.norm(a2, dim=-1)).clamp_min(eps)
    # print(torch.mean(den))
    cos = (num / den).clamp(-1, 1)  # [T-2, N]
    oi = (1 - cos).mean(dim=0)  # [N]
    return oi, oi.mean()


def purposeful_jerk_from_vel(vel, dt, eps=1e-8):
    """
    Compute purposeful jerk from velocity trajectory.
    High values indicate jerk that coincides with velocity direction changes.
    Args:
        vel: [T, N, 3] velocity trajectory
        dt: time step
    Returns:
        per_body_pj: [N] purposeful jerk per body
        mean_pj: scalar mean purposeful jerk
    """
    a = _diff(vel, dt)  # [T-1, N, 3]
    j = _diff(a, dt)  # [T-2, N, 3]
    v1, v2 = vel[:-1], vel[1:]  # [T-1, N, 3]

    num = (v1 * v2).sum(-1)  # [T-1, N]
    den = (torch.linalg.norm(v1, dim=-1) * torch.linalg.norm(v2, dim=-1)).clamp_min(eps)
    misalign = 1 - (num / den).clamp(-1, 1)  # [T-1, N], in [0,2]
    jn = torch.linalg.norm(j, dim=-1)  # [T-2, N]

    # Align shapes: use minimum length
    Tm = min(misalign.shape[0] - 1, jn.shape[0])
    pj = (jn[:Tm] * misalign[1 : 1 + Tm]).mean(dim=0)  # [N]
    return pj, pj.mean()


def create_checkerboard_ground(
    num_envs: int, device: torch.device, simulator_type: str = "isaacgym"
) -> SceneLib:
    """
    Create a visual checkerboard ground plane using a textured mesh.

    Args:
        num_envs: Number of environments
        device: Torch device
        simulator_type: Type of simulator (isaacgym, isaaclab, etc.)

    Returns:
        SceneLib with checkerboard ground for each environment
    """
    # Get path to the checkerboard asset (URDF for IsaacGym, USD for IsaacLab)
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    checkerboard_dir = os.path.join(
        project_root, "protomotions/data/assets/checkerboard"
    )

    if simulator_type == "isaaclab":
        asset_path = os.path.join(checkerboard_dir, "checkerboard_ground.usda")
        asset_type = "USD"
    else:
        # IsaacGym, Newton, MuJoCo use URDF
        asset_path = os.path.join(checkerboard_dir, "checkerboard_ground.urdf")
        asset_type = "URDF"

    if not os.path.exists(asset_path):
        print(f"Warning: Checkerboard ground {asset_type} not found at {asset_path}")
        print(f"Assets should be in: {checkerboard_dir}")
        return None

    # Get texture path for IsaacGym (IsaacLab loads it from USD)
    texture_path = None
    if simulator_type != "isaaclab":
        texture_file = os.path.join(checkerboard_dir, "checkerboard_texture.png")
        if os.path.exists(texture_file):
            texture_path = texture_file

    # Create scenes for each environment
    # IMPORTANT: Each scene needs its own MeshSceneObject instance,
    # otherwise attributes get overwritten during _process_scene_objects()
    scenes = []
    for _ in range(num_envs):
        ground_mesh = MeshSceneObject(
            object_path=asset_path,
            translation=(0.0, 0.0, -0.005),  # Slightly below zero
            rotation=(0.0, 0.0, 0.0, 1.0),  # No rotation (x, y, z, w)
            options=ObjectOptions(
                fix_base_link=True,  # Static object
                vhacd_enabled=False,  # Disable convex decomposition for simple plane
                texture_path=texture_path,  # Texture for IsaacGym (None for IsaacLab)
            ),
        )
        scenes.append(Scene(objects=[ground_mesh], offset=(0.0, 0.0)))

    # Configure scene lib
    scene_lib_config = SceneLibConfig(
        scene_file=None,  # No file, using inline scene
        replicate_method=ReplicationMethod.SEQUENTIAL,
        subset_method=SubsetMethod.FIRST,
        pointcloud_samples_per_object=None,
    )

    # Return a SceneLib without terrain (avoids collision geometry in simulators).
    # num_envs=0 (support-manifest mode, ground comes from the terrain mesh
    # instead) means `scenes` is still an empty LIST here, not None -- but
    # SceneLib's empty-library path checks `scenes is None` specifically, so
    # an empty list falls through to num_envs>0 validation and raises. Pass
    # None explicitly so it takes the designed empty-library path.
    return SceneLib(
        config=scene_lib_config,
        num_envs=num_envs,
        scenes=scenes if scenes else None,
        device=device,
        terrain=None,  # No terrain to avoid unwanted collisions
    )


# ----- Clip lookup across libraries -----
# A predicted motion library saved by evaluation can stop a failed clip at the
# failing frame and stores no frames at all for clips that never played, so the
# same clip can be shorter, or empty, in one library than in the one beside it.


def _longest_clip_length(motion_libs, motion_idx: int) -> int:
    """Number of frames in the longest copy of a clip across all libraries."""
    return max(
        int(motion_lib.get_motion_num_frames(None)[motion_idx])
        for motion_lib in motion_libs
    )


def _exact_frame_state(motion_lib, motion_idx, frame: int):
    """Look up one frame of a clip, holding the clip's last frame past its end.

    Clips are stored back to back, so reading past the end of a short clip would
    return the next clip's frames (or run off the end of the stored data for the
    last clip). Each library is therefore clamped to its own last frame. Returns
    None when this library has no frames for the clip, so the caller can leave
    that library out instead of drawing some other clip's pose.
    """
    num_frames = int(motion_lib.get_motion_num_frames(motion_idx)[0])
    if num_frames == 0:
        return None
    frame_tensor = torch.tensor([min(frame, num_frames - 1)], device=motion_idx.device)
    return motion_lib.get_motion_state_exact_frame(motion_idx, frame_tensor)


class MotionVisualizerSmoothness:
    def __init__(
        self,
        motion_files: List[str],
        robot_name: str = "g1",
        simulator_type: str = "isaacgym",
        headless: bool = False,
        cpu_only: bool = False,
        extra_simulator_params: dict = None,
        playback_speed: float = 1.0,
        metric: str = "nj",
        use_data_vel: bool = False,
        window_sec: float = 2.0,
    ):
        self.motion_files = [Path(f) for f in motion_files]
        self.robot_name = robot_name
        # Absent entries mean "no extra body markers", not an error -- every
        # ROBOT_SPECS entry is an empty viz_bodies list anyway, so a missing
        # one is indistinguishable from a present one in behaviour.
        self.robot_spec = ROBOT_SPECS.get(robot_name, RobotSpec(viz_bodies=[]))
        self.num_envs = len(motion_files)
        self.simulator_type = simulator_type
        self.headless = headless
        self.playback_speed = playback_speed
        self.device = torch.device("cuda:0" if not cpu_only else "cpu")
        self.smoothness_threshold = args.smoothness_threshold
        self.metric = metric
        self.use_data_vel = use_data_vel  # If False (default), use finite differences
        self.window_frames = max(4, int(round(window_sec * FPS)))

        # Load motion libraries (.pt files)
        from protomotions.components.motion_lib import MotionLibConfig

        self.motion_libs = [
            MotionLib(
                config=MotionLibConfig(motion_file=str(motion_file)), device=self.device
            )
            for motion_file in self.motion_files
        ]

        # Move all motions to the specified origin -- UNLESS playing on
        # support geometry: the manifest's boxes are stamped in each clip's
        # raw capture coordinates (offset by its cell anchor), so translating
        # the motions would slide them off their platforms.
        self.library_origins_xy = []
        if not args.support_manifest:
            # A real Terrain always backs this visualizer now (see below),
            # and its default grid is huge (10x10 20m tiles + 40m border =
            # ~240m square) with world (0,0) at a CORNER, not the center --
            # a checkerboard-only ground used to be centered at (0,0), so
            # translating there was correct; against the real terrain it
            # dumps every clip in the far corner. Translate to the grid's
            # actual center instead (same TerrainConfig defaults used below).
            from protomotions.components.terrains.config import TerrainConfig as _TCfg
            _tc = _TCfg()
            center_x = _tc.border_size + _tc.num_terrains * _tc.map_width / 2.0
            center_y = _tc.border_size + _tc.num_levels * _tc.map_length / 2.0
            for i, motion_lib in enumerate(self.motion_libs):
                target_xy = torch.tensor(
                    [center_x + args.origin_xy[0], center_y + args.origin_xy[1]],
                    device=self.device,
                )
                target_xy = target_xy + torch.tensor([1.0 * i, 0.0], device=self.device)
                print(f"Translating motion library {i} to terrain center {target_xy}")
                motion_lib.translate_all_motions_to_origin(target_xy)
                self.library_origins_xy.append(target_xy)
        else:
            # Raw capture coordinates; parked (empty-clip) libraries sit at
            # the world origin offset per library.
            for i in range(len(self.motion_libs)):
                self.library_origins_xy.append(
                    torch.tensor([1.0 * i, 0.0], device=self.device)
                )

        # Motion playback state
        self.current_motion_idx = 0
        self.current_frame = 0
        # Use the first motion lib to determine total motions. Libraries saved by
        # evaluation can hold a shorter (or empty) copy of a clip, so play each
        # clip for as long as its longest copy.
        self.total_motions = self.motion_libs[0].num_motions()
        self.current_motion_length = _longest_clip_length(
            self.motion_libs, self.current_motion_idx
        )

        print(
            f"Loaded {len(self.motion_files)} motion files with {self.total_motions} motions each"
        )
        print(f"Motion files: {[str(f) for f in self.motion_files]}")
        print(
            f"Current motion {self.current_motion_idx} has {self.current_motion_length} frames"
        )

        # Load robot configuration using factory function
        self.robot_cfg = robot_config(robot_name)

        # Store kinematic info for later use
        self.kinematic_info = self.robot_cfg.kinematic_info

        # Create simulator configuration using factory function
        self.simulator_cfg = simulator_config(
            simulator_type,
            self.robot_cfg,
            headless=headless,
            num_envs=self.num_envs,
            experiment_name="motion_viz_smoothness",
        )

        # Projectiles are unused here and crash Isaac Lab 3 scene init
        # (write_root_state_to_sim before the first physics step).
        if hasattr(self.simulator_cfg, "projectile"):
            self.simulator_cfg.projectile.num_projectiles = 0

        # Override robot asset settings for motion visualization
        self.robot_cfg.asset.disable_gravity = True
        self.robot_cfg.asset.fix_base_link = False
        self.robot_cfg.asset.self_collisions = False
        self.robot_cfg.asset.collision_enabled = False
        # Contact sensors need a live PhysX tensor view; kinematic playback
        # never uses them and Lab 3 raises if they are created too early.
        if simulator_type == "isaaclab":
            self.robot_cfg.contact_bodies = None

        # Use torque control (zero torque) to maintain poses
        self.robot_cfg.control.control_type = ControlType.TORQUE

        # Markers are opt-in: IsaacLab point-instancers for per-body joint/contact
        # markers have been stalling the visualizer after robot load (white frozen robot).
        self.viz_markers = {}
        self.joint_marker_name = "joint_highlight_markers"
        self.contact_marker_name = "contact_markers"
        if getattr(args, "markers", False):
            self.viz_markers = self._create_visualization_markers()
            self._initialize_body_markers()
        else:
            print("Markers off (pass --markers to enable)", flush=True)

        # Create custom key handlers for speed and threshold control
        custom_key_handlers = {
            "1": self.increase_speed,  # Key 1: Increase playback speed
            "2": self.decrease_speed,  # Key 2: Decrease playback speed
            "3": self.increase_smoothness_threshold,  # Key 3: Increase smoothness threshold
            "4": self.decrease_smoothness_threshold,  # Key 4: Decrease smoothness threshold
            "R": self._request_next_motion,  # Key R: skip to next motion
            "5": self._toggle_robot_visibility,  # Key 5: show/hide SOMA body
            "6": self._toggle_overlay_visibility,  # Key 6: show/hide overlay
        }

        # A real Terrain (solid, walkable, actually spawned into the physics
        # scene) exists ALWAYS -- flat when no manifest is given, with
        # platforms stamped in when one is. The checkerboard ground mesh
        # used to be the ONLY ground in the default (no-manifest) case, with
        # this Terrain built only for support mode -- so the two modes had
        # different ground mechanisms entirely, and stacking the checkerboard
        # on top of a stamped terrain was also its own z-fighting bug. One
        # ground mechanism for both modes now; checkerboard is never used.
        print("Creating checkerboard ground plane...")
        scene_lib = create_checkerboard_ground(0, self.device, self.simulator_type)
        print("(checkerboard skipped -- ground now comes from Terrain)")

        self._support_origins = {}
        from protomotions.components.terrains.terrain import Terrain
        from protomotions.components.terrains.config import TerrainConfig

        if args.support_manifest:
            print(f"Building support terrain from {args.support_manifest}")
            terrain_cfg = TerrainConfig(
                motion_support_manifest=args.support_manifest,
                motion_support_motion_lib=str(self.motion_files[0]),
            )
        else:
            terrain_cfg = TerrainConfig()
        terrain = Terrain(
            config=terrain_cfg, num_envs=self.num_envs, device=self.device
        )
        if args.support_manifest:
            self._support_origins = dict(
                getattr(terrain, "motion_support_origins", {})
            )
            print(
                f"Support terrain ready: {len(self._support_origins)} clip(s) "
                f"have stamped geometry"
            )
            if self._support_origins:
                # Start on a supported clip -- clip 0 is almost always flat,
                # which defeats the point of asking for this mode.
                self.current_motion_idx = sorted(self._support_origins.keys())[0]
                self.current_motion_length = _longest_clip_length(
                    self.motion_libs, self.current_motion_idx
                )
            else:
                print(
                    "WARNING: manifest produced no stamped clips -- "
                    "check the manifest keys match this motion file's "
                    "internal clip names"
                )
        else:
            print("Flat terrain ready")

        # Get simulator class and instantiate
        SimulatorClass = get_class(self.simulator_cfg._target_)

        extra_params = extra_simulator_params or {}
        print("Creating simulator...", flush=True)
        self.simulator = SimulatorClass(
            config=self.simulator_cfg,
            robot_config=self.robot_cfg,
            terrain=terrain,
            device=self.device,
            scene_lib=scene_lib,
            custom_key_handlers=custom_key_handlers,
            **extra_params,
        )
        print("Simulator constructed; initializing markers/sim...", flush=True)
        # Initialize the simulator with visualization markers
        self.simulator._initialize_with_markers(self.viz_markers)
        print("Simulator init finished", flush=True)

        print(f"Loaded {robot_name} robot using {simulator_type}", flush=True)
        print(f"Visualizing bodies: {self.robot_spec.viz_bodies}")
        vel_source = "data_vel" if self.use_data_vel else "finite_diff"
        print(
            f"Smoothness metric: {self.metric} | velocity source: {vel_source} | window: {self.window_frames} frames"
        )
        print(f"Smoothness threshold: {self.smoothness_threshold}")
        print("Visualization:")
        print("  Red spheres - Specified body markers")
        print("  Yellow spheres - Bodies exceeding smoothness threshold")
        print("  Purple spheres - Bodies in contact with ground")
        print("Controls:")
        print("  Motions AUTO-ADVANCE after --loops_per_motion plays each")
        print("  '1' - Increase playback speed by 150% (NumPad 1 for IsaacLab)")
        print("  '2' - Decrease playback speed by 150% (NumPad 2 for IsaacLab)")
        print("  '3' - Increase smoothness threshold by 1.5x (NumPad 3 for IsaacLab)")
        print("  '4' - Decrease smoothness threshold by 1.5x (NumPad 4 for IsaacLab)")
        print("  '5' - Toggle SOMA capsule body visibility (NumPad 5 for IsaacLab)")
        print("Motion will play automatically and loop")

        # Do not force an immediate motion skip on startup (was skipping clip 0).
        self.simulator.user_requested_reset = False

        # Speed control state
        self.speed_change_factor = 1.5  # 150% speed change
        self.min_speed = 0.01  # Minimum playback speed
        self.max_speed = 10.0  # Maximum playback speed

        # Pre-computed smoothness metrics for current motion
        # Shape: [num_frames, num_envs, num_bodies] - stores smoothness score per body per frame
        self.precomputed_smoothness = None

        # Pre-compute smoothness for the initial motion
        print("Pre-computing smoothness metrics for initial motion...", flush=True)
        self._precompute_motion_smoothness()
        print("Ready to play", flush=True)

    def _create_visualization_markers(self) -> Dict[str, VisualizationMarkerConfig]:
        """Create visualization markers for specified body locations"""
        # Create one marker config for each body we want to visualize
        marker_configs = [
            MarkerConfig(size="regular") for _ in self.robot_spec.viz_bodies
        ]

        # Yellow joint markers for ALL bodies (get count from kinematic_info)
        # Note: kinematic_info will be set after _create_simulator_config is called
        self.joint_marker_name = "joint_highlight_markers"
        # We'll create these markers in the simulator initialization

        # Purple contact markers for ALL bodies
        self.contact_marker_name = "contact_markers"
        # We'll create these markers in the simulator initialization

        # Create visualization marker groups (initially empty, will be populated after config loading)
        markers = {
            "body_markers": VisualizationMarkerConfig(
                type="sphere", color=(1.0, 0.0, 0.0), markers=marker_configs
            ),
        }

        return markers

    def _initialize_body_markers(self):
        """Initialize body markers after kinematic info is loaded"""
        if self.kinematic_info is None:
            return

        num_bodies = self.kinematic_info.num_bodies
        joint_marker_configs = [MarkerConfig(size="regular") for _ in range(num_bodies)]

        contact_marker_configs = [
            MarkerConfig(size="regular")  # Smaller size for contact markers
            for _ in range(num_bodies)
        ]

        # Add the body markers to the existing visualization markers
        self.viz_markers[self.joint_marker_name] = VisualizationMarkerConfig(
            type="sphere",
            color=(1.0, 1.0, 0.0),  # yellow
            markers=joint_marker_configs,
        )

        self.viz_markers[self.contact_marker_name] = VisualizationMarkerConfig(
            type="sphere",
            color=(0.8, 0.0, 0.8),  # purple
            markers=contact_marker_configs,
        )

    def _request_next_motion(self):
        """R-key handler: flag a skip; the play loop consumes it (keeps
        motion-state mutation on the loop thread)."""
        self._next_motion_requested = True

    def _toggle_overlay_visibility(self):
        """6-key handler: show/hide the skinned overlay character."""
        try:
            import omni.usd
            from pxr import UsdGeom

            stage = omni.usd.get_context().get_stage()
            prim = stage.GetPrimAtPath("/World/overlay0")
            if not prim or not prim.IsValid():
                print("[viewer] no overlay character to toggle", flush=True)
                return
            img = UsdGeom.Imageable(prim)
            hidden = img.ComputeVisibility() == UsdGeom.Tokens.invisible
            img.GetVisibilityAttr().Set("inherited" if hidden else "invisible")
            print(f"[viewer] overlay {'shown' if hidden else 'hidden'}",
                  flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"[viewer] overlay toggle failed: {exc}", flush=True)

    def _toggle_robot_visibility(self):
        """5-key handler: show/hide the robot's capsule body (the skinned
        overlay character, if any, is unaffected)."""
        try:
            import omni.usd
            from pxr import UsdGeom

            stage = omni.usd.get_context().get_stage()
            prim = stage.GetPrimAtPath("/World/envs/env_0/Robot")
            if not prim or not prim.IsValid():
                print("[viewer] robot prim not found for toggle", flush=True)
                return
            img = UsdGeom.Imageable(prim)
            hidden = img.ComputeVisibility() == UsdGeom.Tokens.invisible
            img.GetVisibilityAttr().Set("inherited" if hidden else "invisible")
            print(f"[viewer] SOMA body {'shown' if hidden else 'hidden'}",
                  flush=True)
        except Exception:
            import traceback
            traceback.print_exc()

    def _switch_to_next_motion(self):
        """Switch to the next motion: sequential, or a weighted random draw
        from the library's sampling weights (mirrors training's
        torch.multinomial sampling) when --weighted-random is set.

        In support-manifest mode, cycling is restricted to clips that
        actually received stamped elevation -- otherwise most of the
        library is flat ground, which is not what --support-manifest was
        asked to show."""
        if self._support_origins:
            ids = sorted(self._support_origins.keys())
            if self.current_motion_idx in ids:
                self.current_motion_idx = ids[
                    (ids.index(self.current_motion_idx) + 1) % len(ids)
                ]
            else:
                self.current_motion_idx = ids[0]
        elif getattr(args, "weighted_random", False):
            weights = self.motion_libs[0].motion_weights
            self.current_motion_idx = int(torch.multinomial(weights, 1).item())
        else:
            self.current_motion_idx = (self.current_motion_idx + 1) % self.total_motions
        self.current_frame = 0
        self.current_motion_length = _longest_clip_length(
            self.motion_libs, self.current_motion_idx
        )

        print(
            f"Switched to motion {self.current_motion_idx}/{self.total_motions-1} "
            f"(length: {self.current_motion_length} frames)"
        )
        print(
            f"Current motion: {self.motion_libs[0].motion_files[self.current_motion_idx]}"
        )

        # Pre-compute smoothness for new motion
        print("Pre-computing smoothness metrics for new motion...")
        self._precompute_motion_smoothness()

    def _precompute_motion_smoothness(self):
        """Pre-compute smoothness metrics for the entire current motion"""
        motion_idx = torch.tensor(
            [self.current_motion_idx], device=self.device, dtype=torch.long
        )
        dt = 1.0 / FPS

        if self.current_motion_length == 0:
            print(f"Motion {self.current_motion_idx} has no frames in any library")
            self.precomputed_smoothness = None
            return

        # Load all frames for all environments
        all_positions = []
        all_velocities = []

        for frame_idx in range(self.current_motion_length):
            # Get state for all environments
            pos_list = []
            vel_list = []
            for env_id, motion_lib in enumerate(self.motion_libs):
                state = _exact_frame_state(motion_lib, motion_idx, frame_idx)
                if state is None:
                    state = self._parked_state(env_id)
                pos_list.append(state.rigid_body_pos[0])  # [num_bodies, 3]
                if state.rigid_body_vel is not None:
                    vel_list.append(state.rigid_body_vel[0])
                else:
                    vel_list.append(torch.zeros_like(state.rigid_body_pos[0]))

            # Stack: [num_envs, num_bodies, 3]
            all_positions.append(torch.stack(pos_list, dim=0))
            all_velocities.append(torch.stack(vel_list, dim=0))

        # Stack to [num_frames, num_envs, num_bodies, 3]
        positions_tensor = torch.stack(all_positions, dim=0)
        velocities_tensor = torch.stack(all_velocities, dim=0)

        T, E, B, _ = positions_tensor.shape

        # Compute smoothness using sliding window
        # Result shape: [num_frames, num_envs, num_bodies]
        smoothness_scores = torch.zeros(T, E, B, device=self.device)

        for frame_idx in range(T):
            # Get window around this frame
            window_start = max(0, frame_idx - self.window_frames // 2)
            window_end = min(T, frame_idx + self.window_frames // 2 + 1)

            if window_end - window_start < 4:  # Need at least 4 frames for jerk
                continue

            # Get windowed data
            pos_window = positions_tensor[window_start:window_end]  # [W, E, B, 3]
            vel_window = velocities_tensor[window_start:window_end]  # [W, E, B, 3]

            W = pos_window.shape[0]
            N = E * B

            # Reshape to [W, N, 3]
            pos_reshaped = pos_window.view(W, N, 3)
            vel_reshaped = vel_window.view(W, N, 3)

            # Use finite differences if configured
            if not self.use_data_vel:
                vel_reshaped = _diff(pos_reshaped, dt)
                # Pad velocity
                if vel_reshaped.shape[0] >= 2:
                    v_extrapolated = 2 * vel_reshaped[:1] - vel_reshaped[1:2]
                else:
                    v_extrapolated = torch.zeros_like(vel_reshaped[:1])
                vel_reshaped = torch.cat([v_extrapolated, vel_reshaped], dim=0)

            # Compute smoothness metric
            if self.metric == "nj":
                per_body_scores, _ = normalized_jerk_from_vel(vel_reshaped, dt)
            elif self.metric == "oi":
                per_body_scores, _ = oscillation_index_from_vel(vel_reshaped, dt)
            else:  # pj
                per_body_scores, _ = purposeful_jerk_from_vel(vel_reshaped, dt)

            # Reshape back to [E, B]
            per_body_scores = per_body_scores.view(E, B)
            smoothness_scores[frame_idx] = per_body_scores

        # Store pre-computed scores
        self.precomputed_smoothness = smoothness_scores
        print(f"Smoothness pre-computed for {T} frames")

    def _parked_state(self, env_id: int) -> RobotState:
        """Pose for a library with no frames for the current clip.

        The robot is moved far below the ground at its library's origin, the
        same way hidden markers are, so nothing is drawn for that library.
        """
        num_bodies = self.kinematic_info.num_bodies
        rigid_body_pos = torch.zeros(1, num_bodies, 3, device=self.device)
        rigid_body_pos[..., :2] = self.library_origins_xy[env_id]
        rigid_body_pos[..., 2] = -100.0
        rigid_body_rot = torch.zeros(1, num_bodies, 4, device=self.device)
        rigid_body_rot[..., 3] = 1.0  # identity, xyzw
        return RobotState(
            dof_pos=torch.zeros(1, self.kinematic_info.num_dofs, device=self.device),
            rigid_body_pos=rigid_body_pos,
            rigid_body_rot=rigid_body_rot,
            state_conversion=StateConversion.COMMON,
        )

    def _get_current_pose(self):
        """Get the current pose for the selected motion and frame using MotionLib API for all environments"""
        motion_idx = torch.tensor(
            [self.current_motion_idx], device=self.device, dtype=torch.long
        )

        # Get poses from all motion libraries
        dof_pos_list = []
        rigid_body_pos_list = []
        rigid_body_rot_list = []
        rigid_body_vel_list = []

        for env_id, motion_lib in enumerate(self.motion_libs):
            state = _exact_frame_state(motion_lib, motion_idx, self.current_frame)
            if state is None:
                state = self._parked_state(env_id)
            dof_pos_list.append(state.dof_pos[0])
            rigid_body_pos_list.append(state.rigid_body_pos[0])
            rigid_body_rot_list.append(state.rigid_body_rot[0])
            # Handle case where rigid_body_vel might be None
            if state.rigid_body_vel is not None:
                rigid_body_vel_list.append(state.rigid_body_vel[0])
            else:
                rigid_body_vel_list.append(torch.zeros_like(state.rigid_body_pos[0]))

        # Stack to create batch dimension for environments
        dof_pos = torch.stack(dof_pos_list, dim=0)  # [num_envs, num_dofs]
        rigid_body_pos = torch.stack(
            rigid_body_pos_list, dim=0
        )  # [num_envs, num_bodies, 3]
        rigid_body_rot = torch.stack(
            rigid_body_rot_list, dim=0
        )  # [num_envs, num_bodies, 4]
        rigid_body_vel = torch.stack(
            rigid_body_vel_list, dim=0
        )  # [num_envs, num_bodies, 3]

        return dof_pos, rigid_body_pos, rigid_body_rot, rigid_body_vel

    def _update_contact_markers(self) -> Dict[str, MarkerState]:
        """Update contact markers to show which bodies are in contact with the ground."""
        # Get contact data for current frame from the first motion library
        motion_idx = torch.tensor(
            [self.current_motion_idx], device=self.device, dtype=torch.long
        )

        # Get contact state from motion library
        contact_states = []
        for motion_lib in self.motion_libs:
            state = _exact_frame_state(motion_lib, motion_idx, self.current_frame)
            if state is not None and state.rigid_body_contacts is not None:
                contact_states.append(state.rigid_body_contacts[0])  # [num_bodies]
            else:
                # Fallback if no contact data
                contact_states.append(
                    torch.zeros(
                        self.kinematic_info.num_bodies,
                        dtype=torch.bool,
                        device=self.device,
                    )
                )

        # Stack contact states for all environments
        contact_mask = torch.stack(contact_states, dim=0)  # [num_envs, num_bodies]

        # Get positions/orientations for ALL bodies
        all_body_state = self.simulator.get_bodies_state()
        all_translations = (
            all_body_state.rigid_body_pos.detach().clone()
        )  # [num_envs, all_bodies, 3]
        all_orientations = (
            all_body_state.rigid_body_rot.detach().clone()
        )  # [num_envs, all_bodies, 4]

        # Only show contact markers for bodies that are in contact
        # Hide non-contact markers below ground
        mask = contact_mask.unsqueeze(-1)  # [num_envs, all_bodies, 1]
        hidden_pos = torch.tensor([0.0, 0.0, -100.0], device=self.device).view(1, 1, 3)
        contact_translations = torch.where(mask, all_translations, hidden_pos)

        # # Offset contact markers slightly below the body center for visibility
        # contact_offset = torch.tensor([0.0, 0.0, -0.05], device=self.device).view(1, 1, 3)
        # contact_translations = torch.where(mask, contact_translations + contact_offset, hidden_pos)

        return {
            self.contact_marker_name: MarkerState(
                translation=contact_translations, orientation=all_orientations
            )
        }

    def _update_joint_highlights(self) -> Dict[str, MarkerState]:
        """Get which joints to highlight based on pre-computed smoothness metrics and return marker states."""

        # Look up pre-computed smoothness for current frame
        clamped_frame = min(self.current_frame, self.current_motion_length - 1)

        if (
            self.precomputed_smoothness is None
            or clamped_frame >= self.precomputed_smoothness.shape[0]
        ):
            # No pre-computed data available, no highlighting
            self.highlight_mask = torch.zeros(
                self.num_envs,
                self.kinematic_info.num_bodies,
                dtype=torch.bool,
                device=self.device,
            )
        else:
            # Get pre-computed scores for this frame: [num_envs, num_bodies]
            per_body_scores = self.precomputed_smoothness[clamped_frame]

            # Determine which bodies exceed threshold
            highlight = (
                per_body_scores > self.smoothness_threshold
            )  # [num_envs, num_bodies]
            self.highlight_mask = highlight

        # Get positions/orientations for ALL bodies
        all_body_state = self.simulator.get_bodies_state()
        all_translations = (
            all_body_state.rigid_body_pos.detach().clone()
        )  # [num_envs, all_bodies, 3]
        all_orientations = (
            all_body_state.rigid_body_rot.detach().clone()
        )  # [num_envs, all_bodies, 4]

        # Only show for highlighted bodies by hiding non-highlighted markers below ground
        mask = self.highlight_mask.unsqueeze(-1)  # [num_envs, all_bodies, 1]
        hidden_pos = torch.tensor([0.0, 0.0, -100.0], device=self.device).view(1, 1, 3)
        translations = torch.where(mask, all_translations, hidden_pos)

        return {
            self.joint_marker_name: MarkerState(
                translation=translations, orientation=all_orientations
            )
        }

    def _set_robot_pose(self, dof_pos, rigid_body_pos=None, rigid_body_rot=None):
        """Set the robot to the specified pose"""
        from protomotions.simulator.base_simulator.simulator_state import (
            ResetState,
            StateConversion,
        )

        # MotionLib always exposes COMMON xyzw after load.
        root_rot = rigid_body_rot.detach()[:, 0, :]
        root_pos = rigid_body_pos.detach()[:, 0, :]
        anchor = self._support_origins.get(self.current_motion_idx)
        if anchor is not None:
            # Play this clip ON its stamped support cell: boxes were written
            # in the clip's raw coordinates offset by the cell anchor.
            root_pos = root_pos.clone()
            root_pos[:, 0] += anchor[0]
            root_pos[:, 1] += anchor[1]
            if os.environ.get("PM_DEBUG_SUPPORT_TERRAIN"):
                print(f"[support-debug] clip={self.current_motion_idx} "
                      f"anchor={anchor} post-offset root_xy="
                      f"{root_pos[0, :2].tolist()}", flush=True)
        reset_state = ResetState(
            root_pos=root_pos,
            root_rot=root_rot,
            root_vel=torch.zeros(self.num_envs, 3, device=self.device),
            root_ang_vel=torch.zeros(self.num_envs, 3, device=self.device),
            dof_pos=dof_pos.detach(),
            dof_vel=torch.zeros_like(dof_pos).detach(),
            state_conversion=StateConversion.COMMON,
        )
        env_ids = torch.arange(self.num_envs, device=self.device)
        self.simulator.reset_envs(reset_state, env_ids=env_ids)
        # Lab 3 Kit does not show the written pose until PhysX ticks.
        # Collisions and gravity are off in this visualizer, so the step
        # only flushes fabric — it should not yank the body off mocap.
        inner_sim = getattr(self.simulator, "_sim", None)
        scene = getattr(self.simulator, "_scene", None)
        if inner_sim is not None and scene is not None:
            scene.write_data_to_sim()
            inner_sim.step(render=False)
            scene.update(inner_sim.get_physics_dt())

    def _get_updated_marker_positions(self):
        """Update marker positions to follow the specified bodies"""
        if not self.viz_markers:
            return

        # this will convert to sim common ordering, which is the MJCF ordering
        current_state = self.simulator.get_bodies_state()

        idx_in_common = [
            self.simulator._body_names.index(body_name)
            for body_name in self.robot_spec.viz_bodies
        ]

        all_positions = (
            current_state.rigid_body_pos[:, idx_in_common, :].detach().clone()
        )
        all_orientations = (
            current_state.rigid_body_rot[:, idx_in_common, :].detach().clone()
        )

        marker_states = {}

        marker_states["body_markers"] = MarkerState(
            translation=all_positions, orientation=all_orientations
        )

        # Add/update joint highlight markers
        joint_marker_states = self._update_joint_highlights()
        marker_states.update(joint_marker_states)

        # Add/update contact markers
        contact_marker_states = self._update_contact_markers()
        marker_states.update(contact_marker_states)

        return marker_states

    def increase_speed(self):
        """Increase playback speed by the speed change factor"""
        new_speed = min(self.playback_speed * self.speed_change_factor, self.max_speed)
        if new_speed != self.playback_speed:
            self.playback_speed = new_speed
            print(f"Playback speed increased to {self.playback_speed:.3f}x")
            return True
        return False

    def decrease_speed(self):
        """Decrease playback speed by the speed change factor"""
        new_speed = max(self.playback_speed / self.speed_change_factor, self.min_speed)
        if new_speed != self.playback_speed:
            self.playback_speed = new_speed
            print(f"Playback speed decreased to {self.playback_speed:.3f}x")
            return True
        return False

    def increase_smoothness_threshold(self):
        """Increase smoothness threshold by 1.5x"""
        self.smoothness_threshold *= 1.5
        print(f"Smoothness threshold increased to {self.smoothness_threshold:.3f}")

    def decrease_smoothness_threshold(self):
        """Decrease smoothness threshold by 1.5x"""
        new_threshold = max(
            self.smoothness_threshold / 1.5, 0.001
        )  # Minimum threshold of 0.001
        if new_threshold != self.smoothness_threshold:
            self.smoothness_threshold = new_threshold
            print(f"Smoothness threshold decreased to {self.smoothness_threshold:.3f}")
        else:
            print(f"Smoothness threshold at minimum: {self.smoothness_threshold:.3f}")

    def run(self):
        """Main simulation loop"""
        step_count = 0
        marker_states = None
        target_dt = 1.0 / FPS  # wall-clock time per motion frame
        # Capture the robot's DEFAULT-pose body rotations (true rest
        # baseline for the skinned overlay) before any clip pose is pushed.
        if args.overlay_character:
            self._overlay_rest_rot = (
                self.simulator.get_bodies_state().rigid_body_rot[0]
                .detach().cpu().numpy().astype(float)
            )
            print("[overlay] captured default-pose rest rotations", flush=True)
        print("Entering play loop", flush=True)

        while True:
            frame_start = time.perf_counter()

            # R key: skip to the next motion (flag set by the key handler;
            # the old simulator.user_requested_reset API no longer exists)
            if getattr(self, "_next_motion_requested", False):
                self._next_motion_requested = False
                self._loops_done = 0
                self._switch_to_next_motion()

            # Calculate playback parameters based on speed
            # For speed < 1.0: slow down by updating motion less frequently (frames_per_step > 1)
            # For speed >= 1.0: speed up by skipping motion frames (frame_skip > 1)
            if self.playback_speed < 1.0:
                frames_per_step = max(1, int(1.0 / self.playback_speed))
                frame_skip = 1  # Don't skip frames when slowing down
            else:
                frames_per_step = 1  # Update every step when speeding up
                frame_skip = max(
                    1, int(self.playback_speed)
                )  # Skip frames for fast playback

            # Update motion frame based on playback speed
            if step_count % frames_per_step == 0:
                # Get current pose for display
                dof_pos, rigid_body_pos, rigid_body_rot, _ = self._get_current_pose()

                # Set robot pose
                self._set_robot_pose(dof_pos, rigid_body_pos, rigid_body_rot)

                # Skinned overlay (lazy init on first frame; offset the
                # character 1.5 m so capsules and skin are side by side)
                if args.overlay_character:
                    if not hasattr(self, "_overlay"):
                        from protomotions.simulator.isaaclab.overlay import (
                            SkinnedOverlay,
                        )
                        from protomotions.simulator.isaaclab.overlay_map import (
                            SOMA23_TO_CC,
                            SOMA23_REST_REL,
                            SOMA23_TPOSE_POS,
                            SOMA23_PARENT,
                            SOMA23_TO_UE,
                            UE_REST_REL,
                            SOMA23_PARENT_UE,
                            SAMURAI_TPOSE_POS,
                        )
                        if args.overlay_skeleton == "identity":
                            # fbx2robot creatures: the character skeleton IS
                            # the robot — the samurai-proven SkinnedOverlay
                            # with an identity joint map (derived from the
                            # robot's kinematic info).
                            _ki = self.simulator.robot_config.kinematic_info
                            _names = list(_ki.body_names)
                            _map = {b: b for b in _names}
                            _rel = None
                            _par = {
                                b: (_names[pi] if pi >= 0 else None)
                                for b, pi in zip(
                                    _names, list(_ki.parent_indices))
                            }
                        elif args.overlay_skeleton == "ue":
                            _map, _rel, _par = (
                                SOMA23_TO_UE, UE_REST_REL, SOMA23_PARENT_UE)
                        else:
                            _map, _rel, _par = (
                                SOMA23_TO_CC, SOMA23_REST_REL, SOMA23_PARENT)
                        import numpy as _np
                        import omni.usd

                        # SOMA body frames are NOT world-aligned in T-pose
                        # (per-side frame conjugations from the SMPL
                        # conversion: standing hips ~ 180deg about Y). The
                        # rest baseline must be the robot's true default-pose
                        # body rotations, captured from the sim BEFORE any
                        # clip pose was applied this frame.
                        rest = self._overlay_rest_rot
                        try:
                            self._overlay = SkinnedOverlay(
                                stage=omni.usd.get_context().get_stage(),
                                character_usd=args.overlay_character,
                                prim_root="/World/overlay0",
                                body_names=self.motion_libs[0].kinematic_info.body_names
                                if hasattr(self.motion_libs[0], "kinematic_info")
                                else self.simulator.robot_config.kinematic_info.body_names,
                                body_rest_rot_wxyz=rest,
                                joint_map=_map,
                                root_only=args.overlay_root_only,
                                drive_bodies=(
                                    [b for b in _map if b != "Hips"]
                                    if args.overlay_drive.strip() == "all"
                                    else [
                                        b.strip()
                                        for b in args.overlay_drive.split(",")
                                        if b.strip()
                                    ]
                                ),
                                rest_rel=_rel,
                                tpose_pos=(
                                    None
                                    if args.overlay_skeleton == "identity"
                                    else SAMURAI_TPOSE_POS
                                    if args.robot == "samurai"
                                    else SOMA23_TPOSE_POS),
                                limb_match=args.overlay_limb_match,
                                body_parents=_par,
                                fists=args.overlay_fists,
                                head_shift=args.overlay_head_shift,
                            )
                        except Exception:
                            import traceback
                            print("[overlay] INIT FAILED — overlay disabled, "
                                  "playback continues:", flush=True)
                            traceback.print_exc()
                            args.overlay_character = None
                            self._overlay = None
                    if self._overlay is not None and not hasattr(
                            self, "_ov_dbg_done"):
                        self._ov_dbg_done = True
                        try:
                            import omni.usd
                            from pxr import Usd, UsdGeom
                            _st = omni.usd.get_context().get_stage()
                            _ov = _st.GetPrimAtPath("/World/overlay0")
                            print(f"[ovdbg] /World/overlay0 valid={bool(_ov and _ov.IsValid())}", flush=True)
                            if _ov and _ov.IsValid():
                                _c = UsdGeom.BBoxCache(
                                    Usd.TimeCode.Default(),
                                    ["default", "render"])
                                _r = _c.ComputeWorldBound(_ov).ComputeAlignedRange()
                                _sz = _r.GetMax() - _r.GetMin()
                                _mn = _r.GetMin()
                                print(f"[ovdbg] overlay bbox size={tuple(round(v,2) for v in _sz)} min={tuple(round(v,2) for v in _mn)}", flush=True)
                                _ops = UsdGeom.Xformable(_ov).GetOrderedXformOps()
                                print(f"[ovdbg] overlay ops={[o.GetOpName() for o in _ops]}", flush=True)
                                for _pr in Usd.PrimRange(_ov):
                                    if _pr.GetTypeName() == "Mesh":
                                        _rm = _c.ComputeWorldBound(_pr).ComputeAlignedRange()
                                        _s2 = _rm.GetMax() - _rm.GetMin()
                                        print(f"[ovdbg] mesh {_pr.GetName()} size={tuple(round(v,2) for v in _s2)}", flush=True)
                        except Exception:
                            import traceback
                            traceback.print_exc()
                    if self._overlay is not None:
                        shift = rigid_body_pos[0].clone()
                        shift[:, 1] += args.overlay_offset
                        try:
                            self._overlay.sync(shift, rigid_body_rot[0])
                        except Exception:
                            import traceback
                            print("[overlay] SYNC FAILED — overlay disabled, "
                                  "playback continues:", flush=True)
                            traceback.print_exc()
                            args.overlay_character = None
                    self._ov_n = getattr(self, "_ov_n", 0) + 1
                    import os as _oskq
                    if (self._overlay is not None
                            and _oskq.environ.get("OVERLAY_SKELQ")
                            and self._ov_n in (30, 60, 120)):
                        # Ground truth: UsdSkel's own evaluated joint world
                        # transforms vs the robot's body positions.
                        try:
                            import numpy as _np3
                            import omni.usd as _ou
                            from pxr import Usd as _U, UsdSkel as _US
                            _st2 = _ou.get_context().get_stage()
                            _skp = next(
                                p for p in _U.PrimRange(
                                    _st2.GetPrimAtPath("/World/overlay0"))
                                if p.IsA(_US.Skeleton))
                            _cache = _US.Cache()
                            _q = _cache.GetSkelQuery(_US.Skeleton(_skp))
                            from pxr import UsdGeom as _UG2
                            _xc = _UG2.XformCache(_U.TimeCode.Default())
                            _xf = _q.ComputeJointWorldTransforms(_xc)
                            _jn = [j.split("/")[-1]
                                   for j in _q.GetJointOrder()]
                            _bn = list(
                                self.simulator.robot_config
                                .kinematic_info.body_names)
                            _rp = rigid_body_pos[0].cpu().numpy()
                            errs = []
                            for _ji, _n in enumerate(_jn):
                                if _n not in _bn:
                                    continue
                                _cw = _np3.array(_xf[_ji]).reshape(4, 4)[3, :3]
                                _e = _cw - _rp[_bn.index(_n)]
                                errs.append((float(_np3.linalg.norm(_e)), _n,
                                             _np3.round(_e * 100, 1)))
                            errs.sort(reverse=True)
                            _mean = _np3.mean([e[0] for e in errs])
                            print(f"[ov-skelq] n={self._ov_n} joints={len(errs)} "
                                  f"mean err {_mean*100:.1f} cm; worst:",
                                  flush=True)
                            for e in errs[:4]:
                                print(f"[ov-skelq]   {e[1]}: {e[0]*100:.1f} cm "
                                      f"delta {tuple(e[2])}", flush=True)
                            _anc = _skp.GetParent()
                            while _anc and not _anc.IsA(_US.Root):
                                _anc = _anc.GetParent()
                            print(f"[ov-skelq]   live SkelRoot: "
                                  f"{_anc.GetPath() if _anc else 'NONE'}",
                                  flush=True)
                            _aq2 = _q.GetAnimQuery()
                            if _aq2 and "Spine1" in _jn:
                                _si0 = _jn.index("Spine1")
                                _al = _aq2.ComputeJointLocalTransforms(
                                    _U.TimeCode.Default())
                                _sl = _q.ComputeJointLocalTransforms(
                                    _U.TimeCode.Default())
                                print(f"[ov-skelq]   animq local[Spine1] "
                                      f"rot={_US.DecomposeTransform(_al[_si0])[1]}",
                                      flush=True)
                                print(f"[ov-skelq]   skelq local[Spine1] "
                                      f"rot={_US.DecomposeTransform(_sl[_si0])[1]}",
                                      flush=True)
                            _anim2 = _US.Animation(
                                _skp.GetChild("OverlayAnim"))
                            _rots2 = _anim2.GetRotationsAttr().Get()
                            _restq2 = _US.Skeleton(_skp).GetRestTransformsAttr().Get()
                            if _rots2 is not None and "Spine1" in _jn:
                                _si = _jn.index("Spine1")
                                from pxr import Gf as _Gf3
                                _rq = _Gf3.Transform(
                                    _restq2[_si]).GetRotation().GetQuat()
                                print(f"[ov-skelq]   anim rot[Spine1]={_rots2[_si]} "
                                      f"rest rot={_rq}", flush=True)
                            _rr = rigid_body_rot[0].cpu().numpy()
                            for _hn in ("Hips", "Spine1", "Tail1"):
                                if _hn not in _jn or _hn not in _bn:
                                    continue
                                _ji = _jn.index(_hn)
                                _m4 = _np3.array(_xf[_ji]).reshape(4, 4)
                                _cw = _m4[3, :3]
                                _rp2 = _rp[_bn.index(_hn)]
                                _R = _m4[:3, :3].T
                                _R = _R / _np3.cbrt(abs(_np3.linalg.det(_R)))
                                _qx = _rr[_bn.index(_hn)]  # xyzw
                                _w, _x, _y, _z = _qx[3], _qx[0], _qx[1], _qx[2]
                                _Rr = _np3.array([
                                    [1-2*(_y*_y+_z*_z), 2*(_x*_y-_z*_w), 2*(_x*_z+_y*_w)],
                                    [2*(_x*_y+_z*_w), 1-2*(_x*_x+_z*_z), 2*(_y*_z-_x*_w)],
                                    [2*(_x*_z-_y*_w), 2*(_y*_z+_x*_w), 1-2*(_x*_x+_y*_y)]])
                                _E = _Rr.T @ _R
                                _yaw = _np3.degrees(_np3.arctan2(_E[1, 0], _E[0, 0]))
                                print(f"[ov-skelq]   {_hn}: pos err "
                                      f"{_np3.linalg.norm(_cw-_rp2)*100:.1f} cm, "
                                      f"rot err yaw {_yaw:.1f} deg", flush=True)
                        except Exception:
                            import traceback
                            traceback.print_exc()
                    if args.snapshot_dir and self._ov_n in (30, 60, 120):
                        try:
                            import os as _os
                            import numpy as _np2
                            from PIL import Image as _Img
                            self.simulator._sim.render()
                            fr = self.simulator.grab_rgb_frame()
                            if fr is not None:
                                _os.makedirs(args.snapshot_dir, exist_ok=True)
                                _Img.fromarray(fr).save(
                                    f"{args.snapshot_dir}/frame_{self._ov_n:04d}.png")
                                print(f"[snap] frame_{self._ov_n:04d}.png",
                                      flush=True)
                        except Exception:
                            import traceback
                            traceback.print_exc()
                    if self._ov_n in (1, 120, 600):
                        bn = (self.motion_libs[0].kinematic_info.body_names
                              if hasattr(self.motion_libs[0], "kinematic_info")
                              else self.simulator.robot_config.kinematic_info.body_names)
                        for probe in ("Hips", "LeftArm", "RightArm", "LeftLeg", "Head"):
                            if probe in bn:
                                q = rigid_body_rot[0][bn.index(probe)]
                                print(f"[soma-rest-probe] n={self._ov_n} {probe}: "
                                      f"[{q[0]:+.3f} {q[1]:+.3f} {q[2]:+.3f} {q[3]:+.3f}]",
                                      flush=True)

                # Advance frames on the WALL CLOCK: the renderer caps at
                # ~20 fps, so fixed per-render increments flatten every clip
                # to render speed (2x-dt clips looked identical). Advancing
                # by elapsed_time/motion_dt keeps playback real-time — the
                # renderer drops frames instead of stretching time.
                try:
                    _mdt = float(
                        self.motion_libs[0].motion_dt[self.current_motion_idx]
                    )
                except Exception:
                    _mdt = 1.0 / FPS
                _now = time.perf_counter()
                if (getattr(self, "_clip_t0", None) is None
                        or getattr(self, "_clip_frame0_idx", None) != self.current_motion_idx):
                    self._clip_t0 = _now
                    self._clip_frame0_idx = self.current_motion_idx
                    # Announce at the moment the clip STARTS RENDERING -- an
                    # announce at library-load time scrolls away under the
                    # simulator's boot log before the window even opens, and
                    # the switch handler never covers the first clip.
                    if getattr(self, "_announced_idx", None) != self.current_motion_idx:
                        self._announced_idx = self.current_motion_idx
                        print(
                            f"NOW PLAYING [{self.current_motion_idx}/{self.total_motions - 1}]: "
                            f"{self.motion_libs[0].motion_files[self.current_motion_idx]}",
                            flush=True,
                        )
                self.current_frame = int(
                    (_now - self._clip_t0) * self.playback_speed / max(_mdt, 1e-6)
                )

                # Motion finished: replay it loops_per_motion times, then
                # AUTO-ADVANCE to the next motion in the library. (The old
                # R-key path relied on simulator.user_requested_reset, which
                # no longer exists in the simulator API — without this, the
                # visualizer looped motion 0 forever.)
                if self.current_frame >= self.current_motion_length:
                    self.current_frame = 0
                    self._clip_t0 = None  # restart the wall-clock for the next loop/clip
                    self._loops_done = getattr(self, "_loops_done", 0) + 1
                    if self._loops_done >= max(1, int(args.loops_per_motion)):
                        self._loops_done = 0
                        self._switch_to_next_motion()

            if marker_states is None or step_count % frames_per_step == 0:
                marker_states = self._get_updated_marker_positions()

            # PURE KINEMATIC playback: update markers and render WITHOUT
            # stepping physics. The old simulator.step(zero_actions) ran real
            # physics substeps between pose teleports — gravity + zero-target
            # PD dragged the body off the mocap every frame, making playback
            # look like a (bad) tracker following the motion, with genuine
            # foot contacts. Skipping the step shows the recorded motion
            # exactly as stored.
            if marker_states:
                self.simulator._update_markers(marker_states)
            self.simulator.render()  # camera follow + recording bookkeeping
            inner_sim = getattr(self.simulator, "_sim", None)
            if inner_sim is not None and not self.simulator.headless:
                inner_sim.render()  # draw the frame (isaaclab)

            step_count += 1

            # Throttle to real-time (adjusted by playback speed), honoring the
            # CURRENT MOTION's dt — time-scaled clips (e.g. 2x getups, whose
            # motion_dt was halved) now actually play faster instead of being
            # flattened to the global 30 fps frame rate.
            try:
                motion_dt = float(
                    self.motion_libs[0].motion_dt[self.current_motion_idx]
                )
            except Exception:
                motion_dt = target_dt
            elapsed = time.perf_counter() - frame_start
            sleep_time = motion_dt / max(self.playback_speed, 0.01) - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)


def main():
    # Use the global args that were parsed early
    global args, AppLauncher

    device = torch.device("cuda:0") if not args.cpu_only else torch.device("cpu")

    # Extra simulator parameters for IsaacLab
    extra_simulator_params = {}
    if args.simulator == "isaaclab":
        app_launcher_flags = {
            "headless": args.headless,
            "device": str(device),
            **({"enable_cameras": True} if args.snapshot_dir else {}),
            # # Performance settings for faster-than-realtime rendering
            # "rendering_mode": "performance",  # Options: "performance", "balanced", "quality"
        }
        # Isaac Lab 3: the Kit viewport is opt-in. Without this the sim
        # runs but no window opens (NVlabs/ProtoMotions#250 / a6df301).
        # Lab 2 has no visualizer CLI; skip there so Sim 5 still works.
        if not args.headless and hasattr(
            AppLauncher, "sync_visualizer_cli_settings_to_carb"
        ):
            app_launcher_flags["visualizer"] = ["kit"]
        app_launcher = AppLauncher(app_launcher_flags)
        simulation_app = app_launcher.app
        extra_simulator_params["simulation_app"] = simulation_app

    visualizer = MotionVisualizerSmoothness(
        motion_files=args.motion_files,
        robot_name=args.robot,
        simulator_type=args.simulator,
        headless=args.headless,
        cpu_only=args.cpu_only,
        extra_simulator_params=extra_simulator_params,
        playback_speed=args.playback_speed,
        metric=args.metric,
        use_data_vel=args.use_data_vel,
        window_sec=args.window_sec,
    )

    try:
        visualizer.run()
    except KeyboardInterrupt:
        print("\nShutting down...")
    except SystemExit as exit_request:
        # A viewer may request a successful exit instead of ending its loop.
        code = exit_request.code
        if code is not None and (not isinstance(code, int) or code != 0):
            raise

    # Failure must reach the reporter before a backend close can terminate.
    visualizer.simulator.close()


if __name__ == "__main__":
    run_reporting_failures(main)
