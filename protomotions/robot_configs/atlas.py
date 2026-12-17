# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0

from protomotions.robot_configs.base import (
    RobotConfig,
    RobotAssetConfig,
    ControlConfig,
    ControlType,
    SimulatorParams,
)
from protomotions.simulator.isaacgym.config import IsaacGymSimParams
from protomotions.simulator.isaaclab.config import (
    IsaacLabPhysXParams,
    IsaacLabSimParams,
)
from protomotions.simulator.mujoco.config import MujocoSimParams
from protomotions.components.pose_lib import ControlInfo
from typing import List, Dict, Tuple
from dataclasses import dataclass, field


@dataclass
class AtlasRobotConfig(RobotConfig):
    """Boston Dynamics Atlas (2025 rig) tuned as a 150 lb research humanoid.

    Source model: the GMR retargeting rig (GMR/assets/atlas_mujoco/atlas.xml)
    made physics-ready by data/scripts/retune_atlas_mjcf.py — 68.04 kg total,
    EngineAI-class strength-to-weight (280 Nm hips/knees), passive ankle ball joints
    replaced by 2-DOF chained pitch+roll ankles (Ankle_L/R link bodies). 30 DOFs.

    Effort limits live in the MJCF (actuatorfrcrange per joint); the control
    override here supplies PD gains scaled per joint group.
    """

    # Anatomical forward is root-local -Y (the rig faces -Y at identity root,
    # like soma23); measured with scripts/identify_robot_facing_axis.py, hand
    # and foot pairs both at exactly -90 deg.
    semantic_forward_axis_xy: Tuple[float, float] = (0.0, -1.0)

    common_naming_to_robot_body_names: Dict[str, List[str]] = field(
        default_factory=lambda: {
            "all_left_foot_bodies": ["Foot_L"],
            "all_right_foot_bodies": ["Foot_R"],
            "all_left_hand_bodies": ["Hand1_L"],
            "all_right_hand_bodies": ["Hand1_R"],
            "head_body_name": ["Head"],
            "torso_body_name": ["Chest"],
        }
    )

    trackable_bodies_subset: List[str] = field(
        default_factory=lambda: [
            "Hip",
            "Head",
            "Foot_L",
            "Foot_R",
            "Hand1_L",
            "Hand1_R",
        ]
    )

    # Real electric Atlas: 1.52 m tall, 89 kg (asset rescaled 2026-08-01,
    # x0.9048 from the 1.68 m rig; see retune_atlas_mjcf.py --scale).
    default_root_height: float = 0.95

    asset: RobotAssetConfig = field(
        default_factory=lambda: RobotAssetConfig(
            asset_file_name="mjcf/atlas.xml",
            override_visual_material=False,  # USD carries the rig's textures
            # Isaac Lab 3 USD from mjcf/atlas.xml via MjcfConverter.
            # Articulation root is /Geometry/Hip; 33 rigid bodies match MJCF.
            lab3_usd_asset_file_name="usd/atlas/lab3/atlas/atlas.usda",
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            angular_damping=0.0,
            linear_damping=0.0,
            # Disabled 2026-09-03 (Eric). Retargeted reference frames put
            # limbs fractionally inside one another, and with self-collision
            # on, PhysX fires a large separation impulse on the FIRST physics
            # step of any reset landing near such a frame -- violent, and
            # universal across resets rather than a training-progress issue.
            # Same fix already proven on go2 (2026-08-24) and dog_v2.
            self_collisions=False,
        )
    )

    # PD gains per motor class (efforts come from the MJCF actuatorfrcrange).
    # Stiffness ~ effort-scaled, following the h1_2/g1 big-humanoid pattern.
    control: ControlConfig = field(
        default_factory=lambda: ControlConfig(
            control_type=ControlType.BUILT_IN_PD,
            override_control_info={
                # hips + knees (280 Nm class)
                r"Leg_[1358]_[LR]_Joint": ControlInfo(
                    stiffness=400, damping=15, effort_limit=280,
                    velocity_limit=26,
                ),
                # ankles (140 Nm pitch, 60 Nm roll/swivel). Pitch raised
                # 90 -> 140 on 2026-08-13: elite plantarflexion is ~1.6-2
                # Nm/kg, i.e. ~120-150 Nm at this 89 kg / 1.52 m build, and
                # the ankle launches every jump kick in the Reallusion set.
                # 90 was well under the mocap performer.
                r"Foot_[LR]_Pitch": ControlInfo(
                    stiffness=120, damping=6, effort_limit=140,
                    velocity_limit=35,
                ),
                r"Foot_[LR]_Roll": ControlInfo(
                    stiffness=80, damping=4, effort_limit=60,
                    velocity_limit=35,
                ),
                # waist (300 Nm class). Raised 140 -> 300 on 2026-08-13:
                # corpus inverse dynamics put SUSTAINED demand at 145.9 Nm
                # through the kip-up/jump-kick snap -- the only joint group
                # over its limit -- and human athletic trunk extension is
                # 250-400 Nm. 140 could not deliver the moves this corpus
                # asks for; the policy visibly sagged out of them. 300 not
                # 250: the criterion is the PERFORMER (explosive martial
                # artist, trunk 300-400 Nm), lever-corrected to atlas's
                # 1.52 m: ~255-340. 250 was the bottom of that band (Eric
                # caught it); 300 is mid-range, ~2x the 145.9 Nm sustained
                # demand the kip-up actually measures through this body.
                r"(Twist|Backbone)_Joint": ControlInfo(
                    stiffness=250, damping=10, effort_limit=300,
                    velocity_limit=26,
                ),
                # shoulders + elbows (90 Nm class)
                r"Arm_[136]_[LR]_Joint": ControlInfo(
                    stiffness=120, damping=6, effort_limit=90,
                    velocity_limit=35,
                ),
                # upper-arm yaw (60 Nm class)
                r"Arm_4_[LR]_Joint": ControlInfo(
                    stiffness=80, damping=4, effort_limit=60,
                    velocity_limit=35,
                ),
                # wrists (30 Nm class)
                r"Arm_[789]_[LR]_Joint": ControlInfo(
                    stiffness=40, damping=2, effort_limit=30,
                    velocity_limit=35,
                ),
                # neck/head (25 Nm class)
                r"(Neck_2|Head)_Joint": ControlInfo(
                    stiffness=30, damping=1.5, effort_limit=25,
                    velocity_limit=35,
                ),
            },
        )
    )

    # 30 Hz policy, the same physics as soma23. These used to be isaacgym
    # fps=60/decimation=2 and isaaclab/newton fps=120/decimation=4 blocks;
    # decimation is now derived as fps // control_hz. Each passed block
    # replaces (not merges with) the humanoid template for its backend, so
    # fields it omits are class defaults, exactly as before; newton falls back
    # to the humanoid default (120 fps, class-default solver), its old value.
    # MuJoCo used to run its own class default (1000 fps / 20 = 50 Hz, a
    # different control rate from every other backend); it now runs the
    # robot's 30 Hz at 960 fps with implicitfast, as upstream's 30 Hz
    # humanoids do.
    control_hz: int = 30
    simulation_params: SimulatorParams = field(
        default_factory=lambda: SimulatorParams.humanoid(
            30,
            isaacgym=IsaacGymSimParams(fps=60),
            isaaclab=IsaacLabSimParams(
                fps=120,
                physx=IsaacLabPhysXParams(
                    num_position_iterations=4,
                    num_velocity_iterations=4,
                    max_depenetration_velocity=1,
                ),
            ),
            mujoco=MujocoSimParams(fps=960, integrator="implicitfast"),
        )
    )
