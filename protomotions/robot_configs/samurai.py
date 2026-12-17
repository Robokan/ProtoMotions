# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
class SamuraiRobotConfig(RobotConfig):
    """
    Red Samurai robot: auto-generated from the rigged character via
    data/scripts/rig2mjcf.py (see SAMURAI_ROBOT_PLAN.md). Same 23-body /
    66-DOF topology and naming as soma23, with the character's proportions,
    skin-fit collision capsules and 75 kg mass. Derived from SOMASkeleton30 by dropping 7 leaf end-effector
    bodies that have no actuators:
        Jaw, LeftEye, RightEye,
        LeftHandThumbEnd, LeftHandMiddleEnd,
        RightHandThumbEnd, RightHandMiddleEnd

    Remaining 23 bodies (22 joints × 3-DOF hinge = 66 DOFs):
        Hips (root), Spine1, Spine2, Chest,
        Neck1, Neck2, Head,
        RightShoulder, RightArm, RightForeArm, RightHand,
        LeftShoulder, LeftArm, LeftForeArm, LeftHand,
        RightLeg, RightShin, RightFoot, RightToeBase,
        LeftLeg, LeftShin, LeftFoot, LeftToeBase

    See mjcf/soma23_humanoid.xml for definition.
    """

    # Anatomical forward is root-local -Y (the rig faces -Y at identity root,
    # like soma23); measured with scripts/identify_robot_facing_axis.py, hand
    # and foot pairs both at exactly -90 deg.
    semantic_forward_axis_xy: Tuple[float, float] = (0.0, -1.0)

    common_naming_to_robot_body_names: Dict[str, List[str]] = field(
        default_factory=lambda: {
            "all_left_foot_bodies": ["LeftFoot", "LeftToeBase"],
            "all_right_foot_bodies": ["RightFoot", "RightToeBase"],
            "all_left_hand_bodies": ["LeftHand"],
            "all_right_hand_bodies": ["RightHand"],
            "head_body_name": ["Head"],
            "torso_body_name": ["Chest"],
        }
    )

    trackable_bodies_subset: List[str] = field(
        default_factory=lambda: [
            "Hips",
            "Head",
            "LeftFoot",
            "RightFoot",
            "LeftHand",
            "RightHand",
        ]
    )

    default_root_height: float = 0.94

    asset: RobotAssetConfig = field(
        default_factory=lambda: RobotAssetConfig(
            asset_file_name="mjcf/samurai.xml",
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            angular_damping=0.0,
            linear_damping=0.0,
        )
    )

    control: ControlConfig = field(
        default_factory=lambda: ControlConfig(
            control_type=ControlType.BUILT_IN_PD,
            override_control_info={
                "(Spine|Chest|Neck|Head).*": ControlInfo(
                    effort_limit=300, velocity_limit=100
                ),
                ".*(Shoulder|Arm|Hand)_.*": ControlInfo(
                    effort_limit=150, velocity_limit=100
                ),
                ".*(Leg|Shin|Foot|ToeBase)_.*": ControlInfo(
                    effort_limit=300, velocity_limit=100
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
