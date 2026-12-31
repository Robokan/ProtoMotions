# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What Isaac Sim 6.2's MJCF importer changed, and how the port absorbs it."""

import pytest

from protomotions.components.pose_lib import ControlInfo
from protomotions.robot_configs.base import ControlType
from protomotions.simulator.isaaclab.utils.actuator_groups import (
    resolve_actuator_specs_for_control_type,
)
from protomotions.simulator.isaaclab.utils.mjcf_to_usd import (
    physx_variants,
    restore_physx_joint_drives,
    restore_physx_joint_dynamics,
)

pytest.importorskip("pxr")


def _info(**kwargs):
    return ControlInfo(
        stiffness=10.0, damping=1.0, effort_limit=5.0, velocity_limit=3.0, **kwargs
    )


def test_unset_armature_is_left_to_the_asset():
    (spec,) = resolve_actuator_specs_for_control_type(
        {"a": _info(), "b": _info()}, ControlType.BUILT_IN_PD
    )
    assert "armature" not in spec.params
    # A robot that sets it on some joints only keeps the others on the asset.
    specs = resolve_actuator_specs_for_control_type(
        {"a": _info(armature=0.02), "b": _info()}, ControlType.BUILT_IN_PD
    )
    assert [s.params.get("armature") for s in specs] == [0.02, None]


def _converted(path, *, variants=True, physx_armature=None):
    """A USD laid out like a converted MJCF: neutral joint values at the root."""
    from pxr import Sdf, Usd, UsdPhysics

    stage = Usd.Stage.CreateNew(str(path))
    root = stage.DefinePrim("/robot", "Xform")
    stage.SetDefaultPrim(root)
    joint = UsdPhysics.RevoluteJoint.Define(stage, "/robot/j").GetPrim()
    joint.CreateAttribute("newton:armature", Sdf.ValueTypeNames.Float).Set(0.2)
    joint.CreateAttribute("newton:friction", Sdf.ValueTypeNames.Float).Set(0.05)
    if physx_armature is not None:
        joint.CreateAttribute("physxJoint:armature", Sdf.ValueTypeNames.Float).Set(
            physx_armature
        )
    if variants:
        physics = root.GetVariantSets().AddVariantSet("Physics")
        for name in ("physics", "physx"):
            physics.AddVariant(name)
        physics.SetVariantSelection("physics")
    stage.GetRootLayer().Save()
    return str(path)


def _joint_values(path):
    from pxr import Usd

    stage = Usd.Stage.Open(path)
    joint = stage.GetPrimAtPath("/robot/j")
    selected = (
        stage.GetDefaultPrim().GetVariantSets().GetVariantSelection("Physics")
    )
    return (
        joint.GetAttribute("physxJoint:armature").Get(),
        joint.GetAttribute("physxJoint:jointFriction").Get(),
        selected,
    )


def test_physx_joints_get_the_neutral_armature_and_friction(tmp_path):
    path = _converted(tmp_path / "robot.usda")
    assert restore_physx_joint_dynamics(path) == 1
    armature, friction, selected = _joint_values(path)
    assert (armature, friction) == (pytest.approx(0.2), pytest.approx(0.05))
    assert selected == "physics"  # the file's own default is untouched
    assert restore_physx_joint_dynamics(path) == 0  # idempotent


def test_an_authored_physx_armature_wins(tmp_path):
    path = _converted(tmp_path / "robot.usda", physx_armature=0.7)
    restore_physx_joint_dynamics(path)
    assert _joint_values(path)[0] == pytest.approx(0.7)


def test_physx_variant_is_selected_only_where_it_exists(tmp_path):
    assert physx_variants(_converted(tmp_path / "a.usda")) == {"Physics": "physx"}
    assert physx_variants(_converted(tmp_path / "b.usda", variants=False)) is None


def test_joints_without_a_drive_get_one(tmp_path):
    from pxr import Usd, UsdPhysics

    path = _converted(tmp_path / "robot.usda")
    stage = Usd.Stage.Open(path)
    d6 = UsdPhysics.Joint.Define(stage, "/robot/d6").GetPrim()
    for axis, low, high in (("transX", 1, -1), ("rotX", -30, 30), ("rotY", -5, 5)):
        limit = UsdPhysics.LimitAPI.Apply(d6, axis)
        limit.CreateLowAttr().Set(low)
        limit.CreateHighAttr().Set(high)
    UsdPhysics.DriveAPI.Apply(d6, "rotY").CreateStiffnessAttr().Set(7.0)
    UsdPhysics.FixedJoint.Define(stage, "/robot/fixed")
    stage.GetRootLayer().Save()

    assert restore_physx_joint_drives(path) == 2  # the hinge and the D6's rotX

    stage = Usd.Stage.Open(path)

    def drive(joint, axis):
        prim = stage.GetPrimAtPath(f"/robot/{joint}")
        return UsdPhysics.DriveAPI(prim, axis) if prim.HasAPI(
            UsdPhysics.DriveAPI, axis
        ) else None

    assert drive("j", "angular").GetTypeAttr().Get() == "force"
    assert drive("d6", "rotX") is not None
    assert drive("d6", "transX") is None  # locked axis
    assert drive("d6", "rotY").GetStiffnessAttr().Get() == 7.0  # untouched
    assert not any("Drive" in s for s in stage.GetPrimAtPath(
        "/robot/fixed").GetAppliedSchemas())
    assert restore_physx_joint_drives(path) == 0  # idempotent
