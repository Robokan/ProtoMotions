# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0

"""Which robots' colliders can take spawn-time settings, and where the go2's
foot contacts are sensed."""

import argparse

import pytest

from protomotions.simulator.isaaclab.utils.usd_body_paths import (
    has_editable_colliders,
)


@pytest.fixture
def robot_usd(tmp_path):
    pytest.importorskip("pxr")
    from pxr import Sdf, Usd, UsdGeom, UsdPhysics

    def build(instanced: bool) -> str:
        path = str(tmp_path / f"robot_{instanced}.usda")
        stage = Usd.Stage.CreateNew(path)
        shape = UsdGeom.Cube.Define(stage, "/shapes/leg/box").GetPrim()
        UsdPhysics.CollisionAPI.Apply(shape)
        stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/robot").GetPrim())
        leg = stage.DefinePrim("/robot/leg/collisions")
        leg.GetReferences().AddInternalReference("/shapes/leg")
        leg.SetInstanceable(instanced)
        # The shape library is a class-like source, not part of the robot.
        stage.GetPrimAtPath("/shapes").SetSpecifier(Sdf.SpecifierClass)
        stage.Save()
        return path

    return build


def test_instanced_colliders_are_not_editable(robot_usd):
    assert not has_editable_colliders(robot_usd(True))


def test_plain_colliders_are_editable(robot_usd):
    assert has_editable_colliders(robot_usd(False))


@pytest.mark.parametrize(
    "robot_name, suffix", [("go2", "_calf"), ("anymal_d", "_FOOT")]
)
def test_quadruped_senses_the_body_that_carries_the_foot(robot_name, suffix):
    from examples.experiments.mimic import quadruped_mlp
    from protomotions.robot_configs.factory import robot_config

    robot = robot_config(robot_name)
    args = argparse.Namespace(robot_name=robot_name)
    names = robot.common_naming_to_robot_body_names
    feet = names["all_left_foot_bodies"] + names["all_right_foot_bodies"]

    quadruped_mlp.configure_robot_and_simulator(robot, None, args)
    reward = quadruped_mlp.env_config(robot, args).reward_components[
        "contact_match_rew"
    ]

    assert all(name.endswith(suffix) for name in robot.contact_bodies)
    assert set(reward.static_params["body_names"]) == set(robot.contact_bodies)
    # Same leg, same order: labels are read on the feet.
    for foot, sensed in zip(feet, reward.static_params["body_names"]):
        assert foot.split("_")[0] == sensed.split("_")[0]
    assert list(reward.static_params["contact_body_ids"].names) == feet
