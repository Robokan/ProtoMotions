# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
"""BattleEnv / BattleControl / VirtualOpponentControl on the phased BaseEnv.

Built over the kinematic test double (no physics): the wiring is what is
under test -- the battle phases (arena spawn, contact sensing before the
controls advance, partner-mirrored resets), the ``battle.*`` publication the
reward and observation kernels bind, and the snapshot round trip.
"""

import torch

from protomotions.envs.base_env.config import EnvConfig
from protomotions.envs.base_env.env import BaseEnv
from protomotions.envs.battle.context import BATTLE_FIELDS
from protomotions.envs.battle.control import BattleControlConfig
from protomotions.envs.battle.env import (
    BattleEnv,
    BattleResetPose,
    BattleSpawnPlacer,
)
from protomotions.envs.battle.factories import (
    battle_facing_reward_factory,
    battle_task_obs_factory,
    default_battle_reward_components,
)
from protomotions.envs.battle.virtual_opponent import VirtualOpponentControlConfig
from protomotions.tests.support.sensor_simulator import (
    EmptySensorTestMotions,
    EmptySensorTestScenes,
    FlatSensorTestTerrain,
    SensorTestSimulator,
)

NUM_ENVS = 4  # two matches


def _battle_config(**overrides) -> BattleControlConfig:
    # The test chain robot: pelvis, torso, forearm, hand.
    kwargs = dict(
        strike_body_names=["hand", "forearm"],
        strike_body_group_names={"hands": ["hand"], "legs": ["forearm"]},
        strike_group_multipliers={"hands": 1.0, "legs": 2.0},
        damage_body_names=["torso", "pelvis"],
        damage_multipliers=[2.0, 1.0],
        key_body_names=["hand", "torso"],
        head_body_name="torso",
        facing_target_body_name="torso",
        kick_bonus_left_foot_body="hand",
        kick_bonus_right_foot_body="forearm",
        stun_region_weights=[1.0, 0.5],
    )
    kwargs.update(overrides)
    return BattleControlConfig(**kwargs)


def _make_battle_env(seen_forces=None, **battle_overrides):
    sim = SensorTestSimulator(NUM_ENVS)
    sim.robot_config.default_root_height = 1.0
    # Real simulators' default pose stands at the origin; the double spreads
    # its rows out, which would shift every spawn by that row's offset.
    sim.default.root_pos[:, :2] = 0.0
    gen = torch.Generator().manual_seed(1)

    def net_forces():
        forces = torch.zeros(NUM_ENVS, 4, 3)
        forces[:, 3] = torch.randn(NUM_ENVS, 3, generator=gen) * 200.0
        if seen_forces is not None:
            seen_forces.append(forces)
        return forces

    sim.get_net_body_contact_forces = net_forces
    config = EnvConfig(max_episode_length=40)
    battle = _battle_config(**battle_overrides)
    config.control_components = {"battle": battle}
    config.observation_components = {"task_obs": battle_task_obs_factory()}
    config.reward_components = default_battle_reward_components(1.0)
    env = BattleEnv(
        config,
        sim.robot_config,
        torch.device("cpu"),
        FlatSensorTestTerrain(),
        sim,
        EmptySensorTestScenes(),
        EmptySensorTestMotions(),
    )
    return env, sim, battle


def test_battle_env_wires_its_phases():
    env, _, battle = _make_battle_env()
    try:
        # The arena grid starts past the terrain border.
        assert battle.arena_origin == env.terrain.config.border_size
        assert isinstance(env._spawn, BattleSpawnPlacer)
        assert isinstance(env._pose, BattleResetPose)
        names = [getattr(o, "name", None) for o in env._advance_owners]
        assert names.index("battle_sensing") == names.index("controls") - 1
        assert env.num_matches == NUM_ENVS // 2
        assert torch.equal(env.partner, torch.tensor([2, 3, 0, 1]))
    finally:
        env.close()


def test_battle_env_publishes_every_battle_field_and_spawns_in_its_arena():
    env, sim, battle = _make_battle_env()
    try:
        obs, _ = env.reset()
        assert obs["task_obs"].shape[0] == NUM_ENVS
        published = {k for k in env.context if k.startswith("battle.")}
        assert published == {f"battle.{name}" for name in BATTLE_FIELDS}
        control = env.battle_control
        root_xy = sim.get_root_state().root_pos[:, :2]
        offset = (root_xy - control.arena_centers).abs()
        assert bool((offset <= battle.arena_size / 2.0).all())
        # Partners share an arena.
        assert torch.equal(control.arena_centers, control.arena_centers[env.partner])
    finally:
        env.close()


def test_battle_env_feeds_contacts_and_mirrors_resets_across_partners():
    seen = []
    env, _, _ = _make_battle_env(seen_forces=seen, fall_init_prob=0.5)
    try:
        env.reset()
        partner = env.battle_control.partner
        resets = 0
        for _ in range(90):
            obs, rew, reset, terminate, extras = env.step(torch.randn(NUM_ENVS, 2))
            assert torch.equal(reset, reset[partner])
            assert torch.equal(terminate, terminate[partner])
            assert "battle/match_ended" in extras and "battle/win" in extras
            assert torch.isfinite(rew).all()
            if reset.any():
                resets += int(reset.sum())
                env.reset(reset.nonzero().flatten())
        assert len(seen) == 90  # sensed once per step, before the controls
        assert resets > 0
    finally:
        env.close()


def test_battle_env_snapshot_round_trip_restores_the_fight_state():
    env, _, _ = _make_battle_env()
    try:
        env.reset()
        for _ in range(5):
            env.step(torch.randn(NUM_ENVS, 2))
        snapshot = env.save_state()
        before = {k: v.clone() for k, v in env.context.items() if k.startswith("battle.")
                  and torch.is_tensor(v)}
        for _ in range(5):
            env.step(torch.randn(NUM_ENVS, 2))
        env.restore_state(snapshot)
        after = env._publish()
        for key, value in before.items():
            assert torch.equal(after[key], value), key
    finally:
        env.close()


def test_virtual_opponent_drives_the_battle_kernels_on_a_plain_env():
    sim = SensorTestSimulator(3)
    config = EnvConfig(max_episode_length=50)
    config.control_components = {
        "battle": VirtualOpponentControlConfig(
            head_body_name="torso", key_body_template=[[0, 0, 1.6], [0.2, 0, 1.0]]
        )
    }
    config.observation_components = {"task_obs": battle_task_obs_factory()}
    config.reward_components = {"facing": battle_facing_reward_factory(1.0)}
    env = BaseEnv(
        config,
        sim.robot_config,
        torch.device("cpu"),
        FlatSensorTestTerrain(),
        sim,
        EmptySensorTestScenes(),
        EmptySensorTestMotions(),
    )
    try:
        obs, _ = env.reset()
        assert obs["task_obs"].shape[0] == 3
        published = {k for k in env.context if k.startswith("battle.")}
        assert published == {f"battle.{name}" for name in BATTLE_FIELDS}
        first = env.context["battle.opp_root_pos"].clone()
        for _ in range(100):
            obs, rew, reset, _, _ = env.step(torch.randn(3, 2) * 0.3)
            if reset.any():
                env.reset(reset.nonzero().flatten())
        # The placeholder re-jitters within 30-90 steps.
        assert not torch.equal(env.context["battle.opp_root_pos"], first)
    finally:
        env.close()
