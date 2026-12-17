# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0

"""MdpComponent bindings for the battle task.

These bind the pure battle kernels (whose inputs default to
``EnvContext.battle`` / ``EnvContext.current`` paths) with
``MdpComponent.from_kernel`` so experiment configs can register them in
``observation_components`` / ``reward_components`` exactly like the stock
steering/target tasks. Reward weights are ``RewardMeta`` metadata, never
kernel parameters.
"""

from typing import Dict

from protomotions.envs.mdp_component import MdpComponent
from protomotions.envs.rewards.meta import RewardMeta
from protomotions.envs.battle.obs import compute_battle_task_obs
from protomotions.envs.battle.rewards import (
    compute_arena_boundary_penalty,
    compute_facing_passthrough,
    compute_hit_reward,
    compute_hit_taken_penalty,
    compute_idle_penalty,
    compute_range_reward,
    compute_strike_diversity_bonus,
    compute_kick_attempt_bonus,
    compute_win_reward,
)


def _reward(kernel, weight: float, **overrides) -> MdpComponent:
    return MdpComponent.from_kernel(kernel, meta=RewardMeta(weight=weight), **overrides)


def battle_task_obs_factory(
    pos_clamp: float = 14.0, vel_clamp: float = 50.0
) -> MdpComponent:
    """Opponent + fight-state observation (PEFT ``task_obs``)."""
    return MdpComponent.from_kernel(
        compute_battle_task_obs, pos_clamp=pos_clamp, vel_clamp=vel_clamp
    )


def battle_win_reward_factory(weight: float = 100.0) -> MdpComponent:
    """Sparse zero-sum outcome reward (the core signal)."""
    return _reward(compute_win_reward, weight)


def battle_hit_reward_factory(weight: float = 30.0) -> MdpComponent:
    """Hit energy landed (dense bootstrap term; anneal as league matures)."""
    return _reward(compute_hit_reward, weight)


def battle_hit_taken_penalty_factory(weight: float = -20.0) -> MdpComponent:
    """Hit energy absorbed (weight is negative)."""
    return _reward(compute_hit_taken_penalty, weight)


def battle_strike_diversity_factory(weight: float = 90.0) -> MdpComponent:
    """Kickboxing diversity: pays for damage from the under-used limb group."""
    return _reward(compute_strike_diversity_bonus, weight)


def battle_kick_attempt_factory(weight: float = 15.0) -> MdpComponent:
    """Capped per-foot kick-attempt bonus (see compute_kick_attempt_bonus)."""
    return _reward(compute_kick_attempt_bonus, weight)


def battle_facing_reward_factory(weight: float = 2.0) -> MdpComponent:
    """Absolute gaze reward (IsaacLabASE reward_face_w=2.0): pays for looking
    at the opponent, using the pre-computed control-side facing (gaze axis
    already corrected to SOMA's body-frame -y).

    Not farmable in practice: the approach reward (weight 4.0, velocity toward
    the opponent) dominates and the idle penalty punishes standing, so
    circling-while-staring loses to closing-and-hitting. The potential-based
    variant (compute_facing_delta_reward) removed engagement pressure entirely
    and produced fighters that never oriented — reverted.
    """
    return _reward(compute_facing_passthrough, weight)


def battle_range_reward_factory(
    weight: float = 4.0,
    desired_range: float = 1.0,
    back_away_distance: float = 3.0,
    min_closing_speed: float = 0.5,
) -> MdpComponent:
    """Satisficing approach reward: full credit for closing at or above
    ``min_closing_speed`` (m/s), no extra for charging faster — approach pace
    is a tactic for the league to discover, not a prescribed optimum."""
    return _reward(
        compute_range_reward,
        weight,
        desired_range=desired_range,
        back_away_distance=back_away_distance,
        min_closing_speed=min_closing_speed,
    )


def battle_idle_penalty_factory(weight: float = 1.0) -> MdpComponent:
    return _reward(compute_idle_penalty, weight)


def battle_boundary_penalty_factory(
    weight: float = 2.0, margin: float = 1.0
) -> MdpComponent:
    return _reward(compute_arena_boundary_penalty, weight, margin=margin)


def default_battle_reward_components(
    dense_scale: float = 1.0,
) -> Dict[str, MdpComponent]:
    """The simple kickboxing reward: look at each other and make hits.

    Core: sparse win/lose + gaze facing + hit exchange + limb diversity
    (punches AND kicks — the diversity stream pays for damage from the
    under-used limb group). Negative shaping only steers away from things
    we don't want: stalling and edge-hugging. Ring-outs are handled by
    rule (points decision), not reward. ``dense_scale`` anneals every
    dense term toward 0 as the league matures; the win term stays. A term
    annealed to exactly 0 is left out of the table (``RewardMeta`` refuses a
    zero weight: a zero-weighted term is a deleted term).
    """
    factories = {
        "battle_win": (battle_win_reward_factory, 500.0),  # 100 lost to dense income (~1300/ep) -> fighters never finished
        # Approach (velocity toward opponent, gated by range) is the
        # engagement gradient — weight 4.0 per IsaacLabASE, double facing so
        # closing dominates circling. Its absence in the weekend run left
        # fighters with no reason to move together (facing stuck at 0.5).
        "battle_approach": (battle_range_reward_factory, 4.0 * dense_scale),
        "battle_facing": (battle_facing_reward_factory, 2.0 * dense_scale),
        "battle_hit": (battle_hit_reward_factory, 30.0 * dense_scale),
        "battle_hit_taken": (battle_hit_taken_penalty_factory, -20.0 * dense_scale),
        # Diversity bonus back to 30: bumping it to 90 (v3, epochs 860-1479)
        # gave only a transient ~30-epoch improvement that decayed back past
        # the ~34:1 baseline — cranking the bonus can't beat the structural
        # incentive to punch. The real fix is per-limb raw-energy weighting
        # (BattleControlConfig.strike_group_multipliers, legs 2.0 vs hands 1.0),
        # which makes kicks genuinely out-score punches at the source.
        "battle_strike_diversity": (battle_strike_diversity_factory, 30.0 * dense_scale),
        # Kick-attempt shaping (max 3 per foot per episode, hysteresis in
        # the control component): pays for TRYING kicks so the early punch
        # meta can't prune them before they ever land.
        "battle_kick_attempt": (battle_kick_attempt_factory, 15.0 * dense_scale),
        "battle_idle": (battle_idle_penalty_factory, 1.0 * dense_scale),
        "battle_boundary": (battle_boundary_penalty_factory, 1.0 * dense_scale),
    }
    return {
        name: make(weight)
        for name, (make, weight) in factories.items()
        if weight != 0.0
    }


__all__ = [
    "battle_task_obs_factory",
    "battle_win_reward_factory",
    "battle_hit_reward_factory",
    "battle_hit_taken_penalty_factory",
    "battle_strike_diversity_factory",
    "battle_facing_reward_factory",
    "battle_range_reward_factory",
    "battle_idle_penalty_factory",
    "battle_boundary_penalty_factory",
    "default_battle_reward_components",
]
