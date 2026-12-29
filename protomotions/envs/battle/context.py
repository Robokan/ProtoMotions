# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0

"""Typed context view for two-character battle tasks.

Published by :class:`protomotions.envs.battle.control.BattleControl` (and by
the combat-SFT placeholder :class:`~protomotions.envs.battle.virtual_opponent.
VirtualOpponentControl`) through ``publish()`` as ``battle.<field>`` paths, and
consumed by the battle observation / reward / termination kernels through
``EnvContext.battle.<field>`` (the namespace is hung on ``EnvContext`` with
``control_namespace(BattleContext)`` in ``context_views.py``).

Pairing convention: with ``2N`` environments, env ``i`` fights env
``(i + N) % 2N``. All tensors here are laid out per-env (length ``2N``) with
the opponent data already permuted into each env's row, so kernels never need
to know the pairing.
"""

from typing import Optional

from torch import Tensor

from protomotions.envs.context_paths import FieldPath


class BattleContext:
    """View of the battle task state for observation/reward/termination kernels.

    All fields are FieldPath descriptors for dual class/instance access.
    """

    # Opponent root state (already permuted into each env's row)
    opp_root_pos: Tensor = FieldPath()  # [2N, 3]
    opp_root_rot: Tensor = FieldPath()  # [2N, 4] (w-last)
    opp_root_vel: Tensor = FieldPath()  # [2N, 3]
    opp_root_ang_vel: Tensor = FieldPath()  # [2N, 3]

    # Opponent key bodies (hands/feet/head by default), world frame
    opp_key_body_pos: Tensor = FieldPath()  # [2N, K, 3]
    opp_key_body_vel: Tensor = FieldPath()  # [2N, K, 3]

    # Head poses (world frame) for gaze-based rewards: the facing reward is
    # head-looks-at-opponent-head, not root orientation (root-facing rewards
    # a squared pelvis while the fighter stares elsewhere).
    head_pos: Tensor = FieldPath()  # [2N, 3] ego head
    head_rot: Tensor = FieldPath()  # [2N, 4] ego head (w-last)
    opp_head_pos: Tensor = FieldPath()  # [2N, 3] opponent head

    # Fight state scalars
    health: Tensor = FieldPath()  # [2N] in [0, 1]
    opp_health: Tensor = FieldPath()  # [2N] in [0, 1]
    downed: Tensor = FieldPath()  # [2N] normalized down-timer in [0, 1]
    opp_downed: Tensor = FieldPath()  # [2N]
    round_time_left: Tensor = FieldPath()  # [2N] in [0, 1]
    idle_time: Tensor = FieldPath()  # [2N] seconds-equivalent idle accumulator

    # Per-step hit accounting (already region/velocity gated, log-normalized)
    hit_energy_dealt: Tensor = FieldPath()  # [2N] this step
    hit_energy_taken: Tensor = FieldPath()  # [2N] this step
    # Growth of the lesser strike-group cumulative (hands vs legs): pays for
    # damage from the under-used limb group (kickboxing diversity)
    strike_diversity_bonus: Tensor = FieldPath()  # [2N] this step
    # Kick-attempt shaping events this step (0, 1 or 2 feet fired)
    kick_attempt_bonus: Tensor = FieldPath()  # [2N]

    # Gaze quality in [0, 1] and its per-step change (potential-based facing)
    facing: Tensor = FieldPath()  # [2N]
    facing_delta: Tensor = FieldPath()  # [2N]

    # Match outcome, stamped on the step the match ends (else zero)
    win_signal: Tensor = FieldPath()  # [2N] +1 win / -1 loss / 0 otherwise
    match_ended: Tensor = FieldPath()  # [2N] bool
    # The decisive subset of match_ended (KO, ring-out): a true termination
    # with no value bootstrap. A timeout points decision ends the match
    # without it (a truncation).
    match_terminal: Tensor = FieldPath()  # [2N] bool

    # Arena
    arena_center: Tensor = FieldPath()  # [2N, 2] world XY of this match's arena
    arena_half_size: float = FieldPath()  # scalar, half side length in meters



# Every name the namespace declares, in declaration order: a battle control's
# publish() must return all of them (none is ``requires=``-tagged).
BATTLE_FIELDS = tuple(
    name for name, value in vars(BattleContext).items() if isinstance(value, FieldPath)
)


def battle_publish(values: dict, env_ids: Optional[Tensor]) -> dict:
    """``{"battle.<name>": value}`` for every declared field, sliced to ``env_ids``.

    ``values`` maps each name of :data:`BATTLE_FIELDS` to its all-env value;
    tensors are sliced to the rows (None: every env), scalars pass through.
    A missing or extra name raises, naming it.
    """
    missing = sorted(set(BATTLE_FIELDS) - set(values))
    extra = sorted(set(values) - set(BATTLE_FIELDS))
    if missing or extra:
        raise KeyError(
            f"battle publish: missing {missing}, undeclared {extra} "
            "(see envs/battle/context.py)"
        )
    out = {}
    for name in BATTLE_FIELDS:
        value = values[name]
        if env_ids is not None and isinstance(value, Tensor):
            value = value[env_ids]
        out[f"battle.{name}"] = value
    return out


__all__ = ["BATTLE_FIELDS", "BattleContext", "battle_publish"]
