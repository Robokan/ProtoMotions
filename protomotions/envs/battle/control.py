# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0

"""Battle control component: fight state for two-character matches.

Owns everything stateful about a fight — health, per-body hit integration,
knockdown timers, idle/stalling accounting, round timing, and win/lose/draw
determination — and exposes it to observation/reward/termination kernels via
``EnvContext.battle``.

Pairing: with ``2N`` envs, env ``i`` fights env ``(i + N) % 2N``. Match
``m`` (``m < N``) is the pair ``(m, m + N)``.

Match-end rules (per the SOMA GPC combat plan; constants from IsaacLabASE):
- Knockout: a fighter stays "down" (root below ``knockdown_height``) beyond
  ``knockdown_grace_seconds`` — the grace window is what makes get-up tokens
  tactically valuable — or its health reaches zero. The downed fighter loses.
- Out of bounds: leaving the arena loses immediately.
- Timeout: a points decision on remaining-health difference; a draw only when
  healths are within ``points_decision_eps``.

Contract (upstream's control API): the component reads only its
``TaskInputs`` and the robot state the env hands to ``reset_rows`` /
``advance``. Three inputs a control cannot read for itself are pushed in by
:class:`~protomotions.envs.battle.env.BattleEnv`, which owns the simulator:

- the per-body NET contact forces, once per step before ``advance``
  (:meth:`BattleControl.ingest_contact_forces`; the partner-resolved contact
  matrix only pairs bodies within one env, so it cannot see the opponent,
  which lives in the partner env);
- the strike-limb masses for the KE damage model, once after the simulator
  is up (:meth:`BattleControl.set_family_strike_masses`);
- the fall-init rows of a reset, before the reset reaches the controls
  (:meth:`BattleControl.mark_fall_init`).

Everything the kernels read is published under ``battle.*`` by ``publish``;
the match-end checks are the component's ``terminations()``.
"""

import logging
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, TYPE_CHECKING

import torch
from torch import Tensor

from protomotions.envs.battle.context import battle_publish
from protomotions.envs.battle.hit_state import (
    BattleHitState,
    HitStateConfig,
    resolve_body_ids,
)
from protomotions.envs.context_views import EnvContext
from protomotions.envs.control.base import ControlComponent, ControlComponentConfig
from protomotions.envs.control.task_inputs import TaskInputs
from protomotions.envs.mdp_component import MdpComponent
from protomotions.envs.terminations.rule import TerminationRule
from protomotions.simulator.base_simulator.config import (
    MarkerConfig,
    MarkerState,
    VisualizationMarkerConfig,
)
from protomotions.utils import rotations

if TYPE_CHECKING:
    from protomotions.simulator.base_simulator.simulator_state import RobotState

log = logging.getLogger(__name__)


@dataclass
class BattleControlConfig(ControlComponentConfig):
    """Configuration for the battle control component (defaults: soma23)."""

    _target_: str = "protomotions.envs.battle.control.BattleControl"

    # Body sets
    # Strike surfaces span the WHOLE limb (minus the shoulder girdle and toes):
    # arms = upper arm + forearm/elbow + hand; legs = thigh/knee + shin + foot.
    # This lets elbow, forearm, knee, thigh and shin strikes register, not just
    # hands and feet. The hit integrator's closing-velocity gate means a limb
    # resting against the opponent (clinch/block) scores ~nothing; only a limb
    # driven into them counts.
    strike_body_names: List[str] = field(
        default_factory=lambda: [
            "LeftArm", "LeftForeArm", "LeftHand",
            "RightArm", "RightForeArm", "RightHand",
            "LeftLeg", "LeftShin", "LeftFoot",
            "RightLeg", "RightShin", "RightFoot",
        ]
    )
    # Two strike groups for kickboxing diversity accounting (dealt hit energy is
    # tracked per group so the reward pays for the under-used group). Labels are
    # kept as "hands"/"legs" because telemetry and monitoring key off them, but
    # each now spans the whole upper / lower limb respectively.
    strike_body_group_names: Dict[str, List[str]] = field(
        default_factory=lambda: {
            "hands": ["LeftArm", "LeftForeArm", "LeftHand",
                      "RightArm", "RightForeArm", "RightHand"],
            "legs": ["LeftLeg", "LeftShin", "LeftFoot",
                     "RightLeg", "RightShin", "RightFoot"],
        }
    )
    # No per-limb damage multiplier: kick-vs-punch hardness is left entirely to
    # the physics (energy = contact force x closing speed; legs hit harder via
    # their greater mass). Kept as a 1.0 no-op knob in case a mild, explicit
    # nudge is wanted later.
    strike_group_multipliers: Dict[str, float] = field(
        default_factory=lambda: {"hands": 1.0, "legs": 1.0}
    )
    damage_body_names: List[str] = field(
        default_factory=lambda: ["Head", "Chest", "Spine2", "Spine1", "Hips"]
    )
    # Region multipliers, aligned with damage_body_names. Spine2/Spine1 are the
    # mid-torso (upper/lower abdomen — solar plexus / liver), previously not
    # damageable so body shots to the stomach scored nothing.
    # head > stomach > chest > pelvis (a clean liver/solar-plexus shot lands hard)
    damage_multipliers: List[float] = field(
        default_factory=lambda: [2.0, 1.0, 1.25, 1.25, 0.5]
    )
    # Key bodies exposed in opponent observations
    key_body_names: List[str] = field(
        default_factory=lambda: ["Head", "LeftHand", "RightHand", "LeftFoot", "RightFoot"]
    )
    # Head body for the gaze-based facing reward
    head_body_name: str = "Head"

    # Kick-attempt shaping (Eric, 2026-07-26): pay a small bonus each time a
    # foot rises above kick_bonus_height (a real kick-height lift), with
    # hysteresis (must drop below kick_bonus_rearm_height to re-arm) and a
    # per-foot per-episode cap — teaches the league to TRY kicks, which the
    # early punch meta otherwise prunes. Weighted via the dense reward
    # component, so it anneals with --dense-reward-scale.
    kick_bonus_left_foot_body: str = "LeftFoot"
    kick_bonus_right_foot_body: str = "RightFoot"
    kick_bonus_height: float = 0.75
    kick_bonus_rearm_height: float = 0.40
    kick_bonus_max_per_foot: int = 3
    # Where the gaze should POINT: boxers watch the opponent's upper chest /
    # shoulder line (torso telegraphs strikes; hands are too fast to track,
    # eyes deceive), not the face. The chest is also a steadier target that
    # tolerates bladed stances and slipping better than the head.
    facing_target_body_name: str = "Chest"
    # Gaze direction in the head's local frame. SOMA (SMPL-family) faces
    # body-frame -y; +x (the calc_heading convention) points out the ear.
    gaze_forward_axis: Tuple[float, float, float] = (0.0, -1.0, 0.0)

    # Arena geometry (IsaacLabASE: borderline_space = 7.0 m square)
    arena_size: float = 7.0  # side length in meters
    arena_spacing: float = 16.0  # distance between arena centers (>= 2x arena_size)
    # World X/Y where the arena grid starts. None: BattleEnv fills it from the
    # terrain (its border, which is invalid spawn area) before the env builds,
    # and checks the grid fits the terrain; a control cannot see the terrain.
    arena_origin: Optional[float] = None
    min_spawn_center_distance: float = 1.5  # rejection-sample away from center
    min_spawn_partner_distance: float = 1.5  # and away from the opponent
    spawn_max_fraction: float = 0.8  # spawn within this fraction of the arena

    # Fight rules
    initial_health: float = 1.0
    # Health lost per unit of hit energy taken (region-weighted). The energy
    # source depends on raw_health_damage below: log-normalized (False) or raw
    # thresholded (True) — the two scales are NOT comparable (log ~O(1)/step,
    # raw ~O(100) for a hard strike), so this value must match the mode.
    damage_to_health: float = 0.05
    # False (default): health drains from the LOG-NORMALIZED hit energy — the
    # original model every existing checkpoint/frozen config was built with.
    # True: health drains from the KINETIC ENERGY of qualifying strikes —
    # 0.5 * m_limb * v_impact^2, one deposit per contact event, zero below the
    # hit_state.strike_min_speed impact-speed gate (pushes/leans/grinds score
    # nothing; see HitStateConfig). damage_to_health is then HP-per-joule
    # (e.g. ~0.002: a 70 J head strike x2 region mult removes ~28%). STUN, if
    # gated, also uses the same per-hit KE (divided by stun_raw_energy_ref) so
    # only genuine strikes concuss. False (default): the original
    # log-normalized damage model every existing frozen config was built with.
    raw_health_damage: bool = False
    # IMPULSE damage model (supersedes both of the above when True; mutually
    # exclusive with raw_health_damage). Reward and health both come from the
    # contact impulse integrated over hit_state.impulse_window after each
    # contact onset — the solver's own measure of momentum transferred, which
    # includes the whole kinetic chain behind the strike. Motivation and the
    # 2026-08-10 soma calibration live in HitStateConfig. There is NO impact-
    # speed gate in this mode: the 2.5 m/s KE gate is what taught the atlas
    # HLC league keep-away (health_mean 1.0000 over its whole training life).
    impulse_damage: bool = False
    # HP removed per N.s of region-weighted windowed impulse. Calibrated on
    # the soma distribution (median 5.2 / p90 12.8 / max 52.4 N.s): a firm
    # p90 hit removes ~5%, the hardest measured slam ~21% (head hits double
    # via the region multiplier, into the max_hp_per_hit cap).
    damage_per_impulse: float = 0.004
    # N.s counting as one full unit of stun input in impulse mode — set near
    # a genuine slam so only committed head hits concuss.
    stun_raw_impulse_ref: float = 40.0
    # KE (joules) counting as "one full unit" of stun input in KE mode — set
    # near a solid strike's energy so one clean head hit concusses briefly and
    # body hits barely register.
    stun_raw_energy_ref: float = 70.0
    # Hard per-hit ceiling on HP removed by a single contact event in KE mode.
    # Backstop against any residual state glitch: no single touch can wipe a
    # health bar regardless of measured energy.
    max_hp_per_hit: float = 0.25
    knockdown_height: float = 0.2  # m, root below this counts as "down"
    knockdown_grace_seconds: float = 2.0  # get-up window before KO
    # Referee's count: down for ANY reason this long loses the bout,
    # regardless of stun (the concussion gate covers real KOs; this is the
    # backstop so a fighter can't camp on the canvas).
    count_out_seconds: float = 5.0
    points_decision_eps: float = 0.02  # health diff below this at timeout = draw

    # Stun / concussion model. A hit deposits stun scaled by its (region-
    # weighted) energy; stun decays at a FIXED rate, so both the peak and the
    # duration grow with hit hardness from one accumulator. A down fighter is a
    # KO only while still stunned (stun > stun_ko_threshold): a trip or self-
    # fall deposits no stun and can never be a knockout, and a hard enough hit
    # keeps stun above threshold past the get-up window, guaranteeing a KO.
    # stun_region_weights is aligned to damage_body_names — head dominates
    # (a head shot scrambles you; body shots barely stun). (Stage 2 will also
    # drive IMU/proprioception disorientation noise from this same stun value.)
    stun_gain: float = 3.0
    stun_decay_per_sec: float = 0.5
    stun_ko_threshold: float = 0.4
    stun_region_weights: List[float] = field(
        default_factory=lambda: [1.0, 0.1, 0.15, 0.1, 0.05]
    )
    # When True a knockout requires being down AND still stunned (the new
    # concussion model); when False the KO reverts to the original "down past
    # the grace window" rule regardless of stun. Off by default so the striking
    # changes can be validated in isolation before the KO mechanic is enabled.
    stun_gates_ko: bool = False
    # Outcome signal for drawn matches (both fighters). Slightly negative so
    # running out the clock is never the safe harbor — engaging (points win
    # +1 / loss -1, symmetric zero EV) strictly dominates mutual passivity.
    draw_signal: float = -0.25
    # Decisive wins/losses scale by (1 + this * time_left_frac): finishing
    # early pays more, losing early costs more. 0 disables. See the
    # early-finish block in _update_match_state.
    early_finish_win_scale: float = 1.0
    # Out of bounds ends the match with a POINTS DECISION (like timeout)
    # rather than an instant loss: shoving the opponent out only "wins" if
    # you were already ahead on damage, so ring-outs stop being a strategy.
    # Set True to restore instant-loss ring-outs.
    out_of_bounds_loses: bool = False

    # Anti-stalling (IsaacLabASE: +0.005/step below 1.0 rad/s max joint speed)
    idle_joint_speed: float = 1.0
    idle_time_increment: float = 0.005

    # Fall-state initialization curriculum (AmpGetupEnv lineage).
    # Default off: battles should spawn from mocap reference frames.
    # Set >0 only when you explicitly want get-up practice in the arena.
    fall_init_prob: float = 0.0
    recovery_seconds: float = 2.0  # termination suppression after a fall init

    # Viewer: markers per arena side outlining the ring (0 disables)
    arena_ring_markers_per_side: int = 8
    arena_ring_marker_scale: float = 0.02

    # Hit FSM constants
    hit_state: HitStateConfig = field(default_factory=HitStateConfig)

    # Cross-morphology (MULTI_ROBOT_LEAGUE_PLAN Phase 3): body tables for the
    # OPPONENT block (envs [N..2N)) when it hosts a different robot. A dict of
    # battle_table_kwargs(opp_robot) entries PLUS "body_names" (the opponent
    # robot's kinematic body list) and optionally per-stature scalar
    # overrides: "knockdown_height", "kick_bonus_height",
    # "kick_bonus_rearm_height", "default_root_height". None = both sides use
    # the primary tables (single-morphology, exact legacy behavior).
    opponent_tables: Optional[Dict[str, Any]] = None


def resolve_match_outcome(
    loses_now: Tensor,
    loses_now_partner: Tensor,
    oob_end: Tensor,
    oob_self: Tensor,
    ends: Tensor,
    health: Tensor,
    health_partner: Tensor,
    time_left: Tensor,
    points_decision_eps: float,
    draw_signal: float,
    early_finish_win_scale: float,
) -> Tensor:
    """Map end-of-match conditions to the per-fighter win signal.

    Pure so the payout rules can be tested directly -- the ring-out exploit
    (2026-09-02) survived seven days of training partly because nothing
    exercised this arithmetic in isolation.

    Payouts:
      decisive KO win   +1, scaled up to (1 + early_finish_win_scale) early
      decisive KO loss  -1, never scaled
      points win/loss   +/-1 on health difference, NEVER scaled
      draw              draw_signal to both
      ring-out          -1 to the fighter who left, 0 to the other

    The ring-out payout is asymmetric on purpose. Paying 0 to both is not
    enough: a draw costs draw_signal and a KO loss costs 1, so a neutral
    no-contest would be the BEST available outcome for anyone not clearly
    winning, and stepping out would become an escape hatch. Charging the
    leaver a full loss makes leaving never profitable, while paying the other
    side nothing keeps shoving-them-out from becoming its own strategy --
    which is the incentive shape IsaacLabExtensionTemplate gets by teleporting
    both fighters back in instead of ending the match.
    """
    win = torch.zeros_like(health)
    # Decisive: I win if my opponent loses and I don't (simultaneous = draw)
    win = torch.where(loses_now_partner & ~loses_now, torch.ones_like(win), win)
    win = torch.where(loses_now & ~loses_now_partner, -torch.ones_like(win), win)

    health_diff = health - health_partner
    points = torch.where(
        health_diff > points_decision_eps,
        torch.ones_like(win),
        torch.where(
            health_diff < -points_decision_eps,
            -torch.ones_like(win),
            torch.zeros_like(win),
        ),
    )
    # OOB ends are excluded: they must not resolve on health points.
    points_only = ends & ~loses_now & ~loses_now_partner & ~oob_end
    win = torch.where(points_only, points, win)

    # Drawn matches pay draw_signal to BOTH sides so running out the clock is
    # never the safe play. An OOB no-contest is not a draw and pays nothing.
    drawn = ends & ~oob_end & (win.abs() <= 0.5)
    win = torch.where(drawn, torch.full_like(win, draw_signal), win)

    # Ring-out: the fighter who left takes the loss, the other gets nothing.
    # Applied after the draw branch so it overrides it, and it is excluded
    # from the early-finish multiplier below via `decisive`.
    win = torch.where(oob_end & oob_self, -torch.ones_like(win), win)
    win = torch.where(oob_end & ~oob_self, torch.zeros_like(win), win)

    if early_finish_win_scale > 0.0:
        factor = 1.0 + early_finish_win_scale * time_left
        # Only decisive WINS earn it. Amplifying losses made risk-taking
        # strictly dominated (2026-07-24: chip-and-turtle meta). Amplifying
        # points wins made stopping the clock while marginally ahead worth
        # 2x, which is what powered the ring-out exploit.
        decisive = (loses_now | loses_now_partner) & ~oob_end
        win = torch.where(drawn | (win < 0) | ~decisive, win, win * factor)
    return win


def battle_match_terminal(
    match_terminal: Tensor = EnvContext.battle.match_terminal,
) -> Tensor:
    """Decisive match ends (KO, ring-out): a termination, no bootstrap."""
    return match_terminal


def battle_match_ended(match_ended: Tensor = EnvContext.battle.match_ended) -> Tensor:
    """Every match end, the timeout points decision included: the reset."""
    return match_ended


# The fight-state slots that reset with an episode: (name, per-env shape
# beyond the env axis, dtype, reset value). ``health`` resets to the config's
# initial health and is added separately.
_FIGHT_SLOTS = (
    ("down_timer", (), torch.float, 0.0),
    ("stun", (), torch.float, 0.0),
    ("idle_time", (), torch.float, 0.0),
    ("recovery_steps_left", (), torch.long, 0),
    ("hit_energy_taken", (), torch.float, 0.0),
    ("hit_energy_dealt", (), torch.float, 0.0),
    ("strike_diversity_bonus", (), torch.float, 0.0),
    ("kick_attempt_bonus", (), torch.float, 0.0),
    ("kick_counts", (2,), torch.long, 0),
    ("kick_armed", (2,), torch.bool, True),
    ("facing", (), torch.float, 0.0),
    ("facing_delta", (), torch.float, 0.0),
    # prev < 0 marks "just reset": the first post-reset facing delta is zero.
    ("prev_facing", (), torch.float, -1.0),
    ("win_signal", (), torch.float, 0.0),
    ("match_ended", (), torch.bool, False),
    ("match_terminal", (), torch.bool, False),
    ("end_cause_ko", (), torch.bool, False),
    ("end_cause_oob", (), torch.bool, False),
    ("end_cause_points", (), torch.bool, False),
)

# BattleHitState's per-env tensors and its python-float EMA scales: the
# helper keeps its functional updates, so the control snapshots it by hand.
_HIT_STATE_TENSORS = (
    "_active", "_e_accum", "_e_prev", "_cooldown", "_imp_accum", "_imp_left",
    "last_event_speed", "last_event_ke", "last_event_striker",
)
_HIT_STATE_SCALARS = ("_e0", "_e0_b")


class BattleControl(ControlComponent):
    """Stateful fight manager for paired-env battles."""

    namespaces = ("battle",)

    @classmethod
    def terminations(
        cls, config: BattleControlConfig, robot_config
    ) -> Dict[str, TerminationRule]:
        """``match_decided``: a KO or ring-out ends the episode as a failure
        (no bootstrap on top of the decisive payout); ``match_over``: every
        match end, the timeout points decision included, resets the pair
        (a truncation: the agent bootstraps through it)."""
        return {
            "match_decided": TerminationRule(
                MdpComponent.from_kernel(battle_match_terminal)
            ),
            "match_over": TerminationRule(
                MdpComponent.from_kernel(battle_match_ended), truncation=True
            ),
        }

    def __init__(self, config: BattleControlConfig, inputs: TaskInputs):
        super().__init__(config, inputs)
        self.config: BattleControlConfig = config

        num_envs = inputs.num_envs
        if num_envs % 2 != 0:
            raise ValueError(
                f"Battle environments must come in pairs; got num_envs={num_envs}"
            )
        self.num_matches = num_envs // 2
        device = inputs.device
        robot = inputs.robot
        reg = self.state

        # partner[i] = the env index of i's opponent
        self.partner = reg.constant(
            "partner",
            (torch.arange(num_envs, device=device, dtype=torch.long) + self.num_matches)
            % num_envs,
        )

        # Arena centers: one per match, laid out on a square grid, shared by
        # both sides of the pair.
        self.arena_centers = reg.constant("arena_centers", self._build_arena_centers())

        # ---- Per-side body tables (MULTI_ROBOT_LEAGUE_PLAN Phase 3) -------
        # Side A = ego block [0..N), side B = opponent block [N..2N). With
        # config.opponent_tables unset, side B duplicates side A and every
        # per-env tensor is a constant row — numerically identical to the
        # legacy single-table path (gather == index).
        side_a = self._resolve_side_tables(
            {
                "strike_body_names": config.strike_body_names,
                "strike_body_group_names": config.strike_body_group_names,
                "strike_group_multipliers": config.strike_group_multipliers,
                "damage_body_names": config.damage_body_names,
                "damage_multipliers": config.damage_multipliers,
                "stun_region_weights": config.stun_region_weights,
                "key_body_names": config.key_body_names,
                "head_body_name": config.head_body_name,
                "facing_target_body_name": config.facing_target_body_name,
                "gaze_forward_axis": config.gaze_forward_axis,
                "kick_bonus_left_foot_body": config.kick_bonus_left_foot_body,
                "kick_bonus_right_foot_body": config.kick_bonus_right_foot_body,
                "knockdown_height": config.knockdown_height,
                "kick_bonus_height": config.kick_bonus_height,
                "kick_bonus_rearm_height": config.kick_bonus_rearm_height,
                "default_root_height": robot.default_root_height,
            },
            robot.kinematic_info.body_names,
        )
        opp_tables = getattr(config, "opponent_tables", None)
        self._cross_morph = opp_tables is not None
        if self._cross_morph:
            merged = dict(side_a["raw"])
            merged.update({k: v for k, v in opp_tables.items() if k != "body_names"})
            side_b = self._resolve_side_tables(merged, opp_tables["body_names"])
            if side_a["group_labels"] != side_b["group_labels"]:
                raise ValueError(
                    "Strike group labels must match across sides "
                    f"({side_a['group_labels']} vs {side_b['group_labels']})"
                )
            if len(side_a["key_ids"]) != len(side_b["key_ids"]):
                raise ValueError(
                    "Key body count (K) must match across sides — the "
                    "opponent obs kernel width is 20 + 6K league-wide"
                )
        else:
            side_b = side_a
        self.strike_group_labels = side_a["group_labels"]
        # Family table bank (rung 4): 0 = ego robot, 1 = the arena's foreign
        # body. Every env boots family 0 (pure self-play) and flips per
        # match via set_opponent_family when the league serves a foreign
        # snapshot.
        self._family_bank = [side_a, side_b]
        self.opponent_family = torch.zeros(
            self.num_matches, dtype=torch.long, device=device
        )
        # Widest body list across the two families: the padded width of the
        # multi-robot simulator's state tensors.
        self.num_state_bodies = max(
            len(robot.kinematic_info.body_names),
            len(opp_tables["body_names"]) if self._cross_morph else 0,
        )

        widths = {
            "strike": max(len(f["strike_ids"]) for f in self._family_bank),
            "damage": max(len(f["damage_ids"]) for f in self._family_bank),
        }
        self._table_widths = widths

        def full_env(name, vec, width=None, dtype=torch.long, pad=0):
            """[2N, width] all rows = vec (family-0 boot state), registered."""
            width = width or len(vec)
            out = torch.full((num_envs, width), pad, dtype=dtype, device=device)
            out[:, : len(vec)] = torch.as_tensor(vec, dtype=dtype, device=device)
            return reg.constant(name, out)

        def full_mask(name, n, width):
            mask = torch.zeros(num_envs, width, dtype=torch.bool, device=device)
            mask[:, :n] = True
            return reg.constant(name, mask)

        # Own-side per-env tables (family-0 everywhere at boot)
        self.key_body_ids = full_env("key_body_ids", side_a["key_ids"])
        self.head_body_id = reg.constant(
            "head_body_id",
            torch.full((num_envs,), int(side_a["head_id"]), dtype=torch.long,
                       device=device),
        )
        self.facing_target_body_id = reg.constant(
            "facing_target_body_id",
            torch.full((num_envs,), int(side_a["facing_id"]), dtype=torch.long,
                       device=device),
        )
        self.kick_foot_body_ids = full_env("kick_foot_body_ids", side_a["kick_ids"])
        self.damage_body_ids = full_env(
            "damage_body_ids", side_a["damage_ids"], widths["damage"]
        )
        self._damage_mask = full_mask(
            "damage_mask", len(side_a["damage_ids"]), widths["damage"]
        )
        # Partner-side strike tables: row i indexes the OPPONENT's bodies.
        self.strike_body_ids = full_env(
            "strike_body_ids", side_a["strike_ids"], widths["strike"]
        )
        self._strike_mask = full_mask(
            "strike_mask", len(side_a["strike_ids"]), widths["strike"]
        )
        strike_groups_pe = full_env(
            "strike_groups", side_a["groups"], widths["strike"]
        )
        strike_mults_pe = full_env(
            "strike_mults", side_a["strike_mults"], widths["strike"],
            dtype=torch.float,
        )
        damage_mults_pe = full_env(
            "damage_mults", side_a["damage_mults"], widths["damage"],
            dtype=torch.float,
        )
        stun_weights = full_env(
            "stun_region_weights_raw", side_a["stun_weights"], widths["damage"],
            dtype=torch.float,
        )

        def scalar_pe(name, a):
            return reg.constant(
                name, torch.full((num_envs,), float(a), device=device)
            )

        self.knockdown_height_pe = scalar_pe(
            "knockdown_height", side_a["knockdown_height"]
        )
        self.kick_bonus_height_pe = scalar_pe(
            "kick_bonus_height", side_a["kick_bonus_height"]
        )
        self.kick_bonus_rearm_pe = scalar_pe(
            "kick_bonus_rearm_height", side_a["kick_bonus_rearm_height"]
        )
        self.default_root_height_pe = scalar_pe(
            "default_root_height", side_a["default_root_height"]
        )
        self._gaze_axis_pe = reg.constant(
            "gaze_axis",
            torch.tensor(side_a["gaze_axis"], device=device, dtype=torch.float)
            .expand(num_envs, 3)
            .contiguous(),
        )
        self._side_strike_ids = (side_a["strike_ids"], side_b["strike_ids"])
        # Per-family strike-limb masses (kg), pushed by the env once the
        # simulator is up (set_family_strike_masses).
        self._family_strike_masses: List[Optional[Tensor]] = [None] * len(
            self._family_bank
        )

        if config.impulse_damage and config.raw_health_damage:
            raise ValueError(
                "impulse_damage and raw_health_damage are mutually exclusive"
            )
        damage_mults = reg.constant(
            "damage_multipliers", damage_mults_pe * self._damage_mask
        )
        self.hit_state = BattleHitState(
            num_envs=num_envs,
            damage_body_ids=self.damage_body_ids,
            strike_body_ids=self.strike_body_ids,
            damage_multipliers=damage_mults,
            config=config.hit_state,
            dt=inputs.dt,
            device=device,
            strike_body_groups=strike_groups_pe,
            num_strike_groups=len(self.strike_group_labels),
            strike_multipliers=strike_mults_pe,
            # KE mode uses the same per-event physics for the dense reward
            # (continuous, ungated log1p(KE/ref)) as for health (speed-gated).
            reward_from_event_ke=config.raw_health_damage,
            reward_from_event_impulse=config.impulse_damage,
            damage_mask=self._damage_mask,
            strike_mask=self._strike_mask,
        )
        self._stun_region_weights = reg.constant(
            "stun_region_weights", stun_weights * self._damage_mask
        )

        # ---- Per-env fight state (reset, snapshotted and restored) -------
        self.health = reg.add("health", (), torch.float, config.initial_health)
        for name, shape, dtype, value in _FIGHT_SLOTS:
            setattr(self, name, reg.add(name, shape, dtype, value))
        # Cumulative dealt energy per strike group this episode (the
        # kickboxing diversity accounting)
        self.dealt_by_group_cum = reg.add(
            "dealt_by_group_cum", (len(self.strike_group_labels),), torch.float, 0.0
        )

        # ---- What publish() reads: each env's own body views, cached from
        # the robot state the env hands to advance / reset_rows (publish
        # itself never reads the robot). The opponent's views are these rows
        # partner-permuted. Rotations reset to the identity (xyzw).
        k = len(side_a["key_ids"])
        identity = torch.tensor([0.0, 0.0, 0.0, 1.0])
        self._own_root_pos = reg.add("own_root_pos", (3,), torch.float, 0.0)
        self._own_root_rot = reg.add("own_root_rot", (4,), torch.float, identity)
        self._own_root_vel = reg.add("own_root_vel", (3,), torch.float, 0.0)
        self._own_root_ang_vel = reg.add("own_root_ang_vel", (3,), torch.float, 0.0)
        self._own_key_pos = reg.add("own_key_body_pos", (k, 3), torch.float, 0.0)
        self._own_key_vel = reg.add("own_key_body_vel", (k, 3), torch.float, 0.0)
        self._own_head_pos = reg.add("own_head_pos", (3,), torch.float, 0.0)
        self._own_head_rot = reg.add("own_head_rot", (4,), torch.float, identity)

        # ---- Inputs the env pushes in (see the module docstring) ---------
        # Fall-init rows of the reset in flight (BattleEnv.reset marks them
        # before the reset reaches reset_rows).
        self._fall_init = reg.constant(
            "fall_init_pending", torch.zeros(num_envs, dtype=torch.bool, device=device)
        )
        # Per-body NET contact forces of this step [2N, B, 3], common order.
        self._contact_forces = reg.constant(
            "net_contact_forces",
            torch.zeros(num_envs, self.num_state_bodies, 3, device=device),
        )

        self._knockdown_grace_steps = max(
            1, int(round(config.knockdown_grace_seconds / inputs.dt))
        )
        self._recovery_steps = max(1, int(round(config.recovery_seconds / inputs.dt)))

        # Ring outline offsets around the arena center [P, 2] (viewer only)
        self._ring_offsets = self._build_ring_offsets()
        # Sent once — the ring is static, so re-sending every step would just
        # be wasted transform writes.
        self._ring_sent = False
        self._draw_ring = self._ring_offsets.shape[0] > 0

    # ------------------------------------------------------------------
    # Inputs pushed by BattleEnv
    # ------------------------------------------------------------------
    def ingest_contact_forces(self, forces: Tensor) -> None:
        """This step's per-body NET contact forces [2N, B, 3] (common order,
        zero rows for bodies without contact reporting). Called by the env's
        battle sensing advancer right before ``advance``."""
        width = min(forces.shape[1], self._contact_forces.shape[1])
        self._contact_forces.zero_()
        self._contact_forces[:, :width] = forces[:, :width]

    def mark_fall_init(self, env_ids: Tensor, fall_mask: Tensor) -> None:
        """Rows of the reset in flight that start from a tumbled fall pose
        (``fall_mask`` aligned with ``env_ids``); they get the recovery
        window in ``reset_rows``."""
        self._fall_init[env_ids] = fall_mask

    def set_family_strike_masses(self, body_masses_by_family: List[Tensor]) -> None:
        """Common-order per-body masses (kg) [B_family] for family 0 (the
        ego robot) and, cross-morphology, family 1. The KE damage model
        (``raw_health_damage``) weights each strike by its limb's mass; the
        other models ignore masses (the KE diagnostics then use unit
        masses, as before)."""
        for fam, masses in enumerate(body_masses_by_family[: len(self._family_bank)]):
            ids = torch.as_tensor(
                self._family_bank[fam]["strike_ids"], device=masses.device
            )
            self._family_strike_masses[fam] = masses[ids].to(self.inputs.device)
        if not self.config.raw_health_damage:
            return
        mass_ego = self._family_strike_masses[0]
        width = self.strike_body_ids.shape[1]
        mass_pe = torch.zeros(self.inputs.num_envs, width, device=self.inputs.device)
        mass_pe[:, : len(mass_ego)] = mass_ego
        self.hit_state.set_strike_body_masses(mass_pe)
        # Re-stamp any matches already hosting a foreign family.
        foreign = (self.opponent_family != 0).nonzero(as_tuple=False).flatten()
        if len(foreign) > 0:
            fams = self.opponent_family[foreign].clone()
            self.opponent_family[foreign] = 0  # force refresh
            self.set_opponent_family(foreign, fams)
        log.info(
            "KE damage: ego strike-limb masses (kg) = %s",
            [round(float(m), 2) for m in mass_ego],
        )

    def set_opponent_family(self, match_ids: Tensor, families: Tensor) -> None:
        """Re-point per-env tables for matches whose opponent family changed.

        Row j = N + match carries the OPPONENT's own-side tables; row i =
        match carries the ego's partner-side (strike) tables — both flip
        with the opponent's family. The ego row's own tables and the
        opponent row's strike tables (its partner is always the ego robot)
        never change. (The opponent row's PD action scaling is the env's:
        ``BattleEnv.set_opponent_family`` calls this and re-stamps it.)"""
        changed = self.opponent_family[match_ids] != families
        if not changed.any():
            return
        match_ids = match_ids[changed]
        families = families[changed]
        self.opponent_family[match_ids] = families
        device = self.inputs.device
        hs = self.hit_state
        for fam in families.unique().tolist():
            bank = self._family_bank[fam]
            rows_j = (match_ids[families == fam] + self.num_matches).to(device)
            rows_i = match_ids[families == fam].to(device)

            def fill(dst, vec, rows, mask=None):
                t = torch.as_tensor(vec, device=device, dtype=dst.dtype)
                dst[rows] = 0 if dst.dtype != torch.bool else False
                dst[rows.unsqueeze(-1), torch.arange(len(vec), device=device)] = t
                if mask is not None:
                    mask[rows] = False
                    mask[rows.unsqueeze(-1), torch.arange(len(vec), device=device)] = (
                        True
                    )

            # Opponent row: its own body tables
            fill(self.key_body_ids, bank["key_ids"], rows_j)
            self.head_body_id[rows_j] = int(bank["head_id"])
            self.facing_target_body_id[rows_j] = int(bank["facing_id"])
            fill(self.kick_foot_body_ids, bank["kick_ids"], rows_j)
            fill(self.damage_body_ids, bank["damage_ids"], rows_j, self._damage_mask)
            fill(hs.damage_body_ids, bank["damage_ids"], rows_j)
            hs.damage_mask[rows_j] = self._damage_mask[rows_j]
            fill(hs.damage_multipliers, bank["damage_mults"], rows_j)
            fill(self._stun_region_weights, bank["stun_weights"], rows_j)
            self.knockdown_height_pe[rows_j] = bank["knockdown_height"]
            self.kick_bonus_height_pe[rows_j] = bank["kick_bonus_height"]
            self.kick_bonus_rearm_pe[rows_j] = bank["kick_bonus_rearm_height"]
            self.default_root_height_pe[rows_j] = bank["default_root_height"]
            self._gaze_axis_pe[rows_j] = torch.tensor(
                bank["gaze_axis"], device=device, dtype=torch.float
            )
            # Ego row: partner-side strike tables point at the new opponent
            fill(self.strike_body_ids, bank["strike_ids"], rows_i, self._strike_mask)
            fill(hs.strike_body_ids, bank["strike_ids"], rows_i)
            hs.strike_mask[rows_i] = self._strike_mask[rows_i]
            if hs.strike_body_groups is not None:
                fill(hs.strike_body_groups, bank["groups"], rows_i)
            if hs.strike_multipliers is not None:
                fill(hs.strike_multipliers, bank["strike_mults"], rows_i)
            if hs.strike_body_masses is not None:
                masses = self._family_strike_masses[fam]
                if masses is not None:
                    fill(hs.strike_body_masses, masses, rows_i)

    # ------------------------------------------------------------------
    # Table helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _gather_body(t: Tensor, ids: Tensor) -> Tensor:
        """Per-env single-body gather: t [2N, B, C] + ids [2N] -> [2N, C]."""
        idx = ids.view(-1, 1, 1).expand(-1, 1, t.shape[-1])
        return t.gather(1, idx).squeeze(1)

    @staticmethod
    def _gather_bodies(t: Tensor, ids: Tensor) -> Tensor:
        """Per-env multi-body gather: t [2N, B, C] + ids [2N, K] -> [2N, K, C]."""
        idx = ids.unsqueeze(-1).expand(-1, -1, t.shape[-1])
        return t.gather(1, idx)

    @staticmethod
    def _resolve_side_tables(raw: dict, body_names) -> dict:
        """Resolve one side's name tables into id vectors + scalars."""
        group_labels = list(raw["strike_body_group_names"].keys())
        group_of = {}
        for group_idx, (_label, names) in enumerate(
            raw["strike_body_group_names"].items()
        ):
            for name in names:
                group_of[name] = group_idx
        return {
            "raw": raw,
            "group_labels": group_labels,
            "strike_ids": resolve_body_ids(raw["strike_body_names"], body_names),
            "damage_ids": resolve_body_ids(raw["damage_body_names"], body_names),
            "key_ids": resolve_body_ids(raw["key_body_names"], body_names),
            "head_id": int(resolve_body_ids([raw["head_body_name"]], body_names)[0]),
            "facing_id": int(
                resolve_body_ids([raw["facing_target_body_name"]], body_names)[0]
            ),
            "kick_ids": resolve_body_ids(
                [raw["kick_bonus_left_foot_body"], raw["kick_bonus_right_foot_body"]],
                body_names,
            ),
            "groups": [group_of.get(name, 0) for name in raw["strike_body_names"]],
            "strike_mults": [
                raw["strike_group_multipliers"].get(
                    group_labels[group_of.get(name, 0)], 1.0
                )
                for name in raw["strike_body_names"]
            ],
            "damage_mults": list(raw["damage_multipliers"]),
            "stun_weights": list(raw["stun_region_weights"]),
            "gaze_axis": tuple(raw["gaze_forward_axis"]),
            "knockdown_height": raw["knockdown_height"],
            "kick_bonus_height": raw["kick_bonus_height"],
            "kick_bonus_rearm_height": raw["kick_bonus_rearm_height"],
            "default_root_height": raw["default_root_height"],
        }

    def _build_ring_offsets(self) -> Tensor:
        """Evenly spaced XY offsets tracing the square arena boundary."""
        per_side = self.config.arena_ring_markers_per_side
        device = self.inputs.device
        if per_side <= 0:
            return torch.zeros(0, 2, device=device)
        half = self.config.arena_size / 2.0
        t = torch.linspace(-half, half, per_side + 1, device=device)[:-1]
        ones = torch.full_like(t, half)
        # Four sides, corners included once each
        pts = torch.cat(
            [
                torch.stack([t, ones], dim=-1),  # top: left -> right
                torch.stack([ones, -t], dim=-1),  # right: top -> bottom
                torch.stack([-t, -ones], dim=-1),  # bottom: right -> left
                torch.stack([-ones, t], dim=-1),  # left: bottom -> top
            ],
            dim=0,
        )
        return pts  # [4 * per_side, 2]

    # ------------------------------------------------------------------
    # Arena layout
    # ------------------------------------------------------------------
    @staticmethod
    def arena_grid_extent(num_matches: int, arena_spacing: float) -> float:
        """Side length (m) of the square arena grid for ``num_matches``."""
        return math.ceil(math.sqrt(num_matches)) * arena_spacing

    def _build_arena_centers(self) -> Tensor:
        """Arena centers on a square grid, per env (both partners share one).

        The grid starts at ``config.arena_origin`` (BattleEnv sets it to the
        terrain border, whose cells are invalid spawn area, and checks that
        the grid fits inside the generated terrain).
        """
        cfg = self.config
        grid = math.ceil(math.sqrt(self.num_matches))
        origin = float(cfg.arena_origin or 0.0)
        centers = torch.zeros(self.num_matches, 2, device=self.inputs.device)
        for m in range(self.num_matches):
            row, col = divmod(m, grid)
            centers[m, 0] = origin + (col + 0.5) * cfg.arena_spacing
            centers[m, 1] = origin + (row + 0.5) * cfg.arena_spacing
        return centers.repeat(2, 1)  # env i and i+N share centers[i % N]

    def sample_spawn_positions(self, env_ids: Tensor) -> Tensor:
        """Rejection-sample spawn XY within the arena for the given envs.

        Positions are at least ``min_spawn_center_distance`` from the arena
        center; partner separation is enforced by
        :meth:`enforce_partner_separation` once both sides are placed.
        Called by the env's spawn placer during a reset.
        """
        cfg = self.config
        n = len(env_ids)
        device = self.inputs.device
        gen = self.inputs.generator
        centers = self.arena_centers[env_ids]
        max_extent = cfg.arena_size * cfg.spawn_max_fraction

        pos = centers + (torch.rand(n, 2, device=device, generator=gen) - 0.5) * (
            max_extent
        )
        for _ in range(100):
            too_close = (
                torch.norm(pos - centers, dim=-1) < cfg.min_spawn_center_distance
            )
            if not too_close.any():
                break
            resample = centers[too_close] + (
                torch.rand(int(too_close.sum()), 2, device=device, generator=gen) - 0.5
            ) * max_extent
            pos[too_close] = resample
        return pos

    def enforce_partner_separation(self, env_ids: Tensor, spawn_xy: Tensor) -> Tensor:
        """Push apart partners that were sampled closer than the minimum."""
        cfg = self.config
        pos_map: Dict[int, int] = {int(e): i for i, e in enumerate(env_ids.tolist())}
        for i, e in enumerate(env_ids.tolist()):
            p = int(self.partner[e])
            j = pos_map.get(p)
            if j is None or j <= i:
                continue
            delta = spawn_xy[j] - spawn_xy[i]
            dist = torch.norm(delta)
            if dist < cfg.min_spawn_partner_distance:
                direction = (
                    delta / dist
                    if dist > 1e-6
                    else torch.tensor([1.0, 0.0], device=spawn_xy.device)
                )
                push = (cfg.min_spawn_partner_distance - dist) * 0.5 + 1e-3
                spawn_xy[i] = spawn_xy[i] - direction * push
                spawn_xy[j] = spawn_xy[j] + direction * push
        return spawn_xy

    # ------------------------------------------------------------------
    # ControlComponent API
    # ------------------------------------------------------------------
    def _cache_views(self, state: "RobotState", rows: Optional[Tensor]) -> None:
        """Write each env's own body views (what publish permutes into the
        opponent rows) from ``state``; ``rows`` None: every env, else the
        rows ``state`` covers, in order."""
        sel = slice(None) if rows is None else rows
        body_pos, body_rot = state.rigid_body_pos, state.rigid_body_rot
        body_vel = state.rigid_body_vel
        self._own_root_pos[sel] = body_pos[:, 0]
        self._own_root_rot[sel] = body_rot[:, 0]
        self._own_root_vel[sel] = body_vel[:, 0]
        self._own_root_ang_vel[sel] = state.rigid_body_ang_vel[:, 0]
        # Key/head positions gathered with each env's OWN ids (then
        # partner-permuted at publish) — so an atlas ego reads the t800's key
        # bodies through the t800's table, not its own indices.
        self._own_key_pos[sel] = self._gather_bodies(body_pos, self.key_body_ids[sel])
        self._own_key_vel[sel] = self._gather_bodies(body_vel, self.key_body_ids[sel])
        self._own_head_pos[sel] = self._gather_body(body_pos, self.head_body_id[sel])
        self._own_head_rot[sel] = self._gather_body(body_rot, self.head_body_id[sel])

    def reset_rows(self, env_ids: Tensor, state: "RobotState") -> None:
        if len(env_ids) == 0:
            return
        super().reset_rows(env_ids, state)  # every fight slot to its reset value
        self.hit_state.reset(env_ids)
        # Fall-init curriculum: recently fall-initialized envs get a recovery
        # window during which knockout cannot fire (the fighter is expected to
        # be down; it must learn to get up).
        recover = env_ids[self._fall_init[env_ids]]
        self.recovery_steps_left[recover] = self._recovery_steps
        self._fall_init[env_ids] = False
        self._cache_views(state, env_ids)

    def advance(self, state: "RobotState") -> Dict[str, Tensor]:
        """Advance fight state one control step and stamp match outcomes."""
        cfg = self.config
        dt = self.inputs.dt
        clock = self.inputs.clock
        partner = self.partner

        body_pos = state.rigid_body_pos
        body_vel = state.rigid_body_vel
        self._cache_views(state, None)

        taken, taken_by_group, taken_per_body, dmg_per_body = self.hit_state.step(
            contact_forces=self._contact_forces,
            body_pos=body_pos,
            body_vel=body_vel,
            opp_body_pos=body_pos[partner],
            opp_body_vel=body_vel[partner],
            progress=clock.progress_buf,
        )
        # REWARD stream: log-normalized hit energy (stable magnitudes).
        self.hit_energy_taken.copy_(taken)
        self.hit_energy_dealt.copy_(taken[partner])
        # HEALTH — three models, one shape:
        #  impulse mode: one deposit of windowed impulse (N.s) per bout,
        #    damage_per_impulse x J x region multiplier, capped per hit;
        #  KE mode: one deposit per qualifying strike, damage_to_health
        #    (HP/joule) x KE x region multiplier, capped per hit;
        #  legacy: log-normalized accumulated energy stream.
        if cfg.impulse_damage:
            hp_per_hit = (
                cfg.damage_per_impulse * dmg_per_body * self.hit_state.damage_multipliers
            ).clamp_max(cfg.max_hp_per_hit)
            self.health.copy_((self.health - hp_per_hit.sum(dim=-1)).clamp_min(0.0))
        elif cfg.raw_health_damage:
            hp_per_hit = (
                cfg.damage_to_health * dmg_per_body * self.hit_state.damage_multipliers
            ).clamp_max(cfg.max_hp_per_hit)
            self.health.copy_((self.health - hp_per_hit.sum(dim=-1)).clamp_min(0.0))
        else:
            self.health.copy_((self.health - cfg.damage_to_health * taken).clamp_min(0.0))

        # Stun accumulator: deposit region-weighted (head-heavy) hit energy,
        # decay at a fixed rate. Both peak and duration scale with hit hardness.
        # KE/impulse modes: stun comes from the same per-hit deposit as health
        # (normalized by its *_ref), so pushes and taps deposit ~zero stun and
        # the stun_gates_ko concussion gate means what it says.
        if cfg.impulse_damage:
            stun_input = (
                (dmg_per_body / max(cfg.stun_raw_impulse_ref, 1e-6))
                * self._stun_region_weights
            ).sum(dim=-1)
        elif cfg.raw_health_damage:
            stun_input = (
                (dmg_per_body / max(cfg.stun_raw_energy_ref, 1e-6))
                * self._stun_region_weights
            ).sum(dim=-1)
        else:
            stun_input = (taken_per_body * self._stun_region_weights).sum(dim=-1)
        self.stun.copy_(
            (self.stun + cfg.stun_gain * stun_input - cfg.stun_decay_per_sec * dt)
            .clamp_min(0.0)
        )

        # Kickboxing diversity: reward growth of the LESSER cumulative
        # dealt-energy group (hands vs legs) — specialization in one limb
        # group stops earning this stream.
        dealt_by_group = taken_by_group[partner]  # [2N, G]
        prev_min = self.dealt_by_group_cum.min(dim=-1).values
        self.dealt_by_group_cum.add_(dealt_by_group)
        new_min = self.dealt_by_group_cum.min(dim=-1).values
        self.strike_diversity_bonus.copy_((new_min - prev_min).clamp_min(0.0))

        # Kick-attempt shaping: one bonus unit per armed foot crossing
        # kick_bonus_height, capped per foot per episode; foot re-arms
        # after dropping below kick_bonus_rearm_height (no leg-hold farming).
        foot_z = body_pos[..., 2].gather(1, self.kick_foot_body_ids)  # [2N, 2]
        up = foot_z > self.kick_bonus_height_pe.unsqueeze(-1)
        fired = self.kick_armed & up & (self.kick_counts < cfg.kick_bonus_max_per_foot)
        self.kick_counts.add_(fired.long())
        armed = (self.kick_armed & ~fired) | (
            foot_z < self.kick_bonus_rearm_pe.unsqueeze(-1)
        )
        self.kick_armed.copy_(armed)
        self.kick_attempt_bonus.copy_(fired.float().sum(dim=-1))

        # Knockdown timer
        root_height = body_pos[:, 0, 2]
        down = root_height < self.knockdown_height_pe
        self.down_timer.copy_(
            torch.where(down, self.down_timer + dt, torch.zeros_like(self.down_timer))
        )
        self.recovery_steps_left.copy_((self.recovery_steps_left - 1).clamp_min(0))

        # Idle/stalling accounting
        max_joint_speed = state.dof_vel.abs().max(dim=-1).values
        self.idle_time.copy_(
            torch.where(
                max_joint_speed >= cfg.idle_joint_speed,
                torch.zeros_like(self.idle_time),
                self.idle_time + cfg.idle_time_increment,
            )
        )

        # Gaze quality + potential-based delta (SOMA faces body-frame -y).
        # Gaze originates at own head; the TARGET is the opponent's chest —
        # boxer's soft focus on the shoulder line, not eye contact.
        head_pos = self._own_head_pos
        facing_target = self._gather_body(body_pos, self.facing_target_body_id)
        to_opp = torch.nn.functional.normalize(facing_target[partner] - head_pos, dim=-1)
        gaze = torch.nn.functional.normalize(
            rotations.quat_rotate(self._own_head_rot, self._gaze_axis_pe, True), dim=-1
        )
        facing_now = ((gaze * to_opp).sum(dim=-1) + 1.0) * 0.5
        just_reset = self.prev_facing < 0.0
        self.facing_delta.copy_(
            torch.where(
                just_reset, torch.zeros_like(facing_now), facing_now - self.prev_facing
            )
        )
        self.facing.copy_(facing_now)
        self.prev_facing.copy_(facing_now)

        # ---- Match-end determination -------------------------------------
        in_recovery = self.recovery_steps_left > 0
        # A down fighter is knocked out if it's past the get-up window. With
        # stun_gates_ko, that ALSO requires still being stunned from a hard hit
        # (so a trip / self-fall can't KO — the concussion model); otherwise it
        # reverts to the original down-past-grace rule. health<=0 is a separate
        # accumulated-damage TKO either way.
        down_ko = self.down_timer > cfg.knockdown_grace_seconds
        if cfg.stun_gates_ko:
            down_ko = down_ko & (self.stun > cfg.stun_ko_threshold)
        # Referee's count-out: down past count_out_seconds loses regardless
        # of stun — canvas-camping is never safe.
        counted_out = self.down_timer > cfg.count_out_seconds
        knocked_out = (down_ko | counted_out | (self.health <= 0.0)) & ~in_recovery

        root_xy = body_pos[:, 0, :2]
        half = cfg.arena_size / 2.0
        oob = (root_xy - self.arena_centers).abs().max(dim=-1).values > half
        loses_now = knocked_out | (
            oob if cfg.out_of_bounds_loses else torch.zeros_like(oob)
        )

        # The env's timeout check fires at the same step (progress_buf after
        # this step's tick >= max_episode_length - 1).
        progress = clock.progress_buf
        max_len = clock.max_episode_length
        timeout = progress >= max_len - 1
        ends_on_points = timeout | timeout[partner]

        # Leaving the ring ends the match as a NO CONTEST -- zero payout to
        # the side that stayed, a loss to the side that left (see
        # resolve_match_outcome).
        #
        # It used to resolve on health points, which looked safe ("ring-outs
        # aren't a strategy") but was the single worst exploit in the task:
        # combined with the early-finish multiplier below, "land one hit, get
        # 2% ahead on health, then walk out" paid up to 2x the win reward at no
        # risk. 2026-09-02 telemetry after 7 days at epoch 56.5k: 93% of
        # matches ended out-of-bounds, KOs sat at 0.0003, opponent health
        # finished at 98.9%, and strikes DECLINED over the run. Eric watched
        # inference and saw fighters deliberately walking out of the ring.
        #
        # IsaacLabExtensionTemplate never ends a match on OOB at all: it
        # applies a continuous border penalty, credits the opponent +5.0, and
        # teleports both fighters back in (battle_task.py:887), so the fight
        # cannot be escaped. A KO takes precedence, so stepping out cannot
        # dodge a loss.
        oob_end = torch.zeros_like(ends_on_points)
        if not cfg.out_of_bounds_loses:
            oob_end = (oob | oob[partner]) & ~loses_now & ~loses_now[partner]

        ends = loses_now | loses_now[partner] | ends_on_points | oob_end

        time_left = (1.0 - progress.float() / max(max_len, 1)).clamp(0.0, 1.0)
        win = resolve_match_outcome(
            loses_now=loses_now,
            loses_now_partner=loses_now[partner],
            oob_end=oob_end,
            oob_self=oob,
            ends=ends,
            health=self.health,
            health_partner=self.health[partner],
            time_left=time_left,
            points_decision_eps=cfg.points_decision_eps,
            draw_signal=cfg.draw_signal,
            early_finish_win_scale=cfg.early_finish_win_scale,
        )

        self.match_ended.copy_(ends)
        self.win_signal.copy_(torch.where(ends, win, torch.zeros_like(win)))
        # Decisive ends are true terminations (no value bootstrap); a timeout
        # points decision is a reset (bootstrap allowed).
        #
        # A ring-out counts as a TERMINATION: it pays the leaver a full -1,
        # and bootstrapping the next state's value on top of a decisive
        # penalty would dilute exactly the signal that is supposed to stop
        # fighters walking out.
        self.match_terminal.copy_(ends & (loses_now | loses_now[partner] | oob_end))

        # Outcome-cause telemetry: how matches end is the leading indicator
        # of degenerate metas (all-ring-out, all-timeout stalling, ...)
        # points_only mirrors the branch inside resolve_match_outcome -- ends
        # that nobody lost decisively and that were not ring-outs.
        points_only = ends & ~loses_now & ~loses_now[partner] & ~oob_end
        self.end_cause_ko.copy_(ends & (knocked_out | knocked_out[partner]))
        self.end_cause_oob.copy_(ends & (oob | oob[partner]) & ~self.end_cause_ko)
        self.end_cause_points.copy_(points_only)
        return self._logging()

    def _logging(self) -> Dict[str, Tensor]:
        """Per-env outcome and telemetry for ``extras`` (an agent slices the
        ego half [0, N))."""
        ended, win = self.match_ended, self.win_signal
        logging = {
            "battle/match_ended": ended.clone(),
            "battle/win": (ended & (win > 0.5)).float(),
            "battle/lose": (ended & (win < -0.5)).float(),
            "battle/draw": (ended & (win.abs() <= 0.5)).float(),
            "battle/health": self.health.clone(),
            "battle/hit_energy_dealt": self.hit_energy_dealt.clone(),
            # Gaze quality: the primary "are they squaring up" telemetry.
            # Healthy fights = high facing AND rising hit energy; high facing
            # with zero hits = wrong axis; low facing = reward too weak.
            "battle/facing": self.facing.clone(),
            # Outcome-cause telemetry: the leading indicator of degenerate
            # metas (all-ring-out shoving, all-timeout stalling) is HOW
            # matches end.
            "battle/end_ko": self.end_cause_ko.float(),
            "battle/end_ringout": self.end_cause_oob.float(),
            "battle/end_points": self.end_cause_points.float(),
            "battle/stun": self.stun.clone(),
            "battle/dealt_hands": self.dealt_by_group_cum[:, 0].clone(),
        }
        if self.dealt_by_group_cum.shape[1] > 1:
            logging["battle/dealt_legs"] = self.dealt_by_group_cum[:, 1].clone()
        return logging

    def publish(self, env_ids: Optional[Tensor]) -> Dict[str, Any]:
        cfg = self.config
        partner = self.partner
        clock = self.inputs.clock
        downed = (self.down_timer / cfg.knockdown_grace_seconds).clamp(0.0, 1.0)
        time_left = (
            1.0 - clock.progress_buf.float() / max(clock.max_episode_length, 1)
        ).clamp(0.0, 1.0)
        return battle_publish(
            {
                "opp_root_pos": self._own_root_pos[partner],
                "opp_root_rot": self._own_root_rot[partner],
                "opp_root_vel": self._own_root_vel[partner],
                "opp_root_ang_vel": self._own_root_ang_vel[partner],
                "opp_key_body_pos": self._own_key_pos[partner],
                "opp_key_body_vel": self._own_key_vel[partner],
                "head_pos": self._own_head_pos,
                "head_rot": self._own_head_rot,
                "opp_head_pos": self._own_head_pos[partner],
                "health": self.health,
                "opp_health": self.health[partner],
                "downed": downed,
                "opp_downed": downed[partner],
                "round_time_left": time_left,
                "idle_time": self.idle_time,
                "hit_energy_dealt": self.hit_energy_dealt,
                "hit_energy_taken": self.hit_energy_taken,
                "strike_diversity_bonus": self.strike_diversity_bonus,
                "kick_attempt_bonus": self.kick_attempt_bonus,
                "facing": self.facing,
                "facing_delta": self.facing_delta,
                "win_signal": self.win_signal,
                "match_ended": self.match_ended,
                "match_terminal": self.match_terminal,
                "arena_center": self.arena_centers,
                "arena_half_size": cfg.arena_size / 2.0,
            },
            env_ids,
        )

    # ------------------------------------------------------------------
    # Snapshot: the registry plus the hit FSM helper
    # ------------------------------------------------------------------
    def save_state(self) -> Dict[str, Any]:
        snapshot = super().save_state()
        hs = self.hit_state
        snapshot["hit_state"] = {
            **{name: getattr(hs, name).clone() for name in _HIT_STATE_TENSORS},
            **{name: float(getattr(hs, name)) for name in _HIT_STATE_SCALARS},
        }
        return snapshot

    def load_state(self, snapshot: Dict[str, Any]) -> None:
        snapshot = dict(snapshot)
        saved = snapshot.pop("hit_state")
        super().load_state(snapshot)
        hs = self.hit_state
        for name in _HIT_STATE_TENSORS:
            getattr(hs, name).copy_(saved[name])
        for name in _HIT_STATE_SCALARS:
            setattr(hs, name, saved[name])

    # ------------------------------------------------------------------
    # Ring visualization (viewer only)
    # ------------------------------------------------------------------
    def create_visualization_markers(
        self, headless: bool
    ) -> Dict[str, VisualizationMarkerConfig]:
        if headless or not self._draw_ring:
            return {}
        cfg = self.config
        num_points = self._ring_offsets.shape[0]
        return {
            "arena_ring": VisualizationMarkerConfig(
                type="sphere",
                color=(0.9, 0.15, 0.1),
                markers=[MarkerConfig(scale=cfg.arena_ring_marker_scale)] * num_points,
            )
        }

    def get_markers_state(self, state: "RobotState") -> Dict[str, MarkerState]:
        # Ring markers persist once set — only send them the first frame so
        # the viewer isn't re-writing transforms every step.
        if self.inputs.headless or self._ring_sent or not self._draw_ring:
            return {}
        self._ring_sent = True
        num_points = self._ring_offsets.shape[0]
        num_envs = self.inputs.num_envs
        device = self.inputs.device
        pos = torch.zeros(num_envs, num_points, 3, device=device)
        pos[..., :2] = self.arena_centers.unsqueeze(1) + self._ring_offsets.unsqueeze(0)
        pos[..., 2] = 0.05
        rot = torch.zeros(num_envs, num_points, 4, device=device)
        rot[..., 3] = 1.0
        return {"arena_ring": MarkerState(translation=pos, orientation=rot)}


__all__ = [
    "BattleControlConfig",
    "BattleControl",
    "battle_match_ended",
    "battle_match_terminal",
    "resolve_match_outcome",
]
