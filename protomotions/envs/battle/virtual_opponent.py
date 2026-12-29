# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0

"""Virtual-opponent control for combat SFT.

Combat SFT (plan Phase 4) supervises the PEFT adapter on combat clips while
conditioning on the same ``task_obs`` the battle RLFT will use. There is no
second character during SFT, so this component synthesizes a placeholder
opponent — a point held at strike-appropriate range off the character's
heading, re-jittered periodically (the combat analog of the stock SFT's
future-root-XY target jitter) — and publishes it through ``EnvContext.battle``
so ``battle_task_obs_factory`` produces identically-shaped observations in
both phases.

Key-body positions for the virtual opponent are a fixed humanoid template
(head/hands/feet offsets) around the virtual root; velocities are zero. Fight
scalars are neutral (full health, not downed, no hits).
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, TYPE_CHECKING

import torch
from torch import Tensor

from protomotions.envs.battle.context import battle_publish
from protomotions.envs.control.base import ControlComponent, ControlComponentConfig
from protomotions.envs.control.task_inputs import TaskInputs
from protomotions.utils import rotations

if TYPE_CHECKING:
    from protomotions.simulator.base_simulator.simulator_state import RobotState


@dataclass
class VirtualOpponentControlConfig(ControlComponentConfig):
    """Placeholder-opponent parameters for combat SFT."""

    _target_: str = (
        "protomotions.envs.battle.virtual_opponent.VirtualOpponentControl"
    )

    # Strike-appropriate engagement range (meters)
    range_min: float = 0.7
    range_max: float = 1.6
    # Bearing jitter around the character's heading (radians)
    bearing_jitter: float = 0.6
    # Gaze direction in the body frame (SOMA faces -y; see BattleControlConfig)
    gaze_forward_axis: tuple = (0.0, -1.0, 0.0)
    # Re-sample the virtual opponent placement every [min, max] steps
    rejitter_steps_min: int = 30
    rejitter_steps_max: int = 90
    # Arena parameters mirrored from BattleControlConfig so the arena obs
    # terms match the battle env's statistics.
    arena_size: float = 7.0

    # Head body for the gaze-based facing reward
    head_body_name: str = "Head"

    # Humanoid key-body template around the virtual root, [K, 3] offsets in
    # the opponent's local frame (order must match the battle
    # key_body_names: Head, LeftHand, RightHand, LeftFoot, RightFoot —
    # index 0 doubles as the virtual opponent's head).
    key_body_template: List[List[float]] = field(
        default_factory=lambda: [
            [0.0, 0.0, 0.65],  # Head (relative to root at ~0.95m)
            [0.05, 0.25, 0.05],  # LeftHand (guard-ish)
            [0.05, -0.25, 0.05],  # RightHand
            [0.0, 0.12, -0.9],  # LeftFoot
            [0.0, -0.12, -0.9],  # RightFoot
        ]
    )


class VirtualOpponentControl(ControlComponent):
    """Synthesizes a BattleContext-compatible placeholder opponent.

    Reads only its ``TaskInputs`` and the robot state the env hands to
    ``reset_rows`` / ``advance``; publishes every ``battle.*`` name (neutral
    fight scalars, the placeholder's pose and key bodies).
    """

    namespaces = ("battle",)

    def __init__(self, config: VirtualOpponentControlConfig, inputs: TaskInputs):
        super().__init__(config, inputs)
        self.config: VirtualOpponentControlConfig = config

        num_envs = inputs.num_envs
        device = inputs.device
        reg = self.state
        identity = torch.tensor([0.0, 0.0, 0.0, 1.0])
        self._opp_pos = reg.add("opp_pos", (3,), torch.float, 0.0)
        self._opp_rot = reg.add("opp_rot", (4,), torch.float, identity)  # w-last
        self._rejitter_at = reg.add("rejitter_at", (), torch.long, 0)
        self._arena_center = reg.add("arena_center", (2,), torch.float, 0.0)
        # The character's head pose, cached from the state the env hands over
        # (publish never reads the robot).
        self._head_pos = reg.add("head_pos", (3,), torch.float, 0.0)
        self._head_rot = reg.add("head_rot", (4,), torch.float, identity)
        self._template = reg.constant(
            "key_body_template",
            torch.tensor(config.key_body_template, dtype=torch.float, device=device),
        )
        self._zeros = reg.constant("zeros", torch.zeros(num_envs, device=device))
        self._ones = reg.constant("ones", torch.ones(num_envs, device=device))
        self._false = reg.constant(
            "false", torch.zeros(num_envs, dtype=torch.bool, device=device)
        )

        from protomotions.envs.battle.hit_state import resolve_body_ids

        self._head_body_id = int(
            resolve_body_ids(
                [config.head_body_name], inputs.robot.kinematic_info.body_names
            )[0]
        )

    def _place_opponent(self, env_ids: Tensor, root_pos: Tensor, root_rot: Tensor):
        """Place the placeholder for ``env_ids`` given their roots (rows aligned)."""
        cfg = self.config
        n = len(env_ids)
        device = self.inputs.device
        gen = self.inputs.generator

        # Bearing of the character's FACE (not calc_heading's +x convention:
        # SOMA faces body-frame -y; +x points out the ear). Compute the yaw of
        # the rotated gaze axis directly.
        gaze_axis = torch.tensor(
            cfg.gaze_forward_axis, dtype=torch.float, device=device
        ).expand(n, 3)
        face_dir = rotations.quat_rotate(root_rot, gaze_axis, True)
        heading = torch.atan2(face_dir[:, 1], face_dir[:, 0])
        bearing = heading + (
            torch.rand(n, device=device, generator=gen) * 2.0 - 1.0
        ) * cfg.bearing_jitter
        rng = cfg.range_min + torch.rand(n, device=device, generator=gen) * (
            cfg.range_max - cfg.range_min
        )

        opp_pos = root_pos.clone()
        opp_pos[:, 0] += torch.cos(bearing) * rng
        opp_pos[:, 1] += torch.sin(bearing) * rng
        self._opp_pos[env_ids] = opp_pos

        # Virtual opponent faces the character
        face_theta = bearing + torch.pi
        axis = torch.zeros(n, 3, device=device)
        axis[:, 2] = 1.0
        self._opp_rot[env_ids] = rotations.quat_from_angle_axis(face_theta, axis, True)

        steps = torch.randint(
            cfg.rejitter_steps_min,
            cfg.rejitter_steps_max + 1,
            (n,),
            device=device,
            generator=gen,
        )
        self._rejitter_at[env_ids] = self.inputs.clock.progress_buf[env_ids] + steps

    def _cache_head(self, state: "RobotState", rows) -> None:
        self._head_pos[rows] = state.rigid_body_pos[:, self._head_body_id]
        self._head_rot[rows] = state.rigid_body_rot[:, self._head_body_id]

    def reset_rows(self, env_ids: Tensor, state: "RobotState") -> None:
        if len(env_ids) == 0:
            return
        super().reset_rows(env_ids, state)
        root_pos, root_rot = state.rigid_body_pos[:, 0], state.rigid_body_rot[:, 0]
        self._place_opponent(env_ids, root_pos, root_rot)
        self._arena_center[env_ids] = root_pos[:, :2]
        self._cache_head(state, env_ids)

    def advance(self, state: "RobotState") -> Dict[str, Tensor]:
        self._cache_head(state, slice(None))
        due = self.inputs.clock.progress_buf >= self._rejitter_at
        env_ids = due.nonzero(as_tuple=False).flatten()
        if len(env_ids) > 0:
            self._place_opponent(
                env_ids,
                state.rigid_body_pos[env_ids, 0],
                state.rigid_body_rot[env_ids, 0],
            )
        return {}

    def publish(self, env_ids: Optional[Tensor]) -> Dict[str, Any]:
        num_envs = self.inputs.num_envs
        opp_rot = self._opp_rot

        # Key bodies: template offsets rotated by the opponent's yaw
        k = self._template.shape[0]
        rot_exp = opp_rot.unsqueeze(1).expand(-1, k, 4).reshape(-1, 4)
        template = self._template.unsqueeze(0).expand(num_envs, -1, -1).reshape(-1, 3)
        key_pos = rotations.quat_rotate(rot_exp, template, True).reshape(
            num_envs, k, 3
        ) + self._opp_pos.unsqueeze(1)

        clock = self.inputs.clock
        time_left = (
            1.0 - clock.progress_buf.float() / max(clock.max_episode_length, 1)
        ).clamp(0.0, 1.0)

        zeros = self._zeros
        return battle_publish(
            {
                "opp_root_pos": self._opp_pos,
                "opp_root_rot": opp_rot,
                "opp_root_vel": torch.zeros_like(self._opp_pos),
                "opp_root_ang_vel": torch.zeros_like(self._opp_pos),
                "opp_key_body_pos": key_pos,
                "opp_key_body_vel": torch.zeros_like(key_pos),
                "head_pos": self._head_pos,
                "head_rot": self._head_rot,
                "opp_head_pos": key_pos[:, 0],
                "health": self._ones,
                "opp_health": self._ones,
                "downed": zeros,
                "opp_downed": zeros,
                "round_time_left": time_left,
                "idle_time": zeros,
                "hit_energy_dealt": zeros,
                "hit_energy_taken": zeros,
                "strike_diversity_bonus": zeros,
                "kick_attempt_bonus": zeros,
                "facing": zeros,
                "facing_delta": zeros,
                "win_signal": zeros,
                "match_ended": self._false,
                "match_terminal": self._false,
                "arena_center": self._arena_center,
                "arena_half_size": self.config.arena_size / 2.0,
            },
            env_ids,
        )


__all__ = ["VirtualOpponentControlConfig", "VirtualOpponentControl"]
