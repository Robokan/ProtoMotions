# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The typed action configuration.

An ``ActionConfig`` binds a pure action function to the parameters it reads,
checked against the function's signature at creation. It replaces the bare
``{"fn": ..., <param>: ...}`` dict: ``apply(action)`` runs the function,
``to(device)`` moves the tensor parameters, and ``tensors()`` / ``constants()``
split them for the ONNX exporter. The ``make_*_action_config`` helpers return
one. The module imports only torch, inspect, functools, dataclasses and the pure
action functions, so it can be imported at module level wherever a config is
declared without a cycle.
"""

import functools
import inspect
from dataclasses import dataclass
from typing import Any, Callable, Dict, Union

import torch
from torch import Tensor

from protomotions.envs.action.action_functions import (
    ActionTransform,
    bm_pd_action,
    build_pd_action_offset_scale,
    normalized_pd_fixed_gains_action,
    passthrough_pd_action,
)


@dataclass
class ActionConfig:
    """A pure action function bound to the parameters it reads.

    ``fn`` is a plain module-level function taking ``action`` first; ``params``
    holds every other argument it needs (tensors and constants). The binding is
    checked against ``fn``'s signature at creation, so a typo or a missing
    parameter fails loudly here instead of at the first step.
    """

    fn: Callable[..., Dict[str, Tensor]]
    params: Dict[str, Union[Tensor, float, int, str, None]]

    def __post_init__(self) -> None:
        # A partial has no __name__; a C/TorchScript callable may have neither
        # name nor qualname; a method or nested function has a dotted qualname;
        # a lambda is named "<lambda>" at any scope. Each hides from a pickle
        # that stores the function by its import path, so refuse them all here.
        name = getattr(self.fn, "__name__", None)
        qualname = getattr(self.fn, "__qualname__", None)
        if (
            isinstance(self.fn, functools.partial)
            or name is None
            or qualname is None
            or qualname != name
            or name == "<lambda>"
        ):
            raise TypeError(
                "ActionConfig.fn must be a plain module-level function "
                "(no partial, no lambda, no method)"
            )
        if "action" in self.params:
            raise ValueError(
                "ActionConfig.params must not contain 'action'; apply() supplies it"
            )
        parameters = inspect.signature(self.fn).parameters
        for key in self.params:
            if key not in parameters:
                raise ValueError(
                    f"action function {self.fn.__name__} has no parameter {key!r}"
                )
        for name, parameter in parameters.items():
            if name == "action" or parameter.kind in (
                inspect.Parameter.VAR_POSITIONAL,
                inspect.Parameter.VAR_KEYWORD,
            ):
                continue
            if parameter.default is inspect.Parameter.empty and name not in self.params:
                raise ValueError(
                    f"ActionConfig for {self.fn.__name__} is missing {name!r}"
                )

    def apply(self, action: Tensor) -> Dict[str, Tensor]:
        """Run the action function on ``action`` and the bound parameters."""
        return self.fn(action=action, **self.params)

    def to(self, device: torch.device) -> "ActionConfig":
        """A copy with every tensor parameter moved to ``device``."""
        moved = {
            key: (value.to(device) if isinstance(value, torch.Tensor) else value)
            for key, value in self.params.items()
        }
        return ActionConfig(fn=self.fn, params=moved)

    def tensors(self) -> Dict[str, Tensor]:
        """The tensor parameters (the exporter registers these as buffers)."""
        return {
            key: value
            for key, value in self.params.items()
            if isinstance(value, torch.Tensor)
        }

    def constants(self) -> Dict[str, Any]:
        """The non-tensor parameters (the exporter bakes these in as constants)."""
        return {
            key: value
            for key, value in self.params.items()
            if not isinstance(value, torch.Tensor)
        }

    @property
    def num_actions(self) -> int:
        """The action width, read off the first 1-D tensor parameter."""
        for value in self.params.values():
            if isinstance(value, torch.Tensor) and value.dim() == 1:
                return value.shape[0]
        raise ValueError(
            f"ActionConfig for {self.fn.__name__} has no 1-D tensor parameter to "
            f"take num_actions from"
        )

    def neutral_command(self) -> Tensor:
        """The reset action: zeros of width ``num_actions`` (today's reset fill)."""
        return torch.zeros(self.num_actions)


def make_pd_action_config(
    robot_config,
    action_transform: ActionTransform = "tanh",
    clamp_value: float = 1.0,
    action_scale: float = 1.0,
) -> ActionConfig:
    """Normalized PD control: bound actions scaled into the per-joint PD range.

    Args:
        robot_config: Robot configuration with kinematic_info and control fields.
        action_transform: How to bound actions - "tanh" (default), "clamp", or None.
        clamp_value: Max absolute action value for clamp mode.
        action_scale: Scale factor beyond the PD range so the motor does not
            lose strength near joint limits.
    """
    lower = robot_config.kinematic_info.dof_limits_lower.clone()
    upper = robot_config.kinematic_info.dof_limits_upper.clone()
    # Per-robot action-scaling ranges (see RobotConfig.action_scaling_limits):
    # an asset may declare a joint as effectively continuous, which would
    # spread the action space over revolutions the robot never uses.
    overrides = getattr(robot_config, "action_scaling_limits", None)
    explicit_mask = None
    if overrides:
        import re as _re

        explicit_mask = torch.zeros(len(lower), dtype=torch.bool)
        for i, joint in enumerate(robot_config.kinematic_info.dof_names):
            for expr, (lo, hi) in overrides.items():
                if _re.fullmatch(expr, joint):
                    lower[i], upper[i] = float(lo), float(hi)
                    explicit_mask[i] = True
                    break
        # Explicit scaling limits are an exact spec of the commandable range,
        # so tanh saturation must land ON them. build_pd_action_offset_scale
        # widens by `action_scale * (high - low)` used as a HALF-range -- at
        # the default 1.0 that DOUBLES the span around the midpoint: ANYmal's
        # knee, specced [-2.93, 0.55] from mocap+-20 deg, was commandable to
        # [-4.67, +2.29] -- hyperextension far past the joint limit, at KP 40.
        # (Measured on anymal_v11; flailing.) The 2x widening exists for
        # limits DERIVED from joint stops, where losing motor authority at
        # the stop is the concern; an explicit mocap-derived spec is the
        # opposite case. 0.5 makes offset +- scale reproduce the spec exactly.
        action_scale = 0.5

    pd_action_offset, pd_action_scale = build_pd_action_offset_scale(
        robot_config.kinematic_info.hinge_axes_map,
        lower,
        upper,
        action_scale,
        torch.device("cpu"),
        explicit_mask=explicit_mask,
    )

    joint_names = robot_config.kinematic_info.dof_names
    control_info = robot_config.control.control_info
    stiffness = torch.tensor(
        [control_info[j].require("stiffness") for j in joint_names],
        dtype=torch.float32,
    )
    damping = torch.tensor(
        [control_info[j].require("damping") for j in joint_names],
        dtype=torch.float32,
    )

    return ActionConfig(
        fn=normalized_pd_fixed_gains_action,
        params={
            "pd_action_offset": pd_action_offset,
            "pd_action_scale": pd_action_scale,
            "stiffness": stiffness,
            "damping": damping,
            "action_transform": action_transform,
            "clamp_value": clamp_value,
        },
    )



def make_multi_robot_pd_action_config(
    robot_config,
    opponent_robot_config,
    num_envs: int,
    action_transform: ActionTransform = "tanh",
    clamp_value: float = 1.0,
    action_scale: float = 1.0,
) -> ActionConfig:
    """Per-SIDE PD action config for cross-morphology battle envs.

    Block A (envs [0..N)) is scaled with the ego robot's PD ranges, block B
    with the opponent robot's, both zero-padded to max(num_actions) -- the
    padded columns are masked by the multi-robot simulator. Offset/scale
    become [2, D] side-pair tensors that normalized_pd_fixed_gains_action
    expands to the live batch, so the config works at ANY num_envs.
    stiffness/damping stay 1-D at side A's values: BUILT_IN_PD control reads
    gains from the per-articulation actuator configs, not from here.
    """
    cfg_a = make_pd_action_config(
        robot_config, action_transform, clamp_value, action_scale
    )
    cfg_b = make_pd_action_config(
        opponent_robot_config, action_transform, clamp_value, action_scale
    )
    pa, pb = cfg_a.params, cfg_b.params
    width = max(pa["pd_action_offset"].shape[0], pb["pd_action_offset"].shape[0])

    def per_side(key):
        out = torch.zeros(2, width, dtype=torch.float32)
        a, b = pa[key], pb[key]
        out[0, : a.shape[0]] = a
        out[1, : b.shape[0]] = b
        return out

    pad_a = width - pa["stiffness"].shape[0]
    params = dict(pa)
    params.update(
        pd_action_offset=per_side("pd_action_offset"),
        pd_action_scale=per_side("pd_action_scale"),
        stiffness=torch.nn.functional.pad(pa["stiffness"], (0, pad_a)),
        damping=torch.nn.functional.pad(pa["damping"], (0, pad_a)),
    )
    return ActionConfig(fn=cfg_a.fn, params=params)

def make_bm_pd_action_config(
    robot_config, effort_fraction: float = 0.25
) -> ActionConfig:
    """BeyondMimic-style PD scaling: ``effort_fraction * effort_limit / stiffness``.

    Unit policy output produces a proportional torque of ``effort_fraction`` of
    the effort limit at the default pose. The offset is ``default_dof_pos``.
    Gains and limits are read through ``ControlInfo.require`` so a missing one
    fails loudly instead of defaulting to a silent constant.
    """
    joint_names = robot_config.kinematic_info.dof_names
    control_info = robot_config.control.control_info
    stiffness = torch.tensor(
        [control_info[j].require("stiffness") for j in joint_names],
        dtype=torch.float32,
    )
    damping = torch.tensor(
        [control_info[j].require("damping") for j in joint_names],
        dtype=torch.float32,
    )
    effort_limit = torch.tensor(
        [control_info[j].require("effort_limit") for j in joint_names],
        dtype=torch.float32,
    )

    if torch.any(stiffness <= 0):
        raise ValueError("BM PD action stiffness must be positive for all joints")

    action_scale = effort_fraction * effort_limit / stiffness
    pd_action_offset = robot_config.default_dof_pos.clone()

    return ActionConfig(
        fn=bm_pd_action,
        params={
            "pd_action_offset": pd_action_offset,
            "action_scale": action_scale,
            "stiffness": stiffness,
            "damping": damping,
        },
    )


def make_passthrough_pd_action_config(robot_config) -> ActionConfig:
    """Passthrough PD: the policy output is the joint position target, no transform."""
    joint_names = robot_config.kinematic_info.dof_names
    control_info = robot_config.control.control_info
    stiffness = torch.tensor(
        [control_info[j].require("stiffness") for j in joint_names],
        dtype=torch.float32,
    )
    damping = torch.tensor(
        [control_info[j].require("damping") for j in joint_names],
        dtype=torch.float32,
    )

    return ActionConfig(
        fn=passthrough_pd_action,
        params={
            "stiffness": stiffness,
            "damping": damping,
        },
    )


__all__ = [
    "ActionConfig",
    "make_bm_pd_action_config",
    "make_passthrough_pd_action_config",
    "make_pd_action_config",
]
