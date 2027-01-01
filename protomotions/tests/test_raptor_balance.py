# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
"""The raptors' hinge stacks are converted, and clips can be balanced."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from protomotions.robot_configs.factory import robot_config

ROOT = Path(__file__).resolve().parents[2]


def _tool():
    path = ROOT / "data/scripts/balance_motions.py"
    spec = importlib.util.spec_from_file_location("balance_motions", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("name", ["raptor", "utahraptor"])
def test_raptor_hinge_stacks_use_the_rotvec_adapter(name):
    assert robot_config(name).control.hinge_triplet_rotvec_adapter


def test_lunge_past_the_feet_is_balanced_with_the_feet_kept():
    tool = _tool()
    body = tool.Body("raptor")
    T, fps = 45, 30.0
    q = np.zeros((T, body.m.nq))
    q[:, 3] = 1.0
    q[:, 2] = body.m.body_pos[1, 2] - 0.03
    q[:, 1] = -0.10 * np.sin(np.pi * np.arange(T) / (T - 1)) ** 2
    # Plant the feet where the standing pose has them.
    still = q.copy()
    still[:, 1] = 0.0
    tool.leg_ik(body, q, still, tool.toe_goals(body, still))
    q, air = tool.put_on_floor(body, q, fps)
    assert not air.any()
    planted = tool.contacts(body, body.sweep(q)[2], air)
    before = tool.summary(body, tool.dynamics(body, q, fps, planted))
    out, _, miss = tool.balance(body, q, fps, 6, planted, 0.08)
    after = tool.summary(body, tool.dynamics(body, out, fps, planted))
    assert before["bad"] > 15
    assert after["bad"] < 5
    assert miss.max() < 0.005


def test_nearest_in_hull():
    tool = _tool()
    square = np.array([[0.0, 0], [1, 0], [1, 1], [0, 1]])
    assert np.allclose(tool.nearest_in_hull(square, np.array([0.5, 0.5])), [0.5, 0.5])
    assert np.allclose(tool.nearest_in_hull(square, np.array([2.0, 0.5])), [1, 0.5])
