#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
#
# Run the trained Go2 motion tracker in IsaacLab with a SINGLE env (windowed).
#
# Usage:
#   scripts/run_go2_tracker.sh                 # default checkpoint
#   CKPT=results/foo/last.ckpt scripts/run_go2_tracker.sh
#   MOTION=data/motions/go2/foo.pt scripts/run_go2_tracker.sh
#   VENV=/path/to/venv scripts/run_go2_tracker.sh
#   scripts/run_go2_tracker.sh --full-eval     # extra args pass through
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"

source "$REPO/scripts/isaaclab_env.sh"

export DISPLAY="${DISPLAY:-:1}"
export XAUTHORITY="${XAUTHORITY:-/run/user/1000/gdm/Xauthority}"

CKPT="${CKPT:-results/go2_tracker_v1_ported/last.ckpt}"
MOTION="${MOTION:-data/motions/go2/go2_flat_mirrored_balanced.pt}"

python protomotions/inference_agent.py \
    --checkpoint "$CKPT" \
    --motion-file "$MOTION" \
    --simulator isaaclab \
    --num-envs 1 \
    "$@"
