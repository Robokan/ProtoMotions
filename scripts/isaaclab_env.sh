# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
#
# Source this, don't run it: activates the IsaacLab environment (Isaac Sim 6.2 /
# IsaacLab 3.0.0) for the other scripts and sets PY to its python.
#
# VENV=/path/to/venv overrides the default, .venv-isaacsim62 next to the repo.

VENV="${VENV:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/.venv-isaacsim62}"
if [ ! -x "$VENV/bin/python" ]; then
    echo "ERROR: no IsaacLab environment at $VENV" >&2
    echo "Install it (docs/source/getting_started/installation.rst) or set VENV=/path/to/venv." >&2
    exit 1
fi
source "$VENV/bin/activate"
PY="$VENV/bin/python"
export OMNI_KIT_ACCEPT_EULA=YES

# On arm64 the system OpenMP library has to be loaded first.
if [ "$(uname -m)" = "aarch64" ]; then
    export LD_PRELOAD="/lib/aarch64-linux-gnu/libgomp.so.1${LD_PRELOAD:+:$LD_PRELOAD}"
fi
