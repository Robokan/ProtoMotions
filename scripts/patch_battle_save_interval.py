#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0

"""Set save_last_checkpoint_every on a run's resolved config bundle.

RESUME reads the run's ``resolved_configs.json``, never the experiment file, so
this is the only way to change the cadence for an existing run without starting
a new one. (Inference derives its view from the same bundle at load, so there is
no second file to patch.)

Verification reloads the bundle from disk and reports the value the trainer
will actually read -- re-reading an in-memory object proves nothing.

    python scripts/patch_battle_save_interval.py <run_dir> --epochs 240
"""

import argparse
from pathlib import Path

from protomotions.utils.experiment_configs import (
    BUNDLE_FILENAME,
    load_experiment_configs,
    save_experiment_configs,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--epochs", type=int, required=True,
                    help="write last.ckpt every N epochs")
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()

    run = Path(args.run_dir)
    path = run / BUNDLE_FILENAME
    if not path.exists():
        raise SystemExit(f"no {BUNDLE_FILENAME} under {run}")

    configs = load_experiment_configs(path)
    before = getattr(configs.agent, "save_last_checkpoint_every", None)
    if not args.apply:
        print(f"{path.name}: save_last_checkpoint_every {before} -> {args.epochs} (dry run)")
        return
    configs.agent.save_last_checkpoint_every = args.epochs
    save_experiment_configs(configs, run)

    reloaded = load_experiment_configs(path)
    got = getattr(reloaded.agent, "save_last_checkpoint_every", None)
    assert got == args.epochs, f"patch did not persist: {got!r}"
    print(f"{path.name}: save_last_checkpoint_every {before} -> {got} (verified on reload)")


if __name__ == "__main__":
    main()
