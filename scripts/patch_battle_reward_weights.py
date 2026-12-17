#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0

"""Set battle reward weights on a run's resolved config bundle.

RESUME reads the run's ``resolved_configs.json``, not the experiment file, so
an existing run's weights can only be changed here.

TWO THINGS THIS GETS RIGHT, both learned the hard way:

1. Weights live in ``component.meta.weight`` (a frozen ``RewardMeta``; the
   patch swaps in a new one). Setting ``component.weight`` creates an
   attribute nothing reads, so such a patch silently no-ops (cost a weekend,
   2026-08). A weight of 0 is a deleted term (RewardMeta refuses it): the
   patch removes the component instead.

2. Verification reloads from disk AND diffs against
   ``default_battle_reward_components``. Confirming a value is merely *live*
   catches typos but not wrong numbers -- battle_win sat at 50 against a
   documented default of 500 for a 7-day run because "it's in the config" was
   the only check performed (2026-09-02).

    python scripts/patch_battle_reward_weights.py <run_dir>                 # report
    python scripts/patch_battle_reward_weights.py <run_dir> --sync-defaults --apply
    python scripts/patch_battle_reward_weights.py <run_dir> --set battle_win=500 --apply
"""

import argparse
import dataclasses
from pathlib import Path

from protomotions.envs.battle.factories import default_battle_reward_components
from protomotions.utils.experiment_configs import (
    BUNDLE_FILENAME,
    load_experiment_configs,
    save_experiment_configs,
)


def _weight(component):
    meta = getattr(component, "meta", None)
    return None if meta is None else meta.weight


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--set", nargs="*", default=[], metavar="NAME=VALUE")
    ap.add_argument("--sync-defaults", action="store_true",
                    help="set every weight to its factory default")
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()

    overrides = {}
    for item in args.set:
        k, v = item.split("=", 1)
        overrides[k] = float(v)

    default_components = default_battle_reward_components(1.0)
    defaults = {k: _weight(v) for k, v in default_components.items()}

    run = Path(args.run_dir)
    path = run / BUNDLE_FILENAME
    if not path.exists():
        raise SystemExit(f"no {BUNDLE_FILENAME} under {run}")

    configs = load_experiment_configs(path)
    comps = configs.env.reward_components
    changes = []
    for name, comp in list(comps.items()):
        cur = _weight(comp)
        want = overrides.get(name)
        if want is None and args.sync_defaults:
            want = defaults.get(name)
        if want is None or cur == want:
            continue
        changes.append((name, cur, want))
        if args.apply:
            if want == 0.0:
                del comps[name]
            else:
                comp.meta = dataclasses.replace(comp.meta, weight=want)

    if args.sync_defaults:
        # A deleted (zero-weighted) default term comes back at its default.
        for name, comp in default_components.items():
            if name not in comps:
                changes.append((name, 0.0, defaults[name]))
                if args.apply:
                    comps[name] = comp

    print(f"\n{path.name}:")
    if not changes:
        print("  no changes needed")
    for name, cur, want in changes:
        print(f"  {name:26s} {cur:9.1f} -> {want:9.1f}"
              + ("" if args.apply else "   (dry run)"))
    if not args.apply:
        return

    save_experiment_configs(configs, run)

    # Reload from disk and audit against the factory defaults.
    live = load_experiment_configs(path).env.reward_components
    print("  verified on reload:")
    bad = 0
    for name in sorted(defaults):
        if name not in live:
            print(f"    {name:26s} MISSING from run"); bad += 1
            continue
        got = _weight(live[name])
        dflt = defaults[name]
        mark = "" if got == dflt else f"  <-- differs from default {dflt:.1f}"
        if got != dflt:
            bad += 1
        print(f"    {name:26s} {got:9.1f}{mark}")
    # A deliberate divergence is fine, but it must be visible.
    print(f"  {bad} weight(s) differ from factory defaults"
          + (" -- confirm each is intentional" if bad else ""))


if __name__ == "__main__":
    main()
