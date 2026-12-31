# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0

"""Cut the frames where Isaac Sim measured any self-overlap out of a clip folder, then write its recipe.

Takes the JSON files check_self_collisions_isaac.py wrote. The clean stretches
on either side of a cut are kept when they last at least two seconds. Weights
are clip length, scaled so walking gets 85% of the samples and standing 15%.

    PYTHONPATH=.:data/scripts python data/scripts/finish_atlas_walk.py \\
        --clips data/motions/atlas_v19_walk --recipe data/atlas_v19_walk_recipe.yaml audit0.json ...
"""
import build_atlas_v18 as B  # noqa: I001

import argparse
import glob
import json
import os

import numpy as np
import torch
from scipy.ndimage import maximum_filter1d

ap = argparse.ArgumentParser()
ap.add_argument("audits", nargs="+")
ap.add_argument("--clips", required=True)
ap.add_argument("--recipe", required=True)
ap.add_argument("--shortest", type=int, default=60)
args = ap.parse_args()

seen = {}
for a in args.audits:
    for f, r in json.load(open(a)).items():
        if f != "_rest":
            seen[os.path.basename(f)] = sorted({t for v in r["pairs"].values() for t, s in v if s < 0})
files = sorted(glob.glob(args.clips + "/*.motion"))
missing = [f for f in files if os.path.basename(f) not in seen]
assert not missing, f"not measured in Isaac Sim: {missing[:3]}"
cut = 0
for f in files:
    hit = seen[os.path.basename(f)]
    if not hit:
        continue
    d = torch.load(f, map_location="cpu", weights_only=False)
    n = len(d["dof_pos"])
    bad = np.zeros(n, int)
    bad[hit] = 1
    parts = B.runs(maximum_filter1d(bad, 5) == 0, args.shortest)
    for i, (a, b) in enumerate(parts):
        part = {k: v[a:b].clone() if torch.is_tensor(v) and v.ndim and len(v) == n else v for k, v in d.items()}
        torch.save(part, f"{f[:-7]}__p{i}.motion")
    kept = sum(b - a for a, b in parts)
    cut += n - kept
    os.remove(f)
    print(f"{os.path.basename(f)[:70]}: kept {kept}/{n} frames in {len(parts)}")

rows = []
for f in sorted(glob.glob(args.clips + "/*.motion")):
    d = torch.load(f, map_location="cpu", weights_only=False)
    p = d["rigid_body_pos"][:, 0, :2].numpy()
    p = p[::15]
    rows.append((f, len(d["dof_pos"]) / 30, np.linalg.norm(np.diff(p, axis=0), axis=1).sum() / (len(d["dof_pos"]) / 30)))
walk = sum(r[1] for r in rows if r[2] >= 0.15)
stand = sum(r[1] for r in rows if r[2] < 0.15)
with open(args.recipe, "w") as out:
    out.write("motions:\n")
    for f, sec, speed in rows:
        w = sec / walk * 85 if speed >= 0.15 else sec / stand * 15
        out.write(f"- file: {os.path.relpath(f, 'data')}\n  weight: {w:.4f}\n")
print(f"{len(rows)} clips: walking {walk / 60:.1f} min, standing {stand / 60:.1f} min "
      f"({sum(r[2] < 0.15 for r in rows)} clips); cut {cut / 30:.0f} s")
