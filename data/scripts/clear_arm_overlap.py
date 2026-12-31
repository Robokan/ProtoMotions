# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0

"""Lift Atlas's arms and chin out of its own body.

Each arm swings outward at the shoulder by the smallest slow envelope d(t) that
clears everything it touches, eased in and out over about a second -- the arm
version of the stance widening in build_atlas_v18.py. Where the chin sinks into
the chest the head eases back to level the same way. Nothing else moves, so
legs, root, and ground contact stay exactly as they were.

A clip whose arms or head cannot be cleared this way (hands meant to touch) is
reported and not written. Leg contacts are only reported: nothing here moves
them. MuJoCo guides the search; the verdict is PhysX's: run check_self_collisions_isaac.py on the result.

    PYTHONPATH=.:data/scripts python data/scripts/clear_arm_overlap.py \\
        --recipe data/atlas_v18_walk_recipe.yaml --out-dir data/motions/atlas_v18_walk
"""
import build_atlas_v18 as B  # noqa: I001  (pins BLAS threads before numpy)

import argparse
import itertools
import json
import os
from collections import Counter

import mujoco
import numpy as np
import torch
import yaml
from scipy.ndimage import gaussian_filter1d, maximum_filter1d

M, D = B.M, B.D
HEAD = [B.JOINTS.index(n) for n in ("Neck_2_Joint", "Head_Joint")]
ABDUCT = {s: B.JOINTS.index(f"Arm_3_{s}_Joint") for s in "LR"}
GEOMS = {}
for g in B.SOLID:
    GEOMS.setdefault(M.geom_bodyid[g], []).append(g)


def side(b):
    n = M.body(b).name
    if n.startswith(("Neck", "Head")):
        return "H"
    return n[-1] if n.startswith(("Arm", "Hand")) else None


def rest():
    B.pose(np.array([0, 0, 1.0]), np.array([0, 0, 0, 1.0]), np.zeros(len(B.JOINTS)))


def outward():
    """Sign of each shoulder joint that takes the hand away from the body."""
    out = {}
    for s, j in ABDUCT.items():
        hand, x = M.body("Hand1_" + s).id, []
        for a in (0.0, 0.1):
            rest()
            D.qpos[B.QADR[j]] = a
            mujoco.mj_kinematics(M, D)
            x.append(abs(D.xpos[hand, 0]))
        out[s] = float(np.sign(x[1] - x[0]))
    return out


def body_pairs():
    """Body pairs PhysX can report: not a parent and child, apart at rest."""
    rest()
    out, buf = [], np.zeros(6)
    for a, b in itertools.combinations(GEOMS, 2):
        if a in (M.body_parentid[b], b) or b == M.body_parentid[a]:
            continue
        gap = min(mujoco.mj_geomDistance(M, D, x, y, 0.1, buf) for x in GEOMS[a] for y in GEOMS[b])
        if gap > 0.001:
            out.append((a, b, side(a), side(b)))
    return out


PAIRS, SIGN = body_pairs(), outward()


def measure(pos, quat, dof, cap=0.02):
    """Closest gap per frame for the left arm, right arm, head and legs."""
    gap = np.full((len(dof), 4), cap)
    pair, buf = {}, np.zeros(6)
    for t in range(len(dof)):
        B.pose(pos[t], quat[t], dof[t])
        for a, b, sa, sb in PAIRS:
            for x in GEOMS[a]:
                for y in GEOMS[b]:
                    far = np.linalg.norm(D.geom_xpos[x] - D.geom_xpos[y])
                    if far - M.geom_rbound[x] - M.geom_rbound[y] >= cap:
                        continue
                    d = mujoco.mj_geomDistance(M, D, x, y, cap, buf)
                    if d >= cap:
                        continue
                    # A hand at the face is the arm's to move, not the head's.
                    for c in ({sa, sb} & {"L", "R"}) or ({sa, sb} & {"H"}) or {None}:
                        k = {"L": 0, "R": 1, "H": 2, None: 3}[c]
                        gap[t, k] = min(gap[t, k], d)
                    if d < 0.002:
                        key = M.body(a).name + "|" + M.body(b).name
                        pair[key] = pair.get(key, 0) + 1
    return gap, pair


def lift(pos, quat, dof, margin, limit_deg, ease=12, rounds=16):
    d, q = np.zeros((len(dof), 3)), dof  # shoulder L, R in rad; head share 0-1
    for _ in range(rounds):
        gap, pair = measure(pos, quat, q)
        bad = gap[:, :3] < margin
        if not bad.any():
            break
        for k in range(3):
            need = np.where(
                bad[:, k], np.radians(0.5 + 90 * np.clip(margin - gap[:, k], 0, 0.1)), 0.0
            )
            need = gaussian_filter1d(
                maximum_filter1d(need, 2 * ease + 1), ease / 2, mode="nearest"
            )
            top = np.radians(limit_deg) if k < 2 else 1.0
            d[:, k] = np.minimum(d[:, k] + need * (1 if k < 2 else 8), top)
        q = dof.copy()
        q[:, HEAD] *= 1 - d[:, 2:]
        for k, s in enumerate("LR"):
            j = ABDUCT[s]
            q[:, j] = np.clip(q[:, j] + SIGN[s] * d[:, k], *B.LIM[j])
    gap, pair = measure(pos, quat, q)
    return q, d, gap, pair


def job(a):
    path, out, margin, limit = a
    src = torch.load(path, map_location="cpu", weights_only=False)
    dof = src["dof_pos"].numpy().astype(float)
    pos = src["rigid_body_pos"][:, 0].numpy().astype(float)
    quat = src["rigid_body_rot"][:, 0].numpy().astype(float)
    q, d, gap, pair = lift(pos, quat, dof, margin, limit)
    ok = bool(gap[:, :3].min() > 0.002)
    if ok:
        B.write(out, src, pos, quat, q)
    return dict(
        source=path, file=out if ok else None, n=len(dof), gap_cm=float(gap[:, :3].min() * 100), leg_gap_cm=float(gap[:, 3].min() * 100),
        lift_deg=float(np.degrees(d[:, :2].max())), mean_deg=float(np.degrees(d[:, :2].mean())),
        fastest_deg_s=float(np.degrees(np.abs(np.diff(d[:, :2], axis=0)).max() * 30)), stuck=pair,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recipe", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--report", default="data/atlas_v18_walk_arms.json")
    ap.add_argument("--margin", type=float, default=0.006)
    ap.add_argument("--limit-deg", type=float, default=25.0)
    ap.add_argument("--workers", type=int, default=56)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=False)
    clips = ["data/" + m["file"] for m in yaml.safe_load(open(args.recipe))["motions"]]
    clips.sort(key=os.path.getsize, reverse=True)
    jobs = [(c, os.path.join(args.out_dir, os.path.basename(c)), args.margin, args.limit_deg) for c in clips]
    with B.Pool(args.workers) as pool:
        res = list(pool.imap_unordered(job, jobs))
    json.dump(res, open(args.report, "w"), indent=1)
    ok = [r for r in res if r["file"]]
    pick = lambda k: np.round(np.percentile([r[k] for r in ok], [50, 90, 100]), 1)  # noqa: E731
    print(f"{len(ok)}/{len(res)} clips clear, {sum(r['n'] for r in ok) / 1800:.1f} min")
    print("shoulder lift, deg (median, 90%, max):", pick("lift_deg"), "| speed deg/s:", pick("fastest_deg_s"))
    print("not cleared:")
    for r in sorted((r for r in res if not r["file"]), key=lambda r: -r["gap_cm"]):
        print(f"  {r['gap_cm']:6.2f} cm lift {r['lift_deg']:3.0f}  {Counter(r['stuck']).most_common(3)}  {os.path.basename(r['source'])[:70]}")


if __name__ == "__main__":
    main()
