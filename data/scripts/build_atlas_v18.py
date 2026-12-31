# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0

"""Atlas v18: bring the walking back, drop what Atlas cannot balance.

Sources (all read-only; output goes to data/motions/atlas_v18):

  turns  the 41 atlas_v12 walk/jog clips -- the natural retarget, before the
         trajectory optimizer whose corrections read as leg wobble.
  plain  atlas_v3 walks and idles. They were retargeted for the full-size
         robot; the current one is 0.9048 of it, so the same joint angles fit
         exactly once the root path is scaled and set back on the floor.
  fight  the atlas_v17 combat clips, minus the ones out of balance most of
         the time.

Leg overlaps are opened by widening the stance: both hips abduct by the same
d(t), the ankles counter-roll so the soles stay flat. d(t) is the smallest
envelope that clears the legs, eased in and out over about a second, so there
is nothing fast enough to read as wobble. The root then moves by what the
lowest sole moved, so ground contact is the source clip's, frame by frame.
Where the legs truly cross, widening makes it worse; those frames are cut out.

Velocities are central differences of the final poses. The stored ones were
one-sided (joints) and biased (bodies), i.e. inconsistent with the motion the
clip shows in a way a simulated robot never is.

"Unbalanced" is the share of frames whose balance point (ZMP of the smoothed
centre of mass) lies over 10 cm outside everything that touches the floor.

    PYTHONPATH=. python data/scripts/build_atlas_v18.py
"""
import os

os.environ["OMP_NUM_THREADS"] = "1"

import argparse  # noqa: E402
import glob  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
from multiprocessing import Pool  # noqa: E402

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy.ndimage import gaussian_filter1d, maximum_filter1d  # noqa: E402
from scipy.spatial import ConvexHull  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

torch.set_num_threads(1)
FPS = 30.0
M = mujoco.MjModel.from_xml_path("protomotions/data/assets/mjcf/atlas.xml")
D = mujoco.MjData(M)
BODIES = [M.body(i).name for i in range(1, M.nbody)]
JOINTS = [M.joint(j).name for j in range(M.njnt) if M.jnt_type[j] != 0]
QADR = np.array([M.jnt_qposadr[M.joint(n).id] for n in JOINTS])
LIM = np.array([M.jnt_range[M.joint(n).id] for n in JOINTS])
HIP_L, HIP_R, ROLL_L, ROLL_R = (
    JOINTS.index(n)
    for n in ("Leg_3_L_Joint", "Leg_3_R_Joint", "Foot_L_Roll", "Foot_R_Roll")
)
PLAIN_SKIP = re.compile(
    "stairs|ladder|all_fours|dance|table|bend_down|crawl|lying|crouch|sit|item|pick"
)


def _name(g):
    return M.body(M.geom_bodyid[g]).name


SOLID = [g for g in range(M.ngeom) if M.geom_contype[g] and M.geom_bodyid[g] > 0]
LEG = [g for g in SOLID if _name(g).startswith(("Leg", "Foot", "Ankle"))]
LEFT = [g for g in LEG if _name(g).endswith("L")]
RIGHT = [g for g in LEG if _name(g).endswith("R")]


def _points(g):
    s, t = M.geom_size[g], M.geom_type[g]
    if t == mujoco.mjtGeom.mjGEOM_MESH:
        k = M.geom_dataid[g]
        v = M.mesh_vert[M.mesh_vertadr[k] : M.mesh_vertadr[k] + M.mesh_vertnum[k]]
        return v[ConvexHull(v).vertices]
    half = s if t == mujoco.mjtGeom.mjGEOM_BOX else [s[0], s[0], s[0] + s[1] * (t == 3)]
    grid = np.array([[a, b, c] for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)])
    return grid * np.asarray(half)


POINTS = {g: _points(g) for g in SOLID}
FEET = {s: [g for g in LEG if _name(g) in ("Foot_" + s, "Ankle_" + s)] for s in "LR"}


def pose(pos, quat, dof):
    D.qpos[:3] = pos
    D.qpos[3:7] = quat[[3, 0, 1, 2]]
    D.qpos[QADR] = dof
    mujoco.mj_kinematics(M, D)


def leg_gap(cap=0.05):
    buf = np.zeros(6)
    for a in LEFT:
        for b in RIGHT:
            far = np.linalg.norm(D.geom_xpos[a] - D.geom_xpos[b])
            if far - M.geom_rbound[a] - M.geom_rbound[b] < cap:
                cap = min(cap, mujoco.mj_geomDistance(M, D, a, b, cap, buf))
    return cap


def world(g):
    return POINTS[g] @ D.geom_xmat[g].reshape(3, 3).T + D.geom_xpos[g]


def gaps(pos, quat, dof):
    out = np.zeros(len(dof))
    for i in range(len(dof)):
        pose(pos[i], quat[i], dof[i])
        out[i] = leg_gap()
    return out


def soles(pos, quat, dof):
    """Lowest point of each foot, per frame."""
    out = np.zeros((len(dof), 2))
    for i in range(len(dof)):
        pose(pos[i], quat[i], dof[i])
        for j, s in enumerate("LR"):
            out[i, j] = min(world(g)[:, 2].min() for g in FEET[s])
    return out


def lowest(pos, quat, dof):
    out = np.zeros(len(dof))
    for i in range(len(dof)):
        pose(pos[i], quat[i], dof[i])
        out[i] = min(world(g)[:, 2].min() for g in SOLID)
    return out


def unbalanced(pos, quat, dof):
    n = len(dof)
    com, box = np.zeros((n, 3)), np.full((n, 4), np.nan)
    for i in range(n):
        pose(pos[i], quat[i], dof[i])
        mujoco.mj_comPos(M, D)
        com[i] = D.subtree_com[1]
        p = np.concatenate([world(g) for g in SOLID])
        p = p[p[:, 2] < 0.04]
        if len(p):
            box[i] = [*p[:, :2].min(0), *p[:, :2].max(0)]
    k = np.array([1, 2, 3, 2, 1]) / 9
    com = np.stack([np.convolve(com[:, i], k, "valid") for i in range(3)], 1)
    box, acc, c = box[3:-3], np.diff(com, 2, axis=0) * FPS**2, com[1:-1]
    up = acc[:, 2] + 9.81
    ok = (up > 3) & ~np.isnan(box[:, 0])
    zmp = c[:, :2] - c[:, 2:] * acc[:, :2] / np.where(up > 3, up, 3)[:, None]
    out = np.maximum(box[:, :2] - zmp, zmp - box[:, 2:]).max(1)
    return float((out[ok] > 0.10).mean()) if ok.any() else 1.0


def widen(pos, quat, dof, limit_deg=4.0, ease=12):
    """Returns (pos, dof, widening in rad per frame, final gap per frame)."""
    gap = gaps(pos, quat, dof)
    d, q = np.zeros(len(dof)), dof
    for _ in range(14):
        bad = gap < 0.0
        if not bad.any():
            break
        need = np.where(bad, np.radians(0.35 + 60 * np.clip(-gap, 0, 0.05)), 0.0)
        need = gaussian_filter1d(
            maximum_filter1d(need, 2 * ease + 1), ease / 2, mode="nearest"
        )
        d = np.minimum(d + need, np.radians(limit_deg))
        q = dof.copy()
        q[:, HIP_L] += d
        q[:, HIP_R] += d
        q[:, ROLL_L] -= d
        q[:, ROLL_R] -= d
        q = np.clip(q, LIM[:, 0], LIM[:, 1])
        gap = gaps(pos, quat, q)
    if d.max() > 0:
        before, after = soles(pos, quat, dof).min(1), soles(pos, quat, q).min(1)
        pos = pos.copy()
        pos[:, 2] += before - after  # lowest sole back to exactly where it was
    return pos, q, d, gap


def runs(keep, shortest):
    edge = np.flatnonzero(np.diff(np.r_[0, keep.astype(int), 0]))
    return [(a, b) for a, b in zip(edge[::2], edge[1::2]) if b - a >= shortest]


def central(x):
    v = np.empty_like(x)
    v[1:-1] = (x[2:] - x[:-2]) * FPS / 2
    v[0], v[-1] = (x[1] - x[0]) * FPS, (x[-1] - x[-2]) * FPS
    return v


def spin(q):
    n, b = q.shape[:2]
    out = np.empty((n, b, 3))
    lo, hi = np.r_[0, np.arange(n - 2), n - 2], np.r_[1, np.arange(2, n), n - 1]
    step = (
        Rotation.from_quat(q[hi].reshape(-1, 4))
        * Rotation.from_quat(q[lo].reshape(-1, 4)).inv()
    ).as_rotvec()
    out[:] = step.reshape(n, b, 3) * FPS / (hi - lo)[:, None, None]
    return out


def write(path, src, pos, quat, dof):
    n = len(dof)
    X, Q = np.zeros((n, len(BODIES), 3)), np.zeros((n, len(BODIES), 4))
    for i in range(n):
        pose(pos[i], quat[i], dof[i])
        X[i], Q[i] = D.xpos[1:], D.xquat[1:][:, [1, 2, 3, 0]]
    X += 0.0
    V = central(X)
    low = soles(pos, quat, dof)
    contacts = np.zeros((n, len(BODIES)))
    for j, s in enumerate("LR"):
        f = BODIES.index("Foot_" + s)
        contacts[:, f] = (low[:, j] < 0.02) & (np.linalg.norm(V[:, f], axis=1) < 0.4)
    f32 = lambda a: torch.from_numpy(np.ascontiguousarray(a)).float()  # noqa: E731
    torch.save(
        {
            "state_conversion": src["state_conversion"],
            "fps": src["fps"],
            "dof_pos": f32(dof),
            "dof_vel": f32(central(dof)),
            "rigid_body_pos": f32(X),
            "rigid_body_rot": f32(Q),
            "rigid_body_vel": f32(V),
            "rigid_body_ang_vel": f32(spin(Q)),
            "rigid_body_contacts": f32(contacts),
        },
        path,
    )


def build(job):
    kind, path, out_dir, speed_limit = job
    src = torch.load(path, map_location="cpu", weights_only=False)
    dof = src["dof_pos"].numpy().astype(float)
    pos = src["rigid_body_pos"][:, 0].numpy().astype(float)
    quat = src["rigid_body_rot"][:, 0].numpy().astype(float)
    r = dict(kind=kind, file=path, out=[], n=len(dof))
    if float(src["fps"]) != FPS or len(dof) < 45:
        return {**r, "why": "too short or not 30 fps"}
    if kind == "plain":
        pos = pos * 0.9048
        pos[:, 2] -= np.percentile(lowest(pos, quat, dof), 5)
        if (np.abs(np.diff(dof, axis=0)) * FPS / speed_limit).max() > 1:
            return {**r, "why": "joint faster than its motor"}
        low = lowest(pos, quat, dof)
        if np.percentile(low, 98) < 0.05:  # never airborne: any height is drift
            pos[:, 2] -= gaussian_filter1d(low, 3, mode="nearest")
        low = soles(pos, quat, dof).min(1)
        if low.min() < -0.01 or np.median(low) > 0.01:
            return {**r, "why": "feet not on the floor"}
    r["unbalanced"] = unbalanced(pos, quat, dof)
    if r["unbalanced"] > {"plain": 0.20, "turns": 0.60, "fight": 0.50}[kind]:
        return {**r, "why": "out of balance"}
    sole0, gap0 = soles(pos, quat, dof).min(1), gaps(pos, quat, dof)
    r["gap_before"] = float(gap0.min())
    parts = [(0, len(dof))]
    if kind != "fight" and gap0.min() < 0:
        P, q, d, gap = widen(pos, quat, dof)
        if gap.min() < -0.005:  # legs truly cross: cut those moments instead
            if kind == "plain":
                return {**r, "why": "legs cross"}
            keep = ~(maximum_filter1d((gap0 < -0.02).astype(int), 13) > 0)
            parts, r["cut"] = runs(keep, 45), int((~keep).sum())
            fixed = []
            for a, b in parts:
                P2, q2, d2, g2 = widen(pos[a:b], quat[a:b], dof[a:b])
                if g2.min() >= -0.005:
                    fixed.append((a, b, P2, q2, d2, g2))
        else:
            step = np.abs(np.diff(P[:, 2] - pos[:, 2])).max()
            if kind == "plain" and step > 0.004:
                return {**r, "why": "body would jump when widened"}
            fixed = [(0, len(dof), P, q, d, gap)]
    else:
        fixed = [(a, b, pos, dof, np.zeros(b - a), gap0) for a, b in parts]
    if not fixed:
        return {**r, "why": "nothing left after cutting"}
    r.update(gap_after=min(float(f[5].min()) for f in fixed), widen_deg=0.0, sink=0.0, rise=0.0)
    speed = np.linalg.norm(np.diff(pos[:, :2], axis=0), axis=1).mean() * FPS
    r["speed"] = float(speed)
    for i, (a, b, P, q, d, _) in enumerate(fixed):
        change = soles(P, quat[a:b], q).min(1) - sole0[a:b]
        r["widen_deg"] = max(r["widen_deg"], float(np.degrees(d.max())))
        r["sink"], r["rise"] = min(r["sink"], float(change.min())), max(r["rise"], float(change.max()))
        stem = os.path.basename(path)[:-7] + (f"__p{i}" if len(fixed) > 1 else "")
        out = os.path.join(out_dir, stem + ".motion")
        write(out, src, P, quat[a:b], q)
        r["out"].append([out, int(b - a)])
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="data/motions/atlas_v18")
    ap.add_argument("--recipe", default="data/atlas_v18_recipe.yaml")
    ap.add_argument("--report", default="data/atlas_v18_report.json")
    ap.add_argument("--workers", type=int, default=48)
    # Share of clip draws per kind (the motion lib draws clips by weight alone,
    # whatever their length, so within a kind the weight follows the length).
    ap.add_argument("--shares", default="fight=0.45,turns=0.2,plain=0.25,stand=0.1")
    args = ap.parse_args()
    from protomotions.robot_configs.factory import robot_config

    info = robot_config("atlas").control.control_info
    limit = np.array([info[n].velocity_limit or np.inf for n in JOINTS])
    os.makedirs(args.out_dir, exist_ok=False)
    loco = re.compile("walk|jog")
    jobs = [("turns", f) for f in glob.glob("data/motions/atlas_v12/*.motion") if loco.search(f)]
    jobs += [("fight", f) for f in glob.glob("data/motions/atlas_v17/*.motion") if not loco.search(os.path.basename(f))]
    jobs += [
        ("plain", f)
        for f in glob.glob("data/motions/atlas_v3/*.motion")
        if re.search("walk|jog|idle|stand", os.path.basename(f))
        and not PLAIN_SKIP.search(os.path.basename(f))
    ]
    # Some v3 walks are older conversions of the v12 ones; keep only the newer.
    newer = {os.path.basename(f) for k, f in jobs if k != "plain"}
    jobs = [(k, f) for k, f in jobs if k != "plain" or os.path.basename(f) not in newer]
    jobs = [(k, f, args.out_dir, limit) for k, f in sorted(jobs)]
    with Pool(args.workers) as pool:
        report = pool.map(build, jobs, chunksize=2)
    names = [o for r in report for o, _ in r["out"]]
    assert len(names) == len(set(names)), "two clips were written to one file"
    json.dump(report, open(args.report, "w"), indent=1, default=float)
    share = {k: float(v) for k, v in (s.split("=") for s in args.shares.split(","))}
    group = {k: [] for k in share}
    for r in report:
        k = "stand" if r["kind"] == "plain" and r.get("speed", 1) < 0.2 else r["kind"]
        group[k] += r["out"]
    total = {k: sum(n for _, n in v) for k, v in group.items()}
    with open(args.recipe, "w") as f:
        f.write("motions:\n")
        for k, clips in group.items():
            for path, n in sorted(clips):
                f.write(f"- file: {os.path.relpath(path, 'data')}\n  weight: {share[k] * n / total[k] * 100:.4f}\n")
    for k in group:
        print(f"{k:6s} clips {len(group[k]):3d}  {total[k] / FPS / 60:5.1f} min")


if __name__ == "__main__":
    main()
