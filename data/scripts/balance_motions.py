# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
"""Make hand-animated biped clips dynamically balanced.

An animator never has to obey gravity, so these clips ask for ground forces
the feet cannot give: the zero-moment point (ZMP, where the net ground push
must act) lies outside the planted feet, which means the real body would tip.
No policy can reproduce that, and the AMP/ASE discriminator separates on it.

Per clip this alternates, for a few rounds:

  1. Full-body ZMP from the robot's own masses and inertias, including the
     angular momentum of neck, tail and limbs.
  2. A smooth root offset that pulls the ZMP back inside the planted feet, and
     in flight pulls the centre of mass onto a ballistic arc (linear least
     squares over the whole clip).
  3. Leg IK that puts both toe bases back where the animator had them, so
     footfalls and stride are kept.

If a clip is still unbalanced it is retried at a slower tempo (acceleration
falls with the square of speed); clips with a real flight phase are not slowed,
because gravity fixes how long a jump lasts. Upper-body joints never change.

A clip passes when the ZMP is outside the feet at most 10% of the time and the
feet, leg speed and leg pose stayed close to the animation. The rest go to
<out-dir>_still_bad (a sibling folder, because motion_lib.py packs subfolders
too) and should not be trained on as they are.

    python data/scripts/balance_motions.py --robot utahraptor \
        --in-dir data/motions/utahraptor_froude \
        --out-dir data/motions/utahraptor_balanced
    python data/scripts/balance_motions.py --robot utahraptor \
        --in-dir data/motions/utahraptor_balanced        # report only
"""

import argparse
import csv
import glob
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco
import numpy as np
import torch
from scipy.signal import savgol_filter
from scipy.spatial import ConvexHull

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

G = 9.81
# Lengths below are for the 0.51 m-hip raptor and scale with hip height.
REF_HEIGHT = 0.51
CONTACT_HEIGHT = 0.025
OUTSIDE = 0.03  # a frame is unbalanced when the ZMP is further out than this
LEG_BODIES = ("UpLeg", "Leg", "Foot", "ToeBase")


class Body:
    """Robot model plus the index tables the solver needs."""

    def __init__(self, robot):
        self.m = mujoco.MjModel.from_xml_path(
            str(REPO / f"protomotions/data/assets/mjcf/{robot}.xml")
        )
        self.d = mujoco.MjData(self.m)
        m = self.m
        mujoco.mj_kinematics(m, self.d)
        self.scale = float(self.d.xpos[1, 2]) / REF_HEIGHT
        self.mass = m.body_mass[1:].copy()
        self.total = self.mass.sum()
        self.legs = []
        for side in ("Left", "Right"):
            dofs = [
                m.joint(f"{side}{b}_{a}").dofadr[0] for b in LEG_BODIES for a in "xyz"
            ]
            self.legs.append((m.body(f"{side}ToeBase").id, np.array(dofs)))
        self.foot_geoms = [
            i
            for i in range(m.ngeom)
            if any(k in m.body(m.geom_bodyid[i]).name for k in ("Foot", "Toe"))
        ]
        self.lo, self.hi = m.jnt_range[1:, 0], m.jnt_range[1:, 1]

    def sweep(self, qpos):
        """Body CoM positions, world inertias/rotations and foot points."""
        m, d = self.m, self.d
        T, nb = len(qpos), m.nbody - 1
        com, rot = np.zeros((T, nb, 3)), np.zeros((T, nb, 3, 3))
        pts = np.zeros((T, 2 * len(self.foot_geoms), 3))
        g = self.foot_geoms
        for t in range(T):
            d.qpos[:] = qpos[t]
            mujoco.mj_kinematics(m, d)
            com[t], rot[t] = d.xipos[1:], d.ximat[1:].reshape(nb, 3, 3)
            ax = d.geom_xmat[g].reshape(-1, 3, 3)[:, :, 2] * m.geom_size[g, 1:2]
            low = np.array([0, 0, 1]) * m.geom_size[g, 0:1]
            pts[t] = np.concatenate(
                [d.geom_xpos[g] + ax - low, d.geom_xpos[g] - ax - low]
            )
        return com, rot, pts


def smooth(x, fps, deriv):
    w = min(7, (len(x) - 1) // 2 * 2 + 1)
    return savgol_filter(x, w, 3, deriv=deriv, delta=1 / fps, axis=0)


def real_flight(body, qpos, fps, low):
    """Frames where the animal has truly left the floor.

    A clip that merely drifts a little above it is not falling: its feet stay
    low and its centre of mass does not accelerate downwards.
    """
    com, _, _ = body.sweep(qpos)
    acc = smooth((body.mass[:, None] * com).sum(1) / body.total, fps, 2)[:, 2]
    up = low - np.percentile(low, 10) >= CONTACT_HEIGHT * body.scale
    edges = np.flatnonzero(np.diff(np.r_[0, up.astype(int), 0]))
    for a, b in edges.reshape(-1, 2):
        high = (low[a:b] - np.percentile(low, 10)).max() > 0.08 * body.scale
        if not high and acc[a:b].mean() > -0.4 * G:
            up[a:b] = False
    return up


def put_on_floor(body, qpos, fps):
    """Lowest foot point at z = 0 except in flight. Returns qpos, flight mask."""
    low = body.sweep(qpos)[2][..., 2].min(1)
    air = real_flight(body, qpos, fps, low)
    t = np.arange(len(low))
    if air.all():
        return qpos.copy(), air
    off = np.interp(t, t[~air], low[~air])
    out = qpos.copy()
    out[:, 2] -= savgol_filter(off, min(5, (len(off) - 1) // 2 * 2 + 1), 2)
    return out, air


def dynamics(body, qpos, fps, planted=None):
    """ZMP, distance outside the planted feet, and the correction it needs.

    ``planted`` fixes which foot points carry load; the solver keeps the feet
    where they were, so the original clip's contacts stay the right ones.
    """
    com, rot, pts = body.sweep(qpos)
    M, Mt, s = body.mass, body.total, body.scale
    c = (M[:, None] * com).sum(1) / Mt
    cv, acc = smooth(c, fps, 1), smooth(c, fps, 2)
    bv = smooth(com, fps, 1)
    lin = (M[:, None] * np.cross(com - c[:, None], bv - cv[:, None])).sum(1)
    # spin of each body about its own centre
    Rd = smooth(rot, fps, 1)
    W = np.einsum("tbij,tbkj->tbik", Rd, rot)
    w = np.stack([W[..., 2, 1], W[..., 0, 2], W[..., 1, 0]], -1)
    wl = np.einsum("tbji,tbj->tbi", rot, w) * body.m.body_inertia[1:]
    lin += np.einsum("tbij,tbj->ti", rot, wl)
    Ld = smooth(lin, fps, 1)

    if planted is None:
        planted = contacts(body, pts, real_flight(body, qpos, fps, pts[..., 2].min(1)))
    air = ~planted.any(1)
    fz = np.maximum(acc[:, 2] + G, 2.0)
    h = c[:, 2] - pts[..., 2].min(1) * ~air
    zmp = np.stack(
        [
            c[:, 0] - h * acc[:, 0] / fz - Ld[:, 1] / (Mt * fz),
            c[:, 1] - h * acc[:, 1] / fz + Ld[:, 0] / (Mt * fz),
        ],
        -1,
    )
    out, fix = np.zeros(len(c)), np.zeros((len(c), 2))
    for t in np.flatnonzero(~air):
        target = nearest_in_hull(pts[t, planted[t], :2], zmp[t])
        fix[t] = target - zmp[t]
        out[t] = np.linalg.norm(fix[t])
    return dict(
        zmp=zmp, out=out, fix=fix, air=air, acc=acc, h=h, fz=fz
    )


def contacts(body, pts, air):
    """Foot points within reach of each frame's lowest one, none in flight."""
    z = pts[..., 2]
    return (z < z.min(1, keepdims=True) + CONTACT_HEIGHT * body.scale) & ~air[:, None]


def nearest_in_hull(P, x):
    try:
        hull = ConvexHull(P)
    except Exception:  # fewer than three distinct points
        return P[np.linalg.norm(P - x, axis=1).argmin()]
    if (hull.equations[:, :2] @ x + hull.equations[:, 2]).max() <= 0:
        return x
    a = P[hull.simplices[:, 0]]
    b = P[hull.simplices[:, 1]]
    ab = b - a
    u = np.clip(((x - a) * ab).sum(1) / np.maximum((ab**2).sum(1), 1e-12), 0, 1)
    q = a + u[:, None] * ab
    return q[np.linalg.norm(q - x, axis=1).argmin()]


def root_offset(dyn, fps, total, scale, stay):
    """Least-squares root offset increment, [T, 3]; ``stay`` resists drifting."""
    T = len(dyn["out"])
    I = np.eye(T)
    D2 = np.zeros((T, T))
    for t in range(T):
        k = min(max(t, 1), T - 2)
        D2[t, k - 1 : k + 2] = np.array([1, -2, 1]) * fps**2
    D3 = np.diff(I, 3, axis=0) * fps**3
    air, out = dyn["air"], dyn["out"]
    delta = np.zeros((T, 3))
    tau3 = (0.10 * np.sqrt(scale)) ** 3
    for a in range(3):
        rows, rhs = [], []
        if a < 2:
            A = I - (dyn["h"] / dyn["fz"])[:, None] * D2
            w = np.where(air, 0.0, np.where(out > 1e-6, 1.0, 0.25))
            rows.append(w[:, None] * A)
            rhs.append(w * dyn["fix"][:, a])
        else:
            w = np.where(air, 0.0, 1.0)
            rows.append(w[:, None] * I)
            rhs.append(np.zeros(T))
        if air.any():
            want = -dyn["acc"][air, a] - (G if a == 2 else 0.0)
            rows.append(D2[air] / G * scale)
            rhs.append(want / G * scale)
        rows += [stay * I, 0.05 * tau3 * D3]
        rhs += [-stay * total[:, a], -0.05 * tau3 * (D3 @ total[:, a])]
        delta[:, a] = np.linalg.lstsq(
            np.concatenate(rows), np.concatenate(rhs), rcond=None
        )[0]
    return delta


def leg_ik(body, qpos, q0, goals):
    """Put both toe bases back on their targets by moving leg joints only."""
    m, d = body.m, body.d
    jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    L = body.scale
    worst = np.zeros(len(qpos))
    step = np.zeros(len(body.legs[0][1]))
    for t in range(len(qpos)):
        d.qpos[:] = qpos[t]
        for _ in range(12):
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            err = 0.0
            for (bid, dofs), (gp, gR) in zip(body.legs, goals):
                e_p = gp[t] - d.xpos[bid]
                R = d.xmat[bid].reshape(3, 3)
                E = gR[t] @ R.T
                e_r = 0.5 * np.array(
                    [E[2, 1] - E[1, 2], E[0, 2] - E[2, 0], E[1, 0] - E[0, 1]]
                )
                mujoco.mj_jacBody(m, d, jp, jr, bid)
                wr = 0.15  # metres per radian: position matters more
                J = np.concatenate([jp[:, dofs] / L, wr * jr[:, dofs]])
                e = np.concatenate([e_p / L, wr * e_r])
                Ji = J.T @ np.linalg.inv(J @ J.T + 1e-4 * np.eye(6))
                back = q0[t, dofs + 1] - d.qpos[dofs + 1]
                step = Ji @ e + 0.1 * (back - Ji @ (J @ back))
                d.qpos[dofs + 1] = np.clip(
                    d.qpos[dofs + 1] + np.clip(step, -0.3, 0.3),
                    body.lo[dofs - 6],
                    body.hi[dofs - 6],
                )
                err = max(err, np.linalg.norm(e_p))
            if err < 5e-4 * L and np.abs(step).max() < 2e-3:
                break
        qpos[t] = d.qpos
        worst[t] = err
    return worst


def toe_goals(body, qpos):
    goals = []
    T = len(qpos)
    P = np.zeros((T, 2, 3))
    R = np.zeros((T, 2, 3, 3))
    for t in range(T):
        body.d.qpos[:] = qpos[t]
        mujoco.mj_kinematics(body.m, body.d)
        for i, (bid, _) in enumerate(body.legs):
            P[t, i], R[t, i] = body.d.xpos[bid], body.d.xmat[bid].reshape(3, 3)
    for i in range(2):
        goals.append([P[:, i], R[:, i]])
    return goals


def summary(body, dyn):
    g, s = ~dyn["air"], body.scale
    free = np.abs(dyn["acc"][dyn["air"]] + np.array([0, 0, G]))
    return dict(
        bad=100 * (dyn["out"][g] > OUTSIDE * s).mean() if g.any() else 0.0,
        p95=100 * np.percentile(dyn["out"][g], 95) if g.any() else 0.0,
        air=100 * dyn["air"].mean(),
        flight=float(np.linalg.norm(free, axis=1).mean()) if len(free) else 0.0,
    )


def flight_ramp(air):
    """0 on the ground, rising smoothly to 1 in the middle of each flight."""
    w = np.zeros(len(air))
    edges = np.flatnonzero(np.diff(np.r_[0, air.astype(int), 0])).reshape(-1, 2)
    for a, b in edges:
        w[a:b] = np.sin(np.pi * np.arange(1, b - a + 1) / (b - a + 1)) ** 2
    return w


def leg_speed(body, qpos, fps):
    """Fastest leg joint speed in the clip, rad/s."""
    legs = np.concatenate([dofs for _, dofs in body.legs]) + 1
    return np.abs(np.diff(qpos[:, legs], axis=0)).max() * fps + 1e-3


def balance(body, q0, fps, rounds, planted, stay):
    qpos, total = q0.copy(), np.zeros((len(q0), 3))
    goals = toe_goals(body, q0)
    ramp = flight_ramp(~planted.any(1))
    best = (np.inf, q0, total, np.zeros(len(q0)))
    for i in range(rounds + 1):
        dyn = dynamics(body, qpos, fps, planted)
        st = summary(body, dyn)
        if i == 0:
            miss = np.zeros(len(q0))
        # A balanced pose is worth nothing if the feet or the move were lost.
        score = st["bad"] + st["p95"] / body.scale + st["air"] / 100 * st["flight"]
        score += 2000 * max(0.0, miss.max() / body.scale - 0.005)
        ratio = leg_speed(body, qpos, fps) / leg_speed(body, q0, fps)
        score += 30 * max(0.0, ratio - 1.5)
        if score < best[0]:
            best = (score, qpos.copy(), total.copy(), miss)
        if i == rounds or (st["bad"] < 2 and st["flight"] < 2):
            break
        total = total + root_offset(dyn, fps, total, body.scale, stay)
        qpos = q0.copy()
        qpos[:, :3] += total
        # Feet stay where they were on the ground and rise with the body in air.
        lift = total * ramp[:, None]
        moved = [[gp + lift, gR] for gp, gR in goals]
        miss = leg_ik(body, qpos, q0, moved)
    return best[1:]


def load(path):
    d = torch.load(path, map_location="cpu", weights_only=False)
    q = np.concatenate(
        [
            d["rigid_body_pos"][:, 0].numpy(),
            d["rigid_body_rot"][:, 0].numpy()[:, [3, 0, 1, 2]],
            d["dof_pos"].numpy(),
        ],
        1,
    ).astype(np.float64)
    return d, q


def save(d, qpos, fps, robot, path):
    from data.scripts.contact_detection import compute_contact_labels_from_pos_and_vel
    from protomotions.components.pose_lib import (
        extract_kinematic_info,
        extract_transforms_from_qpos,
        fk_from_transforms_with_velocities,
    )

    ki = extract_kinematic_info(
        str(REPO / f"protomotions/data/assets/mjcf/{robot}.xml")
    )
    q = torch.as_tensor(qpos, dtype=torch.float32)
    _, mats = extract_transforms_from_qpos(ki, q)
    unit = max(1, int(round(fps)))
    mo = fk_from_transforms_with_velocities(
        kinematic_info=ki,
        root_pos=q[:, :3],
        joint_rot_mats=mats,
        fps=unit,
        compute_velocities=True,
        velocity_max_horizon=3,
    )
    out = dict(d)
    k = fps / unit  # the helper takes whole fps only
    out["rigid_body_pos"] = mo.rigid_body_pos.contiguous()
    out["rigid_body_rot"] = mo.rigid_body_rot.contiguous()
    out["rigid_body_vel"] = (mo.rigid_body_vel * k).contiguous()
    out["rigid_body_ang_vel"] = (mo.rigid_body_ang_vel * k).contiguous()
    out["dof_pos"] = q[:, 7:].contiguous()
    dv = torch.zeros_like(out["dof_pos"])
    dv[1:] = (out["dof_pos"][1:] - out["dof_pos"][:-1]) * fps
    out["dof_vel"] = dv
    out["fps"] = fps
    out["rigid_body_contacts"] = compute_contact_labels_from_pos_and_vel(
        out["rigid_body_pos"], out["rigid_body_vel"]
    )
    torch.save(out, path)


def bad_dir(out_dir):
    return str(out_dir).rstrip("/") + "_still_bad"


def work(job):
    path, robot, out_dir, rounds, tempos = job
    torch.set_num_threads(1)
    body = Body(robot)
    d, q0 = load(path)
    fps = float(d["fps"])
    name = os.path.basename(path)[:-7]
    if len(q0) < 9:
        return dict(clip=name, status="too short")
    before = summary(body, dynamics(body, q0, fps))
    row = dict(clip=name, seconds=len(q0) / fps, before=before["bad"])
    row.update(before_p95_cm=before["p95"])
    row["before_flight"] = before["flight"]
    if out_dir is None:
        return dict(row, status="measured")
    q0, air = put_on_floor(body, q0, fps)
    planted = contacts(body, body.sweep(q0)[2], air)
    row["air"] = 100 * air.mean()
    best = None
    # Gentlest change first: full tempo before slower, free hips before stiff.
    for k in tempos if not air.any() else [1.0]:
        for stay in (0.08, 0.2, 0.5):
            q, off, miss = balance(body, q0, fps * k, rounds, planted, stay)
            st = summary(body, dynamics(body, q, fps * k, planted))
            st["miss"] = 100 * miss.max()
            st["speed"] = leg_speed(body, q, fps * k) / leg_speed(body, q0, fps)
            st["bend"] = np.degrees(np.abs(q[:, 7:] - q0[:, 7:]).max())
            kept = st["miss"] < 1.5 * body.scale and st["speed"] < 1.6
            kept = kept and st["bend"] < 60
            st["ok"] = bool(kept and st["bad"] <= 10 and st["flight"] < 4)
            cost = st["bad"] + st["p95"] / body.scale + 1000 * (not kept)
            if best is None or st["ok"] or cost < best[0]["cost"] - 5:
                best = (dict(st, cost=cost), q, off, k)
            if st["ok"]:
                break
        if st["ok"]:
            break
    st, q, off, k = best
    row.update(after=st["bad"], after_p95_cm=st["p95"], after_flight=st["flight"])
    row.update(tempo=k, hip_shift_cm=100 * np.linalg.norm(off, axis=1).max())
    row.update(foot_miss_cm=st["miss"], leg_speed_ratio=st["speed"])
    row["leg_change_deg"] = st["bend"]
    row["status"] = "ok" if st["ok"] else "still bad"
    folder = out_dir if st["ok"] else bad_dir(out_dir)
    save(d, q, fps * k, robot, os.path.join(folder, name + ".motion"))
    return row


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--robot", required=True)
    ap.add_argument("--in-dir", required=True)
    ap.add_argument("--out-dir", help="omit to measure without writing clips")
    ap.add_argument("--pattern", default="*", help="clip name glob")
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--tempos", default="1,0.85,0.7", help="tried in order")
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    if args.out_dir:
        os.makedirs(args.out_dir, exist_ok=True)
        os.makedirs(bad_dir(args.out_dir), exist_ok=True)
        if os.path.samefile(args.in_dir, args.out_dir):
            ap.error("--out-dir must differ from --in-dir")
    tempos = [float(x) for x in args.tempos.split(",")]
    paths = sorted(glob.glob(os.path.join(args.in_dir, args.pattern + ".motion")))
    jobs = [(p, args.robot, args.out_dir, args.rounds, tempos) for p in paths]
    with ProcessPoolExecutor(args.workers) as ex:
        rows = list(ex.map(work, jobs))
    keys = list(dict.fromkeys(k for r in rows for k in r))
    for r in rows:
        print(
            f"{r['clip']:30s}",
            " ".join(
                f"{k}={r[k]:.1f}" if isinstance(r[k], float) else f"{k}={r[k]}"
                for k in keys
                if k != "clip" and k in r
            ),
        )
    done = [r for r in rows if "before" in r]
    for k in ("before", "after"):
        v = [r[k] for r in done if k in r]
        if v:
            print(f"{k}: unbalanced time median {np.median(v):.0f}% mean {np.mean(v):.0f}%")
    if args.out_dir:
        print("ok", sum(r["status"] == "ok" for r in rows), "of", len(rows))
        with open(os.path.join(args.out_dir, "_balance_report.csv"), "w") as f:
            w = csv.DictWriter(f, keys)
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
