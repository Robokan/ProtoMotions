# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0

"""Refit get-up clips to Atlas: no self-overlap, on the floor, planted feet flat.

A body folding up off the floor overlaps in many places at once, so easing one
joint (clear_arm_overlap.py) is not enough. Here the whole clip is solved
together: the smallest correction to the original motion, penalised for
accelerating so it stays slow, that

  * keeps every pair of body parts --margin apart,
  * keeps everything above the floor with the lowest point touching it,
  * holds planted feet still, level and on the floor.

Clips recorded for the older, larger Atlas are scaled to the current one first,
and anything before the robot is down is cut. MuJoCo guides the search; run
check_self_collisions_isaac.py on the result for the verdict.

    PYTHONPATH=.:data/scripts python data/scripts/clear_getup_overlap.py \\
        --out-dir data/motions/atlas_getup clip.motion ...
"""
import build_atlas_v18 as B  # noqa: I001  (pins BLAS threads before numpy)
import clear_arm_overlap as C

import argparse
import os

import mujoco
import numpy as np
import torch
from scipy.linalg import solveh_banded
from scipy.ndimage import binary_closing, binary_opening, gaussian_filter1d
from scipy.signal import butter, filtfilt

M, D = B.M, B.D
NV = M.nv
SOLE = {"L": np.array([-0.007, -0.956, 0.295]), "R": np.array([0.004, -0.993, 0.119])}
SOLE = {s: v / np.linalg.norm(v) for s, v in SOLE.items()}
FOOT = {s: M.body("Foot_" + s).id for s in "LR"}
STAND = 0.95  # hip height of the current robot standing in its clips (m)
# One standard deviation of allowed change, and of its change in speed per frame.
PULL = np.r_[[0.05] * 3, [0.10] * 3, [0.20] * 30]
ACCEL = np.r_[[0.002] * 3, [0.006] * 3, [0.010] * 30]


def low_pass(x, hz=5.0):
    b, a = butter(2, hz / (B.FPS / 2))
    return filtfilt(b, a, x, axis=0, padlen=min(30, len(x) - 2))


def load(path, lead):
    src = torch.load(path, map_location="cpu", weights_only=False)
    q = np.zeros((len(src["dof_pos"]), M.nq))
    quat = src["rigid_body_rot"][:, 0].numpy()[:, [3, 0, 1, 2]].astype(float)
    for i in range(1, len(quat)):
        quat[i] *= np.sign(quat[i] @ quat[i - 1]) or 1
    q[:, :3] = src["rigid_body_pos"][:, 0].numpy()
    q[:, 3:7] = quat
    q[:, B.QADR] = np.clip(src["dof_pos"].numpy(), *B.LIM.T)
    top = np.percentile(q[:, 2], 95)
    down = np.flatnonzero(q[:, 2] < 0.40 * top)
    up = np.flatnonzero(q[:, 2] > 0.93 * top)
    a = 0
    if len(down) and q[: down[0] + 1, 2].max() > 0.8 * top:  # starts on its feet: cut the fall
        low = np.flatnonzero(q[:, 2] < 0.45 * top)
        first = low[0]
        a = min(first + 20, max(first, low[-1] - lead))
    last = up[up > (down[-1] if len(down) else 0)]
    b = min(len(q), last[0] + 45) if len(last) else len(q)
    q = low_pass(q[a:b])
    q[:, 3:7] /= np.linalg.norm(q[:, 3:7], axis=1, keepdims=True)
    q[:, :3] *= STAND / top if top > 1.02 else 1.0
    return src, q


def kin(q):
    D.qpos[:] = q
    mujoco.mj_kinematics(M, D)
    mujoco.mj_comPos(M, D)


def jac(point, body):
    J = np.zeros((3, NV))
    mujoco.mj_jac(M, D, J, None, point, body)
    return J


def lowest_points():
    return [(M.geom_bodyid[g], p[np.argmin(p[:, 2])]) for g in B.SOLID for p in [B.world(g)]]


def planted(q):
    """Frames where each foot stands still, near level and near the floor."""
    x, n, h = (np.zeros((len(q), 2, 3)), np.zeros((len(q), 2, 3)), np.zeros((len(q), 2)))
    for i in range(len(q)):
        kin(q[i])
        for j, s in enumerate("LR"):
            x[i, j] = D.xpos[FOOT[s]]
            n[i, j] = D.xmat[FOOT[s]].reshape(3, 3) @ SOLE[s]
            h[i, j] = min(B.world(g)[:, 2].min() for g in B.FEET[s])
    v = np.linalg.norm(np.gradient(x, axis=0), axis=2) * B.FPS
    on = (v < 0.20) & (n[:, :, 2] < -np.cos(np.radians(28))) & (h < 0.06)
    for j in range(2):
        on[:, j] = binary_opening(binary_closing(on[:, j], np.ones(5)), np.ones(6))
    hold = x.copy()
    for j in range(2):
        edge = np.flatnonzero(np.diff(np.r_[0, on[:, j].astype(int), 0]))
        for a, b in zip(edge[::2], edge[1::2]):
            hold[a:b, j] = np.median(x[a:b, j], axis=0)
    return on, hold


def rows(margin, cap, on, hold):
    """Linearised wants at the current pose: (J, distance to move, sigma, one-sided)."""
    out, buf, worst = [], np.zeros(6), cap
    for a, b, _, _ in C.PAIRS:
        for x in C.GEOMS[a]:
            for y in C.GEOMS[b]:
                far = np.linalg.norm(D.geom_xpos[x] - D.geom_xpos[y])
                if far - M.geom_rbound[x] - M.geom_rbound[y] >= cap:
                    continue
                d = mujoco.mj_geomDistance(M, D, x, y, cap, buf)
                if d >= cap:
                    continue
                worst = min(worst, d)
                seg = buf[3:] - buf[:3]
                size = np.linalg.norm(seg)
                if size < 1e-6:
                    seg, size, sign = D.geom_xpos[y] - D.geom_xpos[x], 1.0, 1.0
                    seg = seg / np.linalg.norm(seg)
                else:
                    sign = np.sign(d)
                n = sign * seg / size
                out.append((n @ (jac(buf[3:], b) - jac(buf[:3], a)), margin - d, 0.0015, True))
    low = lowest_points()
    for body, p in low:
        if p[2] < 0.05:
            out.append((jac(p, body)[2], -p[2], 0.0015, True))
    body, p = min(low, key=lambda c: c[1][2])
    out.append((jac(p, body)[2], -p[2], 0.006, False))
    for j, s in enumerate("LR"):
        if not on[j]:
            continue
        f = FOOT[s]
        Jp, Jr = np.zeros((3, NV)), np.zeros((3, NV))
        mujoco.mj_jacBody(M, D, Jp, Jr, f)
        n = D.xmat[f].reshape(3, 3) @ SOLE[s]
        turn = np.cross(n, [0, 0, -1.0])
        out += [(Jr[k], turn[k], 0.008, False) for k in range(2)]
        out += [(Jp[k], hold[j, k] - D.xpos[f, k], 0.006, False) for k in range(2)]
        p = min((B.world(g) for g in B.FEET[s]), key=lambda w: w[:, 2].min())
        p = p[np.argmin(p[:, 2])]
        out.append((jac(p, f)[2], -p[2], 0.0015, False))
    lim, now = M.jnt_range[1:], D.qpos[7:]
    for k in range(NV - 6):
        for sign, room in ((1.0, now[k] - lim[k, 0]), (-1.0, lim[k, 1] - now[k])):
            if room < 0.15:
                e = np.zeros(NV)
                e[6 + k] = sign
                out.append((e, -room, 0.003, True))
    return out, worst


def solve(q0, margin, rounds, cap=0.04):
    n = len(q0)
    on, hold = planted(q0)
    off, q = np.zeros((n, NV)), q0.copy()
    acc = np.diff(np.eye(n), 2, axis=0)
    acc = acc.T @ acc
    width = 3 * NV
    base = np.zeros((width, n * NV))  # upper banded
    for k in range(3):
        v = np.array([acc[i, i + k] for i in range(n - k)])
        base[width - 1 - k * NV, k * NV :] = (v[:, None] / ACCEL**2).ravel()
    base[-1] += np.tile(1 / PULL**2, n)
    col = np.arange(NV)
    best = (-1.0, q0, off)
    for r in range(rounds):
        todo, worst = [], cap
        for i in range(n):
            kin(q[i])
            R, w = rows(margin, cap, on[i], hold[i])
            worst = min(worst, w)
            J = np.array([x[0] for x in R])
            todo.append((J, np.array([x[1] for x in R]) + J @ off[i], 1 / np.array([x[2] for x in R]) ** 2, np.array([x[3] for x in R])))
        if worst > best[0]:
            best = (worst, q.copy(), off.copy())
        new = off
        for _ in range(6):  # which one-sided wants are binding
            A, rhs = base.copy(), np.zeros((n, NV))
            for i, (J, want, w, one) in enumerate(todo):
                use = ~one | (J @ new[i] < want - 1e-5)
                K, W = J[use], w[use][:, None]
                H = K.T @ (W * K)
                rhs[i] = K.T @ (W[:, 0] * want[use])
                for c in range(NV):
                    A[width - 1 - c : width, i * NV + c] += H[: c + 1, c]
            x = solveh_banded(A, rhs.ravel(), check_finite=False).reshape(n, NV)
            done = np.abs(x - new).max() < 1e-4
            new = x
            if done:
                break
        step = new - off
        off = off + step * min(1.0, 0.35 / max(np.abs(step).max(), 1e-9)) * (1.0 if r < rounds - 6 else 0.6)
        for i in range(n):
            q[i] = q0[i]
            mujoco.mj_integratePos(M, q[i], off[i], 1.0)
        q[:, 7:] = np.clip(q[:, 7:], *M.jnt_range[1:].T)
    return best


def job(a):
    path, out, margin, rounds, lead = a
    src, q0 = load(path, lead)
    low = np.zeros(len(q0))
    for i in range(len(q0)):
        kin(q0[i])
        low[i] = min(p[2] for _, p in lowest_points())
    q0[:, 2] -= gaussian_filter1d(low, 3, mode="nearest")
    gap, q, off = solve(q0, margin, rounds)
    B.write(out, src, q[:, :3], q[:, [4, 5, 6, 3]], q[:, B.QADR])
    off = np.abs(off)
    return dict(file=out, n=len(q), gap_mm=1e3 * gap, joint_deg=np.degrees(np.percentile(off[:, 6:], 95)),
                joint_max=np.degrees(off[:, 6:].max()), root_cm=100 * off[:, :3].max())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("clips", nargs="+")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--margin", type=float, default=0.008)
    p.add_argument("--rounds", type=int, default=30)
    p.add_argument("--lead", type=int, default=75, help="frames on the floor to keep before getting up")
    p.add_argument("--workers", type=int, default=40)
    a = p.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    jobs = [(c, os.path.join(a.out_dir, os.path.basename(c)), a.margin, a.rounds, a.lead) for c in a.clips]
    with B.Pool(min(a.workers, len(jobs))) as pool:
        for r in pool.imap_unordered(job, jobs):
            print(f"gap {r['gap_mm']:6.1f} mm  n {r['n']:3d}  joints 95% {r['joint_deg']:4.1f} max {r['joint_max']:5.1f} deg"
                  f"  root {r['root_cm']:4.1f} cm  {os.path.basename(r['file'])}", flush=True)


if __name__ == "__main__":
    main()
