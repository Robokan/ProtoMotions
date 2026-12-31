# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0

"""Write the walking-and-standing recipe from the atlas_v18 clips.

Takes the non-fighting clips and leaves out the ones that skate, lean, crouch
or float. Standing gets 15% of the draws, the rest goes to walking by length.

    PYTHONPATH=.:data/scripts python data/scripts/select_atlas_walk.py
"""
from build_atlas_v18 import (
    BODIES,
    JOINTS,
    D,
    Pool,
    Rotation,
    json,
    np,
    os,
    pose,
    soles,
    torch,
    unbalanced,
)

FEET = [BODIES.index("Foot_L"), BODIES.index("Foot_R")]
STAND_SHARE = 0.15


def tilt(quats, body):
    """Largest lean of a body away from how it sits in the upright pose, in degrees."""
    pose(np.array([0, 0, 1.0]), np.array([0, 0, 0, 1.0]), np.zeros(len(JOINTS)))
    b = BODIES.index(body)
    up = D.xmat[b + 1].reshape(3, 3).T @ np.array([0, 0, 1.0])  # world up, body frame
    cos = Rotation.from_quat(quats[:, b]).apply(up)[:, 2]
    return float(np.degrees(np.arccos(np.clip(cos, -1, 1))).max())


def judge(path):
    d = torch.load(path, weights_only=False)
    X, Q, dof, V = (
        d[k].numpy().astype(float)
        for k in ("rigid_body_pos", "rigid_body_rot", "dof_pos", "rigid_body_vel")
    )
    low = soles(X[:, 0], Q[:, 0], dof)
    foot_speed = np.linalg.norm(V[:, FEET, :2], axis=-1)
    stance = foot_speed[np.arange(len(dof)), low.argmin(1)]
    speed = np.linalg.norm(np.diff(X[:, 0, :2], axis=0), axis=1).mean() * 30
    checks = {
        "fighting stance": "ib_combat" in path,
        "feet skate": np.median(stance[low.min(1) < 0.02]) > 0.2,
        "out of balance": unbalanced(X[:, 0], Q[:, 0], dof) > 0.3,
        "deep crouch": X[:, 0, 2].min() < 0.7,
        "leans over": tilt(Q, BODIES[0]) > 40 or tilt(Q, "Chest") > 45,
        "feet off the floor": (low.min(1) > 0.04).mean() > 0.1,
    }
    return path, len(dof), float(speed), next((k for k, v in checks.items() if v), None)


def main():
    report = json.load(open("data/atlas_v18_report.json"))
    clips = [o for r in report if r["kind"] != "fight" for o, _ in r["out"]]
    with Pool(40) as pool:
        rows = sorted(pool.map(judge, clips))
    for path, _, _, why in rows:
        if why:
            print(f"left out, {why}: {os.path.basename(path)}")
    rows = [r for r in rows if not r[3]]
    total = {s: sum(r[1] for r in rows if (r[2] < 0.2) == s) for s in (True, False)}
    with open("data/atlas_v18_walk_recipe.yaml", "w") as f:
        f.write("motions:\n")
        for path, n, speed, _ in rows:
            stand = speed < 0.2
            w = 100 * (STAND_SHARE if stand else 1 - STAND_SHARE) * n / total[stand]
            f.write(f"- file: {os.path.relpath(path, 'data')}\n  weight: {w:.4f}\n")
    print(f"kept {len(rows)} clips: walking {total[False] / 1800:.1f} min, standing {total[True] / 1800:.1f} min")


if __name__ == "__main__":
    main()
