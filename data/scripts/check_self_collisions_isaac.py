# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0

"""Self-collision audit in Isaac Sim, on the robot's real PhysX colliders.

check_self_collisions.py replays clips through MuJoCo and the MJCF. This one
loads the USD that training uses, with self-collisions forced ON whatever the
robot config says, writes each frame's pose, steps PhysX once and reads the
separation PhysX itself reports for every body pair (negative = penetrating).
No ground, no gravity, zero velocity: the reported separation is that of the
reference pose, not of what the solver does about it afterwards.

    source scripts/isaaclab_env.sh
    python data/scripts/check_self_collisions_isaac.py --robot atlas \\
        --out audit.json data/motions/atlas_v16/*.motion

Output: {clip: {"n": frames, "pairs": {"A|B": [[frame, separation_m], ...]}}}.
Pairs already overlapping in the rest pose are listed under "_rest".
"""
import argparse
import json
import sys

parser = argparse.ArgumentParser()
parser.add_argument("files", nargs="+", help=".motion files, or @list.txt")
parser.add_argument("--robot", default="atlas")
parser.add_argument("--out", required=True)
parser.add_argument("--num-envs", type=int, default=256)

from isaaclab.app import AppLauncher  # noqa: E402

args = parser.parse_args()
app = AppLauncher(headless=True).app

import os  # noqa: E402

import carb  # noqa: E402
import isaaclab.sim as sim_utils  # noqa: E402
import torch  # noqa: E402
import warp as wp  # noqa: E402
from isaaclab.actuators import ImplicitActuatorCfg  # noqa: E402
from isaaclab.assets import ArticulationCfg, AssetBaseCfg  # noqa: E402,F401
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg  # noqa: E402
from isaaclab.utils import configclass  # noqa: E402
from omni.physx import get_physx_simulation_interface  # noqa: E402
from pxr import PhysicsSchemaTools, PhysxSchema, Usd, UsdPhysics  # noqa: E402

from protomotions.robot_configs.factory import robot_config  # noqa: E402


# GPU PhysX does not hand contact details back to USD; the CPU solver does, and
# uses the same cooked colliders.
DEVICE = "cpu"


def to_torch(x):
    return x if isinstance(x, torch.Tensor) else wp.to_torch(x)


def main():
    files = []
    for f in args.files:
        files += open(f[1:]).read().split() if f.startswith("@") else [f]
    rc = robot_config(args.robot)
    usd = os.path.abspath(
        os.path.join(rc.asset.asset_root, rc.asset.lab3_usd_asset_file_name)
    )

    @configclass
    class Cfg(InteractiveSceneCfg):
        robot = ArticulationCfg(
            prim_path="{ENV_REGEX_NS}/Robot",
            spawn=sim_utils.UsdFileCfg(
                usd_path=usd,
                activate_contact_sensors=True,
                rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True),
                articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                    enabled_self_collisions=True
                ),
            ),
            actuators={
                "all": ImplicitActuatorCfg(
                    joint_names_expr=[".*"], stiffness=0.0, damping=0.0
                )
            },
        )

    sim = sim_utils.SimulationContext(
        sim_utils.SimulationCfg(dt=1 / 240, device=DEVICE, gravity=(0, 0, 0))
    )
    scene = InteractiveScene(Cfg(num_envs=args.num_envs, env_spacing=4.0))
    for prim in Usd.PrimRange(sim.stage.GetPseudoRoot()):
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            api = PhysxSchema.PhysxContactReportAPI.Apply(prim)
            api.CreateThresholdAttr().Set(0.0)
    # Isaac Lab switches contact processing off unless a ContactSensor exists;
    # left off, the report below is silently empty.
    carb.settings.get_settings().set_bool("/physics/disableContactProcessing", False)
    sim.reset()
    robot = scene["robot"]
    order = [rc.kinematic_info.dof_names.index(n) for n in robot.joint_names]
    origins = to_torch(scene.env_origins)
    iface = get_physx_simulation_interface()
    names = {}

    def actor(path_id):
        if path_id not in names:
            p = str(PhysicsSchemaTools.intToSdfPath(path_id))
            env = int(p.split("/env_")[1].split("/")[0]) if "/env_" in p else -1
            names[path_id] = (env, p.rsplit("/", 1)[1])
        return names[path_id]

    def measure(pos, rot, dof):
        n, N = len(dof), args.num_envs
        pad = torch.arange(N) % n
        p = pos[pad].to(DEVICE).float().clone()
        p[:, :2] = 0.0  # only the pose matters
        p[:, 2] = 2.0
        p += origins
        pose = torch.cat([p, rot[pad].to(DEVICE).float()], -1)
        q = dof[pad][:, order].to(DEVICE).float()
        robot.write_root_link_pose_to_sim_index(root_pose=pose)
        robot.write_root_com_velocity_to_sim_index(
            root_velocity=torch.zeros(N, 6, device=DEVICE)
        )
        robot.write_joint_state_to_sim(q, torch.zeros_like(q))
        sim.step(render=False)
        headers, data = iface.get_contact_report()
        out = {}
        for h in headers:
            (e0, a), (_, b) = actor(h.actor0), actor(h.actor1)
            if not 0 <= e0 < n or not h.num_contact_data:
                continue
            s = min(
                data[i].separation
                for i in range(
                    h.contact_data_offset, h.contact_data_offset + h.num_contact_data
                )
            )
            key = (e0, "|".join(sorted((a, b))))
            out[key] = min(out.get(key, 1.0), s)
        return out

    up = torch.tensor([[0.0, 0.0, 0.0, 1.0]])
    rest = measure(torch.zeros(1, 3), up, torch.zeros(1, len(order)))
    result = {"_rest": {k[1]: round(v, 5) for k, v in rest.items()}}

    # Self-test: random poses across the joint range must collide somewhere, or
    # an empty audit would mean "not measured" rather than "clean".
    lo, hi = (x[: len(order)].cpu() for x in (
        rc.kinematic_info.dof_limits_lower, rc.kinematic_info.dof_limits_upper))
    n = args.num_envs
    dof = lo + (hi - lo) * torch.rand(n, len(order))
    hits = {k[0] for k, v in measure(torch.zeros(n, 3), up.repeat(n, 1), dof).items() if v < -0.005}
    print(f"SELFTEST {len(hits)}/{n} random poses collide", flush=True)
    if not hits:
        raise RuntimeError("PhysX reported no contact on random poses: not measuring")

    # Frames of all clips packed together, num_envs at a time.
    todo, P, Q, D = [], [], [], []
    for f in files:
        d = torch.load(f, map_location="cpu", weights_only=False)
        n = len(d["dof_pos"])
        result[f] = {"n": n, "pairs": {}}
        todo += [(f, i) for i in range(n)]
        P.append(d["rigid_body_pos"][:, 0])
        Q.append(d["rigid_body_rot"][:, 0])
        D.append(d["dof_pos"])
    P, Q, D = torch.cat(P), torch.cat(Q), torch.cat(D)
    for s in range(0, len(todo), args.num_envs):
        e = min(s + args.num_envs, len(todo))
        for (env, pair), sep in measure(P[s:e], Q[s:e], D[s:e]).items():
            f, i = todo[s + env]
            result[f]["pairs"].setdefault(pair, []).append([i, round(sep, 5)])
    json.dump(result, open(args.out, "w"))
    print(f"AUDIT {len(files)} clips {len(todo)} frames -> {args.out}", flush=True)


try:
    main()
    sys.stdout.flush()
    os._exit(0)
except BaseException:
    import traceback

    traceback.print_exc()
    os._exit(1)
