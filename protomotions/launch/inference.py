# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The inference entry-point body.

``protomotions/inference_agent.py`` is a thin shim that imports the simulator
backend and then calls :func:`run` here.

Fork additions on top of upstream (ported from the old monolithic
``inference_agent.py``): experiment task flags (``--experiment-path``),
skinned character overlays (``--overlay-*``, viewer keys 5/6), the AMP/ASE
style kill in the viewer (``--amp-disc-term`` / ``--do-terminations``),
``--physics``, ``--env-spacing``, the steering gamepad command source,
onboard-camera app launch, nominal dynamics (training domain randomization
stripped), the env inference fast path, and the UnrealProtoMotions pose
stream (``--stream-ue``).
"""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path
from typing import Optional, Sequence

from protomotions.utils.experiment_configs import (
    load_experiment_configs_from_checkpoint,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(name)s: %(message)s")

log = logging.getLogger(__name__)


def create_inference_parser() -> argparse.ArgumentParser:
    """Create and configure the argument parser for inference."""
    parser = argparse.ArgumentParser(
        description="Test trained reinforcement learning agent",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Required arguments
    parser.add_argument(
        "--checkpoint", type=str, required=True, help="Path to checkpoint file to test"
    )
    # Optional arguments
    parser.add_argument(
        "--experiment-path",
        type=str,
        default=None,
        help="Experiment .py file whose additional_experiment_arguments flags "
        "inference should accept (default: the experiment_config.py copy "
        "beside the checkpoint). Its apply_inference_overrides hook is the "
        "recipe hook upstream already runs from that copy; use "
        "--inference-config for an extra hook.",
    )
    parser.add_argument(
        "--overlay-character",
        nargs="+",
        default=None,
        help="Rigged character USD(s) to skin fighters with (UsdSkel). With "
        "multiple paths they cycle across envs (e.g. two fighters get two "
        "different characters). IsaacLab viewer only.",
    )
    parser.add_argument(
        "--overlay-skeleton",
        default="cc",
        choices=["cc", "ue", "identity"],
        help="Overlay rig family: 'cc' (Reallusion), 'ue' (Epic UE5, e.g. "
        "red samurai), or 'identity' (fbx2robot creatures, whose character "
        "USD shares the robot's own skeleton). Auto-selected for raptor/tiger.",
    )
    parser.add_argument(
        "--overlay-fists",
        action="store_true",
        help="Curl overlay characters' fingers into fists.",
    )
    parser.add_argument(
        "--overlay-hide-robot",
        action="store_true",
        help="Hide the robots' capsule bodies (show only the skinned "
        "characters).",
    )
    parser.add_argument(
        "--overlay-ambient",
        type=float,
        default=50.0,
        help="Ambient fill lighting intensity when overlays are active: a "
        "dome light plus a soft opposite-side fill so shadows aren't pure "
        "black (default 50; 0 disables).",
    )
    parser.add_argument(
        "--full-eval",
        action="store_true",
        default=False,
        help="Run full evaluation instead of simple inference",
    )
    parser.add_argument(
        "--amp-disc-term",
        action="store_true",
        default=False,
        help=(
            "Enable AMP/ASE discriminator kill during the viewer: restore "
            "discriminator_reward_threshold from the training bundle "
            "(fallback 0.05) since inference zeroes it, score each "
            "transition, and reset envs that stay below threshold for "
            "discriminator_max_cumulative_bad_transitions steps. Also "
            "restores the training max_episode_length so episodes time out "
            "and reset (inference normally sets this to 1e6). Prints "
            "[AMP disc term] / [episode timeout] when a reset fires."
        ),
    )
    parser.add_argument(
        "--do-terminations",
        action="store_true",
        default=False,
        help=(
            "End episodes exactly the way training did: keep the run's "
            "termination_components, restore the discriminator kill EXACTLY "
            "as trained (its real threshold -- including 0 = off -- grace, "
            "ramp, decay, and the checkpoint epoch), and restore the training "
            "max_episode_length. Unlike --amp-disc-term there is no 0.05 "
            "fallback. Override the horizon with --overrides "
            "env.max_episode_length=N to watch longer."
        ),
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        default=False,
        help="Run simulation in headless mode",
    )
    parser.add_argument(
        "--simulator",
        type=str,
        required=True,
        help="Simulator to use (e.g., 'isaacgym', 'isaaclab', 'newton')",
    )
    parser.add_argument(
        "--physics",
        type=str,
        default=None,
        choices=["physx", "newton"],
        help="Isaac Lab physics backend. Defaults to whatever the checkpoint "
        "trained under. The backend is bound when the simulation context is "
        "created, so it CANNOT be switched from the Kit menu mid-session -- "
        "choose it here.",
    )
    parser.add_argument(
        "--num-envs", type=int, default=1, help="Number of parallel environments to run"
    )
    parser.add_argument(
        "--env-spacing",
        "--env_spacing",
        type=float,
        default=None,
        help=(
            "Max random spawn distance in meters from the walkable-terrain "
            "center (keeps random sampling, but clamps how far apart robots "
            "can be). Also sets IsaacLab cloner spacing."
        ),
    )
    parser.add_argument(
        "--motion-file",
        type=str,
        required=False,
        default=None,
        help="Path to motion file for inference. If not provided, will use the motion file from the checkpoint.",
    )
    parser.add_argument(
        "--scenes-file", type=str, default=None, help="Path to scenes file (optional)"
    )
    parser.add_argument(
        "--overrides",
        nargs="*",
        default=[],
        help="Config overrides in format key=value (e.g., env.max_episode_length=5000 simulator.headless=True)",
    )
    parser.add_argument(
        "--inference-config",
        default=None,
        help="Python file with apply_inference_overrides(); applied to the derived inference view; a hook that undoes a --overrides value is refused",
    )
    parser.add_argument(
        "--command-source",
        nargs="*",
        default=[],
        help=(
            "Steering command source, as [component=]gamepad|random. Gamepad "
            "teleop is opt-in per launch (/dev/input/js0). Target keyboard "
            "control moved to --inference-config "
            "examples/inference/target_keyboard.py."
        ),
    )
    parser.add_argument(
        "--stream-ue",
        default=None,
        metavar="HOST:PORT",
        help="Send env-0 (or --stream-ue-env) body pos/rot as NPOS UDP "
        "packets for UnrealProtoMotions to puppet. Example: 127.0.0.1:27015",
    )
    parser.add_argument(
        "--stream-ue-env",
        type=int,
        default=0,
        help="Which parallel env to stream when --stream-ue is set.",
    )

    return parser


def scene_file_override(scene_lib_config, scenes_file_arg) -> None:
    """Point the scene library at ``--scenes-file`` and re-derive its asset root.

    A named helper, not an override entry, because it derives a second field:
    "none"/"null" disables scenes, and a path's asset root is recomputed (the
    experiment's may point at a different machine, e.g. lustre vs local).
    """
    if scenes_file_arg is None:
        return
    scenes_file = (
        None if scenes_file_arg.lower() in ("none", "null") else scenes_file_arg
    )
    log.info(f"CLI override: scenes_file = {scenes_file}")
    scene_lib_config.scene_file = scenes_file
    if scenes_file is None:
        scene_lib_config.asset_root = None
    elif scene_lib_config.asset_root is not None:
        scene_lib_config.asset_root = os.path.dirname(
            os.path.dirname(os.path.abspath(scenes_file))
        )


# ---------------------------------------------------------------------------
# Fork: experiment task flags
# ---------------------------------------------------------------------------


class _SkipTakenFlags:
    """add_argument proxy that drops options the parser already owns.

    An experiment's flags are registered on top of this script's, and the two
    sets were written independently -- a collision would otherwise be an
    ArgumentError at startup. This script's own flag wins; the experiment's
    duplicate is skipped rather than silently redefining it.
    """

    def __init__(self, parser):
        self._parser = parser

    def add_argument(self, *args, **kwargs):
        taken = {opt for act in self._parser._actions for opt in act.option_strings}
        if any(isinstance(a, str) and a.startswith("-") and a in taken for a in args):
            return None
        return self._parser.add_argument(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._parser, name)


def register_experiment_arguments(parser, experiment_path) -> None:
    """Let the experiment file add its own flags to this script's parser.

    Training goes through the experiment's parser and so has always accepted
    task flags (--unprivileged, --moving-ball, --throw-max ...). Inference
    parses only its own, strictly, so every task flag was a hard
    "unrecognized arguments" error. Same flags, both entry points.
    """
    from protomotions.utils.config_builder import load_experiment_module

    try:
        experiment = load_experiment_module(Path(experiment_path))
    except Exception:
        log.warning(
            f"Could not load {experiment_path} to register its arguments; "
            "task flags will not be recognized.",
            exc_info=True,
        )
        return
    add = getattr(experiment, "additional_experiment_arguments", None)
    if add is None:
        return
    try:
        add(_SkipTakenFlags(parser))
    except Exception:
        log.warning(
            f"additional_experiment_arguments from {experiment_path} failed; "
            "its task flags will not be recognized.",
            exc_info=True,
        )


def parse_inference_args(argv: Sequence[str]) -> argparse.Namespace:
    """Strict parse, after the experiment has registered its task flags."""
    parser = create_inference_parser()
    known, _ = parser.parse_known_args(list(argv))
    experiment_path = known.experiment_path
    if experiment_path is None:
        candidate = Path(known.checkpoint).parent / "experiment_config.py"
        if candidate.exists():
            experiment_path = candidate
    if experiment_path is not None:
        register_experiment_arguments(parser, experiment_path)
    return parser.parse_args(list(argv))


# ---------------------------------------------------------------------------
# Fork: steering gamepad command source
# ---------------------------------------------------------------------------


def apply_command_source_overrides(env_config, command_source_specs) -> None:
    """Switch steering components between gamepad teleop and the random generator."""
    if not command_source_specs:
        return
    from protomotions.envs.steering.command import SteeringCommandControlConfig

    control_components = env_config.control_components or {}
    steering = [
        name
        for name, component in control_components.items()
        if isinstance(component, SteeringCommandControlConfig)
    ]
    for spec in command_source_specs:
        if "=" in spec:
            component_name, source_name = spec.split("=", 1)
        else:
            if len(steering) != 1:
                raise ValueError(
                    "Bare --command-source values require exactly one steering "
                    f"control component (found {steering})"
                )
            component_name, source_name = steering[0], spec
        if component_name not in steering:
            raise ValueError(
                f"--command-source {spec}: '{component_name}' is not a steering "
                "control component. Target keyboard control is now "
                "--inference-config examples/inference/target_keyboard.py."
            )
        component_config = control_components[component_name]
        src = source_name.lower()
        if src in ("gamepad", "joystick", "controller"):
            component_config.command_source = "gamepad"
            log.info(
                "steering: gamepad teleop enabled (/dev/input/js0; if no "
                "pad is connected, commands stay zero until one appears)"
            )
        elif src in ("random", "training"):
            component_config.command_source = None
        else:
            raise ValueError(
                f"Unsupported command source '{source_name}' for the "
                "steering component (use gamepad|random)"
            )


# ---------------------------------------------------------------------------
# Fork: AMP/ASE style kill in the viewer
# ---------------------------------------------------------------------------

_AMP_SHAPE_FIELDS = (
    "discriminator_termination_grace_steps",
    "discriminator_termination_grace_frac",
    "discriminator_termination_ramp_epochs",
    "discriminator_termination_decay_epochs",
    "discriminator_max_cumulative_bad_transitions",
)


def restore_training_terminations(view, training, args, overrides) -> Optional[int]:
    """Re-enable the style kill and the training horizon on the inference view.

    ``AMPAgentConfig.apply_inference_defaults`` zeroes the threshold and
    ``EnvConfig.apply_inference_defaults`` lifts the horizon to 1e6; the
    training bundle (``training``, before derivation) still holds the trained
    values, so they are restored from it. Returns the checkpoint epoch to set
    on the agent after load (the ramp/decay is evaluated from
    ``agent.current_epoch``), or None when the kill is not active.
    """
    import torch

    if not args.amp_disc_term:
        return None
    amp = getattr(view.agent, "amp_parameters", None)
    if amp is None:
        if args.do_terminations:
            # An ASE HLC league agent has no discriminator of its own -- the
            # style critic lives on the frozen LLC. Keep the horizon; skip the
            # style-kill restore instead of aborting.
            log.warning(
                "--do-terminations: agent has no amp_parameters (ASE HLC "
                "league agents keep the discriminator on the frozen LLC). "
                "Keeping training terminations and horizon; skipping the "
                "style-kill restore."
            )
            args.amp_disc_term = False
        else:
            raise ValueError(
                "--amp-disc-term requires an AMP/ASE agent with amp_parameters"
            )

    train_amp = getattr(training.agent, "amp_parameters", None)
    if amp is not None:
        # Restore the WHOLE kill configuration, not just the threshold:
        # whatever the run was actually trained with wins.
        if train_amp is not None:
            for field_name in _AMP_SHAPE_FIELDS:
                train_value = getattr(train_amp, field_name, None)
                if train_value is None:
                    continue
                if getattr(amp, field_name, None) != train_value:
                    log.info(
                        "AMP disc term: restoring %s = %s from the training run",
                        field_name,
                        train_value,
                    )
                    setattr(amp, field_name, train_value)

        if args.do_terminations:
            # Verbatim: 0 means training had no style kill. No fallback.
            if train_amp is not None:
                amp.discriminator_reward_threshold = float(
                    getattr(train_amp, "discriminator_reward_threshold", 0.0)
                )
            if amp.discriminator_reward_threshold <= 0.0:
                log.info(
                    "do-terminations: training had no discriminator kill "
                    "(threshold 0) -- episodes end only on "
                    "termination_components %s or timeout",
                    list(getattr(view.env, "termination_components", {}) or {}),
                )
        elif amp.discriminator_reward_threshold <= 0.0:
            train_threshold = float(
                getattr(train_amp, "discriminator_reward_threshold", 0.0) or 0.0
            )
            amp.discriminator_reward_threshold = (
                train_threshold if train_threshold > 0.0 else 0.05
            )

    # An explicit --overrides env.max_episode_length=N always wins.
    from protomotions.envs.base_env.config import INFERENCE_EPISODE_LENGTH

    if (
        "env.max_episode_length" not in overrides
        and view.env.max_episode_length >= INFERENCE_EPISODE_LENGTH
    ):
        view.env.max_episode_length = int(training.env.max_episode_length)

    if amp is None:
        return None
    log.info(
        "AMP disc termination enabled: threshold=%s max_bad=%s "
        "max_episode_length=%s",
        amp.discriminator_reward_threshold,
        amp.discriminator_max_cumulative_bad_transitions,
        view.env.max_episode_length,
    )
    return int(
        torch.load(args.checkpoint, map_location="cpu", weights_only=False).get(
            "epoch", 0
        )
    )


# ---------------------------------------------------------------------------
# Fork: skinned character overlays (IsaacLab viewer)
# ---------------------------------------------------------------------------


def default_creature_overlay(args, robot_config) -> None:
    """fbx2robot creatures ship a character USD built on the robot's own
    skeleton, so skin them by default (keys 5/6 toggle robot body / mesh)."""
    creature = next(
        (
            c
            for c in ("utahraptor", "raptor", "tiger")
            if c in type(robot_config).__name__.lower()
        ),
        None,
    )
    if not creature:
        return
    if not args.overlay_character:
        cusd = Path(f"protomotions/data/assets/overlay/{creature}.usd")
        if cusd.exists():
            args.overlay_character = [str(cusd)]
            log.info("overlay: auto-skinning %s (keys 5=robot, 6=mesh)", creature)
        else:
            log.warning("overlay: %s not found, capsules only", cusd)
    # A creature's character USD is built on the robot's own skeleton, so
    # identity is right whether the USD came from the auto-default or from
    # explicit --overlay-character paths.
    if args.overlay_skeleton == "cc":  # i.e. left at the default
        args.overlay_skeleton = "identity"


def install_skinned_overlays(args, env, robot_config, simulator_config) -> None:
    """Skinned character overlays: one per env, synced from live sim state."""
    # Skinned character overlays: one per env, synced from live sim state
    # after every simulator step (get_bodies_state returns common xyzw —
    # the layout SkinnedOverlay expects). Battle exhibitions: pass two
    # character USDs to skin the two fighters differently.
    if args.overlay_character and args.simulator == "isaaclab" \
            and not args.headless:
        try:
            import numpy as np
            import omni.usd
            from protomotions.simulator.isaaclab.overlay import SkinnedOverlay
            from protomotions.simulator.isaaclab.overlay_map import (
                SOMA23_TO_CC, SOMA23_REST_REL, SOMA23_TPOSE_POS,
                SOMA23_PARENT, SOMA23_TO_UE, UE_REST_REL, SOMA23_PARENT_UE,
            )

            # Absolute character paths: a relative layer reference makes the
            # asset's own relative texture paths (@./textures/...@) resolve
            # against the wrong anchor -> untextured (black) characters.
            # --overlay-character takes a PATH, not a character name. A bare
            # name like "raptor" silently resolves to a non-existent file in
            # the cwd, suppresses the creature auto-skin, and the viewer comes
            # up with no mesh and no explanation. Fail loudly instead.
            _missing = [p for p in args.overlay_character
                        if not Path(p).expanduser().exists()]
            if _missing:
                _hint = ", ".join(
                    str(q) for q in sorted(
                        Path("protomotions/data/assets/overlay").glob("*.usd")))
                raise FileNotFoundError(
                    f"--overlay-character path(s) not found: {_missing}. "
                    f"Pass a path to a .usd, not a character name. "
                    f"Available: {_hint}")
            args.overlay_character = [
                str(Path(p).expanduser().resolve())
                for p in args.overlay_character
            ]
            _bn = list(robot_config.kinematic_info.body_names)
            if args.overlay_skeleton == "identity":
                # fbx2robot creatures (raptor/tiger): the character USD IS
                # the robot's skeleton, so the joint map is the identity and
                # the parent chain comes from kinematic_info.
                _ki = robot_config.kinematic_info
                _map = {b: b for b in _bn}
                _rel = None
                _par = {
                    b: (_bn[pi] if pi >= 0 else None)
                    for b, pi in zip(_bn, list(_ki.parent_indices))
                }
                _tpose = None
            elif args.overlay_skeleton == "ue":
                _map, _rel, _par = SOMA23_TO_UE, UE_REST_REL, SOMA23_PARENT_UE
                _tpose = SOMA23_TPOSE_POS
            else:
                _map, _rel, _par = SOMA23_TO_CC, SOMA23_REST_REL, SOMA23_PARENT
                _tpose = SOMA23_TPOSE_POS
            _stage = omni.usd.get_context().get_stage()
            if args.overlay_ambient > 0:
                from pxr import UsdLux, Gf as _Gf, UsdGeom as _UsdGeom
                _dome = UsdLux.DomeLight.Define(
                    _stage, "/World/overlayDomeLight")
                _dome.GetIntensityAttr().Set(args.overlay_ambient)
                # Soft fill from the opposite side of the sun (-Y, high
                # angle) at ~40% key intensity so shaded sides read.
                _fill = UsdLux.DistantLight.Define(
                    _stage, "/World/overlayFillLight")
                _fill.GetIntensityAttr().Set(0.4 * args.overlay_ambient)
                _fill.GetAngleAttr().Set(5.0)
                _xf = _UsdGeom.Xformable(_fill.GetPrim())
                _xf.AddRotateXYZOp().Set(_Gf.Vec3f(-130.0, 0.0, 0.0))
                log.info("overlay: dome %.0f + fill %.0f",
                         args.overlay_ambient, 0.4 * args.overlay_ambient)
                # Ring lights: sphere lights around the arena aimed inward,
                # like arena floods — kills the hard single-sun shadows on
                # the fighters from every camera angle.
                _nring = 4

                def _ring_centers(st):
                    # Battle envs know their arena centers exactly (one
                    # arena per match, shared by the env pair); otherwise
                    # every env gets its own ring at its root position.
                    bc = getattr(env, "battle_control", None)
                    z = float(st.rigid_body_pos[:, 0, 2].mean())
                    if bc is not None and hasattr(bc, "arena_centers"):
                        cs = bc.arena_centers.unique(dim=0).cpu().numpy()
                        return [(float(c[0]), float(c[1]), z) for c in cs]
                    roots = st.rigid_body_pos[:, 0, :].cpu().numpy()
                    return [(float(r[0]), float(r[1]), float(r[2]))
                            for r in roots]

                def _place_ring(st):
                    # Fighters' true positions exist only after the first
                    # step (init-time state predates terrain placement).
                    centers = _ring_centers(st)
                    for ci, c in enumerate(centers):
                        for k in range(_nring):
                            _sl = UsdLux.SphereLight.Define(
                                _stage,
                                f"/World/overlayRing{ci}Light{k}")
                            _sl.GetRadiusAttr().Set(1.0)
                            # Sphere falloff ~ (radius/dist)^2: a 1 m light
                            # ~10 m out needs ~1e6 intensity to rival the
                            # sun. 6000x ambient = 3M at the default 500.
                            _sl.GetIntensityAttr().Set(
                                6000.0 * args.overlay_ambient)
                            _sl.GetNormalizeAttr().Set(True)
                            ang = 2.0 * np.pi * k / _nring + 0.7854
                            _UsdGeom.Xformable(
                                _sl.GetPrim()).AddTranslateOp().Set(
                                _Gf.Vec3d(
                                    c[0] + 9.0 * np.cos(ang),
                                    c[1] + 9.0 * np.sin(ang),
                                    c[2] + 5.0))
                    print(f"[overlay] ring lights: {len(centers)} arena(s) "
                          f"x {_nring} lights", flush=True)
            _n = simulator_config.num_envs
            _overlays = []
            for i in range(_n):
                _overlays.append(SkinnedOverlay(
                    stage=_stage,
                    character_usd=args.overlay_character[
                        i % len(args.overlay_character)],
                    prim_root=f"/World/overlay{i}",
                    body_names=_bn,
                    body_rest_rot_wxyz=np.zeros((len(_bn), 4)),
                    joint_map=_map,
                    root_only=True,
                    drive_bodies=[
                        b for b in _map
                        if b not in ("Hips", "Hip", "Pelvis", "RigPelvis")
                    ],
                    rest_rel=_rel,
                    tpose_pos=_tpose,
                    body_parents=_par,
                    fists=args.overlay_fists,
                ))
                if args.overlay_hide_robot:
                    _overlays[-1].set_capsules_visible(
                        f"/World/envs/env_{i}/Robot", False)
            log.info("Skinned overlays active on %d envs", _n)

            # Hook the ACTUAL frame draw. IsaacLabSimulator._physics_step
            # calls self._sim.render() inside its decimation loop, and only
            # afterwards does step() call simulator.render() (which just
            # moves the camera). Syncing anywhere later wrote the skin one
            # frame behind the robot -- visible as the mesh trailing in fast
            # motion. _scene.update() also runs after that draw, so refresh
            # the read buffers here before sampling the pose.
            _ring_placed = [False]
            _sim_ctx = env.simulator._sim
            _orig_sim_render = _sim_ctx.render

            def _sim_render_with_overlays(*a, **kw):
                try:
                    env.simulator._scene.update(
                        dt=_sim_ctx.get_physics_dt())
                    st = env.simulator.get_bodies_state()
                    if not _ring_placed[0] and args.overlay_ambient > 0:
                        _place_ring(st)
                        _ring_placed[0] = True
                    for i, ov in enumerate(_overlays):
                        try:
                            ov.sync(st.rigid_body_pos[i], st.rigid_body_rot[i])
                        except Exception:
                            pass
                except Exception:
                    pass
                return _orig_sim_render(*a, **kw)

            _sim_ctx.render = _sim_render_with_overlays

            # A reset (R key) rewrites the robot pose outside the step/render
            # cycle, and a windowed Kit app redraws continuously — so the
            # viewport showed the teleported robot against a stale skin until
            # the next render. reset_envs' state read-back is already fresh
            # (verified: root AND limb transforms update immediately), so
            # sync right there.
            _orig_reset = env.simulator.reset_envs

            def _reset_with_overlays(*a, **kw):
                out = _orig_reset(*a, **kw)
                try:
                    st = env.simulator.get_bodies_state()
                    for i, ov in enumerate(_overlays):
                        try:
                            ov.sync(st.rigid_body_pos[i], st.rigid_body_rot[i])
                        except Exception:
                            pass
                except Exception:
                    pass
                return out

            env.simulator.reset_envs = _reset_with_overlays

            # Same viewer keys as motion_libs_visualizer: 5 toggles the
            # robot's collision/visual body, 6 toggles the skinned mesh.
            # One tracked flag per layer, applied identically to every env.
            # Reading each prim's own visibility and inverting it made the
            # envs drift out of phase the moment any two differed (and an
            # ancestor-hidden prim reports 'invisible' while its own attr is
            # unset, so the flip was a no-op for it) -- pressing 5 with
            # several raptors then hid some and showed others.
            _hidden = {"robot": False, "mesh": False}

            def _set_layer(kind, paths):
                from pxr import UsdGeom as _UG
                _hidden[kind] = not _hidden[kind]
                token = "invisible" if _hidden[kind] else "inherited"
                missing = 0
                for path in paths:
                    prim = _stage.GetPrimAtPath(path)
                    if not prim or not prim.IsValid():
                        missing += 1
                        continue
                    _UG.Imageable(prim).GetVisibilityAttr().Set(token)
                state = "hidden" if _hidden[kind] else "shown"
                note = f" ({missing} prim(s) missing)" if missing else ""
                print(f"[viewer] {kind} {state} on {len(paths) - missing} "
                      f"env(s){note}", flush=True)

            def _toggle_robots():
                _set_layer("robot",
                           [f"/World/envs/env_{i}/Robot" for i in range(_n)])

            def _toggle_meshes():
                _set_layer("mesh", [f"/World/overlay{i}" for i in range(_n)])

            try:
                env.simulator._register_custom_user_interface_keys(
                    {"5": _toggle_robots, "6": _toggle_meshes})
                log.info("overlay keys: 5 = robot on/off, 6 = mesh on/off")
            except Exception as exc:  # noqa: BLE001
                log.warning("could not register overlay keys: %s", exc)
        except Exception:
            import traceback
            log.error("overlay setup failed — continuing without skins:")
            traceback.print_exc()


def attach_ue_stream(args, env) -> None:
    """Stream one env's body pose to UnrealProtoMotions (NPOS UDP)."""
    if not args.stream_ue:
        return
    import sys

    ue = Path(__file__).resolve().parents[3] / "UnrealProtoMotions" / "python"
    if ue.is_dir() and str(ue) not in sys.path:
        sys.path.insert(0, str(ue))
    from pmue.pose_packet import attach_env_stream

    attach_env_stream(env, args.stream_ue, args.stream_ue_env)


def run(argv: Sequence[str], app_launcher: Optional[type]) -> None:
    """Derive the inference view from the training bundle, build env+agent, evaluate."""
    from protomotions.utils.hydra_replacement import get_class
    from protomotions.utils.fabric_config import FabricConfig
    from lightning.fabric import Fabric

    args = parse_inference_args(argv)

    checkpoint = Path(args.checkpoint)

    # Inference derives its view from the one (training) bundle at load; there
    # is no second file.
    log.info(f"Loading resolved configs from the bundle beside {checkpoint}")
    training = load_experiment_configs_from_checkpoint(checkpoint)

    # Switch the simulator before deriving, so the derivation and its binding
    # check run against the backend inference will use.
    current_simulator = training.simulator._target_.split(".")[-3]
    if args.simulator != current_simulator:
        log.info(
            f"Switching simulator from '{current_simulator}' (training) to "
            f"'{args.simulator}' (inference)"
        )
        from protomotions.simulator.factory import update_simulator_config_for_test

        training.simulator = update_simulator_config_for_test(
            current_simulator_config=training.simulator,
            new_simulator=args.simulator,
            robot_config=training.robot,
        )

    if args.do_terminations:
        # Subsumes --amp-disc-term (minus its 0.05 fallback). Promoted BEFORE
        # the recipe's apply_inference_overrides hook runs: hooks read
        # args.amp_disc_term to decide whether to lift max_episode_length.
        args.amp_disc_term = True

    # The scalar inference flags are override entries through the same funnel;
    # the parsed --overrides win on a duplicate key.
    from protomotions.utils.config_utils import parse_cli_overrides

    overrides = {
        "simulator.num_envs": args.num_envs,
        "simulator.headless": args.headless,
    }
    if args.motion_file is not None:
        overrides["motion_lib.motion_file"] = args.motion_file
        overrides["motion_lib.motion_file_shard_indices"] = None
    if args.overrides:
        overrides.update(parse_cli_overrides(args.overrides))

    from protomotions.utils.inference_utils import (
        derive_inference_configs,
        recipe_hooks,
    )

    view = derive_inference_configs(
        training,
        args,
        overrides,
        recipe_hooks(checkpoint.parent, args.inference_config),
    )
    scene_file_override(view.scene_lib, args.scenes_file)

    default_creature_overlay(args, view.robot)

    # Training-time domain randomization (action noise, friction buckets) is
    # in the bundle, but evaluation should run nominal dynamics -- we want to
    # see the policy, not the noise it trained under.
    if getattr(view.simulator, "domain_randomization", None) is not None:
        log.info("Stripping training-time domain_randomization for inference")
        view.simulator.domain_randomization = None
    if args.physics and hasattr(view.simulator, "physics_backend"):
        if view.simulator.physics_backend != args.physics:
            log.info(
                "Physics backend: %s (checkpoint trained under %s)",
                args.physics,
                view.simulator.physics_backend,
            )
        view.simulator.physics_backend = args.physics
    if args.env_spacing is not None:
        log.info(f"CLI override: env_spacing = {args.env_spacing}")
        view.simulator.env_spacing = args.env_spacing
        view.env.env_spacing = args.env_spacing

    apply_command_source_overrides(view.env, args.command_source)
    amp_disc_term_epoch = restore_training_terminations(
        view, training, args, overrides
    )

    agent_config = view.agent

    # Create fabric config for inference (simplified)
    # MuJoCo is CPU-only, so force CPU accelerator
    accelerator = "cpu" if args.simulator == "mujoco" else "gpu"
    fabric_config = FabricConfig(
        accelerator=accelerator,
        devices=1,
        num_nodes=1,
        loggers=[],  # No loggers needed for inference
        callbacks=[],  # No callbacks needed for inference
    )
    fabric: Fabric = Fabric(**fabric_config.as_kwargs())
    fabric.launch()

    # Setup IsaacLab simulation_app if using IsaacLab simulator
    simulator_extra_params = {}
    if args.simulator == "isaaclab":
        app_launcher_flags = {"headless": args.headless, "device": str(fabric.device)}
        if not args.headless:
            app_launcher_flags["visualizer"] = ["kit"]
        # Onboard cameras are RTX render products: Kit will not create them
        # unless the app was launched with cameras enabled, and the failure is
        # silent -- the sensor exists and its output is never populated.
        if getattr(view.simulator, "onboard_cameras", None):
            app_launcher_flags["enable_cameras"] = True
        launcher = app_launcher(app_launcher_flags)
        simulator_extra_params["simulation_app"] = launcher.app

    # Create the env over its components (the simulator initialises inside).
    # The friction conversion is written back into the view, which nothing saves.
    from protomotions.envs.base_env.env import BaseEnv
    from protomotions.utils.component_builder import build_env_from_configs

    env: BaseEnv = build_env_from_configs(
        view,
        fabric.device,
        **simulator_extra_params,  # simulation_app for IsaacLab
    )

    # Demo/viewer: skip per-step reward computation and raw-state logging
    # (only needed for training) so the inference frame rate isn't
    # bottlenecked by training-only work.
    env.inference_mode = True

    install_skinned_overlays(args, env, view.robot, view.simulator)

    # Determine root_dir for agent based on checkpoint path
    agent_kwargs = {}
    checkpoint_path = Path(args.checkpoint)
    agent_kwargs["root_dir"] = checkpoint_path.parent

    # Create agent
    from protomotions.agents.base_agent.agent import BaseAgent

    AgentClass = get_class(agent_config._target_)
    agent: BaseAgent = AgentClass(
        config=agent_config, env=env, fabric=fabric, **agent_kwargs
    )

    agent.setup(training=False)
    agent.load(
        args.checkpoint, load_env=False, load_training_state=False, for_inference=True
    )

    if args.amp_disc_term and amp_disc_term_epoch is not None:
        # load_training_state=False leaves current_epoch at 0, but the kill's
        # ramp/decay is a function of the epoch. Set it from the checkpoint so
        # the runtime schedule resolves to the threshold the policy was last
        # trained under (active_disc_threshold applies the schedule once).
        agent.current_epoch = amp_disc_term_epoch
        amp_comp = getattr(agent, "amp_component", None)
        if amp_comp is not None:
            params = agent.config.amp_parameters
            log.info(
                "AMP disc term ACTIVE: epoch=%d threshold=%.5f grace_steps=%s "
                "max_bad=%s  -> earliest style kill at step %s",
                agent.current_epoch,
                amp_comp.active_disc_threshold,
                params.discriminator_termination_grace_steps,
                params.discriminator_max_cumulative_bad_transitions,
                int(params.discriminator_termination_grace_steps or 0)
                + int(params.discriminator_max_cumulative_bad_transitions),
            )

    attach_ue_stream(args, env)

    headless = getattr(env.simulator, "headless", True)
    ui = getattr(env.simulator, "user_interface", None)
    if not headless and ui is not None:
        help_text = ui.help_text()
        if help_text:
            log.info("Viewer keybinds:\n%s", help_text)

    try:
        if args.full_eval:
            agent.evaluator.eval_count = 0
            result = agent.evaluator.evaluate()

            # Print evaluation metrics
            print("\n" + "=" * 60)
            print("EVALUATION RESULTS")
            print("=" * 60)
            for key, value in sorted(result.logs.items()):
                print(f"  {key}: {value:.6f}")
            print(f"  Items Evaluated: {result.num_items}")
            print("=" * 60)
            if result.score is not None:
                print(f"  Overall Score: {result.score:.6f}")
            print("=" * 60 + "\n")
        else:
            agent.evaluator.simple_test_policy()
    finally:
        # Ensure simulator viewer is properly closed (prevents hangs)
        if hasattr(env.simulator, "shutdown"):
            env.simulator.shutdown()
