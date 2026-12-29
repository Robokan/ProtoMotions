# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0

"""Let a trained VLA drive the chase, and score it against the demonstrator.

The demonstrator (MaskedMimicGoalControl) still runs underneath -- it is the
referee: it knows where the ball is, whether it is in the eye's window, what
the right answer is right now, and what conditioning IT would send (the
DAgger label, _label_mm). What it no longer does is DRIVE. At the student's
rate (10 Hz) each dog's eye crop, request and self-knowledge go to the VLA
server (scripts/vla_server.py), and its reply IS the dog's MaskedMimic
conditioning (lerobot_recorder.masked_targets, inverted) and the eye's next
gaze:

    per body   position, orientation  -> ref_pos, ref_rot (robot frame -> world)
    per body   on / rot_on            -> target_bodies_masks
    seconds    lead time              -> the targets' deadline, counting down
    gaze       u, v, zoom             -> CameraEye.set_external

Real-time chunking. The model answers with the next second of actions (a
chunk, one per frame at the recording rate), and the sim NEVER WAITS for it:
a request goes out, the sim keeps stepping on the chunk in hand, and the
reply is picked up whenever it lands. Each chunk is indexed by the sim time
of the frame it was asked about, so the steps that went by while the model
thought are skipped. Optionally a new chunk's first steps are cross-faded
from the old one (RTC's soft mask, blend_steps), off by default: these are
MaskedMimic targets, not motor commands, and the prior already moves
smoothly from one target to the next. (True RTC also inpaints the new chunk
to agree with the frozen prefix; that needs a sampled -- flow or diffusion --
head, and this one is a single regression pass.) Within a frame the world
targets stand still and the deadline counts down, as the demonstrator's do.

What goes over is only what the robot would have: the 224x224 crop, the
request and how long ago it was made, the VLA's OWN previous answer and
heading, how far the body has turned since the throw (gyro), which side the
weight is on (foot loads), and where the eye is pointed. Nothing privileged.
"""

from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass
from typing import Dict, List, Optional

import torch
from torch import Tensor

from protomotions.envs.control.ball_chase import (
    ANSWER_NO,
    ANSWER_NONE,
    ANSWER_YES,
    GoalConditioning,
    MaskedMimicGoalControl,
    MaskedMimicGoalControlConfig,
)
from protomotions.envs.control.chase_world import ground_heights_of
from protomotions.envs.control.task_inputs import TaskInputs
from protomotions.simulator.base_simulator.simulator_state import RobotState
from protomotions.utils import rotations

AUTHKEY = b"protomotions-vla"
NOTHING_SAID = "nothing yet"


def answer_kind(text: str) -> int:
    """ANSWER_* that a sentence commits to (as the training script grades it)."""
    t = (text or "").lower()
    if t.startswith("no") or "can't find" in t:
        return ANSWER_NO
    # "getting the green ball", "I'm sitting": found it / done it.
    if t.startswith("yes") or t.startswith("getting the") or t.startswith("i'm"):
        return ANSWER_YES
    return ANSWER_NONE



def targets_to_world(act: Tensor, root_pos: Tensor, root_rot: Tensor, ground_height):
    """Invert lerobot_recorder.masked_targets: robot-frame targets -> world.

    ``ground_height`` is the env's ground query (``TaskInputs.ground_height``:
    points [n, 2] -> heights [n]).

    act is [N, 9B + 2B + 1] over the conditionable bodies (position x y z,
    orientation fwd xyz up xyz; then on, rot_on per body; then seconds).
    Returns world positions [N, B, 3], orientations [N, B, 4] (xyzw), the
    bits [N, B, 2] as bools, and seconds [N].
    """
    n = act.shape[0]
    b = (act.shape[1] - 1) // 11
    poses = act[:, : 9 * b].view(n, b, 9)
    bits = act[:, 9 * b : 11 * b].view(n, b, 2) > 0.5
    spin = rotations.calc_heading_quat(root_rot, True)
    spin_b = spin.unsqueeze(1).expand(n, b, 4).reshape(-1, 4)
    flat = poses[..., :3].clone()
    flat[..., 2] = 0.0
    pos = rotations.quat_rotate(spin_b, flat.reshape(-1, 3), True).view(n, b, 3)
    pos[..., :2] += root_pos[:, :2].unsqueeze(1)
    ground = ground_heights_of(ground_height, pos[..., :2])
    pos[..., 2] = ground + poses[..., 2]
    local = rotations.tan_norm_to_quat(poses[..., 3:9].reshape(-1, 6), True)
    rot = rotations.quat_mul(spin_b, local, True).view(n, b, 4)
    # An orientation it does not ask for is only a placeholder (zeros are
    # not even a rotation): identity, masked out.
    ident = torch.zeros_like(rot)
    ident[..., 3] = 1.0
    rot = torch.where(bits[..., 1:2] & torch.isfinite(rot).all(-1, keepdim=True), rot, ident)
    return pos, rot, bits, act[:, 11 * b]


def blend_chunks(old: Optional[Tensor], old_t0: float, new: Tensor, new_t0: float,
                 now: float, frame_dt: float, blend_steps: int,
                 old_valid: Optional[Tensor] = None) -> Tensor:
    """A new chunk [N, H, D] (frame j due at new_t0 + j * frame_dt), its first
    frames from now on cross-faded from the old chunk at the same moments.

    The old chunk is what the robot is already doing; jumping straight to
    the new one would jerk at every seam. RTC's soft mask: the frame due now
    is all old, the next blend_steps fade linearly to all new, and moments
    the old chunk does not cover are the new one's alone. old_valid [N] says
    which envs' old chunk still applies (not after a new request was made).
    """
    if old is None or blend_steps <= 0:
        return new
    n, h, _ = new.shape
    now_j = (now - new_t0) / frame_dt
    shift = (new_t0 - old_t0) / frame_dt
    out = new.clone()
    for j in range(h):
        oi = int(round(j + shift))
        if j < math.floor(now_j + 1e-6) or not 0 <= oi < old.shape[1]:
            continue
        w = max(0.0, 1.0 - (j - math.floor(now_j + 1e-6)) / float(blend_steps))
        if w <= 0.0:
            break
        wv = torch.full((n, 1), w, device=new.device)
        if old_valid is not None:
            wv = wv * old_valid.float().unsqueeze(-1)
        out[:, j] = wv * old[:, oi] + (1.0 - wv) * new[:, j]
    return out


def hold_action(names: List[str], robot_config, chunk: int) -> Tensor:
    """"Stand where you are, facing the way you face": [chunk, D]."""
    act = torch.zeros(len(names))
    act[names.index("base_link_z")] = float(getattr(robot_config, "default_root_height", 0.34))
    act[names.index("base_link_fwd_x")] = 1.0
    act[names.index("base_link_up_z")] = 1.0
    act[names.index("base_link_on")] = 1.0
    act[names.index("base_link_rot_on")] = 1.0
    act[names.index("seconds")] = 0.5
    if "gaze_zoom" in names:
        act[names.index("gaze_zoom")] = 1.0
    return act.unsqueeze(0).expand(chunk, -1).clone()

@dataclass
class VlaGoalControlConfig(MaskedMimicGoalControlConfig):
    """The chase, driven by a VLA server instead of the demonstrator."""

    _target_: str = "protomotions.envs.control.vla_driver.VlaGoalControl"

    server: str = "localhost:6010"
    # One request for every throw ("is there a green ball?", "sit"), or None
    # for the recorder's mix of requests, one phrasing per throw.
    prompt: Optional[str] = None
    # The VLA runs at this rate (what it was trained on).
    vla_hz_rate: float = 10.0
    # Generate the answer text every Nth call; actions come every call.
    answer_every: int = 3
    camera: str = "front_camera"
    report_every: int = 250
    # Never block the sim on the model (real-time chunking). False: wait for
    # every reply, as a headless evaluation can afford to.
    async_inference: bool = True
    # How many frames of a new chunk are cross-faded from the old one. Off:
    # the actions are MaskedMimic TARGETS, not motor commands, and the prior
    # already moves smoothly between targets (a single-step model replacing
    # its target every frame drove smoothly); averaging two chunks that
    # disagree -- a search turning left vs right -- gives a target neither
    # meant.
    blend_steps: int = 0


class VlaGoalControl(MaskedMimicGoalControl):
    config: VlaGoalControlConfig

    def __init__(self, config: VlaGoalControlConfig, inputs: TaskInputs):
        super().__init__(config, inputs)
        n = inputs.num_envs
        add = self.state.add
        b = self.num_conditionable_bodies
        # The VLA's last conditioning, in the world: [N, B, 3], [N, B, 4],
        # [N, B, 2] over the conditionable bodies, and when it is due.
        self._vla_pos = add("vla_pos", (b, 3), torch.float, 0.0)
        self._vla_rot = add(
            "vla_rot", (b, 4), torch.float, self._identity_quat.cpu().expand(b, 4)
        )
        self._vla_bits = add("vla_bits", (b, 2), torch.bool, False)
        self._vla_has = False  # nothing asked yet
        self._vla_deadline = add("vla_deadline", (), torch.float, 0.0)
        self._vla_prev: List[str] = [NOTHING_SAID] * n
        self._vla_turned = add("vla_turned", (), torch.float, 0.0)
        # When this throw's request was made: the model is told how long ago.
        self._vla_asked_at = add("vla_asked_at", (), torch.float, 0.0)
        # Its own last commanded heading (egocentric), fed back like the answer.
        self._vla_prev_heading = add("vla_prev_heading", (), torch.float, 0.0)
        self._vla_skip = False
        self._vla_throw = add("vla_throw", (), torch.long, -1)
        self._vla_ticks = 0
        self._vla_calls = 0
        self._vla_started = False
        self._conn = None
        # The chunk being executed [N, H, D], the sim time of the frame it was
        # asked about, which frame of it is applied, and the request in flight.
        self._chunk: Optional[Tensor] = None
        self._chunk_t0 = 0.0
        self._chunk_throw = add("vla_chunk_throw", (), torch.long, -1)
        self._applied = -1
        self._pending = None  # (sim time, throw ids, wall time, wanted an answer)
        self._last_send = -1e9
        self._frame_dt = 1.0 / config.vla_hz_rate
        self._lag_frames: List[int] = []
        self._step_ms: List[float] = []
        self._agree = self._judged = 0
        self._act_ms: List[float] = []
        self._ans_ms: List[float] = []
        self._rtt_ms: List[float] = []
        # What the VLA would be handed for this frame -- its own last answer
        # and heading (the recorder's DAgger inputs); None before the first.
        self._vla_inputs_text: Optional[List[str]] = None
        self._vla_inputs_heading = add("vla_inputs_heading", (), torch.float, 0.0)

    @property
    def _vla_inputs_now(self):
        if self._vla_inputs_text is None:
            return None
        return self._vla_inputs_text, self._vla_inputs_heading

    @property
    def _label_mm(self) -> Optional[GoalConditioning]:
        """The demonstrator's conditioning this step: the DAgger label."""
        return self._mm

    # ------------------------------------------------------------------
    # The MaskedMimic conditioning -- the VLA's reply
    # ------------------------------------------------------------------

    def _drive(self, mm: GoalConditioning) -> GoalConditioning:
        """The demonstrator's conditioning is the label (_label_mm, kept by
        _compose before this); the VLA's is sent."""
        if not self._vla_has:
            return mm  # nothing asked yet: the demonstrator's first step stands
        n, steps = mm.ref_pos.shape[0], mm.ref_pos.shape[1]
        cond = self.conditionable_body_ids
        ref_pos, ref_rot = mm.ref_pos.clone(), mm.ref_rot.clone()
        ref_pos[:, :, cond] = self._vla_pos.unsqueeze(1).expand(-1, steps, -1, -1)
        ref_rot[:, :, cond] = self._vla_rot.unsqueeze(1).expand(-1, steps, -1, -1)
        masks = self._vla_bits.unsqueeze(1).expand(-1, steps, -1, -1).reshape(n, -1)
        remaining = (self._vla_deadline - self._now()).clamp(
            self.config.min_horizon_sec, self.config.max_horizon_sec
        )
        # The viewer's target spheres show where the VLA sends the trunk
        # (_write draws them from what is sent).
        return GoalConditioning(
            ref_pos=ref_pos,
            ref_rot=ref_rot,
            target_times=mm.target_times,
            time_offsets=remaining.unsqueeze(-1) * self._fractions().unsqueeze(0),
            target_poses_masks=mm.target_poses_masks,
            target_bodies_masks=masks.contiguous(),
        )

    def _apply(self, act: Tensor) -> None:
        """A reply ([N, 9B + 2B + 1], robot frame) as the world targets to send."""
        pos, rot, bits, seconds = targets_to_world(
            act, self._root_pos, self._root_rot, self.inputs.ground_height
        )
        self._vla_pos[:] = pos
        self._vla_rot[:] = rot
        self._vla_bits[:] = bits
        self._vla_has = True
        self._vla_deadline[:] = self._now() + seconds.clamp_min(self.config.min_horizon_sec)
        # base_link is the first conditionable body: its forward vector.
        fx, fy = act[:, 3], act[:, 4]
        self._vla_prev_heading[:] = torch.where(
            bits[:, 0, 1], torch.atan2(fy, fx), torch.zeros_like(fx)
        )

    # ------------------------------------------------------------------

    def _connect(self):
        from multiprocessing.connection import Client

        host, _, port = self.config.server.rpartition(":")
        print(f"[vla] connecting to {host}:{port} ...", flush=True)
        self._conn = Client((host or "localhost", int(port)), authkey=AUTHKEY)
        print("[vla] connected", flush=True)

    def _start(self) -> None:
        """First step: pin the typed request onto the throws, then re-throw."""
        self._vla_started = True
        source = self._ball_source()
        prompt = self.config.prompt
        if prompt:
            from protomotions.envs.control.lerobot_recorder import LeRobotRecorderConfig

            phrasings = LeRobotRecorderConfig().prompts
            poses = list(getattr(source.config, "poses", []))
            said = prompt.strip().lower()
            pose = next((i for i, name in enumerate(poses)
                         if said in phrasings.get(f"pose_{name}", [])), -1)
            source.force_pose = pose
            if pose >= 0:
                print(f"[vla] every throw: {prompt!r} (pose: {poses[pose]})", flush=True)
            else:
                colors = list(getattr(source.config, "colors", ["red"]))
                named = [i for i, c in enumerate(colors) if c in said]
                source.force_look = said.endswith("?")
                source.force_color = named[0] if named else -1
                kind = "question" if source.force_look else "fetch"
                what = colors[named[0]] if named else "any colour"
                print(f"[vla] every throw: {prompt!r} ({kind}, {what})", flush=True)
        ids = torch.arange(self.inputs.num_envs, device=self.inputs.device)
        source.throw(ids, self._root_pos, self._root_rot)

    def _prompts(self) -> List[str]:
        """What each dog is asked this throw, worded as the recordings word it."""
        n = self.inputs.num_envs
        if self.config.prompt:
            return [self.config.prompt] * n
        from protomotions.envs.control.lerobot_recorder import (
            LeRobotRecorderConfig, language_texts,
        )

        table = LeRobotRecorderConfig()
        source = self._ball_source()
        colors = list(getattr(source.config, "colors", None) or ["red"])
        texts = language_texts(self, source, table.prompts, table.responses, colors, n, self.inputs.device)
        return [prompt for prompt, _ in texts]

    def advance(self, state: RobotState) -> Dict[str, Tensor]:
        t_wall = time.time()
        # The VLA reads (and _apply places from) this step's measurement.
        self._latch(None, state)
        if not self._vla_started:
            self._start()
        source = self._ball_source()
        # A new throw: the dog has said nothing and turned nowhere yet.
        fresh = (source.throw_id != self._vla_throw).nonzero(as_tuple=False).flatten().tolist()
        for e in fresh:
            self._vla_prev[e] = NOTHING_SAID
        if fresh:
            ids = torch.tensor(fresh, device=self.inputs.device)
            self._vla_turned[ids] = 0.0
            self._vla_asked_at[ids] = self._now()[ids]
            self._vla_throw[ids] = source.throw_id[ids]
            self._vla_prev_heading[ids] = 0.0
            # The frame in hand was rendered before the throw: it shows the
            # old ball. Ask on the next one.
            self._vla_skip = True
        yaw_rate = rotations.quat_rotate_inverse(state.root_rot, state.root_ang_vel, True)[:, 2]
        self._vla_turned += yaw_rate.abs() * self.inputs.dt
        # What the VLA would be handed for this frame -- its own last answer
        # and heading. The recorder writes these as the INPUTS of a DAgger row.
        self._vla_inputs_text = list(self._vla_prev)
        self._vla_inputs_heading.copy_(self._vla_prev_heading)

        # The driver's own clock, shared by every env: the episode clock
        # (_now) goes back to zero when an env resets, and a chunk's frames
        # and the next request must not.
        now = self._vla_ticks * self.inputs.dt
        self._receive(now, block=not self.config.async_inference)
        if self._vla_skip:
            self._vla_skip = False
        elif self._pending is None and now - self._last_send >= self._frame_dt - 1e-6:
            self._send(now)
            if not self.config.async_inference:
                self._receive(now, block=True)
        self._execute(now)
        self._vla_ticks += 1
        logging = super().advance(state)
        self._score()
        self._step_ms.append((time.time() - t_wall) * 1000.0)
        return logging

    def _send(self, now: float) -> None:
        """Ask about the frame in hand; the reply is collected by _receive."""
        eye = self._eye()
        frames = self._world.camera_images().get(self.config.camera)
        if frames is None or eye is None:
            return
        if self._conn is None:
            self._connect()
        crops = eye.crop(frames)[..., :3].detach().cpu().numpy()
        gaze = eye.gaze().tolist()
        lean = self._lean_sign().tolist()
        prompts = self._prompts()
        elapsed = (self._now() - self._vla_asked_at).tolist()
        want_answer = self._vla_calls % max(self.config.answer_every, 1) == 0
        request = {
            "want_answer": want_answer,
            "envs": [
                {
                    "image": crops[e].tobytes(), "shape": crops[e].shape,
                    "prompt": prompts[e], "prev": self._vla_prev[e],
                    "turned": float(self._vla_turned[e]),
                    "elapsed": float(elapsed[e]),
                    "prev_heading": float(self._vla_prev_heading[e]),
                    "lean": "left" if lean[e] > 0 else "right",
                    "gaze": gaze[e],
                }
                for e in range(self.inputs.num_envs)
            ],
        }
        self._conn.send(request)
        self._pending = (now, self._vla_throw.clone(), time.time(), want_answer, prompts)
        self._last_send = now
        self._vla_calls += 1

    def _receive(self, now: float, block: bool) -> None:
        """Take the reply if it is in (or wait for it), and blend its chunk in."""
        if self._pending is None or (not block and not self._conn.poll(0)):
            return
        reply = self._conn.recv()
        t_obs, throw_at_send, wall, want_answer, prompts = self._pending
        self._pending = None
        self._rtt_ms.append((time.time() - wall) * 1000.0)
        self._act_ms.append(reply["action_ms"])
        if want_answer:
            self._ans_ms.append(reply["answer_ms"])
        new = torch.tensor(reply["actions"], device=self.inputs.device, dtype=torch.float32)
        if new.dim() == 2:
            new = new.unsqueeze(1)  # a model from before chunks: one step
        from protomotions.envs.control.lerobot_recorder import masked_target_names

        names = masked_target_names(self) + ["gaze_u", "gaze_v", "gaze_zoom"]
        if new.shape[-1] != len(names):
            raise RuntimeError(
                f"[vla] the model answers {new.shape[-1]} numbers, this robot's conditioning "
                f"plus gaze is {len(names)}: a model trained on an older recording"
            )
        # A reply about a frame from before this throw is about the old
        # request: stand still until one about the new one comes back.
        stale = throw_at_send != self._vla_throw
        if bool(stale.any()):
            new[stale] = hold_action(names, self.inputs.robot, new.shape[1]).to(new)
        old_valid = (self._chunk_throw == self._vla_throw) & ~stale
        # Registered as a constant: each reply replaces it whole, and a row
        # reset must not zero it (_chunk_throw says which rows it still fits).
        self._chunk = self.state.constant("vla_chunk", blend_chunks(
            self._chunk, self._chunk_t0, new, t_obs, now, self._frame_dt,
            self.config.blend_steps, old_valid,
        ))
        self._chunk_t0 = t_obs
        self._chunk_throw.copy_(self._vla_throw)
        self._applied = -1
        self._lag_frames.append(int((now - t_obs) / self._frame_dt + 1e-6))
        for e, said in enumerate(reply["answers"]):
            if said is None or bool(stale[e]):
                continue
            if said != self._vla_prev[e]:
                print(f"[vla] dog {e}: {prompts[e]!r} -> {said!r}", flush=True)
            self._vla_prev[e] = said

    def _execute(self, now: float) -> None:
        """Apply the chunk's frame for this moment, converted where the dog is now."""
        if self._chunk is None:
            return
        frame = int((now - self._chunk_t0) / self._frame_dt + 1e-6)
        frame = max(0, min(frame, self._chunk.shape[1] - 1))
        if frame == self._applied:
            return
        self._applied = frame
        act = self._chunk[:, frame]
        self._apply(act[:, :-3])
        eye = self._eye()
        if eye is not None:
            eye.set_external(act[:, -3:])
        if os.environ.get("PROTOMOTIONS_VLA_DEBUG"):
            heading = rotations.calc_heading(self._root_rot, True)
            c, s_ = torch.cos(heading[0]), torch.sin(heading[0])
            ball = self._ball().tar_pos[0, :2] - self._root_pos[0, :2]
            bx, by = float(c * ball[0] + s_ * ball[1]), float(-s_ * ball[0] + c * ball[1])
            a = act[0].tolist()
            b = len(self.conditionable_body_ids)
            legs_on = int(sum(x > 0.5 for x in a[9 * b + 2 : 11 * b : 2]))
            print(
                f"[vla-debug] frame {frame} prev={self._vla_prev[0]!r} "
                f"turned={math.degrees(float(self._vla_turned[0])):.0f} | trunk x {a[0]:+.2f} y {a[1]:+.2f} "
                f"z {a[2]:.2f} h {math.degrees(float(self._vla_prev_heading[0])):+.0f} "
                f"t {a[11 * b]:.2f} legs on {legs_on} gaze {a[-3]:+.2f} {a[-2]:+.2f} {a[-1]:.1f} "
                f"| ball body ({bx:+.2f}, {by:+.2f}) in_view={bool(self._ball_in_view[0])} "
                f"truth_answer={int(self._answer[0])} | label {self._debug_label()}",
                flush=True,
            )

    def _debug_label(self) -> str:
        """The demonstrator's conditioning for dog 0, as the VLA debug line shows its own."""
        from protomotions.envs.control.lerobot_recorder import masked_targets

        if self._label_mm is None:
            return "-"
        a = masked_targets(
            self._label_mm, self, self._root_pos, self._root_rot,
            self.inputs.ground_height,
        )[0].tolist()
        b = len(self.conditionable_body_ids)
        legs_on = int(sum(x > 0.5 for x in a[9 * b + 2 : 11 * b : 2]))
        return (f"trunk x {a[0]:+.2f} y {a[1]:+.2f} z {a[2]:.2f} "
                f"h {math.degrees(math.atan2(a[4], a[3])):+.0f} t {a[11 * b]:.2f} legs on {legs_on}")

    def _score(self) -> None:
        """Does what the VLA last said match what the demonstrator knows?"""
        said = torch.tensor([answer_kind(p) for p in self._vla_prev], device=self.inputs.device)
        self._agree += int((said == self._answer).sum())
        self._judged += self.inputs.num_envs
        if self._vla_ticks % self.config.report_every != 0 or not self._rtt_ms:
            return
        med = lambda xs: sorted(xs)[len(xs) // 2] if xs else float("nan")  # noqa: E731
        lag = sorted(self._lag_frames)
        print(
            f"[vla] answers agree with the demonstrator {100.0 * self._agree / max(self._judged, 1):.0f}% "
            f"of steps; model {med(self._act_ms):.0f} ms actions, {med(self._ans_ms):.0f} ms answer, "
            f"{med(self._rtt_ms):.0f} ms round trip; chunks land {med(lag)} frames late "
            f"(max {lag[-1] if lag else 0}); sim step {med(self._step_ms):.0f} ms median, "
            f"{max(self._step_ms) if self._step_ms else 0:.0f} ms max",
            flush=True,
        )
        self._agree = self._judged = 0
        self._act_ms, self._ans_ms, self._rtt_ms = [], [], []
        self._lag_frames, self._step_ms = [], []
