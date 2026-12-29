# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0

"""What the chase controls read beyond their TaskInputs, in one place.

A control reads ``self.inputs`` and nothing else (``control/base.py``). The
go2 ball chase needs six things that value does not carry:

* its sibling chase controls -- the ball, the demonstrator, the eye, the
  recorder -- which the old components reached through
  ``env.control_manager.components[name]``;
* the onboard cameras' latest frames (``simulator.get_camera_images``) and
  their configs (``simulator.config.onboard_cameras``);
* the foot loads (``simulator.get_contact_forces`` + ``contact_layout``);
* the rooms (``SimulatorConfig.rooms``: the room centres, their half extent,
  and ``simulator.randomize_rooms`` -- a write, one per throw);
* the motion library by clip NAME (``motion_files``, ``num_motions``), which
  ``PlacedReference`` does not expose;
* which env the viewer follows (the caption).

:class:`ChaseWorld` is that channel, one per ``TaskInputs`` (so one per env),
shared by every chase control built from it. The siblings register
themselves by role (:data:`ROLES`) when constructed and are looked up lazily,
so dict order in ``control_components`` does not matter for the lookup (it
still sets the order they advance in).

Where the simulator-side facts come from, in order:

1. :meth:`ChaseWorld.bind` -- explicit providers (a test, or a launcher that
   hands them over);
2. the same-named fields of ``TaskInputs``, should the env ever declare them
   (``camera_images``, ``onboard_cameras``, ``contact_load``, ``rooms``);
3. otherwise the placed reference's own handles: the spawn placer it is
   built over holds the simulator and the room centres, and its motion
   owner the motion library. That last route is a SHIM -- it reaches through
   private attributes of ``PlacedReference`` -- kept in this one module so
   the day the env declares these channels on ``TaskInputs`` only the
   resolver here changes.

Nothing here holds the simulator as an attribute
(``ControlManager.check_holds_no_handles`` walks the controls, and a world
is not a handle), and every read is lazy: a world built in a test without a
simulator only fails if a test asks it for a camera.
"""

from __future__ import annotations

import weakref
from typing import Any, Callable, Dict, Optional, Sequence, Tuple

import torch
from torch import Tensor

# The sibling roles a chase control registers under.
ROLES = ("ball", "goal", "eye", "recorder")

_WORLDS: Dict[int, "ChaseWorld"] = {}


class ChaseWorld:
    """The chase controls' shared channel; see the module docstring."""

    def __init__(self, inputs):
        self._inputs_ref = weakref.ref(inputs)
        self._peers: Dict[str, Any] = {}
        self._bound: Dict[str, Any] = {}
        self._warned: set = set()

    # ------------------------------------------------------------------
    # One per TaskInputs
    # ------------------------------------------------------------------

    @classmethod
    def of(cls, inputs) -> "ChaseWorld":
        """The world of ``inputs`` (created on first use, dropped with it)."""
        key = id(inputs)
        world = _WORLDS.get(key)
        if world is None or world._inputs_ref() is not inputs:
            world = cls(inputs)
            _WORLDS[key] = world
            weakref.finalize(inputs, _WORLDS.pop, key, None)
        return world

    @property
    def inputs(self):
        inputs = self._inputs_ref()
        if inputs is None:
            raise RuntimeError("the TaskInputs this chase world served is gone")
        return inputs

    # ------------------------------------------------------------------
    # Siblings
    # ------------------------------------------------------------------

    def register(self, role: str, component: Any) -> None:
        """Make ``component`` the sibling of ``role`` (one per role)."""
        if role not in ROLES:
            raise ValueError(f"unknown chase role '{role}' (one of {ROLES})")
        held = self._peers.get(role)
        if held is not None and held is not component:
            raise ValueError(
                f"two chase controls claim the '{role}' role "
                f"({type(held).__name__} and {type(component).__name__})"
            )
        self._peers[role] = component

    def peer(self, role: str, required: bool = True) -> Any:
        """The sibling of ``role``; None (or a clear error) when absent."""
        component = self._peers.get(role)
        if component is None and required:
            raise LookupError(
                f"no chase control has the '{role}' role: add it to "
                "env.control_components (see examples/experiments/masked_mimic/"
                "chase_ball.py)"
            )
        return component

    # ------------------------------------------------------------------
    # Providers
    # ------------------------------------------------------------------

    def bind(self, **providers: Any) -> "ChaseWorld":
        """Hand over providers explicitly: ``simulator``, ``motion_lib``,
        ``room_centers`` (a tensor or None), or any of the per-fact
        callables (``camera_images(kind)``, ``contact_load(names)``)."""
        self._bound.update(providers)
        return self

    def _declared(self, name: str) -> Any:
        if name in self._bound:
            return self._bound[name]
        return getattr(self.inputs, name, None)

    def _spawn(self):
        reference = self.inputs.reference
        return getattr(reference, "_spawn", None) if reference is not None else None

    def simulator(self):
        """The simulator, for the reads below only (never stored on a control)."""
        if "simulator" in self._bound:
            return self._bound["simulator"]
        spawn = self._spawn()
        return getattr(spawn, "simulator", None)

    def motion_lib(self):
        """The installed motion library (clip names, counts, poses)."""
        if "motion_lib" in self._bound:
            return self._bound["motion_lib"]
        reference = self.inputs.reference
        motion = getattr(reference, "_motion", None)
        lib = getattr(motion, "motion_lib", None)
        if lib is None:
            raise RuntimeError("the chase needs a motion library and has none")
        return lib

    # ------------------------------------------------------------------
    # Cameras
    # ------------------------------------------------------------------

    def camera_images(self, data_type: str = "rgb") -> Dict[str, Tensor]:
        """Latest frame per onboard camera, keyed by name; ``{}`` without any."""
        declared = self._declared("camera_images")
        if callable(declared):
            return declared(data_type) or {}
        sim = self.simulator()
        if sim is None or not hasattr(sim, "get_camera_images"):
            return {}
        return sim.get_camera_images(data_type) or {}

    def onboard_cameras(self) -> Dict[str, Any]:
        """The configured onboard cameras (``SimulatorConfig.onboard_cameras``)."""
        declared = self._declared("onboard_cameras")
        if declared is not None:
            return dict(declared)
        sim = self.simulator()
        config = getattr(sim, "config", None)
        return dict(getattr(config, "onboard_cameras", None) or {})

    def followed_env(self) -> int:
        """The env the viewer camera follows (0 without a viewer)."""
        sim = self.simulator()
        target = getattr(sim, "_camera_target", None) or {}
        try:
            return int(target.get("env", 0))
        except AttributeError:
            return 0

    # ------------------------------------------------------------------
    # Contacts
    # ------------------------------------------------------------------

    def contact_load(self, names: Sequence[str]) -> Optional[Tensor]:
        """[N, len(names)] contact-force magnitude on each named body (summed
        over every partner), or None when the simulator reports no contacts
        or a body is not a contact row."""
        names = list(names)
        if not names:
            return None
        declared = self._declared("contact_load")
        if callable(declared):
            return declared(names)
        sim = self.simulator()
        if sim is None or not getattr(sim, "contacts_enabled", False):
            return None
        layout = getattr(sim, "contact_layout", None)
        rows = getattr(layout, "body_index", None) or {}
        if any(name not in rows for name in names):
            return None
        forces = sim.get_contact_forces()  # [N, body, partner, 3]
        picked = forces[:, [rows[name] for name in names]].sum(dim=2)
        return picked.norm(dim=-1)

    def contact_sensor_count(self) -> int:
        """How many contact sensors the backend built (a readout only)."""
        sim = self.simulator()
        return len(getattr(sim, "_contact_sensor_map", None) or {})

    # ------------------------------------------------------------------
    # Rooms
    # ------------------------------------------------------------------

    def rooms(self):
        """``SimulatorConfig.rooms``, or None."""
        declared = self._declared("rooms")
        if declared is not None:
            return declared
        sim = self.simulator()
        return getattr(getattr(sim, "config", None), "rooms", None)

    def room_centers(self) -> Optional[Tensor]:
        """[N, 2] room centres, or None without rooms."""
        if "room_centers" in self._bound:
            return self._bound["room_centers"]
        spawn = self._spawn()
        return getattr(spawn, "room_centers", None) if spawn is not None else None

    def room_bounds(self, margin: float) -> Optional[Tensor]:
        """[N, 4] (x_lo, x_hi, y_lo, y_hi) of each env's room floor, ``margin``
        in from every wall; None without rooms."""
        centers = self.room_centers()
        rooms = self.rooms()
        if centers is None or rooms is None:
            return None
        hx, hy = rooms.half_extent
        return torch.stack(
            [
                centers[:, 0] - hx + margin,
                centers[:, 0] + hx - margin,
                centers[:, 1] - hy + margin,
                centers[:, 1] + hy - margin,
            ],
            dim=-1,
        )

    def randomize_rooms(self, env_ids: Tensor) -> None:
        """Re-randomize these envs' rooms (a no-op without rooms)."""
        declared = self._declared("randomize_rooms")
        if callable(declared):
            declared(env_ids)
            return
        sim = self.simulator()
        randomize = getattr(sim, "randomize_rooms", None)
        if randomize is not None:
            randomize(env_ids)

    # ------------------------------------------------------------------

    def warn_once(self, key: str, message: str) -> None:
        """Print ``message`` the first time ``key`` is warned about."""
        if key in self._warned:
            return
        self._warned.add(key)
        print(message, flush=True)


def ground_heights_of(ground_height: Callable[[Tensor], Tensor], xy: Tensor) -> Tensor:
    """Ground height under every point of ``xy`` [..., 2 or 3], shaped [...]."""
    flat = xy.reshape(-1, xy.shape[-1])
    return ground_height(flat).reshape(xy.shape[:-1])


__all__: Tuple[str, ...] = ("ChaseWorld", "ROLES", "ground_heights_of")
