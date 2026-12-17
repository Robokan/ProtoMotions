# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Configuration classes for base simulator and domain randomization."""

import math
from typing import Literal, Tuple, List, Dict, Optional, Any, Union
import torch
import re
from dataclasses import dataclass, field


def get_matching_indices(
    names: List[str],
    names_to_match: Optional[List[str]] = None,
    indices_to_match: Optional[List[int]] = None,
) -> List[int]:
    """
    Get the indices of the names that match the given names or indices.

    Args:
        names: List of all available names
        names_to_match: List of regex patterns to match against names
        indices_to_match: List of indices to return directly

    Returns:
        List of indices where names match the regex patterns
    """
    assert (
        names_to_match is not None or indices_to_match is not None
    ), "Either names_to_match or indices_to_match must be provided"
    assert (
        names_to_match is None or indices_to_match is None
    ), "Only one of names_to_match or indices_to_match must be provided"

    if names_to_match is not None:
        # Set to store unique matching names (avoid duplicates from multiple regex)
        matching_names = set()

        # Go over all regex patterns
        for regex_pattern in names_to_match:
            # Find all names that match the current regex
            for i, name in enumerate(names):
                if re.fullmatch(regex_pattern, name):
                    assert (
                        i not in matching_names
                    ), f"Multiple regex patterns match the same name {name}"
                    matching_names.add(i)

        # Get indices for all unique matching names
        return list(matching_names)

    return indices_to_match


@dataclass
class MarkerConfig:
    """Configuration for a single marker instance."""

    size: Literal["tiny", "small", "regular", "large", "huge"] = field(
        default="regular", metadata={"help": "Marker size for visualization."}
    )
    scale: Optional[float] = field(
        default=None,
        metadata={"help": "Explicit marker scale; overrides the size preset."},
    )


@dataclass
class OnboardCameraConfig:
    """A camera bolted to the robot, rendering what the robot can see.

    Distinct from ``SimulatorConfig.camera``, which is where the VIEWER looks
    from. This one is a sensor: it is parented to a body of the articulation,
    moves with it, and its images are an observation.

    Rendering costs real time, so these are opt-in per experiment (an empty
    ``SimulatorConfig.onboard_cameras`` renders nothing) and the simulation
    app has to be launched with cameras enabled -- the entry points do that
    automatically when any are configured.
    """

    body_name: str = field(
        default="",
        metadata={
            "help": "Robot body to bolt the camera to (e.g. 'base_link'). "
            "Empty means the robot's own root body."
        },
    )
    pos: Tuple[float, float, float] = field(
        default=(0.0, 0.0, 0.0),
        metadata={"help": "Offset from that body's origin, in its frame (m)."},
    )
    pitch_deg: float = field(
        default=0.0,
        metadata={"help": "Downward tilt from level, degrees (positive = down)."},
    )
    yaw_deg: float = field(
        default=0.0,
        metadata={"help": "Rotation off straight ahead, degrees (positive = left)."},
    )
    width: int = field(default=224, metadata={"help": "Image width in pixels."})
    height: int = field(default=224, metadata={"help": "Image height in pixels."})
    horizontal_fov_deg: float = field(
        default=120.0,
        metadata={
            "help": "Horizontal field of view. The vertical one follows from "
            "the aspect ratio. Should match whatever field of view a policy "
            "is told the robot has -- see ball_chase's fov_deg."
        },
    )
    data_types: List[str] = field(
        default_factory=lambda: ["rgb"],
        metadata={"help": "Isaac Lab camera outputs, e.g. rgb, distance_to_camera."},
    )
    near_far: Tuple[float, float] = field(
        default=(0.05, 40.0), metadata={"help": "Clipping range (m)."}
    )
    update_period: float = field(
        default=0.0,
        metadata={
            "help": "Seconds between refreshes. 0 renders every control step; "
            "set it to 1/vla_hz to render only as often as the policy looks."
        },
    )


@dataclass
class VisualizationMarkerConfig:
    """Configuration for a group of visualization markers."""

    type: Literal["sphere", "arrow", "usd"] = field(
        default="sphere", metadata={"help": "Marker geometry type."}
    )
    usd_path: Optional[str] = field(
        default=None,
        metadata={
            "help": "For type='usd': asset path relative to "
            "protomotions/data/assets (e.g. 'usd/markers/circle_arrows.usd'). "
            "The asset's own materials are used verbatim -- this is how the "
            "IsaacLabASE game-controller markers are reproduced exactly."
        },
    )
    color: Tuple[float, float, float] = field(
        default=(1.0, 0.0, 0.0), metadata={"help": "RGB color values (0-1)."}
    )
    markers: List[MarkerConfig] = field(
        default_factory=list, metadata={"help": "List of marker configurations."}
    )
    camera_visible: bool = field(
        default=False,
        metadata={
            "help": "Let this marker appear in ONBOARD CAMERA images. Markers "
            "are normally annotation for a human -- a conditioned target, a "
            "velocity arrow -- and a policy learning from camera frames must "
            "not see them, or it learns to read the answer off the overlay "
            "instead of finding the object. Set True only for markers that "
            "stand in for a real thing in the world, like the chase ball. "
            "Enforced on headless (recording) runs; with a viewer open every "
            "marker renders, including into the camera."
        },
    )
    cast_shadows: bool = field(
        default=False,
        metadata={
            "help": "Spheres only: draw one real prim per env instead of a "
            "PointInstancer so the marker casts a shadow (RTX casts none from "
            "instancer instances). A prim per env -- viewer-scale env counts."
        },
    )


@dataclass
class MarkerState:
    """Represents the state of a marker in 3D space."""

    translation: torch.Tensor = field(
        default=None, metadata={"help": "Translation vector (position)."}
    )
    orientation: torch.Tensor = field(
        default=None, metadata={"help": "Orientation quaternion."}
    )
    color: Optional[Tuple[float, float, float]] = field(
        default=None, metadata={"help": "Optional RGB color override."}
    )


@dataclass
class ActionNoiseDomainRandomizationConfig:
    """Configuration for action noise domain randomization."""

    action_noise_range: Tuple[float, float] = field(
        default=None, metadata={"help": "Range (min, max) for action noise."}
    )
    dof_names: Optional[List[str]] = field(
        default=None, metadata={"help": "DOF names to apply noise to (regex patterns)."}
    )
    dof_indices: Optional[List[int]] = field(
        default=None, metadata={"help": "DOF indices to apply noise to."}
    )

    def __post_init__(self):
        """Validate that dof_names and dof_indices are not both provided."""
        if self.dof_names is not None and self.dof_indices is not None:
            raise ValueError("Only one of dof_names or dof_indices must be provided.")
        if self.dof_names is None and self.dof_indices is None:
            raise ValueError("Either dof_names or dof_indices must be provided.")
        if self.action_noise_range is None:
            raise ValueError("action_noise_range must be provided.")
        if self.action_noise_range[0] >= self.action_noise_range[1]:
            raise ValueError(
                "action_noise_range must be a tuple of two values where the first value is less than the second value."
            )


@dataclass
class LatencyDomainRandomizationConfig:
    """Configuration for action latency randomization."""

    max_latency_ms: float = field(
        default=0.0,
        metadata={
            "help": "Maximum action latency in milliseconds. Zero disables randomization."
        },
    )

    def __post_init__(self):
        if not math.isfinite(self.max_latency_ms) or self.max_latency_ms < 0.0:
            raise ValueError("max_latency_ms must be non-negative.")


@dataclass
class FrictionDomainRandomizationConfig:
    """Configuration for friction domain randomization."""

    num_buckets: int = field(
        default=10,
        metadata={"help": "Number of friction buckets for environments.", "min": 1},
    )
    static_friction_range: Optional[Tuple[float, float]] = field(
        default=(0.5, 1.5), metadata={"help": "Range (min, max) for static friction."}
    )
    dynamic_friction_range: Optional[Tuple[float, float]] = field(
        default=(0.5, 1.5), metadata={"help": "Range (min, max) for dynamic friction."}
    )
    restitution_range: Optional[Tuple[float, float]] = field(
        default=(0.0, 0.1), metadata={"help": "Range (min, max) for restitution."}
    )
    body_names: Optional[List[str]] = field(
        default=None,
        metadata={"help": "Body names to apply randomization to (regex patterns)."},
    )
    body_indices: Optional[List[int]] = field(
        default=None, metadata={"help": "Body indices to apply randomization to."}
    )

    def __post_init__(self):
        """Validate that body_names and body_indices are not both provided."""
        if self.body_names is not None and self.body_indices is not None:
            raise ValueError("Only one of body_names or body_indices must be provided.")
        if self.body_names is None and self.body_indices is None:
            raise ValueError("Either body_names or body_indices must be provided.")


@dataclass
class BodyMassDomainRandomizationConfig:
    """Configuration for robot rigid-body mass randomization.

    ``mass_range`` contains absolute kilograms.  Log-uniform sampling is the
    default because the useful range for small end-effectors spans orders of
    magnitude (for example, 1 g through 1 kg).  Inertia tensors are scaled by
    the same mass ratio by simulator backends that expose mutable inertias.
    """

    num_buckets: int = field(
        default=10,
        metadata={"help": "Number of mass buckets for environments.", "min": 1},
    )
    mass_range: Tuple[float, float] = field(
        default=(1e-3, 1.0),
        metadata={"help": "Absolute mass range in kilograms (min, max)."},
    )
    log_uniform: bool = field(
        default=True,
        metadata={"help": "Sample uniformly in log mass instead of linear mass."},
    )
    body_names: Optional[List[str]] = field(
        default=None,
        metadata={"help": "Body names to randomize (regex patterns)."},
    )
    body_indices: Optional[List[int]] = field(
        default=None, metadata={"help": "Body indices to randomize."}
    )

    def __post_init__(self):
        if self.num_buckets < 1:
            raise ValueError("num_buckets must be at least 1.")
        if self.body_names is not None and self.body_indices is not None:
            raise ValueError("Only one of body_names or body_indices must be provided.")
        if self.body_names is None and self.body_indices is None:
            raise ValueError("Either body_names or body_indices must be provided.")
        if len(self.mass_range) != 2:
            raise ValueError("mass_range must contain exactly two values.")
        mass_min, mass_max = self.mass_range
        if not (math.isfinite(mass_min) and math.isfinite(mass_max)):
            raise ValueError("mass_range values must be finite.")
        if mass_min <= 0 or mass_min >= mass_max:
            raise ValueError("mass_range must satisfy 0 < min < max.")

    def sample(self, num_samples: int, num_bodies: int, device=None) -> torch.Tensor:
        """Sample absolute masses with shape ``[num_samples, num_bodies]``."""

        samples = torch.rand(num_samples, num_bodies, device=device)
        mass_min, mass_max = self.mass_range
        if self.log_uniform:
            log_min = torch.log(torch.tensor(mass_min, device=device))
            log_max = torch.log(torch.tensor(mass_max, device=device))
            return torch.exp(samples * (log_max - log_min) + log_min)
        return samples * (mass_max - mass_min) + mass_min


@dataclass
class ObjectAssetDomainRandomizationConfig:
    """Configuration for scene object asset domain randomization.

    Ranges are absolute sampled values. When a range is set, it overrides the
    matching base value from each scene object's ObjectOptions.
    """

    num_buckets: int = field(
        default=10,
        metadata={"help": "Number of object asset property buckets.", "min": 1},
    )
    static_friction_range: Optional[Tuple[float, float]] = field(
        default=None,
        metadata={"help": "Absolute range (min, max) for object static friction."},
    )
    dynamic_friction_range: Optional[Tuple[float, float]] = field(
        default=None,
        metadata={"help": "Absolute range (min, max) for object dynamic friction."},
    )
    restitution_range: Optional[Tuple[float, float]] = field(
        default=None,
        metadata={"help": "Absolute range (min, max) for object restitution."},
    )
    mass_range: Optional[Tuple[float, float]] = field(
        default=None, metadata={"help": "Absolute range (min, max) for object mass."}
    )
    density_range: Optional[Tuple[float, float]] = field(
        default=None,
        metadata={"help": "Absolute range (min, max) for object density."},
    )
    center_of_mass_range: Optional[Dict[str, Tuple[float, float]]] = field(
        default=None,
        metadata={
            "help": (
                "Absolute local center-of-mass range per axis, e.g. "
                "{'x': (-0.05, 0.05), 'y': (0.0, 0.0), 'z': (0.0, 0.1)}."
            )
        },
    )

    def __post_init__(self):
        if self.num_buckets < 1:
            raise ValueError("num_buckets must be at least 1.")
        if self.mass_range is not None and self.density_range is not None:
            raise ValueError("Only one of mass_range or density_range may be set.")

        range_fields = (
            "static_friction_range",
            "dynamic_friction_range",
            "restitution_range",
            "mass_range",
            "density_range",
            "center_of_mass_range",
        )
        if all(getattr(self, field_name) is None for field_name in range_fields):
            raise ValueError(
                "At least one object asset randomization range is required."
            )
        for field_name in range_fields:
            value_range = getattr(self, field_name)
            if value_range is None:
                continue
            if field_name == "center_of_mass_range":
                self._validate_center_of_mass_range(value_range)
                continue
            if len(value_range) != 2 or value_range[0] >= value_range[1]:
                raise ValueError(
                    f"{field_name} must be a tuple of two values where min < max."
                )

    @staticmethod
    def _validate_center_of_mass_range(
        center_of_mass_range: Dict[str, Tuple[float, float]],
    ) -> None:
        if not center_of_mass_range:
            raise ValueError("center_of_mass_range must define at least one axis.")
        invalid_axes = set(center_of_mass_range) - {"x", "y", "z"}
        if invalid_axes:
            raise ValueError(
                f"center_of_mass_range contains invalid axes: {invalid_axes}"
            )
        for axis, value_range in center_of_mass_range.items():
            # Equal bounds let configs pin an axis while randomizing others.
            if len(value_range) != 2 or value_range[0] > value_range[1]:
                raise ValueError(
                    f"center_of_mass_range['{axis}'] must be a tuple of two values where min <= max."
                )

    def sample(self, num_samples: int, num_assets: int, device=None) -> Dict[str, Any]:
        """Sample absolute object asset properties for each bucket and asset."""

        def sample_range(value_range):
            if value_range is None:
                return None
            return (
                torch.rand(num_samples, num_assets, device=device)
                * (value_range[1] - value_range[0])
                + value_range[0]
            )

        center_of_mass = None
        if self.center_of_mass_range is not None:
            center_of_mass = torch.zeros(
                num_samples, num_assets, 3, device=device, dtype=torch.float
            )
            for axis_idx, axis in enumerate(("x", "y", "z")):
                value_range = self.center_of_mass_range.get(axis)
                if value_range is None:
                    continue
                center_of_mass[..., axis_idx] = (
                    torch.rand(num_samples, num_assets, device=device)
                    * (value_range[1] - value_range[0])
                    + value_range[0]
                )

        return {
            "static_friction": sample_range(self.static_friction_range),
            "dynamic_friction": sample_range(self.dynamic_friction_range),
            "restitution": sample_range(self.restitution_range),
            "mass": sample_range(self.mass_range),
            "density": sample_range(self.density_range),
            "center_of_mass": center_of_mass,
        }


@dataclass
class CenterOfMassDomainRandomizationConfig:
    """Configuration for center of mass domain randomization."""

    com_range: Dict[str, Tuple[float, float]] = field(
        default_factory=dict,
        metadata={
            "help": "Range per axis: {'x': (-0.1, 0.1), 'y': (-0.1, 0.1), 'z': (-0.1, 0.1)}"
        },
    )
    body_names: Optional[List[str]] = field(
        default=None,
        metadata={"help": "Body names to apply randomization to (regex patterns)."},
    )
    body_indices: Optional[List[int]] = field(
        default=None, metadata={"help": "Body indices to apply randomization to."}
    )

    def __post_init__(self):
        """Validate that com_range is a dictionary with valid keys."""
        if self.com_range is None:
            raise ValueError("com_range must be a dictionary with valid keys.")
        if not all(key in ["x", "y", "z"] for key in self.com_range.keys()):
            raise ValueError("com_range must be a dictionary with valid keys.")
        if self.body_names is None and self.body_indices is None:
            raise ValueError("Either body_names or body_indices must be provided.")
        if self.body_names is not None and self.body_indices is not None:
            raise ValueError("Only one of body_names or body_indices must be provided.")


@dataclass
class RobotNoiseConfig:
    """Reset-only uniform perturbations of joints and the physical root state.

    Measurement noise belongs to env.sensors, never to this reset config.
    """

    # DOF-level noise
    dof_pos_noise: Union[float, List[float]] = field(
        default=0.0,
        metadata={
            "help": "Noise scale for DOF positions. Scalar or per-DOF list (radians)."
        },
    )
    dof_vel_noise: Union[float, List[float]] = field(
        default=0.0,
        metadata={
            "help": "Noise scale for DOF velocities. Scalar or per-DOF list (rad/s)."
        },
    )

    # Root body noise
    root_pos_noise: Union[float, List[float]] = field(
        default=0.0,
        metadata={
            "help": "Noise scale for root position. Scalar or per-axis [x,y,z] (meters)."
        },
    )
    root_rot_noise: Union[float, List[float]] = field(
        default=0.0,
        metadata={
            "help": "Noise scale for root orientation. Scalar or per-axis [roll,pitch,yaw] (radians)."
        },
    )
    root_vel_noise: Union[float, List[float]] = field(
        default=0.0,
        metadata={
            "help": "Noise scale for root linear velocity. Scalar or per-axis [x,y,z] (m/s)."
        },
    )
    root_ang_vel_noise: Union[float, List[float]] = field(
        default=0.0,
        metadata={
            "help": "Noise scale for root angular velocity. Scalar or per-axis (rad/s)."
        },
    )

    def _is_nonzero(self, value: Union[float, List[float]]) -> bool:
        if isinstance(value, list):
            return any(v != 0.0 for v in value)
        return value != 0.0

    def has_noise(self) -> bool:
        """Check if any noise is configured."""
        return (
            self._is_nonzero(self.dof_pos_noise)
            or self._is_nonzero(self.dof_vel_noise)
            or self._is_nonzero(self.root_pos_noise)
            or self._is_nonzero(self.root_rot_noise)
            or self._is_nonzero(self.root_vel_noise)
            or self._is_nonzero(self.root_ang_vel_noise)
        )


@dataclass
class PushDomainRandomizationConfig:
    """Configuration for push/perturbation domain randomization.

    Applies random velocity impulses to the robot at random intervals to
    simulate external disturbances (bumps, pushes) for sim-to-real transfer.

    Push velocities are sampled uniformly from [-max, +max] for each component.
    Push is enabled when any velocity component is non-zero.
    """

    push_interval_range: Tuple[float, float] = field(
        default=(1.0, 3.0),
        metadata={"help": "Range (min, max) in seconds between pushes."},
    )
    max_linear_velocity: Tuple[float, float, float] = field(
        default=(0.0, 0.0, 0.0),
        metadata={"help": "Max linear velocity impulse (x, y, z) in m/s."},
    )
    max_angular_velocity: Tuple[float, float, float] = field(
        default=(0.0, 0.0, 0.0),
        metadata={"help": "Max angular velocity impulse (roll, pitch, yaw) in rad/s."},
    )

    def __post_init__(self):
        if self.push_interval_range[0] <= 0 or self.push_interval_range[1] <= 0:
            raise ValueError("push_interval_range values must be positive.")
        if self.push_interval_range[0] > self.push_interval_range[1]:
            raise ValueError(
                "push_interval_range[0] must be <= push_interval_range[1]."
            )

    def has_push(self) -> bool:
        """Check if any push velocity is configured (non-zero)."""
        return any(v != 0.0 for v in self.max_linear_velocity) or any(
            v != 0.0 for v in self.max_angular_velocity
        )


@dataclass
class ProjectileConfig:
    """Configuration for projectile cube throwing (J-key perturbation)."""

    num_projectiles: int = 0
    cube_half_size_range: Tuple[float, float] = (0.05, 0.15)  # per-pool-index size
    density: float = 500.0  # kg/m^3
    speed_range: Tuple[float, float] = (30.0, 40.0)  # m/s (ASE uses 30-40)
    spawn_distance_range: Tuple[float, float] = (4.0, 5.0)  # meters from robot
    spawn_height_range: Tuple[float, float] = (
        -0.65,
        1.1,
    )  # meters relative to robot root
    direction_noise_std: float = 0.1  # std of Gaussian noise added to aim direction
    hide_delay: float = 2.0  # seconds before cube disappears
    hide_z: float = -2.0  # z-position when hidden
    hide_spacing: float = 4.0  # z-spacing between hidden projectile slots

    def get_sizes(self) -> list:
        """Return per-pool-index half sizes, linearly interpolated."""
        lo, hi = self.cube_half_size_range
        n = self.num_projectiles
        if n == 1:
            return [lo]
        return [lo + (hi - lo) * i / (n - 1) for i in range(n)]

    def hidden_z_for_index(self, projectile_index: int) -> float:
        """Return a hidden z-position that avoids projectile-projectile overlap."""
        return self.hide_z - self.hide_spacing * projectile_index


@dataclass
class DomainRandomizationConfig:
    """Configuration for domain randomization."""

    action_noise: Optional[ActionNoiseDomainRandomizationConfig] = field(
        default=None, metadata={"help": "Action noise configuration."}
    )
    latency: Optional[LatencyDomainRandomizationConfig] = field(
        default=None, metadata={"help": "Action latency randomization configuration."}
    )
    friction: Optional[FrictionDomainRandomizationConfig] = field(
        default=None, metadata={"help": "Friction randomization configuration."}
    )
    body_mass: Optional[BodyMassDomainRandomizationConfig] = field(
        default=None,
        metadata={"help": "Robot rigid-body mass randomization configuration."},
    )
    center_of_mass: Optional[CenterOfMassDomainRandomizationConfig] = field(
        default=None, metadata={"help": "Center of mass randomization configuration."}
    )
    object_assets: Optional[ObjectAssetDomainRandomizationConfig] = field(
        default=None,
        metadata={"help": "Scene object asset property randomization configuration."},
    )
    push: Optional[PushDomainRandomizationConfig] = field(
        default=None,
        metadata={"help": "Push/perturbation randomization for sim-to-real transfer."},
    )


@dataclass
class SimParams:
    """Configuration for core simulation parameters.

    Physics steps per control step are not stored here: the policy's control
    rate is ``RobotConfig.control_hz`` and ``Simulator.__init__`` derives the
    decimation as ``sim.fps // control_hz``.
    """

    fps: Optional[int] = field(
        default=None,
        metadata={
            "help": "Simulation frames per second. None means derive it as "
            "control_hz times the backend's physics substeps per control step; "
            "an explicit value is honoured and must be a multiple of control_hz.",
            "min": 1,
        },
    )



@dataclass
class RoomsConfig:
    """One room per env: a visual scene around each robot, randomized.

    The room is VISUAL. Physics stays on the terrain the policy was trained
    on; the room's own colliders are switched off, so walls do not stop a
    robot -- the task keeps it inside instead (the chase throws and bounds
    its balls within the room). Walls do block the camera, which is the
    point: other envs are out of sight, and the scene varies.
    """

    usd_path: str = field(
        default="{ISAAC_NUCLEUS_DIR}/Environments/Simple_Warehouse/warehouse.usd",
        metadata={"help": "The room. {ISAAC_NUCLEUS_DIR} etc. are expanded."},
    )
    spacing: float = field(
        default=45.0,
        metadata={"help": "Centre-to-centre distance between rooms (m). 45 "
                  "clears a 24 x 39 m warehouse with room to spare and fits "
                  "a 5 x 4 grid (20 envs) on the default 200 m terrain."},
    )
    # Measured in Simple_Warehouse (Isaac 6.0): walls x[-10.3, 9.4]
    # y[-12.2, 18.0], racks and pallets along the -x wall, and a line of
    # floor-to-ceiling pillars down x ~ -1.3..0.4 every 6 m. The clear floor
    # is the +x bay, x[1.2, 8.8] y[-11.5, 17.3].
    floor_center: Tuple[float, float] = field(
        default=(5.0, 2.9),
        metadata={
            "help": "Centre of the usable floor in the room USD's own "
            "coordinates. The room is placed so this lands on the env's "
            "room centre, where the robot spawns."
        },
    )
    half_extent: Tuple[float, float] = field(
        default=(3.8, 14.4),
        metadata={
            "help": "Usable floor around the room centre, +/- x and y (m): "
            "where the robot and every ball stay."
        },
    )
    z_offset: float = field(
        default=0.005,
        metadata={"help": "Lift the room's floor this much above the terrain "
                  "so the two surfaces do not z-fight."},
    )
    props: List[str] = field(
        default_factory=lambda: [
            "{ISAAC_NUCLEUS_DIR}/Environments/Simple_Warehouse/Props/SM_CardBoxA_01.usd",
            "{ISAAC_NUCLEUS_DIR}/Environments/Simple_Warehouse/Props/SM_CardBoxB_01_681.usd",
            "{ISAAC_NUCLEUS_DIR}/Environments/Simple_Warehouse/Props/SM_PaletteA_01.usd",
        ],
        metadata={"help": "Clutter scattered along the edges of the floor."},
    )
    props_per_room: int = field(
        default=8, metadata={"help": "How many props each room gets."}
    )
    prop_band: float = field(
        default=0.6,
        metadata={"help": "Props sit in this band just outside half_extent (m)."},
    )
    randomize: bool = field(
        default=True,
        metadata={"help": "Re-randomize a room's lights, surfaces and props "
                  "(Replicator) whenever the task asks -- the chase does on "
                  "every throw."},
    )

@dataclass
class SimulatorConfig:
    """Main configuration class for the simulator."""

    _target_: str = field(
        default=None, metadata={"help": "Path to the simulator class."}
    )
    w_last: bool = field(
        default=None,
        metadata={"help": "Quaternion format: True for xyzw, False for wxyz."},
    )
    default_robot_friction: float = field(
        default=1.0,
        metadata={
            "help": "Friction coefficient assigned to character collision shapes.",
            "min": 0.0,
        },
    )
    headless: bool = field(
        default=None, metadata={"help": "Run without GUI visualization."}
    )
    num_envs: int = field(
        default=None, metadata={"help": "Number of parallel environments.", "min": 1}
    )
    sim: SimParams = field(
        default=None, metadata={"help": "Simulation parameters (fps)."}
    )
    experiment_name: str = field(
        default=None, metadata={"help": "Name for this experiment (used for logging)."}
    )
    camera: Optional[Any] = field(
        default=None, metadata={"help": "Camera configuration for rendering."}
    )
    rooms: Optional["RoomsConfig"] = field(
        default=None,
        metadata={
            "help": "Put each env's robot in its own room (e.g. a warehouse), "
            "a copy per env on a grid, randomized by Replicator. None: the "
            "plain shared ground. See RoomsConfig."
        },
    )
    onboard_cameras: Dict[str, OnboardCameraConfig] = field(
        default_factory=dict,
        metadata={
            "help": "Cameras carried BY the robot, keyed by name (the viewer "
            "camera above is a different thing). Empty by default: rendering "
            "them costs time, so each experiment opts in."
        },
    )
    record_viewer: bool = field(
        default=False, metadata={"help": "Record viewer output to video."}
    )
    viewer_record_dir: str = field(
        default="output/recordings/viewer",
        metadata={"help": "Directory for viewer recordings."},
    )
    domain_randomization: Optional[DomainRandomizationConfig] = field(
        default=None,
        metadata={
            "help": "Domain randomization configuration for sim-to-real transfer."
        },
    )
    projectile: ProjectileConfig = field(
        default_factory=lambda: ProjectileConfig(),
        metadata={
            "help": (
                "Projectile cube perturbation configuration (J-key throws). "
                "Training defaults to no projectiles; inference enables one."
            )
        },
    )
    pd_target_max_accel: Optional[float] = field(
        default=None,
        metadata={
            "help": (
                "Maximum acceleration (second derivative) of PD targets in rad/step^2. "
                "Limits how quickly the direction of action change can reverse, preventing "
                "oscillatory jerk while allowing large single-step corrections. "
                "None = disabled (no acceleration limit)."
            ),
            "min": 0.0,
        },
    )

    def __post_init__(self):
        assert self._target_ is not None, "SimulatorConfig._target_ must be provided"
        assert self.w_last is not None, "SimulatorConfig.w_last must be provided"
        assert self.headless is not None, "SimulatorConfig.headless must be provided"
        assert self.num_envs is not None, "SimulatorConfig.num_envs must be provided"
        assert self.sim is not None, "SimulatorConfig.sim must be provided"
        assert (
            self.experiment_name is not None
        ), "SimulatorConfig.experiment_name must be provided"
        # The action-latency bound is checked in Simulator.__init__, where the
        # robot's control_hz is known: max_latency_ms must not exceed one control
        # interval (1000 / control_hz ms). SimParams has no decimation to check.

    def apply_inference_defaults(self) -> None:
        """Make the J-key projectile perturbation available during inference.

        Training defaults to no projectiles; inference enables one so the key
        does something. A recipe or ``--overrides`` can still set any pool size,
        including zero.
        """
        if self.projectile.num_projectiles == 0:
            self.projectile.num_projectiles = 1


@dataclass
class SimBodyOrdering:
    """Configuration for the ordering of bodies in the simulation."""

    body_names: List[str] = field(
        default_factory=list, metadata={"help": "Ordered list of rigid body names."}
    )
    dof_names: List[str] = field(
        default_factory=list, metadata={"help": "Ordered list of DOF (joint) names."}
    )
