"""Unified configuration and robot firmware limit resolution for Gen3 tools.

Clear separation of parameter ownership:
- Robot firmware limits (`RobotTwistLimits`): read directly from Kortex
  `GetAllKinematicSoftLimits` (CARTESIAN_JOYSTICK & ANGULAR_JOYSTICK) /
  `GetKinematicHardLimits`.
- Software overrides (`ControlConfig` / `ObservationConfig`): optional user
  settings loaded from JSON and/or CLI. A speed limit of `None` means no
  software override is applied (follows robot firmware soft_limits directly).
"""
from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
import struct

import numpy as np

from probe import ROOT

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent / 'config' / 'follow_config.json'


def _require_positive(name, value):
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value) or value <= 0:
        raise ValueError(f'{name} must be a finite positive number (got {value!r})')
    return float(value)


def _require_nonnegative(name, value):
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value) or value < 0:
        raise ValueError(f'{name} must be a finite nonnegative number (got {value!r})')
    return float(value)


def _optional_positive(name, value):
    if value is None:
        return None
    return _require_positive(name, value)


def load_mesh_bounds(path, scale=1.0):
    """Compute axis-aligned bounding box [[xmin,ymin,zmin],[xmax,ymax,zmax]] in metres."""
    scale = _require_positive('mesh_scale', scale)
    mesh_path = Path(path)
    if not mesh_path.is_file():
        raise FileNotFoundError(f'Mesh file not found: {mesh_path}')
    suffix = mesh_path.suffix.lower()
    if suffix == '.stl':
        raw = mesh_path.read_bytes()
        if len(raw) >= 84:
            tri_count = struct.unpack('<I', raw[80:84])[0]
            if len(raw) == 84 + tri_count * 50 and tri_count > 0:
                dtype = np.dtype([
                    ('normal', '<f4', (3,)),
                    ('v0', '<f4', (3,)),
                    ('v1', '<f4', (3,)),
                    ('v2', '<f4', (3,)),
                    ('attr', '<u2'),
                ])
                tris = np.frombuffer(raw, dtype=dtype, offset=84, count=tri_count)
                vertices = np.concatenate((tris['v0'], tris['v1'], tris['v2']), axis=0).astype(np.float64)
                return _bounds_from_vertices(vertices, scale)
        verts = []
        for line in raw.decode('utf-8', errors='ignore').splitlines():
            parts = line.strip().split()
            if len(parts) == 4 and parts[0].lower() == 'vertex':
                verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
        if not verts:
            raise ValueError(f'Could not parse STL vertices from {mesh_path}')
        return _bounds_from_vertices(np.asarray(verts, dtype=np.float64), scale)
    if suffix == '.obj':
        verts = []
        for line in mesh_path.read_text(encoding='utf-8', errors='ignore').splitlines():
            parts = line.strip().split()
            if len(parts) >= 4 and parts[0] == 'v':
                verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
        if not verts:
            raise ValueError(f'Could not parse OBJ vertices from {mesh_path}')
        return _bounds_from_vertices(np.asarray(verts, dtype=np.float64), scale)
    raise ValueError(f'Unsupported mesh format for automatic bounds: {mesh_path.suffix}')


def _bounds_from_vertices(vertices, scale):
    if vertices.ndim != 2 or vertices.shape[1] != 3 or not len(vertices) or not np.isfinite(vertices).all():
        raise ValueError('Mesh vertices must be finite N×3 coordinates')
    scaled = vertices * scale
    low = scaled.min(axis=0)
    high = scaled.max(axis=0)
    if np.any(high <= low):
        raise ValueError('Mesh has degenerate bounding box')
    return [low.tolist(), high.tolist()]


@dataclass(frozen=True)
class RobotConfig:
    ip: str = '192.168.1.10'
    loop_period_s: float = 0.05
    read_timeout_ms: int = 2000
    feedback_timeout_ms: int = 800
    motion_timeout_ms: int = 200
    comm_glitch_grace_ticks: int = 2
    comm_recovery_timeout_s: float = 5.0

    def __post_init__(self):
        object.__setattr__(self, 'loop_period_s', _require_positive('loop_period_s', self.loop_period_s))
        object.__setattr__(self, 'comm_recovery_timeout_s', _require_nonnegative('comm_recovery_timeout_s', self.comm_recovery_timeout_s))
        for name in ('read_timeout_ms', 'feedback_timeout_ms', 'motion_timeout_ms'):
            val = getattr(self, name)
            if not isinstance(val, int) or isinstance(val, bool) or val <= 0:
                raise ValueError(f'{name} must be a positive integer')
        if not isinstance(self.comm_glitch_grace_ticks, int) or isinstance(self.comm_glitch_grace_ticks, bool) or self.comm_glitch_grace_ticks < 0:
            raise ValueError('comm_glitch_grace_ticks must be a nonnegative integer')


@dataclass(frozen=True)
class ObjectConfig:
    mesh: str = 'SR300_step_target_M4.stl'
    mesh_scale: float = 0.001
    mesh_color: tuple[int, int, int] | None = (255, 255, 255)
    bounds_m: tuple[tuple[float, float, float], tuple[float, float, float]] | None = None
    center_m: tuple[float, float, float] | None = None

    def __post_init__(self):
        object.__setattr__(self, 'mesh_scale', _require_positive('mesh_scale', self.mesh_scale))
        if self.mesh_color is not None:
            color = tuple(int(c) for c in self.mesh_color)
            if len(color) != 3 or any(c < 0 or c > 255 for c in color):
                raise ValueError('mesh_color must be three integers in 0..255')
            object.__setattr__(self, 'mesh_color', color)
        if self.bounds_m is not None:
            arr = np.asarray(self.bounds_m, dtype=float)
            if arr.shape != (2, 3) or not np.isfinite(arr).all() or np.any(arr[1] <= arr[0]):
                raise ValueError('bounds_m must be 2×3 finite increasing min/max coordinates')
            object.__setattr__(self, 'bounds_m', (tuple(arr[0].tolist()), tuple(arr[1].tolist())))
        if self.center_m is not None:
            arr = np.asarray(self.center_m, dtype=float)
            if arr.shape != (3,) or not np.isfinite(arr).all():
                raise ValueError('center_m must be a finite 3-element vector')
            object.__setattr__(self, 'center_m', tuple(arr.tolist()))

    def mesh_path(self, root=ROOT):
        path = Path(self.mesh)
        return path if path.is_absolute() else (Path(root) / path)

    def resolve_geometry(self, root=ROOT, mesh_override=None, scale_override=None):
        """Return (bounds_m, center_m) in object coordinates (metres)."""
        if self.bounds_m is not None and mesh_override is None:
            bounds = [list(self.bounds_m[0]), list(self.bounds_m[1])]
        else:
            mesh_path = Path(mesh_override) if mesh_override else self.mesh_path(root)
            scale = scale_override if scale_override is not None else self.mesh_scale
            bounds = load_mesh_bounds(mesh_path, scale)
        if self.center_m is not None and mesh_override is None:
            center = list(self.center_m)
        else:
            center = ((np.asarray(bounds[0]) + np.asarray(bounds[1])) / 2.0).tolist()
        return bounds, center


@dataclass(frozen=True)
class ControlConfig:
    follow_mode: str = 'pose'
    position_gain: float = 3.0
    rotation_gain: float = 2.0
    position_deadband_m: float = 0.0
    rotation_deadband_deg: float = 0.0
    linear_speed_limit_m_s: float | None = None
    angular_speed_limit_deg_s: float | None = None
    joint_speed_limit_deg_s: float | None = None
    linear_accel_limit_m_s2: float | None = 0.6
    angular_accel_limit_deg_s2: float | None = 90.0
    observation_timeout_s: float = 0.5
    feedback_timeout_s: float = 0.2
    max_step_s: float = 0.2
    continuous_deadband: bool = True
    auto_resume_on_relocalize: bool = True
    # SE(3) One-Euro Filter & jump/occlusion outlier gate (None cutoff disables filtering)
    filter_min_cutoff_pos_hz: float | None = 1.0
    filter_beta_pos: float = 20.0
    filter_min_cutoff_rot_hz: float | None = 0.5
    filter_beta_rot: float = 8.0
    filter_max_pos_jump_m: float | None = 0.12
    filter_max_rot_jump_deg: float | None = 45.0
    filter_jump_confirm_frames: int = 3
    # Optional object velocity feedforward (0.0 disables; ready for high-speed tracking)
    feedforward_gain: float = 0.0
    # 7-DOF constrained QP differential IK & deadzone safety envelope parameters
    nullspace_weight: float = 0.25
    nullspace_gain: float = 0.6
    singularity_damping: float = 0.002
    limit_stop_margin_deg: float = 5.0
    limit_slow_margin_deg: float = 25.0
    braking_accel_scale: float = 0.75
    reach_safety_margin_m: float = 0.035
    min_base_radius_m: float = 0.16
    min_z_m: float | None = None
    enable_reachability_guard: bool = True
    unreachable_pos_threshold_m: float = 0.06
    unreachable_rot_threshold_deg: float = 25.0

    def __post_init__(self):
        if self.follow_mode not in ('position', 'pose'):
            raise ValueError("follow_mode must be 'position' or 'pose'")
        for flag in ('continuous_deadband', 'auto_resume_on_relocalize', 'enable_reachability_guard'):
            if type(getattr(self, flag)) is not bool:
                raise ValueError(f'{flag} must be boolean')
        for name in ('position_gain', 'rotation_gain', 'observation_timeout_s', 'feedback_timeout_s',
                     'max_step_s', 'unreachable_pos_threshold_m', 'unreachable_rot_threshold_deg'):
            object.__setattr__(self, name, _require_positive(name, getattr(self, name)))
        for name in ('position_deadband_m', 'rotation_deadband_deg',
                     'filter_beta_pos', 'filter_beta_rot', 'feedforward_gain',
                     'nullspace_weight', 'nullspace_gain', 'singularity_damping',
                     'limit_stop_margin_deg', 'reach_safety_margin_m', 'min_base_radius_m'):
            object.__setattr__(self, name, _require_nonnegative(name, getattr(self, name)))
        object.__setattr__(self, 'limit_slow_margin_deg', _require_positive('limit_slow_margin_deg', self.limit_slow_margin_deg))
        if self.limit_stop_margin_deg >= self.limit_slow_margin_deg:
            raise ValueError('limit_stop_margin_deg must be smaller than limit_slow_margin_deg')
        if not math.isfinite(self.braking_accel_scale) or not 0.1 <= self.braking_accel_scale <= 1.0:
            raise ValueError('braking_accel_scale must be in [0.1, 1.0]')
        if self.min_z_m is not None and (not isinstance(self.min_z_m, (int, float)) or isinstance(self.min_z_m, bool) or not math.isfinite(self.min_z_m)):
            raise ValueError('min_z_m must be a finite number or null')
        if self.feedforward_gain > 1.5:
            raise ValueError('feedforward_gain must be in [0, 1.5]')
        for name in ('linear_speed_limit_m_s', 'angular_speed_limit_deg_s', 'joint_speed_limit_deg_s',
                     'linear_accel_limit_m_s2', 'angular_accel_limit_deg_s2',
                     'filter_min_cutoff_pos_hz', 'filter_min_cutoff_rot_hz',
                     'filter_max_pos_jump_m', 'filter_max_rot_jump_deg'):
            object.__setattr__(self, name, _optional_positive(name, getattr(self, name)))
        if (not isinstance(self.filter_jump_confirm_frames, int)
                or isinstance(self.filter_jump_confirm_frames, bool)
                or self.filter_jump_confirm_frames < 1):
            raise ValueError('filter_jump_confirm_frames must be a positive integer')


@dataclass(frozen=True)
class ObservationConfig:
    camera_latency_s: float = 0.04
    max_rgbd_skew_ms: float | None = 50.0
    depth_range_m: tuple[float, float] | None = None
    min_visible_box_fraction: float | None = None
    use_depth_correction: bool = True
    min_depth_support_samples: int | None = None

    def __post_init__(self):
        object.__setattr__(self, 'camera_latency_s', _require_nonnegative('camera_latency_s', self.camera_latency_s))
        object.__setattr__(self, 'max_rgbd_skew_ms', _optional_positive('max_rgbd_skew_ms', self.max_rgbd_skew_ms))
        if type(self.use_depth_correction) is not bool:
            raise ValueError('use_depth_correction must be boolean')
        if self.depth_range_m is not None:
            if len(self.depth_range_m) != 2:
                raise ValueError('depth_range_m must be [min_m, max_m]')
            low = _require_positive('depth_range_m[0]', self.depth_range_m[0])
            high = _require_positive('depth_range_m[1]', self.depth_range_m[1])
            if not low < high:
                raise ValueError('depth_range_m requires min < max')
            object.__setattr__(self, 'depth_range_m', (low, high))
        if self.min_visible_box_fraction is not None:
            frac = _require_positive('min_visible_box_fraction', self.min_visible_box_fraction)
            if frac > 1.0:
                raise ValueError('min_visible_box_fraction must be in (0, 1]')
            object.__setattr__(self, 'min_visible_box_fraction', frac)
        if self.min_depth_support_samples is not None:
            val = self.min_depth_support_samples
            if not isinstance(val, int) or isinstance(val, bool) or val <= 0:
                raise ValueError('min_depth_support_samples must be a positive integer')


@dataclass(frozen=True)
class RobotTwistLimits:
    """Cartesian and joint speed/acceleration limits read from the robot firmware."""
    linear_m_s: float
    angular_deg_s: float
    source: str = 'robot_soft_limits:CARTESIAN_JOYSTICK'
    joint_speed_limits_deg_s: tuple[float, ...] = (50.0, 50.0, 50.0, 50.0, 50.0, 50.0, 50.0)
    joint_accel_limits_deg_s2: tuple[float, ...] | None = None
    joint_limits_source: str = 'robot_soft_limits:ANGULAR_JOYSTICK'

    def __post_init__(self):
        object.__setattr__(self, 'linear_m_s', _require_positive('linear_m_s', self.linear_m_s))
        object.__setattr__(self, 'angular_deg_s', _require_positive('angular_deg_s', self.angular_deg_s))
        js = tuple(_require_positive('joint_speed_limit', v) for v in self.joint_speed_limits_deg_s)
        if len(js) != 7:
            raise ValueError('joint_speed_limits_deg_s must have 7 values')
        object.__setattr__(self, 'joint_speed_limits_deg_s', js)
        if self.joint_accel_limits_deg_s2 is not None:
            ja = tuple(_require_positive('joint_accel_limit', v) for v in self.joint_accel_limits_deg_s2)
            if len(ja) != 7:
                raise ValueError('joint_accel_limits_deg_s2 must have 7 values')
            object.__setattr__(self, 'joint_accel_limits_deg_s2', ja)


@dataclass(frozen=True)
class FollowConfig:
    robot: RobotConfig = field(default_factory=RobotConfig)
    object: ObjectConfig = field(default_factory=ObjectConfig)
    control: ControlConfig = field(default_factory=ControlConfig)
    observation: ObservationConfig = field(default_factory=ObservationConfig)

    def to_dict(self):
        return asdict(self)


def load_config(path=None):
    """Load FollowConfig from JSON (defaults to gen3/config/follow_config.json)."""
    config_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    if not config_path.is_file():
        if path is not None:
            raise FileNotFoundError(f'Config file not found: {config_path}')
        return FollowConfig()
    raw = json.loads(config_path.read_text(encoding='utf-8'))
    if not isinstance(raw, dict):
        raise ValueError('Config file root must be a JSON object')
    return FollowConfig(
        robot=RobotConfig(**raw.get('robot', {})),
        object=ObjectConfig(**raw.get('object', {})),
        control=ControlConfig(**raw.get('control', {})),
        observation=ObservationConfig(**raw.get('observation', {})),
    )


def _valid_seven(values):
    return (isinstance(values, (list, tuple)) and len(values) == 7
            and all(isinstance(v, (int, float)) and math.isfinite(v) and v > 0 for v in values))


def extract_robot_twist_limits(robot_config):
    """Extract Cartesian and joint firmware limits from Kortex configuration dict."""
    soft_list = robot_config.get('soft_limits', {}).get('kinematic_limits_list', [])
    cart_row = next((r for r in soft_list if r.get('control_mode') == 'CARTESIAN_JOYSTICK'), None)
    ang_row = next((r for r in soft_list if r.get('control_mode') == 'ANGULAR_JOYSTICK'), None)
    hard_row = robot_config.get('hard_limits')

    source = 'robot_soft_limits:CARTESIAN_JOYSTICK'
    row = cart_row
    if row is None:
        row = hard_row
        source = 'robot_hard_limits'
    if not isinstance(row, dict):
        raise ValueError('Robot configuration contains neither CARTESIAN_JOYSTICK soft limits nor hard limits.')
    linear = row.get('twist_linear')
    angular = row.get('twist_angular')
    if linear is None or angular is None:
        raise ValueError(f'Missing twist_linear/twist_angular in {source}.')

    # Joint speed limits: prefer ANGULAR_JOYSTICK -> CARTESIAN_JOYSTICK -> hard_limits
    joint_speeds = None
    joint_source = 'default_fallback'
    for cand, label in (
        (ang_row, 'robot_soft_limits:ANGULAR_JOYSTICK'),
        (cart_row, 'robot_soft_limits:CARTESIAN_JOYSTICK'),
        (hard_row, 'robot_hard_limits'),
    ):
        if isinstance(cand, dict) and _valid_seven(cand.get('joint_speed_limits')):
            joint_speeds = tuple(float(v) for v in cand['joint_speed_limits'])
            joint_source = label
            break
    if joint_speeds is None:
        joint_speeds = (50.0,) * 7

    joint_accels = None
    for cand in (ang_row, hard_row):
        if isinstance(cand, dict) and _valid_seven(cand.get('joint_acceleration_limits')):
            joint_accels = tuple(float(v) for v in cand['joint_acceleration_limits'])
            break

    return RobotTwistLimits(
        linear_m_s=float(linear),
        angular_deg_s=float(angular),
        source=source,
        joint_speed_limits_deg_s=joint_speeds,
        joint_accel_limits_deg_s2=joint_accels,
        joint_limits_source=joint_source,
    )


def resolve_control_limits(control_cfg, robot_limits=None):
    """Combine optional software overrides with robot firmware limits."""
    from geometry_control import ControlLimits

    clamped = []
    if robot_limits is not None:
        if control_cfg.linear_speed_limit_m_s is None:
            linear = robot_limits.linear_m_s
            linear_source = robot_limits.source
        elif control_cfg.linear_speed_limit_m_s > robot_limits.linear_m_s:
            linear = robot_limits.linear_m_s
            linear_source = robot_limits.source
            clamped.append(
                f'linear_speed_limit_m_s ({control_cfg.linear_speed_limit_m_s:g}) exceeds '
                f'robot limit ({robot_limits.linear_m_s:g}); using robot limit')
        else:
            linear = control_cfg.linear_speed_limit_m_s
            linear_source = 'software_override'

        if control_cfg.angular_speed_limit_deg_s is None:
            angular_deg = robot_limits.angular_deg_s
            angular_source = robot_limits.source
        elif control_cfg.angular_speed_limit_deg_s > robot_limits.angular_deg_s:
            angular_deg = robot_limits.angular_deg_s
            angular_source = robot_limits.source
            clamped.append(
                f'angular_speed_limit_deg_s ({control_cfg.angular_speed_limit_deg_s:g}) exceeds '
                f'robot limit ({robot_limits.angular_deg_s:g}); using robot limit')
        else:
            angular_deg = control_cfg.angular_speed_limit_deg_s
            angular_source = 'software_override'

        fw_joint_speeds = robot_limits.joint_speed_limits_deg_s
        if control_cfg.joint_speed_limit_deg_s is None:
            joint_speeds = fw_joint_speeds
            joint_source = robot_limits.joint_limits_source
        else:
            joint_speeds = tuple(min(control_cfg.joint_speed_limit_deg_s, v) for v in fw_joint_speeds)
            if any(control_cfg.joint_speed_limit_deg_s > v for v in fw_joint_speeds):
                clamped.append(
                    f'joint_speed_limit_deg_s ({control_cfg.joint_speed_limit_deg_s:g}) exceeds '
                    f'robot joint limit ({min(fw_joint_speeds):g}); clamped to robot limit')
                joint_source = robot_limits.joint_limits_source
            else:
                joint_source = 'software_override'
        joint_accels = robot_limits.joint_accel_limits_deg_s2
    else:
        linear = control_cfg.linear_speed_limit_m_s
        linear_source = 'software_override' if linear is not None else 'unbounded_offline'
        angular_deg = control_cfg.angular_speed_limit_deg_s
        angular_source = 'software_override' if angular_deg is not None else 'unbounded_offline'
        joint_speeds = ((control_cfg.joint_speed_limit_deg_s,) * 7
                        if control_cfg.joint_speed_limit_deg_s is not None else (50.0,) * 7)
        joint_source = 'software_override' if control_cfg.joint_speed_limit_deg_s is not None else 'default_offline'
        joint_accels = None

    limits = ControlLimits(
        position_gain=control_cfg.position_gain,
        rotation_gain=control_cfg.rotation_gain,
        linear_speed_m_s=linear,
        angular_speed_rad_s=math.radians(angular_deg) if angular_deg is not None else None,
        linear_accel_m_s2=control_cfg.linear_accel_limit_m_s2,
        angular_accel_rad_s2=(math.radians(control_cfg.angular_accel_limit_deg_s2)
                              if control_cfg.angular_accel_limit_deg_s2 is not None else None),
        position_deadband_m=control_cfg.position_deadband_m,
        rotation_deadband_rad=math.radians(control_cfg.rotation_deadband_deg),
        observation_timeout_s=control_cfg.observation_timeout_s,
        feedback_timeout_s=control_cfg.feedback_timeout_s,
        max_step_s=control_cfg.max_step_s,
        continuous_deadband=control_cfg.continuous_deadband,
        joint_speed_limits_deg_s=joint_speeds,
        joint_accel_limits_deg_s2=joint_accels,
    )
    summary = dict(
        robot_firmware_limits=asdict(robot_limits) if robot_limits is not None else None,
        software_overrides=dict(
            linear_speed_limit_m_s=control_cfg.linear_speed_limit_m_s,
            angular_speed_limit_deg_s=control_cfg.angular_speed_limit_deg_s,
            joint_speed_limit_deg_s=control_cfg.joint_speed_limit_deg_s,
            linear_accel_limit_m_s2=control_cfg.linear_accel_limit_m_s2,
            angular_accel_limit_deg_s2=control_cfg.angular_accel_limit_deg_s2,
        ),
        effective=dict(
            linear_speed_m_s=linear,
            linear_speed_source=linear_source,
            angular_speed_deg_s=angular_deg,
            angular_speed_source=angular_source,
            joint_speed_limits_deg_s=list(joint_speeds),
            joint_speed_source=joint_source,
            linear_accel_m_s2=control_cfg.linear_accel_limit_m_s2,
            angular_accel_deg_s2=control_cfg.angular_accel_limit_deg_s2,
        ),
        clamped_by_robot_firmware=clamped,
    )
    return limits, summary
