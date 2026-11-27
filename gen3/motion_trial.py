"""Shared robot validation, feedback checks, stop helper, and single-axis trial logic.

Only real Kortex prerequisites and fatal safety faults are enforced here.
Hardware model/gripper mass/firmware version hardcodes and artificial low speed
ceilings are intentionally absent; speed limits default to the robot firmware's
own soft_limits unless the caller specifies a lower override.
"""
from dataclasses import dataclass
import math
import time

import numpy as np

from config import extract_robot_twist_limits
from follow_core import pose_error
from preview_state import sdk_pose
from read_state import DiagnosticError, fault_summary, safe_error


def configuration_modes(config):
    meta = config['metadata']
    return dict(operating_mode=meta['operating_mode']['operating_mode'],
                servoing_mode=meta['servoing_mode']['servoing_mode'],
                control_mode=config['control_mode']['control_mode'])


@dataclass(frozen=True)
class TrialPlan:
    """Single-axis BASE-frame translation plan.

    speed_mm_s=None uses the robot firmware's current CARTESIAN_JOYSTICK soft limit.
    """
    axis: str
    direction: str = 'positive'
    distance_mm: float = 10.0
    speed_mm_s: float | None = None

    def __post_init__(self):
        if self.axis not in ('x', 'y', 'z') or self.direction not in ('positive', 'negative'):
            raise ValueError('Choose one base axis x/y/z and positive/negative direction.')
        if not math.isfinite(self.distance_mm) or self.distance_mm <= 0:
            raise ValueError('Trial distance_mm must be finite and positive.')
        if self.speed_mm_s is not None and (not math.isfinite(self.speed_mm_s) or self.speed_mm_s <= 0):
            raise ValueError('Trial speed_mm_s must be None (robot limit) or finite and positive.')

    @property
    def vector(self):
        value = np.zeros(3)
        value['xyz'.index(self.axis)] = 1.0 if self.direction == 'positive' else -1.0
        return value

    @property
    def token(self):
        sign = '+' if self.direction == 'positive' else '-'
        return f'MOVE {sign}{self.axis.upper()} {self.distance_mm:g} MM'

    def effective_speed_m_s(self, robot_limits):
        if self.speed_mm_s is None:
            return robot_limits.linear_m_s
        return min(self.speed_mm_s / 1000.0, robot_limits.linear_m_s)


def joint_delta(a, b):
    return (np.asarray(a) - np.asarray(b) + 180.0) % 360.0 - 180.0


def check_feedback(sample, now, *, feedback_timeout_s=0.2):
    """Validate feedback freshness, finiteness, and absence of robot faults.

    Robot warnings (warning_bank_*) are returned for visibility rather than
    hard-blocking motion; nonzero faults (fault_bank_*) always block motion.
    """
    start, end, raw = sample['request_s'], sample['receive_s'], sample['feedback']
    if (not all(math.isfinite(x) for x in (start, end, now)) or
            end < start or now < end or
            now - end > feedback_timeout_s):
        raise DiagnosticError(f'Feedback is stale (age > {feedback_timeout_s:g}s) or timestamps invalid.')
    if len(raw.get('actuators', [])) != 7 or 'base' not in raw:
        raise DiagnosticError('Incomplete base or seven-joint feedback.')
    alerts = fault_summary(raw)
    if alerts['nonzero_faults']:
        raise DiagnosticError(f'Robot fault active: {alerts["nonzero_faults"]}')
    base = raw['base']
    try:
        pose = sdk_pose(base)
        joints = np.array([[j['position'], j['velocity'], j['torque']] for j in raw['actuators']], dtype=float)
        linear = np.array([base['tool_twist_linear_' + a] for a in 'xyz'], dtype=float)
        angular = np.array([base['tool_twist_angular_' + a] for a in 'xyz'], dtype=float)
        if not np.isfinite(np.r_[joints.ravel(), linear, angular]).all():
            raise ValueError('Non-finite reading')
    except (KeyError, ValueError) as exc:
        raise DiagnosticError('Missing or non-finite motion feedback.') from exc
    return pose, joints[:, 0], joints[:, 1], linear, angular, alerts['nonzero_warnings']


def validate_configuration(config):
    """Verify real structural prerequisites and return the robot's twist limits."""
    meta = config['metadata']
    if meta.get('actuator_count') != 7:
        raise DiagnosticError('Expected a 7-DOF robot.')
    modes = configuration_modes(config)
    if modes['operating_mode'] != 'RUN_MODE' or modes['servoing_mode'] != 'SINGLE_LEVEL_SERVOING':
        raise DiagnosticError(f'Require RUN_MODE and SINGLE_LEVEL_SERVOING; observed {modes}.')
    tool_transform = meta.get('tool_configuration', {}).get('tool_transform')
    if not tool_transform:
        raise DiagnosticError('Robot tool_transform is unavailable.')
    sdk_pose(tool_transform, prefix='')
    try:
        return extract_robot_twist_limits(config)
    except ValueError as exc:
        raise DiagnosticError(str(exc)) from exc


def stop_robot(io, log=None, *, clock=time.monotonic):
    """Send BaseClient.Stop() once and record the result without blocking waits."""
    result = dict(stop_attempted=True, stop_rpc_returned=False, stop_request_s=clock())
    try:
        io.stop()
        result['stop_rpc_returned'] = True
    except BaseException as exc:
        result['stop_error_type'] = type(exc).__name__
        result['stop_error'] = safe_error(exc)
    result['stop_rpc_finished_s'] = clock()
    if log is not None:
        try:
            log(dict(kind='stop', **result))
        except BaseException:
            pass
    return result


def run_trial(io, plan, initial, robot_limits, log, *, clock=time.monotonic, sleep=time.sleep,
              cancel=lambda: False, loop_period_s=0.05, feedback_timeout_s=0.2):
    """Run one single-axis translation at bounded speed; always calls Stop in finally."""
    pose, joints, *_ = check_feedback(initial, clock(), feedback_timeout_s=feedback_timeout_s)
    origin = (pose, joints)
    speed_m_s = plan.effective_speed_m_s(robot_limits)
    distance_m = plan.distance_mm / 1000.0
    timeout = distance_m / speed_m_s + 2.0
    start = clock()
    report = dict(command_attempts=0, commands_returned=0, outcome='not_started',
                  effective_speed_m_s=speed_m_s)
    try:
        while True:
            now = clock()
            if cancel():
                report['outcome'] = 'user_cancelled'
                break
            if now - start >= timeout:
                report['outcome'] = 'time_budget_reached'
                break
            sample = io.feedback()
            now = clock()
            pose, _, _, _, _, warnings = check_feedback(sample, now, feedback_timeout_s=feedback_timeout_s)
            dp, dr = pose_error(pose, origin[0])
            along_m = float(dp @ plan.vector)
            lateral_m = float(np.linalg.norm(dp - along_m * plan.vector))
            metrics = dict(along_mm=along_m * 1000.0, lateral_mm=lateral_m * 1000.0,
                           rotation_deg=float(np.rad2deg(np.linalg.norm(dr))),
                           warnings=warnings)
            log(dict(kind='motion_feedback', **metrics, **sample))
            remaining_m = distance_m - along_m
            if remaining_m <= 0.0002:
                report['outcome'] = 'distance_reached'
                break
            # Proportional slowdown in the final 10 ms * speed or 2 mm for clean stop.
            desired_speed = min(speed_m_s, max(0.002, remaining_m * 3.0))
            report['command_attempts'] += 1
            io.send_twist(plan.vector * desired_speed, max_linear_m_s=speed_m_s)
            report['commands_returned'] += 1
            log(dict(kind='velocity_command', host_s=clock(),
                     linear_m_s=(plan.vector * desired_speed).tolist()))
            sleep(max(0.0, loop_period_s - (clock() - now)))
    except BaseException as exc:
        report.update(outcome='trial_interrupted', error=safe_error(exc))
    finally:
        if report['command_attempts']:
            report['stop'] = stop_robot(io, log, clock=clock)
        else:
            report['stop'] = dict(stop_attempted=False, stop_rpc_returned=False)
    try:
        final_sample = io.feedback()
        final_pose, *_ = check_feedback(final_sample, clock(), feedback_timeout_s=feedback_timeout_s)
        dp, dr = pose_error(final_pose, origin[0])
        along_m = float(dp @ plan.vector)
        lateral_m = float(np.linalg.norm(dp - along_m * plan.vector))
        report['final_metrics'] = dict(along_mm=along_m * 1000.0, lateral_mm=lateral_m * 1000.0,
                                       rotation_deg=float(np.rad2deg(np.linalg.norm(dr))))
    except Exception as exc:
        report['final_metrics_error'] = safe_error(exc)
    report['passed'] = (report['outcome'] == 'distance_reached' and
                        bool(report['stop'].get('stop_rpc_returned')))
    return report
