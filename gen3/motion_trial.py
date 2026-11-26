"""Bounded single-axis translation trial; independent of vision following.

Default CLI is read-only. Execution is local, explicit and supervised. Software
distance/time checks are stop triggers, NOT hard physical travel guarantees. A
lost network, killed process or unavailable robot cannot be stopped by finally.
"""
from dataclasses import dataclass
import math
import time

import numpy as np

from follow_core import pose_error
from preview_state import sdk_pose
from read_state import DiagnosticError, fault_summary, safe_error


# ControlConfig.ControlMode identifies the controller, not whether an action is
# currently running. Readiness is checked separately in live BaseCyclic feedback.
# Force/admittance and unknown modes remain unsupported by this first trial.
POSITION_CONTROL_MODES = frozenset((
    'IDLE', 'ANGULAR_JOYSTICK', 'CARTESIAN_JOYSTICK', 'ANGULAR_TRAJECTORY',
    'CARTESIAN_TRAJECTORY', 'CARTESIAN_WAYPOINT_TRAJECTORY',
))


def configuration_modes(config):
    meta = config['metadata']
    return dict(operating_mode=meta['operating_mode']['operating_mode'],
                servoing_mode=meta['servoing_mode']['servoing_mode'],
                control_mode=config['control_mode']['control_mode'])


@dataclass(frozen=True)
class TrialPlan:
    axis: str
    direction: str = 'positive'
    distance_mm: float = 2.
    speed_mm_s: float = 2.

    def __post_init__(self):
        if self.axis not in ('x', 'y', 'z') or self.direction not in ('positive', 'negative'):
            raise ValueError('Choose one base axis x/y/z and positive/negative direction.')
        if not math.isfinite(self.distance_mm) or not .5 <= self.distance_mm <= 5:
            raise ValueError('Trial distance must be 0.5..5 mm.')
        if not math.isfinite(self.speed_mm_s) or not .5 <= self.speed_mm_s <= 2:
            raise ValueError('Trial speed must be 0.5..2 mm/s.')
        if self.distance_mm / self.speed_mm_s > 3:
            raise ValueError('Nominal travel time must not exceed 3 seconds.')

    @property
    def vector(self):
        value = np.zeros(3)
        value['xyz'.index(self.axis)] = 1 if self.direction == 'positive' else -1
        return value

    @property
    def token(self):
        sign = '+' if self.direction == 'positive' else '-'
        return f'MOVE {sign}{self.axis.upper()} {self.distance_mm:g} MM'


def joint_delta(a, b):
    return (np.asarray(a) - np.asarray(b) + 180) % 360 - 180


def check_feedback(sample, now, *, idle=False, command_connection_id=None):
    start, end, raw = sample['request_s'], sample['receive_s'], sample['feedback']
    if not all(math.isfinite(x) for x in (start, end, now)) or not 0 <= end-start <= .1 or not 0 <= now-end <= .1:
        raise DiagnosticError('Feedback is stale or its round-trip time exceeds 100 ms.')
    if len(raw.get('actuators', [])) != 7 or 'base' not in raw:
        raise DiagnosticError('Incomplete base or seven-joint feedback.')
    banks = ('fault_bank_a', 'fault_bank_b', 'warning_bank_a', 'warning_bank_b')
    if any(any(name not in component for name in banks)
           for component in [raw['base']] + raw['actuators']):
        raise DiagnosticError('Missing base or joint alert bank; motion is blocked.')
    alerts = fault_summary(raw)
    if alerts['banks_read'] < 32 or alerts['nonzero_faults'] or alerts['nonzero_warnings']:
        raise DiagnosticError('Missing alert banks, robot fault or warning; motion is blocked.')
    base = raw['base']
    # A Stop sent by this API can itself leave firmware 2.8 in MANUALLY_CONTROLLED.
    # Before any own command, require READY. Afterwards a known local connection
    # permits manual/API state, but only with matching last-state-change source.
    # This identifier is evidence of a state change source, not a control lease.
    own_command = command_connection_id is not None
    if own_command:
        if type(command_connection_id) is not int or command_connection_id <= 0:
            raise DiagnosticError('Missing valid local command connection identifier.')
        source = base.get('active_state_connection_identifier')
        if type(source) is not int or source != command_connection_id:
            raise DiagnosticError(f'Arm state-change connection={source}; expected local '
                                  f'connection={command_connection_id}. Another source or missing identity.')
    allowed = ('ARMSTATE_SERVOING_READY',) if idle and not own_command else (
        'ARMSTATE_SERVOING_READY', 'ARMSTATE_SERVOING_MANUALLY_CONTROLLED')
    if base['active_state'] not in allowed:
        raise DiagnosticError(f"Unexpected arm active_state={base['active_state']}; "
                              f"required {','.join(allowed)}. Another controller may be active.")
    try:
        pose = sdk_pose(base)
        joints = np.array([[j['position'], j['velocity'], j['torque']] for j in raw['actuators']])
        linear = np.array([base['tool_twist_linear_'+a] for a in 'xyz'])
        angular = np.array([base['tool_twist_angular_'+a] for a in 'xyz'])
        if not np.isfinite(np.r_[joints.ravel(), linear, angular]).all():
            raise ValueError('Non-finite reading')
    except (KeyError, ValueError) as exc:
        raise DiagnosticError('Missing or non-finite motion feedback.') from exc
    if idle and (np.max(np.abs(joints[:,1])) > .05 or np.linalg.norm(linear) > .0002 or np.linalg.norm(angular) > .1):
        raise DiagnosticError('Robot is moving; idle feedback is required.')
    return pose, joints[:,0], joints[:,1], linear, angular


def validate_configuration(config, plan=None):
    """Check configuration only. Callers MUST also observe fresh idle feedback.

    A permitted control mode is not authorization to move and is not evidence of
    an idle robot. observe_idle additionally requires SERVOING_READY, alert-free,
    stationary joint/TCP feedback and no position drift for the entire window.
    """
    if config['sdk_version'] != '2.8.0.post5':
        raise DiagnosticError('Motion adapter requires the inspected Kortex SDK 2.8.0.post5.')
    meta = config['metadata']
    if meta.get('read_errors') or meta.get('actuator_count') != 7:
        raise DiagnosticError('Configuration reads incomplete or robot is not seven-DOF.')
    product = meta['product_configuration']
    expected = dict(model='MODEL_ID_L53', degree_of_freedom=7,
                    end_effector_type='END_EFFECTOR_TYPE_ROBOTIQ_2F_85',
                    vision_module_type='VISION_MODULE_TYPE_L53_2D3D', wrist_type='WRIST_TYPE_SPHERICAL')
    if any(product.get(k) != v for k,v in expected.items()):
        raise DiagnosticError('Robot/gripper/vision configuration differs from the reviewed Gen3.')
    if not meta['firmware_bundle']['main_bundle_version'].startswith('2.8.0'):
        raise DiagnosticError('Robot firmware is outside the inspected 2.8.0 family.')
    modes = configuration_modes(config)
    if modes['operating_mode'] != 'RUN_MODE' or modes['servoing_mode'] != 'SINGLE_LEVEL_SERVOING':
        raise DiagnosticError(f"Require RUN_MODE and SINGLE_LEVEL_SERVOING; observed {modes}. "
                              'No mode is changed automatically.')
    if modes['control_mode'] not in POSITION_CONTROL_MODES:
        raise DiagnosticError(f"Unsupported control_mode={modes['control_mode']}; "
                              'force/admittance or unknown modes are not enabled by this trial.')
    tool, payload = meta['tool_configuration'], meta['payload_information']
    expected_tool = dict(x=0, y=0, z=.12, theta_x=0, theta_y=0, theta_z=0)
    if any(not math.isclose(tool['tool_transform'].get(k, math.nan), v, abs_tol=1e-5) for k,v in expected_tool.items()):
        raise DiagnosticError('Configured TCP differs from the reviewed original tool.')
    if (not math.isclose(tool['tool_mass'], .831, abs_tol=.001) or
            not np.allclose([tool['tool_mass_center'][a] for a in 'xyz'], [0,0,.0473], rtol=0, atol=1e-4) or
            not math.isclose(payload['payload_mass'], 0, abs_tol=1e-6)):
        raise DiagnosticError('Tool/payload differs from the reviewed unloaded installation.')
    # Twist interpretation is explicitly BASE in each message. Read but do not
    # overwrite the user's stored Cartesian reference-frame preference.
    hard = config['hard_limits']
    soft = config['soft_limits']['kinematic_limits_list']
    candidates = [row for row in soft if row['control_mode'] in ('CARTESIAN_JOYSTICK', 'CARTESIAN_TRAJECTORY')]
    if {row['control_mode'] for row in candidates} != {'CARTESIAN_JOYSTICK','CARTESIAN_TRAJECTORY'}:
        raise DiagnosticError('Required Cartesian limits were not returned; inspect the saved configuration.')
    requested = plan.speed_mm_s / 1000 if plan else .002
    for row in [hard] + candidates:
        speed = row.get('twist_linear', math.nan)
        if not math.isfinite(speed) or speed < requested:
            raise DiagnosticError('Configured Cartesian speed limit is absent or below the proposed speed.')


def observe_idle(io, log, *, clock=time.monotonic, sleep=time.sleep, seconds=.75, origin=None):
    began, first, last = clock(), None, None
    count = 0
    while clock() - began < seconds:
        tick = clock()
        sample = io.feedback()
        pose, joints, *_ = check_feedback(sample, clock(), idle=True)
        if first is None:
            first = (pose, joints)
        reference = origin or first
        dp, dr = pose_error(pose, reference[0])
        if np.linalg.norm(dp) > .0005 or np.linalg.norm(dr) > math.radians(.2) or np.max(np.abs(joint_delta(joints, reference[1]))) > .2:
            raise DiagnosticError('Robot position changed during preflight/confirmation.')
        log(dict(kind='idle_feedback', **sample))
        count += 1
        last = sample
        sleep(max(0, .05 - (clock()-tick)))
    if count < 8:
        raise DiagnosticError('Insufficient fresh idle feedback.')
    return last, first


def validate_ik_path(io, sample, plan, *, result=None, log=lambda row:None):
    base = sample['feedback']['base']
    positions = [joint['position'] for joint in sample['feedback']['actuators']]
    if result is None:
        result = []
    for fraction in (0., .5, 1.):
        target = {k: base['tool_pose_'+k] for k in ('x','y','z','theta_x','theta_y','theta_z')}
        target[plan.axis] += plan.vector['xyz'.index(plan.axis)] * plan.distance_mm * .001 * fraction
        log(dict(kind='ik_target',fraction=fraction,target=target))
        solution, reconstructed = io.solve_ik(target, positions)
        if len(solution) != 7 or not np.isfinite(solution).all() or np.max(np.abs(joint_delta(solution, positions))) > 2:
            raise DiagnosticError('IK unavailable or would require a large joint change; choose another initial posture.')
        dp, dr = pose_error(sdk_pose(target, prefix=''), sdk_pose(reconstructed, prefix=''))
        if np.linalg.norm(dp) > .0005 or np.linalg.norm(dr) > math.radians(.2):
            raise DiagnosticError('IK/FK consistency check failed.')
        result.append(dict(fraction=fraction, target=target, joint_angles_deg=solution,
                           ik_fk_position_residual_mm=float(np.linalg.norm(dp)*1000),
                           ik_fk_orientation_residual_deg=float(np.rad2deg(np.linalg.norm(dr)))))
    return result


def travel_metrics(sample, origin, plan, now, *, command_connection_id=None):
    pose, joints, speed, linear, angular = check_feedback(sample, now,command_connection_id=command_connection_id)
    dp, dr = pose_error(pose, origin[0])
    along = float(dp @ plan.vector)
    lateral = float(np.linalg.norm(dp - along*plan.vector))
    if (along < -.0005 or along > (plan.distance_mm+.5)*.001 or lateral > .0008 or
            np.linalg.norm(dr) > math.radians(.3) or np.max(np.abs(joint_delta(joints,origin[1]))) > 2 or
            np.max(np.abs(speed)) > 5 or np.linalg.norm(linear) > .006 or np.linalg.norm(angular) > 1):
        raise DiagnosticError('Observed direction, displacement, rotation or speed exceeded the small-trial envelope.')
    return dict(along_mm=along*1000, lateral_mm=lateral*1000, rotation_deg=float(np.rad2deg(np.linalg.norm(dr))))


def stop_and_observe(io, log, *, clock=time.monotonic, sleep=time.sleep):
    """Attempt Stop even if sending timed out; never equate RPC success to stopped."""
    result = dict(stop_attempted=True, stop_rpc_returned=False, observed_stationary=False,
                  observations=[], active_state_counts={}, rejection_counts={},
                  observation_window_s=2., required_quiet_s=.5,
                  required_quiet_samples=8, stop_request_s=clock())
    try:
        io.stop()
        result['stop_rpc_returned'] = True
    except BaseException as exc:
        result['stop_error_type'] = type(exc).__name__
        result['stop_error'] = safe_error(exc)
    result['stop_rpc_finished_s'] = clock()
    # Cached from RouterClient after authentication; never obtain/guess it from
    # the post-Stop feedback itself. No extra RPC can delay the Stop attempt.
    connection_id = getattr(io,'connection_id',None)
    result['local_command_connection_id'] = connection_id
    result['state_change_source_conflict_observed'] = False
    own_source_seen = False
    deadline, quiet_since, quiet_origin, samples = clock()+2., None, None, 0
    last_receive = None
    while clock() < deadline:
        # Retain every read, including rejected feedback. The earlier version
        # discarded the only evidence needed to explain an unconfirmed stop.
        record = dict(kind='after_stop_feedback', accepted=False, host_s=clock())
        try:
            sample = io.feedback()
            record.update(sample)
            state = str(sample.get('feedback',{}).get('base',{}).get('active_state','MISSING'))
            result['active_state_counts'][state] = result['active_state_counts'].get(state,0)+1
            if connection_id is not None:
                source_id = sample.get('feedback',{}).get('base',{}).get('active_state_connection_identifier')
                if source_id == connection_id:
                    own_source_seen = True
                elif own_source_seen:
                    result['state_change_source_conflict_observed'] = True
                if result['state_change_source_conflict_observed']:
                    raise DiagnosticError('Arm state-change source changed after our Stop was observed; '
                                          'confirmation is latched off for this trial.')
            pose, joints, *_ = check_feedback(sample, clock(), idle=True,command_connection_id=connection_id)
            if last_receive is not None and sample['receive_s']-last_receive > .15:
                quiet_since = quiet_origin = None
                samples = 0
                record['quiet_reset_reason'] = 'FEEDBACK_GAP_OVER_150MS'
            last_receive = sample['receive_s']
            if quiet_origin is not None:
                dp, dr = pose_error(pose, quiet_origin[0])
                record['quiet_drift'] = dict(tcp_mm=float(np.linalg.norm(dp)*1000),
                    orientation_deg=float(math.degrees(np.linalg.norm(dr))),
                    joint_deg=float(np.max(np.abs(joint_delta(joints,quiet_origin[1])))))
                if (np.linalg.norm(dp) > .0002 or np.linalg.norm(dr) > math.radians(.1) or
                        np.max(np.abs(joint_delta(joints,quiet_origin[1]))) > .1):
                    quiet_since = quiet_origin = None
                    samples = 0
                    record['quiet_reset_reason'] = 'POSITION_DRIFT'
            if quiet_since is None:
                quiet_since, quiet_origin, samples = clock(), (pose, joints), 0
            samples += 1
            record.update(accepted=True,quiet_s=clock()-quiet_since,quiet_samples=samples)
        except BaseException as exc:
            result['observation_error_type'] = type(exc).__name__
            result['last_observation_error'] = record['error'] = safe_error(exc)
            label = record['error'].get('reason',record['error']['type'])
            result['rejection_counts'][label] = result['rejection_counts'].get(label,0)+1
            quiet_since = quiet_origin = None
            samples = 0
            last_receive = None
        result['observations'].append(record)
        try:
            # Stop already happened. A disk error cannot suppress it, and raw
            # observations remain in the returned report if event writing fails.
            log(record)
            if record['accepted'] and clock()-sample['receive_s'] > .1:
                raise DiagnosticError('Feedback became stale while saving stop observations.')
        except BaseException as exc:
            result['observation_error_type'] = type(exc).__name__
            result['last_observation_error'] = record['recording_error'] = safe_error(exc)
            quiet_since = quiet_origin = None
            samples = 0
            last_receive = None
        if (record['accepted'] and quiet_since is not None and
                clock()-quiet_since >= .5 and samples >= 8):
            result.update(observed_stationary=True, last_feedback=sample)
            break
        sleep(.05)
    result['observation_count'] = len(result['observations'])
    result['observation_finished_s'] = clock()
    if not result['observed_stationary']:
        if result.get('last_observation_error'):
            result['confirmation_failure'] = result['last_observation_error']
        else:
            result['confirmation_failure'] = dict(type='DiagnosticError',reason=(
                'No continuous 0.5-second quiet window with at least 8 fresh ready samples '
                'within 2 seconds; inspect quiet_reset_reason and quiet_drift.'))
    return result


def run_trial(io, plan, initial, log, *, clock=time.monotonic, sleep=time.sleep, cancel=lambda:False):
    """One low-speed pulse, no return movement, no retry. Caller arms explicitly.

    Stop is attempted on every exit once a nonzero command might have been sent,
    including a failed/timeout send. No claim is made about process kill/network
    loss. Keep the independent physical stop available for unconfirmed stopping.
    """
    connection_id = getattr(io,'connection_id',None)
    pose, joints, *_ = check_feedback(initial, clock(), idle=True,command_connection_id=connection_id)
    origin = (pose, joints)
    start = last_tick = clock()
    timeout = plan.distance_mm / plan.speed_mm_s + .3
    report = dict(command_attempts=0, commands_returned=0, outcome='not_started')
    velocity = 0.
    try:
        while True:
            now = clock()
            if cancel():
                report['outcome'] = 'user_cancelled'
                break
            if now-start >= timeout:
                report['outcome'] = 'time_budget_reached'
                break
            if now-last_tick > .12:
                raise DiagnosticError('Control loop missed its 120 ms deadline.')
            sample = io.feedback()
            now = clock()
            metrics = travel_metrics(sample, origin, plan, now,command_connection_id=connection_id)
            log(dict(kind='motion_feedback', **metrics, **sample))
            if metrics['along_mm'] >= plan.distance_mm-.1:
                report['outcome'] = 'distance_stop_trigger'
                break
            if now-start >= timeout or now-last_tick > .12:
                raise DiagnosticError('Deadline reached during feedback read; no new velocity is sent.')
            # One-way motion only. Decelerate near the small target; never chase
            # overshoot backwards or automatically perform a return move.
            dt = max(0., now-last_tick)
            remaining = max(0, (plan.distance_mm-metrics['along_mm'])*.001)
            desired = min(plan.speed_mm_s*.001, math.sqrt(2*.01*remaining))
            velocity = min(desired, velocity+.01*dt)
            last_tick = now
            if velocity > 0:
                # Mark before entering RPC: timeout does not mean not executed.
                report['command_attempts'] += 1
                io.send_twist(plan.vector * velocity)
                report['commands_returned'] += 1
                log(dict(kind='velocity_command_returned', host_s=clock(), linear_m_s=(plan.vector*velocity).tolist()))
            sleep(max(0., .05 - (clock()-now)))
    except BaseException as exc:
        from read_state import safe_error
        report.update(outcome='trial_interrupted_or_rejected', error=safe_error(exc))
    finally:
        if report['command_attempts']:
            # Stop first; logging/disk failures must not prevent the Stop RPC.
            report['stop'] = stop_and_observe(io, log, clock=clock, sleep=sleep)
        else:
            report['stop'] = dict(stop_attempted=False, observed_stationary=False)
    if report['stop'].get('last_feedback'):
        try:
            report['final_metrics'] = travel_metrics(report['stop']['last_feedback'], origin, plan, clock(),
                                                     command_connection_id=connection_id)
        except DiagnosticError as exc:
            report['final_metrics_error'] = str(exc)
    report['passed'] = (report['outcome'] == 'distance_stop_trigger' and
                        report['stop'].get('stop_rpc_returned') and report['stop'].get('observed_stationary') and
                        'final_metrics' in report and abs(report['final_metrics']['along_mm']-plan.distance_mm) <= .5)
    return report
