"""Gen3 single-axis translation test. Default: read-only preflight.

Pass --execute to move along one BASE axis after typed confirmation.
Speed defaults to the robot firmware's current CARTESIAN_JOYSTICK soft limit
unless --speed-mm-s is explicitly specified.
"""
import argparse
from dataclasses import asdict
from importlib.metadata import version
import json
from pathlib import Path
import time

import numpy as np
from kortex_api.RouterClient import RouterClient
from kortex_api.autogen.messages import Base_pb2

from config import DEFAULT_CONFIG_PATH, RobotConfig, load_config
from diagnose_warning import local_connection
from motion_trial import (TrialPlan, check_feedback, configuration_modes,
                          run_trial, stop_robot, validate_configuration)
from platform_io import getwch, kbhit, require_interactive, start_keyboard
from probe import output_directory, robot_address, save_json
from read_state import (BaseClient, BaseCyclicClient, ControlConfigClient,
                        DeviceConfigClient, DeviceManagerClient,
                        DiagnosticError, RouterClientSendOptions,
                        VisionConfigClient, as_dict, read_metadata, safe_error)


def normalize_ik_solution(solution):
    """Return seven ordered joint angles and a canonical FK request."""
    rows = list(solution.joint_angles)
    identifiers = [row.joint_identifier for row in rows]
    if len(rows) != 7:
        raise DiagnosticError(f'IK returned {len(rows)} joint values; require 7.')
    if not all(np.isfinite(row.value) for row in rows):
        raise DiagnosticError('IK returned non-finite joint values.')
    if identifiers == [0] * 7:
        ordered = rows
        interpretation = 'official_array_order_default_identifiers'
    elif set(identifiers) == set(range(7)):
        ordered = sorted(rows, key=lambda row: row.joint_identifier)
        interpretation = 'explicit_zero_based_identifiers'
    else:
        raise DiagnosticError(f'IK returned ambiguous joint identifiers: {identifiers}.')
    canonical = Base_pb2.JointAngles()
    for index, row in enumerate(ordered):
        joint = canonical.joint_angles.add()
        joint.joint_identifier, joint.value = index, row.value
    return [row.value for row in ordered], canonical, interpretation


class TrialRobot:
    def __init__(self, router, audit=None, *, robot_cfg=None):
        cfg = robot_cfg or RobotConfig()
        self.router = router
        self.audit = audit or (lambda row: None)
        self.base = BaseClient(router)
        self.cyclic = BaseCyclicClient(router)
        self.control = ControlConfigClient(router)
        self.read_options = RouterClientSendOptions()
        self.read_options.timeout_ms = cfg.read_timeout_ms
        self.motion_options = RouterClientSendOptions()
        self.motion_options.timeout_ms = cfg.motion_timeout_ms
        self.feedback_options = RouterClientSendOptions()
        self.feedback_options.timeout_ms = cfg.feedback_timeout_ms

    def configuration(self):
        opts = self.read_options
        result = dict(
            sdk_version=version('kortex-api'),
            metadata=read_metadata(
                self.base, DeviceManagerClient(self.router),
                DeviceConfigClient(self.router), VisionConfigClient(self.router),
                self.control, opts),
            control_mode=as_dict(self.control.GetControlMode(options=opts)),
            stored_reference_frame=as_dict(self.control.GetCartesianReferenceFrame(options=opts)),
            hard_limits=as_dict(self.control.GetKinematicHardLimits(options=opts)),
            soft_limits=as_dict(self.control.GetAllKinematicSoftLimits(options=opts)),
        )
        connection_id = self.router.getConnectionId()
        if type(connection_id) is int and connection_id > 0:
            self.connection_id = result['local_connection_id'] = connection_id
        else:
            self.connection_id = None
        return result

    def feedback(self):
        start = time.monotonic()
        raw = self.cyclic.RefreshFeedback(options=self.feedback_options)
        return dict(request_s=start, receive_s=time.monotonic(), feedback=as_dict(raw))

    def solve_ik(self, target, positions):
        if len(positions) != 7 or not np.isfinite(positions).all():
            raise DiagnosticError('IK seed requires seven finite measured joint angles.')
        request = Base_pb2.IKData()
        for name, value in target.items():
            setattr(request.cartesian_pose, name, value)
        for i, value in enumerate(positions):
            joint = request.guess.joint_angles.add()
            joint.joint_identifier, joint.value = i, value
        self.audit(dict(kind='ik_request', request=as_dict(request)))
        solution = self.base.ComputeInverseKinematics(request, options=self.read_options)
        self.audit(dict(kind='ik_response_raw', response=as_dict(solution)))
        angles, canonical, interpretation = normalize_ik_solution(solution)
        self.audit(dict(kind='ik_mapping', interpretation=interpretation, fk_request=as_dict(canonical)))
        reconstructed = self.base.ComputeForwardKinematics(canonical, options=self.read_options)
        self.audit(dict(kind='fk_response', response=as_dict(reconstructed)))
        return angles, as_dict(reconstructed)

    def send_twist(self, linear_m_s, *, max_linear_m_s=None):
        vector = np.asarray(linear_m_s, dtype=float)
        if vector.shape != (3,) or not np.isfinite(vector).all():
            raise DiagnosticError('Invalid non-finite velocity vector.')
        if max_linear_m_s is not None and np.linalg.norm(vector) > max_linear_m_s + 1e-9:
            raise DiagnosticError(f'Requested velocity exceeds limit ({max_linear_m_s:g} m/s).')
        command = Base_pb2.TwistCommand()
        command.reference_frame = Base_pb2.CARTESIAN_REFERENCE_FRAME_BASE
        for axis, value in zip('xyz', vector):
            setattr(command.twist, 'linear_' + axis, float(value))
        self.base.SendTwistCommand(command, options=self.motion_options)

    def stop(self):
        self.base.Stop(options=self.motion_options)


def execute_if_confirmed(io, plan, robot_limits, log, confirm, status, *,
                         stop_only=False, loop_period_s=0.05, feedback_timeout_s=0.2):
    token = 'TEST STOP' if stop_only else plan.token
    if confirm(token) != token:
        return dict(outcome='cancelled_without_commands', passed=False,
                    command_attempts=0, commands_returned=0)
    if status.get('router_errors') or status.get('connection_timeout_observed'):
        raise DiagnosticError('Connection error before execution.')
    if stop_only:
        stop_res = stop_robot(io, log)
        return dict(outcome='stop_sent', passed=bool(stop_res['stop_rpc_returned']),
                    stop=stop_res, command_attempts=0, commands_returned=0)

    def cancel():
        if status.get('router_errors') or status.get('connection_timeout_observed'):
            raise DiagnosticError('Connection health changed during trial.')
        return kbhit() and getwch().lower() in ('q', '\x1b')

    initial = io.feedback()
    return run_trial(io, plan, initial, robot_limits, log, cancel=cancel,
                     loop_period_s=loop_period_s, feedback_timeout_s=feedback_timeout_s)


def run(args, cfg):
    out = output_directory(prefix='motion-test')
    ip = args.ip or cfg.robot.ip
    plan = TrialPlan(args.axis, args.direction, args.distance_mm, args.speed_mm_s) if args.axis else None
    report = dict(execute_requested=args.execute, stop_only=args.stop_only,
                  plan=asdict(plan) if plan else None, frame='BASE', robot_ip=ip,
                  outcome='started')
    print(f'Report: {out / "report.json"}', flush=True)
    save_json(out / 'report.json', report)
    try:
        with local_connection(ip, report) as router, (out / 'events.jsonl').open('w', encoding='utf-8') as log_file:
            def log(value):
                log_file.write(json.dumps(value, allow_nan=False) + '\n')
                log_file.flush()

            io = TrialRobot(router, audit=log, robot_cfg=cfg.robot)
            config = io.configuration()
            save_json(out / 'configuration.json', config)
            report['observed_modes'] = configuration_modes(config)
            robot_limits = validate_configuration(config)
            report['robot_firmware_limits'] = asdict(robot_limits)
            print('Observed modes:', json.dumps(report['observed_modes']), flush=True)
            print(f'Robot firmware twist limits ({robot_limits.source}): '
                  f'linear {robot_limits.linear_m_s:g} m/s, angular {robot_limits.angular_deg_s:g} deg/s',
                  flush=True)

            sample = io.feedback()
            report['preflight_feedback'] = sample
            _, _, _, _, _, warnings = check_feedback(
                sample, time.monotonic(), feedback_timeout_s=cfg.control.feedback_timeout_s)
            if warnings:
                print('Robot warnings (non-blocking):', json.dumps(warnings), flush=True)

            if plan:
                eff_speed = plan.effective_speed_m_s(robot_limits)
                base = sample['feedback']['base']
                print(f'Proposed move: {plan.token}, BASE frame, effective speed {eff_speed*1000:g} mm/s', flush=True)
                print('Current TCP xyz m:', [base['tool_pose_' + a] for a in 'xyz'], flush=True)

            if not args.execute:
                report['outcome'] = 'read_only_checks_passed'
                report['read_only_checks_passed'] = True
                print('Read-only checks complete. No motion commands were sent.', flush=True)
                return 0

            def confirm(token):
                return input(f'To execute, type {token} (anything else cancels): ').strip()

            save_json(out / 'report.json', report)
            start_keyboard()
            report['trial'] = execute_if_confirmed(
                io, plan, robot_limits, log, confirm, report,
                stop_only=args.stop_only,
                loop_period_s=cfg.robot.loop_period_s,
                feedback_timeout_s=cfg.control.feedback_timeout_s,
            )
            report['outcome'] = report['trial']['outcome']
            report['passed'] = bool(report['trial']['passed'])
            print(f'Outcome: {report["outcome"]} | commands: {report["trial"].get("command_attempts", 0)}', flush=True)
            return 0 if report['passed'] else 2
    except KeyboardInterrupt:
        report['outcome'] = 'user_interrupted'
        return 1
    except Exception as exc:
        report['outcome'] = 'failed'
        report['error'] = safe_error(exc)
        print('Motion-test ended:', json.dumps(report['error']), flush=True)
        return 1
    finally:
        save_json(out / 'report.json', report)
        print(f'Report: {out / "report.json"}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=None, help=f'JSON config path (default: {DEFAULT_CONFIG_PATH})')
    parser.add_argument('--ip', type=robot_address, default=None)
    parser.add_argument('--axis', choices=['x', 'y', 'z'])
    parser.add_argument('--direction', choices=['positive', 'negative'], default='positive')
    parser.add_argument('--distance-mm', type=float, default=10.0)
    parser.add_argument('--speed-mm-s', type=float, default=None,
                        help='Optional software speed cap in mm/s (omit to use robot firmware soft_limits)')
    parser.add_argument('--execute', action='store_true', help='Require local typed confirmation and execute')
    parser.add_argument('--stop-only', action='store_true', help='With --execute, test Stop RPC only')
    parser.add_argument('--check', action='store_true', help='Offline SDK interface check only')
    args = parser.parse_args()

    if args.stop_only and args.axis:
        parser.error('--stop-only cannot be combined with --axis')
    if args.execute and not args.axis and not args.stop_only:
        parser.error('--execute requires an explicit --axis or --stop-only')
    try:
        cfg = load_config(args.config)
        TrialPlan(args.axis or 'x', args.direction, args.distance_mm, args.speed_mm_s)
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))

    if args.check:
        assert set(Base_pb2.TwistCommand.DESCRIPTOR.fields_by_name) == {'reference_frame', 'twist'}
        for cls, name in ((RouterClient, 'getConnectionId'), (BaseClient, 'SendTwistCommand'),
                          (BaseClient, 'Stop'), (BaseClient, 'ComputeInverseKinematics'),
                          (BaseClient, 'ComputeForwardKinematics'),
                          (ControlConfigClient, 'GetControlMode'),
                          (ControlConfigClient, 'GetKinematicHardLimits'),
                          (ControlConfigClient, 'GetAllKinematicSoftLimits')):
            assert hasattr(cls, name), name
        print('Motion-test SDK interface check OK. No connection opened.')
        return 0
    require_interactive(parser, 'Q/Esc cancel')
    return run(args, cfg)


if __name__ == '__main__':
    raise SystemExit(main())
