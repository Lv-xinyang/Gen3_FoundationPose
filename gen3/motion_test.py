"""Gen3 supervised single-axis motion trial. Default: READ ONLY preflight.

--execute requires local typed authorization after a concrete plan is displayed.
No visual targets, automatic Home, gripper command, mode change or fault clear.
"""
import argparse
from dataclasses import asdict
from importlib.metadata import version
import json
from pathlib import Path
import sys
import time

import numpy as np
from kortex_api.RouterClient import RouterClient
from kortex_api.autogen.messages import Base_pb2

from diagnose_warning import local_connection
from motion_trial import (TrialPlan, check_feedback, configuration_modes, joint_delta, observe_idle, run_trial, stop_and_observe,
                          validate_configuration, validate_ik_path)
from platform_io import getwch, kbhit, require_interactive, start_keyboard
from probe import output_directory, robot_address, save_json
from read_state import (BaseClient, BaseCyclicClient, ControlConfigClient, DeviceConfigClient,
                        DeviceManagerClient, VisionConfigClient, RouterClientSendOptions,
                        DiagnosticError, as_dict, read_metadata, safe_error)


def normalize_ik_solution(solution):
    """Return seven ordered angles and a canonical FK request, never a command.

    Kinova's 111-kinematics/01-compute-kinematics.py reads the IK array by
    position, assigning its own index instead of using joint_identifier.
    Accept that zero/default-ID format as well as complete explicit 0..6 IDs.
    Other duplicate/mixed IDs are ambiguous and remain rejected.
    """
    rows = list(solution.joint_angles)
    identifiers = [row.joint_identifier for row in rows]
    if len(rows) != 7:
        raise DiagnosticError(f'IK returned {len(rows)} joint values; require 7. '
                              f'Returned identifiers: {identifiers}. See saved IK response.')
    if not all(np.isfinite(row.value) for row in rows):
        raise DiagnosticError('IK returned non-finite joint values. See saved IK response.')
    if identifiers == [0] * 7:
        ordered = rows
        interpretation = 'official_array_order_default_identifiers'
    elif set(identifiers) == set(range(7)):
        ordered = sorted(rows, key=lambda row:row.joint_identifier)
        interpretation = 'explicit_zero_based_identifiers'
    else:
        raise DiagnosticError(f'IK returned ambiguous joint identifiers: {identifiers}. '
                              'See saved IK response; no joint mapping is guessed.')
    canonical = Base_pb2.JointAngles()
    for index,row in enumerate(ordered):
        joint = canonical.joint_angles.add()
        joint.joint_identifier, joint.value = index, row.value
    return [row.value for row in ordered], canonical, interpretation


class TrialRobot:
    def __init__(self, router, audit=None):
        self.router = router
        self.audit = audit or (lambda row:None)
        self.base, self.cyclic = BaseClient(router), BaseCyclicClient(router)
        self.control = ControlConfigClient(router)
        self.read_options = RouterClientSendOptions()
        self.read_options.timeout_ms = 2000
        self.motion_options = RouterClientSendOptions()
        self.motion_options.timeout_ms = 200
        # Feedback is polled every tick; 200 ms was tight enough that a single
        # scheduler hiccup ended the whole run with TimeoutError. Motion commands
        # keep the short timeout so a late Stop is still reported quickly.
        self.feedback_options = RouterClientSendOptions()
        self.feedback_options.timeout_ms = 800

    def configuration(self):
        opts = self.read_options
        result = dict(sdk_version=version('kortex-api'),
                    metadata=read_metadata(self.base, DeviceManagerClient(self.router),
                        DeviceConfigClient(self.router), VisionConfigClient(self.router), self.control, opts),
                    control_mode=as_dict(self.control.GetControlMode(options=opts)),
                    stored_reference_frame=as_dict(self.control.GetCartesianReferenceFrame(options=opts)),
                    hard_limits=as_dict(self.control.GetKinematicHardLimits(options=opts)),
                    soft_limits=as_dict(self.control.GetAllKinematicSoftLimits(options=opts)))
        # Use the authenticated SDK connection, not a robot feedback identifier.
        connection_id = self.router.getConnectionId()
        if type(connection_id) is not int or connection_id <= 0:
            raise DiagnosticError('Authenticated SDK connection identifier is unavailable.')
        self.connection_id = result['local_connection_id'] = connection_id
        return result

    def feedback(self):
        start = time.monotonic()
        raw = self.cyclic.RefreshFeedback(options=self.feedback_options)
        return dict(request_s=start, receive_s=time.monotonic(), feedback=as_dict(raw))

    def solve_ik(self, target, positions):
        if len(positions) != 7 or not np.isfinite(positions).all():
            raise DiagnosticError('IK seed requires seven finite measured joint angles.')
        request = Base_pb2.IKData()
        for name,value in target.items():
            setattr(request.cartesian_pose, name, value)
        for i,value in enumerate(positions):
            joint = request.guess.joint_angles.add()
            joint.joint_identifier, joint.value = i, value
        self.audit(dict(kind='ik_request',request=as_dict(request)))
        solution = self.base.ComputeInverseKinematics(request, options=self.read_options)
        # Save before validation so count/identifier failures remain diagnosable.
        self.audit(dict(kind='ik_response_raw',response=as_dict(solution)))
        angles, canonical, interpretation = normalize_ik_solution(solution)
        self.audit(dict(kind='ik_mapping',interpretation=interpretation,
                        fk_request=as_dict(canonical)))
        # FK sees the same canonical order that is used for the joint-delta
        # guard; do not pass an all-zero-ID or differently ordered message on.
        reconstructed = self.base.ComputeForwardKinematics(canonical, options=self.read_options)
        self.audit(dict(kind='fk_response',response=as_dict(reconstructed)))
        return angles, as_dict(reconstructed)

    def send_twist(self, linear_m_s):
        vector = np.asarray(linear_m_s, dtype=float)
        if vector.shape != (3,) or not np.isfinite(vector).all() or np.linalg.norm(vector) > .002000001:
            raise DiagnosticError('Invalid or excessive motion-test velocity.')
        # Field pattern adapted from Kinova 03-twist_command.py, Copyright (c)
        # 2018 Kinova inc., BSD-3-Clause. Complete license in third_party/references.
        # SDK 2.8 has no duration field. Do not assume any firmware watchdog here.
        command = Base_pb2.TwistCommand()
        command.reference_frame = Base_pb2.CARTESIAN_REFERENCE_FRAME_BASE
        for axis,value in zip('xyz',vector):
            setattr(command.twist,'linear_'+axis,float(value))
        self.base.SendTwistCommand(command, options=self.motion_options)

    def stop(self):
        self.base.Stop(options=self.motion_options)

    def stop_snapshot(self):
        """Supplementary READS after Stop observation, never used to arm motion."""
        result = {}
        for name,method in (('arm_state',self.base.GetArmState),
                            ('control_mode',self.control.GetControlMode)):
            value = dict(request_s=time.monotonic())
            try:
                value['data'] = as_dict(method(options=self.read_options))
            except Exception as exc:
                value['error'] = safe_error(exc)
            value['receive_s'] = time.monotonic()
            result[name] = value
        return result


def execute_if_confirmed(io, plan, before, initial, log, confirm, status, *, stop_only=False):
    """Recheck after local confirmation; no mutation on cancel or changed config."""
    token = 'TEST STOP' if stop_only else plan.token
    if confirm(token) != token:
        return dict(outcome='cancelled_without_commands', passed=False, command_attempts=0,commands_returned=0)
    # Read and compare configuration again after an arbitrarily long input wait.
    after = io.configuration()
    validate_configuration(after, plan)
    if after != before:
        raise DiagnosticError('Robot configuration changed while waiting; rerun preflight.')
    _, origin = observe_idle(io, log)
    from preview_state import sdk_pose
    from follow_core import pose_error
    initial_pose = sdk_pose(initial['feedback']['base'])
    initial_joints = [j['position'] for j in initial['feedback']['actuators']]
    def require_reviewed_posture(pose, joints):
        dp, dr = pose_error(pose, initial_pose)
        if (np.linalg.norm(dp) > .0005 or np.linalg.norm(dr) > np.deg2rad(.2) or
                np.max(np.abs(joint_delta(joints, initial_joints))) > .2):
            raise DiagnosticError('Robot moved after the reviewed plan; no velocity command is sent.')
    require_reviewed_posture(*origin)
    if status.get('router_errors') or status.get('connection_timeout_observed'):
        raise DiagnosticError('Connection error before execution.')
    # Verify Stop RPC on an already stationary arm before the first velocity.
    stop_test = stop_and_observe(io, log)
    if stop_only or not stop_test['stop_rpc_returned'] or not stop_test['observed_stationary']:
        if hasattr(io,'stop_snapshot'):
            stop_test['supplementary_read_only_snapshot'] = io.stop_snapshot()
    if not stop_test['stop_rpc_returned'] or not stop_test['observed_stationary']:
        return dict(outcome='initial_stop_test_unconfirmed', passed=False, stop=stop_test,
                    command_attempts=0,commands_returned=0)
    if stop_only:
        return dict(outcome='idle_stop_rpc_and_stationary_feedback_observed', passed=True, stop=stop_test,
                    command_attempts=0,commands_returned=0)
    # Normal operation can be cancelled with Q, Esc or Ctrl+C. Hard process kill
    # and total communication loss cannot be handled by this Python finally.
    def cancel():
        if status.get('router_errors') or status.get('connection_timeout_observed'):
            raise DiagnosticError('Connection health changed during trial.')
        return kbhit() and getwch().lower() in ('q','\x1b')
    sample = io.feedback()
    pose, joints, *_ = check_feedback(sample, time.monotonic(), idle=True,
                                      command_connection_id=getattr(io,'connection_id',None))
    require_reviewed_posture(pose, joints)
    result = run_trial(io, plan, sample, log, cancel=cancel)
    result['initial_stop_test'] = stop_test
    return result


def run(args):
    out = output_directory(prefix='motion-test')
    plan = TrialPlan(args.axis, args.direction, args.distance_mm, args.speed_mm_s) if args.axis else None
    report = dict(execute_requested=args.execute, stop_only=args.stop_only,
                  plan=asdict(plan) if plan else None, frame='BASE', robot_ip=args.ip,
                  outcome='started', physical_stop_validated=False,
                  limitations=[
                      'Read-only by default; an execution run requires local typed authorization.',
                      'Distance and time caps are software stop triggers, not hard physical travel guarantees.',
                      'No verified whole-arm collision/singularity model or workspace clearance check is included.',
                      'IK samples do not certify a continuous collision-free path.',
                      'Stop finally cannot guarantee stopping after network loss, process kill or PC failure.',
                      'Independent physical stop and an experienced on-site operator are required for first execution.',
                      'This trial does not track an object or maintain object distance.'
                  ])
    print(f'Report: {out / "report.json"}',flush=True)
    save_json(out / 'report.json',report)
    try:
        with local_connection(args.ip,report) as router, (out/'events.jsonl').open('w',encoding='utf-8') as log_file:
            def log(value):
                log_file.write(json.dumps(value,allow_nan=False)+'\n')
                log_file.flush()
            report['kinematics_diagnostics'] = []
            def audit_kinematics(value):
                report['kinematics_diagnostics'].append(value)
                log(value)
            io = TrialRobot(router,audit=audit_kinematics)
            report['phase'] = 'read_configuration'
            config = io.configuration()
            save_json(out/'configuration.json',config)
            report['observed_modes'] = configuration_modes(config)
            report['local_connection_id'] = config.get('local_connection_id')
            print('Observed modes:', json.dumps(report['observed_modes']),flush=True)
            report['phase'] = 'configuration_check'
            validate_configuration(config,plan)
            report['phase'] = 'stationary_feedback_check'
            # Persist a real feedback sample before the observation window: even
            # if readiness fails, the report explains what the robot reported.
            sample = io.feedback()
            report['preflight_feedback'] = sample
            print('Arm active state:',sample['feedback'].get('base',{}).get('active_state','MISSING'),flush=True)
            check_feedback(sample,time.monotonic(),idle=True)
            initial, origin = observe_idle(io,log,seconds=1.)
            report['initial_feedback'] = initial
            if plan:
                report['phase'] = 'candidate_ik_check'
                report['ik_path_samples'] = []
                validate_ik_path(io,initial,plan,result=report['ik_path_samples'],log=audit_kinematics)
                # IK calls may take time; recheck that the reviewed pose stayed fixed.
                initial, _ = observe_idle(io,log,origin=origin)
                base = initial['feedback']['base']
                report['initial_feedback'] = initial
                print(f'Proposed single move: {plan.token}, BASE frame, speed cap {plan.speed_mm_s:g} mm/s, fixed orientation.',flush=True)
                print('Current TCP xyz m:', [base['tool_pose_'+a] for a in 'xyz'],flush=True)
                print('Proposed endpoint xyz m:', [float(report['ik_path_samples'][-1]['target'][a]) for a in 'xyz'],flush=True)
            if not args.execute:
                report['phase'] = 'completed_read_only'
                report['outcome'] = 'read_only_candidate_checks_passed' if plan else 'read_only_robot_checks_passed_no_axis_selected'
                report['read_only_checks_passed'] = True
                print('Read-only checks complete. No Stop or motion commands were sent.',flush=True)
                return 0
            if args.stop_only:
                print('Stop-only diagnostic: keep the arm stationary and other controllers untouched. '
                      'No velocity command will be sent.',flush=True)
            else:
                print('Before execution: an experienced operator must confirm the BASE-axis direction and clearance',flush=True)
                print('for the entire arm, original unloaded tool, exclusive control, and the independent physical stop.',flush=True)
            print('Q/Esc or Ctrl+C requests software stopping. Network loss or process kill can prevent Stop delivery.',flush=True)
            def confirm(token):
                return input(f'To execute this ONE trial, type {token} (anything else cancels): ').strip()
            # Persist the requested plan before entering any mutation path.
            save_json(out/'report.json',report)
            start_keyboard()
            report['phase'] = 'local_confirmation_and_trial'
            report['trial'] = execute_if_confirmed(io,plan,config,initial,log,confirm,report,stop_only=args.stop_only)
            report['outcome'] = report['trial']['outcome']
            report['passed'] = bool(report['trial']['passed'])
            report['motion_command_attempts'] = report['trial'].get('command_attempts',0)
            report['phase'] = 'completed_trial'
            stop = report['trial'].get('stop',{})
            print(f"Velocity command attempts: {report['motion_command_attempts']}",flush=True)
            if stop.get('confirmation_failure'):
                print('Stop confirmation reason:',json.dumps(stop['confirmation_failure']),flush=True)
                print('Observed states after Stop:',json.dumps(stop.get('active_state_counts',{})),flush=True)
            if stop.get('stop_attempted') and not stop.get('observed_stationary'):
                if report['motion_command_attempts'] == 0:
                    print('INITIAL STOP CHECK NOT CONFIRMED. No velocity command was sent. '
                          'Inspect the arm; use the independent physical stop if it moves or appears abnormal. '
                          'Do not retry motion until the recorded reason is resolved.',flush=True)
                else:
                    print('STOP NOT CONFIRMED. Use the independent physical stop and inspect the arm. Do not retry motion.',flush=True)
            elif stop.get('observed_stationary'):
                print('Fresh feedback was stationary for at least 0.5 s. Review the measured travel in the report.',flush=True)
            return 0 if report.get('passed') else 2
    except KeyboardInterrupt:
        report['outcome'] = 'user_interrupted_before_trial'
        return 1
    except Exception as exc:
        report['outcome'] = 'checks_or_execution_failed'
        report['error'] = safe_error(exc)
        print('Motion-test ended:', json.dumps(report['error']),flush=True)
        return 1
    finally:
        save_json(out/'report.json',report)
        print(f'Report: {out / "report.json"}',flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ip',type=robot_address,default='192.168.1.10')
    parser.add_argument('--axis',choices=['x','y','z'])
    parser.add_argument('--direction',choices=['positive','negative'],default='positive')
    parser.add_argument('--distance-mm',type=float,default=2.)
    parser.add_argument('--speed-mm-s',type=float,default=2.)
    parser.add_argument('--execute',action='store_true',help='After checks, require a local typed authorization; default is read only')
    parser.add_argument('--stop-only',action='store_true',help='With --execute, test Stop on an already idle arm; no velocity command')
    parser.add_argument('--check',action='store_true',help='Offline schema check; no connection or credentials')
    args = parser.parse_args()
    if args.stop_only and args.axis:
        parser.error('--stop-only cannot be combined with an axis')
    if args.execute and not args.axis and not args.stop_only:
        parser.error('--execute requires an explicit --axis or --stop-only')
    try:
        TrialPlan(args.axis or 'x',args.direction,args.distance_mm,args.speed_mm_s)
    except ValueError as exc:
        parser.error(str(exc))
    if args.check:
        assert set(Base_pb2.TwistCommand.DESCRIPTOR.fields_by_name) == {'reference_frame','twist'}
        for cls,name in ((RouterClient,'getConnectionId'),(BaseClient,'SendTwistCommand'),(BaseClient,'Stop'),(BaseClient,'GetArmState'),
                         (BaseClient,'ComputeInverseKinematics'),(BaseClient,'ComputeForwardKinematics'),
                         (ControlConfigClient,'GetControlMode'),(ControlConfigClient,'GetCartesianReferenceFrame'),
                         (ControlConfigClient,'GetKinematicHardLimits'),
                         (ControlConfigClient,'GetAllKinematicSoftLimits')):
            assert hasattr(cls,name), name
        print('Motion-test SDK schema and bounded-plan checks OK. No connection opened.')
        return 0
    require_interactive(parser, 'Q/Esc cancel')
    return run(args)


if __name__ == '__main__':
    raise SystemExit(main())
