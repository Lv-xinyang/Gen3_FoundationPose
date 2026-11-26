"""Gen3 position following with fixed taught TCP attitude; optional full-pose mode.

Default is read-only; --execute enables G.

Vision runs in a separate process so GPU inference never blocks the control loop.
Boundary-only pauses of an enabled session can resume after three fresh valid frames.
"""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
import time

import numpy as np

from diagnose_warning import local_connection
from follow_core import inverse, kortex_preview_message, pose_error, rigid
from follow_preview import find_new_run, LatestSnapshot, validate_calibration
from follow_state import BoundaryObservationError, DemoLimits, FollowState, ObservationError, demo_feedback
from motion_test import TrialRobot
from motion_trial import POSITION_CONTROL_MODES, configuration_modes, joint_delta, stop_and_observe
from platform_io import getwch, kbhit, launcher_hint, require_interactive, start_keyboard
from preview_state import sdk_pose
from probe import ROOT, output_directory, robot_address, save_json
from read_state import DiagnosticError, detailed_error as safe_error


def validate_demo_configuration(config, limits):
    """One startup read; no tiny-jog IK gates or hardcoded tool mass comparison."""
    meta = config['metadata']
    modes = configuration_modes(config)
    if (config['sdk_version'] != '2.8.0.post5' or meta.get('actuator_count') != 7 or
            not meta['firmware_bundle']['main_bundle_version'].startswith('2.8.0') or
            meta['product_configuration']['vision_module_type'] != 'VISION_MODULE_TYPE_L53_2D3D'):
        raise DiagnosticError('This demo requires the reviewed 7-DOF Gen3 vision / Kortex 2.8 configuration.')
    if (modes['operating_mode'] != 'RUN_MODE' or modes['servoing_mode'] != 'SINGLE_LEVEL_SERVOING' or
            modes['control_mode'] not in POSITION_CONTROL_MODES):
        raise DiagnosticError(f'Unsupported modes: {modes}. No mode is changed automatically.')
    sdk_pose(meta['tool_configuration']['tool_transform'], prefix='')
    rows = [config['hard_limits']] + [row for row in config['soft_limits']['kinematic_limits_list']
                                    if row['control_mode'] == 'CARTESIAN_JOYSTICK']
    if len(rows) != 2:
        raise DiagnosticError('Cartesian joystick limits unavailable.')
    for row in rows:
        linear, angular = row.get('twist_linear', float('nan')), row.get('twist_angular', float('nan'))
        if (not np.isfinite([linear, angular]).all() or linear < limits.speed_mm_s / 1000 or
                angular < limits.angular_deg_s):
            raise DiagnosticError('Configured Cartesian speed limits are below this demo request.')
        joints = row.get('joint_speed_limits', [])
        if (len(joints) != 7 or not np.isfinite(joints).all()
                or min(joints) < limits.joint_speed_reference_deg_s()):
            raise DiagnosticError('Seven configured joint speed limits must cover the demo joint-speed reference.')


class DemoRobot(TrialRobot):
    """Separate 6D adapter: the independent 2 mm jog's limits are unchanged."""
    def __init__(self, router, limits, audit=None):
        super().__init__(router, audit)
        self.limits = limits.velocity_limits()

    def send_decision(self, decision):
        command = kortex_preview_message(decision, self.limits)
        self.base.SendTwistCommand(command, options=self.motion_options)


def observe_demo_stationary(io, log, *, clock=time.monotonic, sleep=time.sleep):
    began, origin, samples = clock(), None, 0
    while clock() - began < .5:
        tick = clock()
        sample = io.feedback()
        pose, joints, *_ = demo_feedback(sample, clock(), stationary=True)
        if origin is None:
            origin = pose, joints
        dp, dr = pose_error(pose, origin[0])
        if (np.linalg.norm(dp) > .0005 or np.linalg.norm(dr) > np.deg2rad(.2) or
                np.max(np.abs(joint_delta(joints, origin[1]))) > .2):
            raise DiagnosticError('Robot moved during startup; leave all other controllers untouched.')
        log(dict(kind='startup_stationary', **sample))
        samples += 1
        sleep(max(0, .05 - (clock() - tick)))
    if samples < 8:
        raise DiagnosticError('Insufficient fresh stationary startup feedback.')


class FollowSession:
    """Orchestration shared by the real loop and deterministic simulated tests."""
    def __init__(self, io, state, execute, log, status, *, clock=time.monotonic, sleep=time.sleep,
                 log_interval_s=0.):
        self.io, self.state, self.execute = io, state, execute
        self.log, self.status, self.clock, self.sleep = log, status, clock, sleep
        self.stop_needed = False
        self.auto_resume_boundary = False
        # 0 logs every tick (tests and the simulator rely on that). A real run
        # passes an interval: one telemetry row serialises 5-10 kB of feedback
        # JSON plus a flush, which otherwise runs inside the decision-to-send
        # deadline on the control thread.
        self.log_interval_s = log_interval_s
        self._last_tick_log = None
        self._last_tick_signature = None
        # Sampling removes the per-tick rows, so keep the loop cadence in memory
        # (no I/O on the control thread) and publish it once in report.json.
        self._last_tick_at = None
        status['tick_stats'] = dict(count=0, sum_gap_ms=0., max_gap_ms=0.)
        status.update(command_attempts=0, commands_returned=0, stops=[])

    def _record_tick_gap(self, now):
        stats = self.status['tick_stats']
        if self._last_tick_at is not None:
            gap_ms = (now - self._last_tick_at) * 1000
            stats['count'] += 1
            stats['sum_gap_ms'] += gap_ms
            stats['max_gap_ms'] = max(stats['max_gap_ms'], gap_ms)
        self._last_tick_at = now

    def log_tick(self, row):
        """Sample per-tick telemetry; state or reason changes are always written."""
        signature = (row.get('state'), row.get('reason'))
        due = (self.log_interval_s <= 0 or self._last_tick_log is None
               or self.clock() - self._last_tick_log >= self.log_interval_s)
        if not due and signature == self._last_tick_signature:
            return False
        self._last_tick_log = self.clock()
        self._last_tick_signature = signature
        self.log(row)
        return True

    def initialize_stop(self):
        if not self.execute:
            return
        result = stop_and_observe(self.io, self.log, clock=self.clock, sleep=self.sleep)
        self.status['initial_stop'] = result
        if not result['stop_rpc_returned'] or not result['observed_stationary']:
            raise DiagnosticError('Initial Stop not confirmed; no velocity command sent. See initial_stop in report.')
        self.state.connection_id = self.io.connection_id

    def stop(self, reason, *, auto_resume=False):
        was_active = self.state.active
        may_resume = auto_resume and (was_active or self.auto_resume_boundary)
        self.auto_resume_boundary = False
        self.state.pause(reason)
        self.status['last_state'] = dict(active=False, reason=reason, good_frames=0)
        if self.execute and self.stop_needed:
            # Consume the request before observing: never retry automatically.
            self.stop_needed = False
            result = stop_and_observe(self.io, self.log, clock=self.clock, sleep=self.sleep)
            self.status['stops'].append(dict(reason=reason, **result))
            if not result['stop_rpc_returned'] or not result['observed_stationary']:
                raise DiagnosticError('Stop not confirmed. Use the independent physical stop if the arm moves; do not resume.')
            if may_resume:
                # The stop confirmation blocked normal feedback collection. Use
                # only its validated reads to bracket subsequent camera images.
                history = self.state.history
                for sample in result['observations']:
                    if not sample['accepted'] or 'recording_error' in sample:
                        continue
                    request_ns, receive_ns = (round(sample[key] * 1e9) for key in ('request_s', 'receive_s'))
                    if not history.samples or (request_ns + receive_ns) / 2e9 > history.samples[-1][0]:
                        history.add(request_ns, receive_ns, sdk_pose(sample['feedback']['base']))
            if was_active and reason not in ('USER_EXIT', 'SESSION_EXIT'):
                resume_hint = ('Waiting for three fresh valid frames to resume.' if may_resume
                               else 'When tracking is valid, press G to resume.')
                print(f'PAUSED: {reason}. Stop confirmed. {resume_hint}', flush=True)
        self.auto_resume_boundary = may_resume
        self.status['last_state']['auto_resume_boundary'] = may_resume

    def tick(self, packet, key=None):
        self._record_tick_gap(self.clock())
        if key in ('t', 'r'):
            self.auto_resume_boundary = False
        if key in ('p', ' ', 'q', '\x1b'):
            self.stop('USER_PAUSE' if key in ('p', ' ') else 'USER_EXIT')
            return key not in ('q', '\x1b')
        if self.status.get('router_errors') or self.status.get('connection_timeout_observed'):
            self.auto_resume_boundary = False
            raise DiagnosticError('Robot connection health changed.')
        sample = self.io.feedback()
        try:
            self.state.feedback(sample, self.clock())
        except (DiagnosticError, ObservationError) as exc:
            self.auto_resume_boundary = False
            # Keep the rejected sample in memory before the outer finally stops
            # the robot. Do not delay Stop with file I/O or lose this exact frame.
            self.status['rejected_feedback'] = dict(error=safe_error(exc), **sample)
            self.status['joint_governor'] = dict(self.state.joint_governor.status)
            raise
        # Resolve the latest pose AFTER the blocking feedback RPC. A snapshot
        # read before that RPC can miss a newer inference result by one tick.
        if callable(packet):
            packet = packet()
        row = dict(kind='follow_tick', **sample, pose_packet=packet, key=key,
                   joint_governor=dict(self.state.joint_governor.status))
        self.status['joint_governor'] = row['joint_governor']
        # Report the age of the packet actually inspected, even when stale or
        # invalid. Previously the status line kept the last VALID packet's age.
        self.status['telemetry'] = {}
        source = packet.get('source') if isinstance(packet, dict) else None
        stamp = source.get('older_host_receive_ns') if isinstance(source, dict) else None
        if type(stamp) is int:
            row['receipt_age_ms'] = (self.clock() - stamp / 1e9) * 1000
            self.status['telemetry']['receipt_age_ms'] = row['receipt_age_ms']
        try:
            observation = self.state.inspect(packet, self.clock(), recovering_boundary=self.auto_resume_boundary)
        except DiagnosticError:
            self.auto_resume_boundary = False
            raise
        except ObservationError as exc:
            if self.state.boundary_since is not None:
                row.update(boundary_frames=self.state.boundary_frames,
                           boundary_elapsed_s=self.clock() - self.state.boundary_since)
            self.stop(str(exc), auto_resume=isinstance(exc, BoundaryObservationError) and key not in ('r', 't'))
            if key in ('t', 'g'):
                self.key_result(key, False, str(exc))
            self.log_tick(dict(row, state='PAUSED', reason=str(exc),
                               auto_resume_boundary=self.auto_resume_boundary))
            return True
        row.update(frame=observation['frame'], T_B_P=observation['part'].tolist(),
                   visible_box_fraction=observation['visible_box_fraction'],
                   boundary_pending=observation['boundary_pending'],
                   boundary_reason=observation['boundary_reason'],
                   boundary_frames=observation['boundary_frames'],
                   T_B_P_unfiltered=observation['raw_part'].tolist(),
                   rotation_filter_error_deg=observation['rotation_filter_error_deg'],
                   target_hold=observation['target_hold'],
                   target=observation['target'].tolist() if observation['target'] is not None else None,
                   raw_target=observation['raw_target'].tolist() if observation['raw_target'] is not None else None,
                   workspace_limited=observation['workspace_limited'], depth_source=observation['depth_source'],
                   center_depth_m=observation['center_C_m'][2],
                   receipt_age_ms=(self.clock() - observation['observation_at']) * 1000)
        if observation['target'] is not None:
            dp, dr = pose_error(observation['target'], self.state.current)
            raw_dp, _ = pose_error(observation['raw_target'], self.state.current)
            row.update(position_error_xyz_mm=(dp * 1000).tolist(),
                       position_error_mm=float(np.linalg.norm(dp) * 1000),
                       raw_position_error_mm=float(np.linalg.norm(raw_dp) * 1000),
                       raw_position_error_xyz_mm=(raw_dp * 1000).tolist(),
                       workspace_loss_mm=float(np.linalg.norm(raw_dp-dp)*1000),
                       orientation_error_deg=float(np.rad2deg(np.linalg.norm(dr))))
        self.status['telemetry'] = {k: row[k] for k in ('frame', 'receipt_age_ms',
            'position_error_mm', 'position_error_xyz_mm', 'orientation_error_deg',
            'visible_box_fraction', 'boundary_pending', 'boundary_reason', 'boundary_frames',
            'workspace_limited', 'workspace_loss_mm', 'raw_position_error_mm',
            'depth_source', 'center_depth_m', 'rotation_filter_error_deg', 'target_hold', 'joint_governor') if k in row}
        if key == 't':
            try:
                reference = self.state.teach()
                self.status['reference'] = reference
                self.log(dict(kind='reference', **reference))
                self.key_result(key, True, 'REFERENCE_SET_PRESS_G')
                print(f"Reference: camera to center {reference['camera_to_center_m']*100:.1f} cm; "
                      f"TCP to center {reference['tcp_to_center_m']*100:.1f} cm. Press G to follow.", flush=True)
            except ObservationError as exc:
                self.state.reason = str(exc)
                self.key_result(key, False, str(exc))
        if key == 'g' and self.state.active:
            self.key_result(key, True, 'ALREADY_FOLLOWING')
        if key == 'g' and not self.state.active:
            try:
                self.state.enable(self.clock())
                self.auto_resume_boundary = False
                self.stop_needed = self.execute
                self.key_result(key, True, 'FOLLOWING' if self.execute else 'DRY_RUN')
                self.log(dict(row, state='ENABLED' if self.execute else 'DRY_RUN_ENABLED'))
                return True  # first velocity on the next control tick, ramping from zero
            except ObservationError as exc:
                self.state.reason = str(exc)
                self.key_result(key, False, str(exc))
        if self.auto_resume_boundary and self.state.good_frames >= self.state.BOUNDARY_FRAMES:
            self.auto_resume_boundary = False
            try:
                self.state.enable(self.clock())
            except ObservationError as exc:
                self.stop(str(exc))
                self.log_tick(dict(row, state='PAUSED', reason=str(exc), auto_resume_boundary=False))
                return True
            self.stop_needed = self.execute
            self.log(dict(row, state='AUTO_RESUMED', T_P_G_des=self.state.offset.tolist()))
            print('Boundary cleared for three fresh frames. Resuming with the taught reference.', flush=True)
            return True
        if self.state.active:
            try:
                decision_at = self.clock()
                decision = self.state.step(decision_at)
            except ObservationError as exc:
                self.stop(str(exc), auto_resume=isinstance(exc, BoundaryObservationError) and key not in ('r', 't'))
                self.log_tick(dict(row, state='PAUSED', reason=str(exc),
                                   auto_resume_boundary=self.auto_resume_boundary))
                return True
            run_state = 'FOLLOWING' if self.execute else 'DRY_RUN'
            if observation['boundary_pending']:
                run_state = 'BOUNDARY_BRAKING' if self.execute else 'DRY_RUN_BRAKING'
            row.update(state=run_state,
                       linear_m_s=decision.linear_m_s.tolist(), angular_deg_s=np.rad2deg(decision.angular_rad_s).tolist())
            self.log_tick(row)
            now = self.clock()
            # Logging/feedback may have delayed the send. Never refresh the image
            # timestamp or send a previously computed command after a long wait.
            if (now - observation['observation_at'] >= self.state.limits.image_age_ms / 1000 or
                    now - sample['request_s'] >= .1 or
                    now - decision_at >= .05):
                self.stop('DEADLINE_BEFORE_SEND')
                return True
            if self.execute:
                self.stop_needed = True
                self.status['command_attempts'] += 1  # before RPC; timeout may mean applied
                self.io.send_decision(decision)
                self.status['commands_returned'] += 1
        else:
            self.log_tick(dict(row, state='READY_TO_TEACH' if self.state.offset is None else 'PAUSED',
                               reason=self.state.reason, good_frames=self.state.good_frames,
                               auto_resume_boundary=self.auto_resume_boundary))
        return True

    def key_result(self, key, accepted, reason):
        result = dict(key=key.upper(), accepted=accepted, reason=reason,
                      good_frames=self.state.good_frames, at_s=self.clock())
        self.status['last_key_result'] = result
        self.log(dict(kind='key_result', **result))
        print(f'{key.upper()} {"ACCEPTED" if accepted else "REJECTED"}: {reason} '
              f'(valid frames: {self.state.good_frames}).', flush=True)


def run(args, limits):
    out = output_directory(prefix='follow-demo')
    debug = ROOT / 'upstream/debug'
    existing = set(debug.glob('gen3-pose-*'))
    start_ns = time.monotonic_ns()
    status = dict(robot_ip=args.ip, execute=args.execute, limits=asdict(limits),
                  effective_velocity_limits=asdict(limits.velocity_limits()),
                  joint_speed_reference_deg_s=limits.joint_speed_reference_deg_s(),
                  hardware_validated=False, started_monotonic_ns=start_ns,
                  limitations=['Nominal optical mount, not independently calibrated.',
                               'Host receipt matching, not exposure synchronization.',
                               'Depth-box support is not tracking confidence or occlusion detection.',
                               'Translation radius is optional; no whole-arm collision/singularity planner.',
                               'Software Stop cannot guarantee stopping after network/process failure.'])
    mount_config = json.loads((Path(__file__).parent / 'config/nominal_mount.json').read_text())
    status['mount_reference'] = mount_config
    print(f'Report: {out / "report.json"}', flush=True)
    save_json(out / 'report.json', status)
    try:
        with (out / 'events.jsonl').open('w', encoding='utf-8') as events:
            def log(row):
                events.write(json.dumps(dict(row, logged_s=time.monotonic()), allow_nan=False) + '\n')
                events.flush()
            with local_connection(args.ip, status) as router:
                io = DemoRobot(router, limits, log)
                config = io.configuration()
                save_json(out / 'configuration.json', config)
                validate_demo_configuration(config, limits)
                observe_demo_stationary(io, log)
                tool = config['metadata']['tool_configuration']['tool_transform']
                mount = inverse(sdk_pose(tool, prefix='')) @ rigid(mount_config['T_E_C'])
                state = FollowState(mount, start_ns, limits)
                status['joint_governor_configuration'] = state.joint_governor.configuration()
                session = FollowSession(io, state, args.execute, log, status,
                                        log_interval_s=args.log_interval_s)
                try:
                    session.initialize_stop()
                    print('Startup checks complete. ' + ('REAL MOTION ENABLED BY G.' if args.execute else 'READ ONLY: no Stop or velocity RPCs.'), flush=True)
                    timer = f'{limits.seconds:g} seconds per enable' if limits.seconds else 'no automatic session timer'
                    behavior = ('POSITION FOLLOW: XYZ follows the part center; TCP orientation stays at the taught value.'
                                if limits.follow_mode == 'position' else 'FULL POSE FOLLOW: fixed relative 6D pose.')
                    print(behavior, flush=True)
                    radius = (f'TCP radius {limits.radius_mm:g} mm' if limits.radius_mm > 0
                              else 'TCP translation radius OFF')
                    rotation = (f'orientation {limits.rotation_deg:g} deg from start' if limits.rotation_deg > 0
                                else 'cumulative orientation limit OFF')
                    print(f'Speed caps: {limits.speed_mm_s:g} mm/s, {limits.angular_deg_s:g} deg/s; '
                          f'{radius}, {rotation}; '
                          f'{timer}.', flush=True)
                    print(f'Position gain: {limits.velocity_limits().position_gain:g}/s; '
                          f'acceleration: {limits.velocity_limits().linear_accel_m_s2*1000:g} mm/s^2.', flush=True)
                    print(f'Image age limit: {limits.image_age_ms:g} ms; stale input stops motion and requires G to resume.', flush=True)
                    print('During following, a depth-supported distance or view boundary brakes motion. '
                          'Three fresh valid frames resume it. P cancels automatic resume.', flush=True)
                    print(f'Target hold: {limits.target_hold_mm:g} mm / {limits.target_hold_deg:g} deg; '
                          'two fresh frames release the hold, continuous deadband speed. '
                          f'Joint slowdown starts around {state.joint_governor.soft_speed:g} deg/s '
                          'or while approaching a joint position boundary.', flush=True)
                    if limits.follow_mode == 'position':
                        print(f'Optical depth: RGB-D interior measurement when published. Workspace policy: {limits.workspace_policy}.', flush=True)
                    else:
                        print(f'Rotation: gain {limits.rotation_gain:g}/s, deadband {limits.rotation_deadband_deg:g} deg, '
                              f'acceleration {limits.angular_accel_deg_s2:g} deg/s^2, filter {limits.rotation_filter_ms:g} ms. '
                              'Depth: CAD_RGBD with the updated vision process; POSE means raw legacy input.', flush=True)
                    print('Keep the fixed base/tool unchanged, clear the whole arm path, leave the gamepad untouched, '
                          'and keep the independent physical stop accessible.', flush=True)
                    print('Supervised demo: mounting geometry and image timing are approximate; '
                          'depth screening does not prove tracking is correct.', flush=True)
                    print('Use a SECOND project terminal: ' + launcher_hint('pose', '--publish-pose'), flush=True)
                    print('Camera: SPACE, outline the part, Enter. After box fits: THIS terminal T teaches, G starts/resumes; '
                          'P/SPACE pauses, R waits for a restarted camera while keeping the offset, Q/Esc exits. '
                          'Close camera with Q separately.', flush=True)
                    pose_run = None
                    pose_reader = None
                    discovery_at = print_at = 0.
                    previous = None
                    start_keyboard()
                    period = 1. / args.tick_hz
                    while True:
                        tick = time.monotonic()
                        key = getwch().lower() if kbhit() else None
                        if key == 'r':
                            session.stop('MANUAL_TRACKING_RESET')
                            state.reset_tracking(time.monotonic())
                            existing = set(debug.glob('gen3-pose-*'))
                            pose_run = pose_reader = None
                            log(dict(kind='manual_tracking_reset', reference_preserved=state.offset is not None))
                            print('Offset preserved. Close the old camera with Q, restart terminal B and select the part again. '
                                  'Only G resumes; T explicitly replaces the offset.', flush=True)
                        if pose_run is None and tick - discovery_at >= .5:
                            pose_run = find_new_run(debug, existing)
                            discovery_at = tick
                            if pose_run:
                                snapshot = json.loads((pose_run / 'input/calibration_snapshot.json').read_text(encoding='utf-8'))
                                validate_calibration(snapshot, config['metadata'], args.ip)
                                status['pose_run'] = str(pose_run)
                                pose_reader = LatestSnapshot(pose_run / 'pose/latest_pose.json')
                                print(f'Pose input: {pose_run.name}', flush=True)
                        packet = pose_reader.read if pose_reader else None
                        if isinstance(packet, dict) and packet.get('status') == 'closed':
                            # Terminal B closes its snapshot on exit; waiting for
                            # live tracking would hang until the operator notices.
                            session.stop('POSE_SESSION_ENDED')
                            status['outcome'] = 'pose_session_ended'
                            print('Terminal B closed its pose session. Restart it, reselect the part, '
                                  'then press G to resume. Staying in PAUSED would wait forever.', flush=True)
                            break
                        keep_going = session.tick(packet, key)
                        if pose_reader:
                            status['pose_channel'] = dict(read_failures=pose_reader.read_failures,
                                                         last_error=pose_reader.last_error)
                        status['last_state'] = dict(active=state.active, reason=state.reason,
                                                    good_frames=state.good_frames,
                                                    auto_resume_boundary=session.auto_resume_boundary)
                        if not keep_going:
                            status['outcome'] = 'user_or_pose_exit'
                            break
                        view = (state.active, state.reason, state.offset is not None, state.good_frames >= 3,
                                session.auto_resume_boundary)
                        if tick - print_at >= 1 or view != previous:
                            label = ('FOLLOWING' if args.execute else 'DRY_RUN') if state.active else 'PAUSED'
                            hint = ('T ready' if state.good_frames >= 3 else 'waiting for 3 valid frames') if state.offset is None else (state.enable_blocker() or 'G ready')
                            telemetry = status.get('telemetry', {})
                            if telemetry.get('boundary_pending'):
                                label = 'BOUNDARY_BRAKING' if args.execute else 'DRY_RUN_BRAKING'
                                hint = (f"{telemetry['boundary_reason']} | "
                                        f"out-of-range frames {telemetry['boundary_frames']}/{state.BOUNDARY_FRAMES} | "
                                        f"valid recovery frames {state.good_frames}/{state.BOUNDARY_FRAMES}")
                            elif session.auto_resume_boundary:
                                label = 'WAITING_FOR_BOUNDARY_RECOVERY'
                                hint = f'auto-resume after three fresh valid frames ({state.good_frames}/3); P cancels'
                            boundary = (f'WORKSPACE_LIMITED lost {telemetry.get("workspace_loss_mm", 0):.1f} mm'
                                        if telemetry.get('workspace_limited') else
                                        ('inside workspace' if limits.radius_mm > 0 else 'translation radius OFF'))
                            age = (f'{telemetry["receipt_age_ms"]:.0f} ms'
                                   if 'receipt_age_ms' in telemetry else 'unavailable')
                            joints = status.get('joint_governor', {})
                            joint_hint = (f'joint scale {joints.get("scale", 1):.2f} '
                                          f'{joints.get("reason", "NORMAL")} | '
                                          f'J{joints.get("nearest_joint", "?")} margin '
                                          f'{joints.get("nearest_margin_deg", 0):.1f} deg')
                            if joints and joints['nearest_margin_deg'] < 5:
                                joint_hint += ' CLOSE TO LIMIT: pause and adjust arm posture'
                            hold = telemetry.get('target_hold', {})
                            hold_hint = f'hold XYZ {hold.get("position_held", False)} R {hold.get("rotation_held", False)}'
                            print(f'{label} | {state.reason} | input {state.input_status} | {hint} | '
                                  f'age {age} | '
                                  f'error {telemetry.get("position_error_mm", 0):.1f} mm / '
                                  f'{telemetry.get("orientation_error_deg", 0):.1f} deg | '
                                  f'raw error {telemetry.get("raw_position_error_mm", 0):.1f} mm | '
                                  f'rotation filter {telemetry.get("rotation_filter_error_deg", 0):.1f} deg | '
                                  f'{hold_hint} | {joint_hint} | '
                                  f'Z {telemetry.get("depth_source", "unavailable")} {telemetry.get("center_depth_m", 0)*100:.1f} cm | {boundary} | '
                                  f'commands {status["commands_returned"]}', flush=True)
                            previous, print_at = view, tick
                        time.sleep(max(0, period - (time.monotonic() - tick)))
                except BaseException as exc:
                    status['control_exit_reason'] = safe_error(exc)
                    raise
                finally:
                    # Runs while the authenticated transport is still open, and
                    # even if feedback, publication, logging or SendTwist failed.
                    session.stop('SESSION_EXIT')
    except KeyboardInterrupt:
        status['outcome'] = 'user_interrupt'
    except Exception as exc:
        status['error'] = safe_error(exc)
        print('Follow demo ended:', json.dumps(status['error']), flush=True)
    finally:
        save_json(out / 'report.json', status)
    print(f'Velocity command attempts: {status.get("command_attempts", 0)}', flush=True)
    print(f'Report: {out / "report.json"}', flush=True)
    return 1 if 'error' in status else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ip', type=robot_address, default='192.168.1.10')
    parser.add_argument('--execute', action='store_true', help='Allow initial Stop check and motion after local T/G keys')
    parser.add_argument('--check', action='store_true', help='Offline imports and installed SDK message check only')
    parser.add_argument('--simulate', action='store_true', help='Offline integrated RGB-D publication, following and pause/resume simulation; no robot connection')
    parser.add_argument('--follow-mode', choices=('position', 'pose'), default='position',
                        help='position (default): follow XYZ, hold taught TCP attitude; pose: filtered relative 6D follow')
    parser.add_argument('--speed-mm-s', type=float, default=None,
                        help='Linear speed cap, 1..150 mm/s; default 100 in both modes')
    parser.add_argument('--accel-mm-s2', type=float, default=None,
                        help='Linear acceleration, 10..600 mm/s^2; default 300')
    parser.add_argument('--position-gain', type=float, default=None,
                        help='Position P gain, 0.1..6 per second; default 3')
    parser.add_argument('--workspace-policy', choices=('limit', 'stop'), default='limit',
                        help='position mode: limit target inside workspace (default), or pause on out-of-range target')
    parser.add_argument('--angular-deg-s', type=float, default=None, help='Angular speed cap .2..20 deg/s; default 10 for pose, 2 for position')
    parser.add_argument('--rotation-gain', type=float, default=None, help='Angular P gain .1..6/s; default 2 for pose, .5 for position')
    parser.add_argument('--angular-accel-deg-s2', type=float, default=None, help='Angular acceleration 1..90 deg/s^2; default 30 for pose, 5 for position')
    parser.add_argument('--rotation-deadband-deg', type=float, default=None, help='Angular deadband 0..5 deg; default 1 for pose, 2 for position')
    parser.add_argument('--rotation-filter-ms', type=float, default=80., help='Pose rotation filter 0..500 ms; default 80 plus a three-frame medoid; 0 bypasses both')
    parser.add_argument('--target-hold-mm', type=float, default=3., help='Object position stationary hold release band 0..10 mm; default 3, 0 bypasses')
    parser.add_argument('--target-hold-deg', type=float, default=1.2, help='Object rotation stationary hold release band 0..5 deg; default 1.2, 0 bypasses')
    parser.add_argument('--radius-mm', type=float, default=0.,
                        help='Optional start-relative translation radius: 0 disables it (default in both modes); otherwise 10..300 mm')
    parser.add_argument('--rotation-deg', type=float, default=None, help='Optional cumulative orientation limit 0..180 deg; 0 disables (pose default); position default 12')
    parser.add_argument('--seconds', type=float, default=0.,
                        help='Optional pause timer per G enable, in seconds; default 0 runs until pause, exit or a stop condition')
    parser.add_argument('--image-age-ms', type=float, default=400.,
                        help='Maximum original image receipt age, 100..500 ms; default 400 for the measured low-speed demo')
    parser.add_argument('--tick-hz', type=float, default=20.,
                        help='Control loop target rate, 10..50 Hz; default 20 (the documented 50 ms period)')
    parser.add_argument('--log-interval-s', type=float, default=2.,
                        help='Minimum seconds between per-tick telemetry rows; 0 logs every tick')
    args = parser.parse_args()
    if not 10 <= args.tick_hz <= 50:
        parser.error('tick-hz must be within 10..50')
    if args.log_interval_s < 0:
        parser.error('log-interval-s must be nonnegative')
    if args.speed_mm_s is None:
        args.speed_mm_s = 100.
    try:
        limits = DemoLimits(args.speed_mm_s, args.angular_deg_s, args.radius_mm, args.rotation_deg,
                            args.seconds, args.image_age_ms, args.follow_mode, args.workspace_policy,
                            args.position_gain, args.accel_mm_s2,
                            args.rotation_gain, args.angular_accel_deg_s2,
                            args.rotation_deadband_deg, args.rotation_filter_ms,
                            args.target_hold_mm, args.target_hold_deg)
    except ValueError as exc:
        parser.error(str(exc))
    if args.simulate:
        if args.execute:
            parser.error('--simulate cannot be combined with --execute')
        from follow_offline import simulate
        return simulate(limits=limits)
    if args.check:
        from follow_core import PreviewDecision
        command = kortex_preview_message(PreviewDecision(np.zeros(3), np.array([0., 0., limits.velocity_limits().angular_speed_rad_s / 2]), False, 'check'), limits.velocity_limits())
        assert command.twist.angular_z > 0 and hasattr(DemoRobot, 'send_decision')
        print(f'{limits.follow_mode} demo imports, limits and Kortex message OK. No robot connection opened.')
        return 0
    require_interactive(parser, 'T/G/P/Q')
    return run(args, limits)


if __name__ == '__main__':
    raise SystemExit(main())
