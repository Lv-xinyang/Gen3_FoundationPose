"""Deterministic closed-loop simulations; no robot or camera connection."""
from copy import deepcopy
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'gen3'))
sys.path.insert(0, str(ROOT / 'upstream'))
from follow_core import inverse, pose_error, PreviewDecision
from follow_demo import DemoRobot, FollowSession, observe_demo_stationary, validate_demo_configuration
from follow_state import DemoLimits, FollowState, ObservationError
from pose_output import PosePublisher, depth_support
from read_state import DiagnosticError
from kortex_api.autogen.messages import Base_pb2
from test_motion import SimRobot, configuration
from test_preview import packet


class DemoSimulation(SimRobot):
    def __init__(self):
        super().__init__()
        self.connection_id = 16
        self.orientation = Rotation.identity()
        self.angular = np.zeros(3)
        self.own_state = False
        self.fail_initial_stop = False
        self.decisions = []
        self.feedback_history = []

    def sleep(self, seconds):
        super().sleep(seconds)
        self.orientation = Rotation.from_rotvec(self.angular * seconds) * self.orientation

    def pose(self):
        result = np.eye(4)
        result[:3, :3], result[:3, 3] = self.orientation.as_matrix(), self.xyz
        return result

    def feedback(self):
        result = super().feedback()
        base = result['feedback']['base']
        # The generic motion-test fixture used 180 for every joint. Limited
        # Gen3 joints cannot physically occupy that pose; use neutral angles.
        for joint in (2, 4, 6):
            result['feedback']['actuators'][joint-1]['position'] = 0.
        base['active_state'] = 'ARMSTATE_SERVOING_MANUALLY_CONTROLLED' if self.own_state else 'ARMSTATE_SERVOING_READY'
        base['active_state_connection_identifier'] = 16 if self.own_state else 15
        for axis, angle, velocity in zip('xyz', self.orientation.as_euler('xyz', degrees=True), np.rad2deg(self.angular)):
            base['tool_pose_theta_' + axis] = float(angle)
            base['tool_twist_angular_' + axis] = float(velocity)
        self.feedback_history.append((self.now - .0005, self.pose()))
        return result

    def stop(self):
        self.own_state = True
        super().stop()
        self.angular[:] = 0
        if self.fail_initial_stop:
            self.own_state = False

    def send_decision(self, decision):
        self.decisions.append(decision)
        self.velocity, self.angular = decision.linear_m_s.copy(), decision.angular_rad_s.copy()
        if self.fail_send:
            raise TimeoutError('Command applied, acknowledgement lost')


class FollowDemoTests(unittest.TestCase):
    def setUp(self):
        self.io = DemoSimulation()
        self.state = FollowState(np.eye(4), 9_000_000_000,
                                 DemoLimits(speed_mm_s=10, angular_deg_s=2, radius_mm=60,
                                            rotation_deg=12, follow_mode='pose', position_gain=.5,
                                            accel_mm_s2=20, rotation_gain=.5, angular_accel_deg_s2=5,
                                            rotation_deadband_deg=2, rotation_filter_ms=0))
        self.status, self.rows = {}, []
        self.session = FollowSession(self.io, self.state, True, self.rows.append, self.status,
                                     clock=self.io.clock, sleep=self.io.sleep)
        self.session.initialize_stop()
        self.number = 0
        self.part = self.io.pose().copy()
        self.part[:3, 3] += [0, 0, .619]
        self.latest = None

    def tick(self, key=None, part=None, fresh=True, source_age=.02):
        self.io.sleep(.05)
        if fresh:
            self.number += 1
            stamp = self.io.now - source_age
            if source_age > .05:
                camera = self.state.history.at(stamp)
            elif len(self.state.history.samples) >= 1:
                # Midpoint of current constant-twist interval. Tests of exact
                # interpolation below supply a dedicated known camera trajectory.
                camera = self.io.pose()
                camera[:3, 3] -= self.io.velocity * .02
                camera[:3, :3] = (Rotation.from_rotvec(-self.io.angular * .02) * self.io.orientation).as_matrix()
            else:
                camera = self.io.pose()
            pose = inverse(camera) @ (self.part if part is None else part) @ inverse(self.state.center)
            self.latest = packet(self.number, stamp)
            self.latest['T_C_O'] = pose.tolist()
            self.latest['quality'] = dict(method='cad_box_depth_band_v1', samples=1000,
                valid_fraction=.95, support_fraction=.9, tolerance_m=.02)
        return self.session.tick(deepcopy(self.latest), key)

    def teach_enable(self):
        for _ in range(4):
            self.tick()
        self.tick('t')
        self.assertIsNotNone(self.state.offset)
        self.tick('g')
        self.assertTrue(self.state.active)

    def test_complete_translation_rotation_follow_and_stop(self):
        self.teach_enable()
        origin = self.io.pose()
        desired = self.part.copy()
        desired[:3, 3] += [.015, .005, .002]
        desired[:3, :3] = Rotation.from_euler('xyz', [3, -2, 4], degrees=True).as_matrix()
        # Smooth real object motion, then hold; camera compensation continues as arm moves.
        for fraction in np.linspace(0, 1, 50):
            moved = self.part.copy()
            moved[:3, 3] += (desired[:3, 3] - self.part[:3, 3]) * fraction
            moved[:3, :3] = Rotation.from_rotvec(Rotation.from_matrix(desired[:3, :3]).as_rotvec() * fraction).as_matrix()
            self.tick(part=moved)
        for _ in range(200):
            self.tick(part=desired)
        target = desired @ self.state.offset
        dp, dr = pose_error(target, self.io.pose())
        self.assertLess(np.linalg.norm(dp), .004)
        self.assertLess(np.rad2deg(np.linalg.norm(dr)), 2.1)
        self.assertGreater(np.linalg.norm(self.io.pose()[:3, 3] - origin[:3, 3]), .01)
        self.assertTrue(any(np.linalg.norm(d.angular_rad_s) > 0 for d in self.io.decisions))
        self.assertEqual(self.status['command_attempts'], self.status['commands_returned'])
        self.assertLessEqual(max(np.linalg.norm(d.linear_m_s) for d in self.io.decisions), .01000001)
        self.assertLessEqual(max(np.linalg.norm(d.angular_rad_s) for d in self.io.decisions), np.deg2rad(2.00001))
        self.session.stop('DONE')
        self.assertTrue(self.status['stops'][-1]['observed_stationary'])

    def test_stale_input_stops_and_never_auto_resumes_or_changes_offset(self):
        self.teach_enable()
        saved = self.state.offset.copy()
        for _ in range(8):
            self.tick(fresh=False)
        self.assertFalse(self.state.active)
        self.assertEqual(self.io.stops, 2)
        commands = len(self.io.decisions)
        for _ in range(20):
            self.tick()
        self.assertEqual(len(self.io.decisions), commands)
        np.testing.assert_allclose(self.state.offset, saved)
        self.tick('g')
        self.tick()
        self.assertGreater(len(self.io.decisions), commands)

    def test_status_shows_current_stale_age_not_last_valid_age(self):
        self.teach_enable()
        saved_time = self.latest['source']['older_host_receive_ns'] / 1e9
        for _ in range(10):
            self.tick(fresh=False)
        self.assertFalse(self.state.active)
        self.assertGreater(self.status['telemetry']['receipt_age_ms'], 300)
        self.assertAlmostEqual(self.status['telemetry']['receipt_age_ms'],
                               (self.io.now - saved_time) * 1000)
        self.assertEqual(self.rows[-1]['receipt_age_ms'], self.status['telemetry']['receipt_age_ms'])
        self.session.tick(dict(status='closed'))
        self.assertNotIn('receipt_age_ms', self.status['telemetry'])

    def test_pause_resume_does_not_reteach(self):
        self.teach_enable()
        self.tick()
        saved = self.state.offset.copy()
        self.tick('p')
        for _ in range(20):
            self.tick()
        self.assertFalse(self.state.active)
        self.tick('g')
        self.assertTrue(self.state.active)
        np.testing.assert_allclose(saved, self.state.offset)

    def test_missing_depth_and_out_of_view_stop(self):
        for field in ('depth', 'view'):
            with self.subTest(field=field):
                self.setUp()
                self.teach_enable()
                self.tick()
                self.io.sleep(.05)
                bad = deepcopy(self.latest)
                bad['sequence'] += 1
                bad['frame'] = str(int(bad['frame']) + 1)
                bad['source']['frame'] = int(bad['frame'])
                stamp = round((self.io.now - .02) * 1e9)
                bad['source']['older_host_receive_ns'] = stamp
                for name in ('color', 'depth'):
                    bad['source'][name]['host_receive_monotonic_ns'] = stamp
                if field == 'depth':
                    bad['quality']['support_fraction'] = .1
                else:
                    bad['T_C_O'][0][3] = 3
                self.session.tick(bad)
                self.assertFalse(self.state.active)
                self.assertEqual(self.state.reason, 'INSUFFICIENT_CAD_BOX_DEPTH_SUPPORT' if field == 'depth' else 'OBJECT_BOX_OUTSIDE_VIEW')
                self.assertTrue(self.status['stops'][-1]['observed_stationary'])

    def test_pose_jump_stops(self):
        self.teach_enable()
        changed = self.part.copy()
        changed[0, 3] += .03
        self.tick(part=changed)
        self.assertFalse(self.state.active)
        self.assertEqual(self.state.reason, 'OBJECT_POSE_JUMP')

    def test_workspace_blocks_slow_large_target_and_does_not_expand_on_reteach(self):
        self.state.limits = DemoLimits(radius_mm=20, follow_mode='pose')
        self.teach_enable()
        anchor = self.state.origin.copy()
        for delta in np.linspace(0, .07, 60):
            moved = self.part.copy()
            moved[0, 3] += delta
            self.tick(part=moved)
        self.assertFalse(self.state.active)
        np.testing.assert_allclose(self.state.origin, anchor)
        self.assertIn('WORKSPACE', self.state.last_stop_reason)

    def test_angular_workspace_stop(self):
        self.state.limits = DemoLimits(speed_mm_s=10, rotation_deg=5, follow_mode='pose')
        self.teach_enable()
        for angle in np.linspace(0, 14, 40):
            moved = self.part.copy()
            moved[:3, :3] = Rotation.from_euler('z', angle, degrees=True).as_matrix()
            self.tick(part=moved)
        self.assertFalse(self.state.active)
        self.assertIn('WORKSPACE', self.state.last_stop_reason)

    def test_rpc_timeout_still_stops_using_finally(self):
        self.teach_enable()
        self.io.fail_send = True
        with self.assertRaises(TimeoutError):
            try:
                self.tick()
            finally:
                self.session.stop('EXIT')
        self.assertEqual(self.status['command_attempts'], 1)
        self.assertEqual(self.status['commands_returned'], 0)
        self.assertTrue(self.status['stops'][-1]['observed_stationary'])

    def test_logging_error_still_stops(self):
        self.teach_enable()
        self.tick()
        def fail(_):
            raise OSError('disk full')
        self.session.log = fail
        with self.assertRaises((OSError, DiagnosticError)):
            try:
                self.tick()
            finally:
                self.session.stop('EXIT')
        self.assertEqual(self.io.stops, 2)
        self.assertTrue(self.status['stops'][-1]['stop_rpc_returned'])

    def test_initial_stop_failure_no_commands_or_retry(self):
        self.io.fail_initial_stop = True
        with self.assertRaises(DiagnosticError):
            self.session.initialize_stop()
        self.session.stop('EXIT')
        self.assertEqual(len(self.io.decisions), 0)
        self.assertEqual(self.io.stops, 2)  # setUp's good stop, then this failed check

    def test_foreign_controller_and_faults_abort(self):
        self.teach_enable()
        self.tick()
        for change in ('source', 'fault', 'tcp_angular_speed', 'rtt'):
            with self.subTest(change=change):
                raw = self.io.feedback()
                if change == 'source':
                    raw['feedback']['base']['active_state_connection_identifier'] = 99
                elif change == 'fault':
                    raw['feedback']['actuators'][1]['warning_bank_a'] = 32
                elif change == 'tcp_angular_speed':
                    raw['feedback']['base']['tool_twist_angular_y'] = 5.1
                else:
                    raw['request_s'] -= .2
                with self.assertRaises(DiagnosticError):
                    self.state.feedback(raw, self.io.now)

    def test_loop_stall_stops(self):
        self.teach_enable()
        self.tick()
        self.io.sleep(.15)
        self.tick()
        self.assertFalse(self.state.active)
        self.assertTrue(self.status['stops'][-1]['observed_stationary'])

    def test_rejected_feedback_retains_tcp_overspeed_without_extra_command_or_delayed_stop(self):
        self.teach_enable()
        self.tick()
        before = self.status['command_attempts']
        read_feedback = self.io.feedback
        reads = 0
        def one_bad_sample():
            nonlocal reads
            sample = read_feedback()
            reads += 1
            if reads == 1:
                sample['feedback']['base']['tool_twist_linear_x'] = -.02625
            return sample
        self.io.feedback = one_bad_sample
        with self.assertRaisesRegex(DiagnosticError, r'TCP linear speed 26.250 mm/s'):
            try:
                self.tick()
            finally:
                self.session.stop('SESSION_EXIT')
        self.assertEqual(self.status['command_attempts'], before)
        rejected = self.status['rejected_feedback']
        self.assertEqual(rejected['feedback']['base']['tool_twist_linear_x'], -.02625)
        self.assertIn('limit 25', rejected['error']['reason'])
        self.assertTrue(self.status['stops'][-1]['observed_stationary'])
        self.assertFalse(self.status['last_state']['active'])

    def test_default_follow_continues_past_previous_60_second_timeout(self):
        self.teach_enable()
        # Advance the real state machine with fresh feedback and frames, not
        # just the enable timestamp. The old fixed timer stops this run.
        for _ in range(1250):
            self.tick()
        self.assertTrue(self.state.active)
        self.assertEqual(self.io.stops, 1)  # Only the initial Stop check.
        self.tick('p')
        self.assertFalse(self.state.active)
        self.assertTrue(self.status['stops'][-1]['observed_stationary'])

    def test_explicit_run_time_limit_still_pauses_and_requires_g(self):
        self.state = FollowState(np.eye(4), 9_000_000_000, DemoLimits(seconds=1))
        self.state.connection_id = self.io.connection_id
        self.session.state = self.state
        self.teach_enable()
        for _ in range(25):
            self.tick()
        self.assertFalse(self.state.active)
        self.assertIn('RUN_TIME_LIMIT', self.state.last_stop_reason)
        commands = len(self.io.decisions)
        for _ in range(20):
            self.tick()
        self.assertEqual(len(self.io.decisions), commands)
        self.tick('g')
        self.assertTrue(self.state.active)

    def test_resume_catches_up_50mm_with_caps_and_without_reteaching(self):
        self.teach_enable()
        saved = self.state.offset.copy()
        self.tick('p')
        desired = self.part.copy()
        for delta in np.linspace(0, .05, 60):
            desired[0, 3] = self.part[0, 3] + delta
            self.tick(part=desired)
        self.assertGreater(np.linalg.norm(self.state.observation['target'][:3, 3] - self.io.xyz), .04)
        first = len(self.io.decisions)
        self.tick('g', part=desired)
        self.assertTrue(self.state.active)
        for _ in range(250):
            self.tick(part=desired)
        self.assertTrue(self.state.active)
        np.testing.assert_allclose(self.state.offset, saved)
        commands = self.io.decisions[first:]
        self.assertGreater(len(commands), 0)
        self.assertLessEqual(np.linalg.norm(commands[0].linear_m_s), .00100001)
        self.assertLessEqual(max(np.linalg.norm(d.linear_m_s) for d in commands), .01000001)
        dp, _ = pose_error(self.state.observation['target'], self.io.pose())
        self.assertLess(np.linalg.norm(dp), .004)
        self.tick('p')
        self.assertTrue(self.status['stops'][-1]['observed_stationary'])

    def test_resume_rotates_10deg_with_caps_and_without_reteaching(self):
        self.teach_enable()
        saved = self.state.offset.copy()
        self.tick('p')
        # Rotation about the camera's viewing axis avoids a large orbital TCP
        # displacement; both target orientation and position stay in workspace.
        desired = self.part.copy()
        for angle in np.linspace(0, 10, 60):
            desired[:3, :3] = Rotation.from_euler('z', angle, degrees=True).as_matrix()
            self.tick(part=desired)
        self.tick('g', part=desired)
        self.assertTrue(self.state.active)
        first = len(self.io.decisions)
        for _ in range(240):
            self.tick(part=desired)
        self.assertTrue(self.state.active)
        np.testing.assert_allclose(self.state.offset, saved)
        commands = self.io.decisions[first:]
        self.assertLessEqual(np.linalg.norm(commands[0].angular_rad_s), np.deg2rad(.250001))
        self.assertLessEqual(max(np.linalg.norm(d.angular_rad_s) for d in commands), np.deg2rad(2.00001))
        _, dr = pose_error(self.state.observation['target'], self.io.pose())
        self.assertLess(np.rad2deg(np.linalg.norm(dr)), 2.1)

    def test_joint_reconfiguration_does_not_override_tcp_workspace(self):
        self.teach_enable()
        original = self.io.feedback
        def reconfigured_feedback():
            sample = original()
            sample['feedback']['actuators'][0]['position'] += 20.
            return sample
        self.io.feedback = reconfigured_feedback
        self.tick()
        self.assertTrue(self.state.active)
        self.assertEqual(len(self.io.decisions), 1)

    def test_resume_still_rejects_target_outside_original_workspace(self):
        for channel in ('translation', 'rotation'):
            with self.subTest(channel=channel):
                self.setUp()
                self.teach_enable()
                self.tick('p')
                saved = self.state.offset.copy()
                desired = self.part.copy()
                for fraction in np.linspace(0, 1, 80):
                    if channel == 'translation':
                        desired[0, 3] = self.part[0, 3] + fraction * .07
                    else:
                        desired[:3, :3] = Rotation.from_euler('z', fraction * 14, degrees=True).as_matrix()
                    self.tick(part=desired)
                commands = len(self.io.decisions)
                self.tick('g', part=desired)
                self.assertFalse(self.state.active)
                self.assertEqual(self.state.reason, 'TARGET_TCP_OUTSIDE_START_WORKSPACE')
                self.assertEqual(len(self.io.decisions), commands)
                np.testing.assert_allclose(self.state.offset, saved)

    def test_dry_run_never_sends_stop_or_velocity(self):
        self.io = DemoSimulation()
        self.state = FollowState(np.eye(4), 9_000_000_000)
        self.session = FollowSession(self.io, self.state, False, self.rows.append, self.status,
                                     clock=self.io.clock, sleep=self.io.sleep)
        self.session.initialize_stop()
        self.teach_enable()
        for _ in range(10):
            self.tick()
        self.session.stop('EXIT')
        self.assertEqual(self.io.stops, 0)
        self.assertEqual(len(self.io.decisions), 0)

    def test_session_change_requires_restart(self):
        self.teach_enable()
        bad = deepcopy(self.latest)
        bad['pose_session'] = 'different'
        with self.assertRaises(DiagnosticError):
            self.state.inspect(bad, self.io.now)

    def test_source_age_skew_and_sequence_are_not_overridden_by_new_publication(self):
        self.teach_enable()
        for fault in ('age', 'skew', 'future', 'sequence'):
            with self.subTest(fault=fault):
                bad = deepcopy(self.latest)
                bad['published_monotonic_ns'] = round(self.io.now * 1e9)
                if fault == 'age':
                    for name in ('color', 'depth'):
                        bad['source'][name]['host_receive_monotonic_ns'] -= 500_000_000
                    bad['source']['older_host_receive_ns'] -= 500_000_000
                elif fault == 'skew':
                    bad['source']['depth']['host_receive_monotonic_ns'] -= 60_000_000
                    bad['source']['older_host_receive_ns'] -= 60_000_000
                elif fault == 'future':
                    for name in ('color', 'depth'):
                        bad['source'][name]['host_receive_monotonic_ns'] += 100_000_000
                    bad['source']['older_host_receive_ns'] += 100_000_000
                else:
                    bad['sequence'] -= 1
                with self.assertRaises(ObservationError):
                    self.state.inspect(bad, self.io.now)

    def test_repeated_frame_cannot_satisfy_three_frame_enable(self):
        for _ in range(5):
            self.tick()
        self.state.good_frames = 0
        for _ in range(3):
            self.tick(fresh=False)
        self.assertEqual(self.state.good_frames, 0)
        with self.assertRaises(ObservationError):
            self.state.teach()

    def test_delay_while_logging_cannot_send_old_command(self):
        self.teach_enable()
        def slow_log(row):
            self.io.sleep(.11)
        self.session.log = slow_log
        # The slow logger also prevents stop confirmation, but Stop is still
        # attempted, and the first stale velocity is never sent.
        with self.assertRaises(DiagnosticError):
            self.tick()
        self.assertEqual(self.status['command_attempts'], 0)
        self.assertEqual(self.io.stops, 2)

    def test_latest_pose_is_read_after_feedback_rpc(self):
        self.teach_enable()
        old = deepcopy(self.latest)
        # Tick builds a valid new image while the previous snapshot is now old.
        for _ in range(8):
            self.tick()
        reads = []
        feedback = self.io.feedback
        def blocking_feedback():
            result = feedback()
            reads.append('feedback')
            return result
        def latest_packet():
            self.assertEqual(reads, ['feedback'])
            reads.append('pose')
            return deepcopy(self.latest)
        self.io.feedback = blocking_feedback
        self.io.sleep(.03)
        self.assertGreater(self.io.now - old['source']['older_host_receive_ns'] / 1e9, .4)
        self.session.tick(latest_packet)
        self.assertEqual(reads, ['feedback', 'pose'])
        self.assertTrue(self.state.active)

    def test_pause_does_not_wait_for_pose_reader(self):
        self.teach_enable()
        def blocked_reader():
            raise AssertionError('Pause must not read the image channel')
        self.session.tick(blocked_reader, 'p')
        self.assertFalse(self.state.active)
        self.assertTrue(self.status['stops'][-1]['observed_stationary'])

    def warm_up_delayed_input(self):
        # Build robot history before receiving the first delayed vision result.
        for _ in range(20):
            self.io.sleep(.05)
            self.session.tick(None)
        for _ in range(4):
            self.tick(source_age=.35)
        self.tick('t', source_age=.35)
        self.tick('g', source_age=.35)
        self.assertTrue(self.state.active)

    def test_350ms_input_follows_but_stale_input_still_latches_stop(self):
        self.warm_up_delayed_input()
        for _ in range(30):
            self.tick(source_age=.35)
        self.assertTrue(self.state.active)
        self.assertEqual(self.status['command_attempts'], 30)
        # Freeze the producer; a new publication timestamp must not extend age.
        for _ in range(3):
            self.tick(fresh=False)
        self.assertFalse(self.state.active)
        self.assertEqual(self.state.last_stop_reason, 'IMAGE_AGE_OVER_400MS')
        sent = self.status['command_attempts']
        # Stop confirmation occupies a separate feedback window. Rebuild a
        # continuous history before constructing delayed synthetic observations.
        for _ in range(8):
            self.io.sleep(.05)
            self.session.tick(None)
        for _ in range(10):
            self.tick(source_age=.35)
        self.assertEqual(self.status['command_attempts'], sent)
        self.assertFalse(self.state.active)

    def test_send_deadline_uses_same_400ms_budget(self):
        self.warm_up_delayed_input()
        normal_log = self.session.log
        def slow_log(row):
            normal_log(row)
            if row.get('state') == 'FOLLOWING':
                self.io.sleep(.035)
        self.session.log = slow_log
        self.tick(source_age=.38)
        self.assertFalse(self.state.active)
        self.assertEqual(self.state.last_stop_reason, 'DEADLINE_BEFORE_SEND')
        self.assertEqual(self.status['command_attempts'], 0)

    def test_g_rejection_is_reported_and_not_queued(self):
        for _ in range(5):
            self.tick()
        self.tick('g')
        self.assertEqual(self.status['last_key_result']['reason'], 'G_REQUIRES_T_FIRST')
        self.assertFalse(self.status['last_key_result']['accepted'])
        self.tick('t')
        self.assertTrue(self.status['last_key_result']['accepted'])
        self.tick()
        self.assertFalse(self.state.active)
        self.tick('g')
        self.assertTrue(self.status['last_key_result']['accepted'])
        self.assertTrue(self.state.active)
        self.assertEqual([r['accepted'] for r in self.rows if r.get('kind') == 'key_result'], [False, True, True])

    def test_g_on_invalid_input_is_reported_and_requires_another_press(self):
        self.teach_enable()
        self.tick('p')
        self.session.tick(None, 'g')
        self.assertFalse(self.status['last_key_result']['accepted'])
        self.assertEqual(self.status['last_key_result']['reason'], 'WAITING_FOR_LIVE_TRACKING')
        for _ in range(10):
            self.tick()
        self.assertFalse(self.state.active)
        self.assertIsNone(self.state.enable_blocker())
        self.assertEqual(self.state.reason, 'READY_TO_RESUME_PRESS_G')
        self.tick('g')
        self.assertTrue(self.state.active)

    def test_image_time_compensation_for_translating_camera(self):
        state = FollowState(np.eye(4), 0)
        state.current = np.eye(4)
        for stamp in (10., 10.05, 10.10, 10.15, 10.20):
            transform = np.eye(4)
            transform[0, 3] = .1 * (stamp - 10)
            state.history.add(round((stamp - .001) * 1e9), round((stamp + .001) * 1e9), transform)
        p = packet(1, 10.08, x=-.098)
        p['quality'] = self.latest['quality'] if self.latest else dict(method='cad_box_depth_band_v1', samples=1000,
                valid_fraction=.95, support_fraction=.9, tolerance_m=.02)
        result = state.inspect(p, 10.21)
        self.assertAlmostEqual(result['part'][0, 3], 0, places=10)
        # Using current TCP instead would introduce 12 mm artificial object motion.


class AdapterTests(unittest.TestCase):
    def test_optional_timer_does_not_relax_speed_or_workspace_limits(self):
        self.assertEqual(DemoLimits().seconds, 0)
        self.assertEqual(DemoLimits().radius_mm, 0)
        self.assertEqual(DemoLimits(seconds=600).seconds, 600)
        for kwargs in (dict(seconds=-1), dict(seconds=float('nan')), dict(seconds=float('inf')),
                       dict(speed_mm_s=151), dict(angular_deg_s=21), dict(follow_mode='unknown'),
                       dict(radius_mm=301), dict(radius_mm=-1), dict(radius_mm=5),
                       dict(radius_mm=float('nan')), dict(radius_mm=float('inf')),
                       dict(rotation_deg=181), dict(rotation_deg=-1), dict(image_age_ms=501),
                       dict(rotation_gain=0), dict(rotation_filter_ms=-1), dict(rotation_filter_ms=float('nan')),
                       dict(rotation_deadband_deg=6), dict(angular_accel_deg_s2=91),
                       dict(position_gain=7), dict(accel_mm_s2=601), dict(position_gain=float('nan')),
                       dict(image_age_ms=99), dict(image_age_ms=float('nan'))):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                DemoLimits(**kwargs)
        self.assertAlmostEqual(DemoLimits().velocity_limits().observation_timeout_s, .4)
        self.assertAlmostEqual(DemoLimits(image_age_ms=300).velocity_limits().observation_timeout_s, .3)

    def test_real_sdk_6d_units_and_caps(self):
        adapter = DemoRobot.__new__(DemoRobot)
        adapter.base, adapter.motion_options = Mock(), object()
        adapter.limits = DemoLimits().velocity_limits()
        d = PreviewDecision(np.array([.001, .002, .003]), np.deg2rad([.2, -.3, .4]), False, 'test')
        adapter.send_decision(d)
        message = adapter.base.SendTwistCommand.call_args.args[0]
        self.assertAlmostEqual(message.twist.angular_y, -.3, places=6)
        self.assertAlmostEqual(message.twist.linear_z, .003, places=6)
        self.assertEqual(message.reference_frame, Base_pb2.CARTESIAN_REFERENCE_FRAME_BASE)
        with self.assertRaises(ValueError):
            adapter.send_decision(PreviewDecision(np.ones(3), np.zeros(3), False, 'bad'))
        self.assertEqual(adapter.base.SendTwistCommand.call_count, 1)

    def test_startup_manual_label_is_not_a_motion_test_but_speed_still_is(self):
        io = DemoSimulation()
        io.own_state = True
        observe_demo_stationary(io, lambda row: None, clock=io.clock, sleep=io.sleep)
        io.velocity[0] = .001
        with self.assertRaises(DiagnosticError):
            observe_demo_stationary(io, lambda row: None, clock=io.clock, sleep=io.sleep)

    def test_demo_config_accepts_real_position_mode_without_jog_mass_equality(self):
        cfg = configuration()
        cfg['hard_limits']['twist_angular'] = 100
        cfg['soft_limits']['kinematic_limits_list'][0]['twist_angular'] = 60
        cfg['hard_limits']['joint_speed_limits'] = [70]*7
        cfg['soft_limits']['kinematic_limits_list'][0]['joint_speed_limits'] = [70]*7
        cfg['control_mode']['control_mode'] = 'ANGULAR_TRAJECTORY'
        validate_demo_configuration(cfg, DemoLimits())
        cfg['hard_limits']['twist_angular'] = 1
        with self.assertRaises(DiagnosticError):
            validate_demo_configuration(cfg, DemoLimits())

    def test_depth_support_rejects_wrong_plane_and_missing_depth(self):
        bounds = [[0, 0, 0], [.18, .14, .038]]
        p = packet(1, 10.)
        for value, expected in ((.62, 1), (.9, 0), (0., 0), (float('nan'), 0)):
            quality = depth_support(np.full((480, 640), value), p['K'], p['T_C_O'], bounds, np.eye(4))
            self.assertGreater(quality['samples'], 40)
            self.assertEqual(quality['support_fraction'], expected)
        with tempfile.TemporaryDirectory() as folder:
            publisher = PosePublisher(folder, bounds)
            frame = ('1', np.zeros((480, 640, 3)), np.full((480, 640), .62), p['K'], None)
            publisher.publish(frame, p['T_C_O'], 'track')
            self.assertIn('cad_box_depth_band_v1', publisher.path.read_text())


if __name__ == '__main__':
    unittest.main()
