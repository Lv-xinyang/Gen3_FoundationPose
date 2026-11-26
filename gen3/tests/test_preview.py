import copy
import json
import math
from pathlib import Path
import socket
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'gen3'))
sys.path.insert(0, str(ROOT / 'upstream'))
from preview_state import FeedbackHistory, PreviewState, sdk_pose
from pose_output import PosePublisher
from rgbd_stream import encode_frame, decode_frame
from follow_preview import PreviewReader, find_new_run, read_packet, validate_calibration
from read_state import DiagnosticError


def feedback():
    return dict(base=dict(active_state='ARMSTATE_SERVOING_READY', tool_pose_x=0, tool_pose_y=0,
                          tool_pose_z=0, tool_pose_theta_x=0, tool_pose_theta_y=0, tool_pose_theta_z=0,
                          fault_bank_a=0, warning_bank_a=0),
                actuators=[dict(velocity=0, fault_bank_a=0, warning_bank_a=0) for _ in range(7)])


def packet(frame, stamp, x=-.09, pose_session='pose-a', source_session='camera-a'):
    pose = np.eye(4)
    pose[:3, 3] = [x, -.07, .6]
    stamp_ns = round(stamp * 1e9)
    return dict(schema='foundationpose-preview-v1', pose_session=pose_session, sequence=frame,
                status='pose', stage='track', frame=str(frame), T_C_O=pose.tolist(),
                K=[[650, 0, 320], [0, 650, 240], [0, 0, 1]], image_size=[640, 480],
                convention='object_to_camera; OpenCV axes; translation in metres',
                source=dict(frame=frame, clock='host_monotonic', source_session=source_session,
                            pairing='host_receive_times_only', older_host_receive_ns=stamp_ns,
                            color=dict(host_receive_monotonic_ns=stamp_ns),
                            depth=dict(host_receive_monotonic_ns=stamp_ns)))


class PreviewTests(unittest.TestCase):
    def setUp(self):
        self.preview = PreviewState(np.eye(4), 1_000_000_000)

    def feed(self, stamp, raw=None):
        self.preview.feedback(round((stamp - .005) * 1e9), round((stamp + .005) * 1e9), raw or feedback())

    def teach(self):
        self.feed(1.)
        for frame in range(1, 4):
            now = 1 + frame * .05
            self.feed(now)
            result = self.preview.evaluate(packet(frame, now - .02), now + .006, teach=True)
        self.assertEqual(result['state'], 'REFERENCE_SET')
        self.assertAlmostEqual(result['reference_camera_to_center_m'], .619)
        self.assertAlmostEqual(result['reference_tcp_to_center_m'], .619)
        self.assertAlmostEqual(result['reference_camera_center_z_m'], .619)

    def test_shortest_rotation_interpolation_and_no_extrapolation(self):
        history = FeedbackHistory()
        for index, angle in enumerate((179, -179)):
            pose = np.eye(4)
            pose[:3, :3] = Rotation.from_euler('z', angle, degrees=True).as_matrix()
            pose[0, 3] = index * .02
            history.add(1_000_000_000 + index * 50_000_000,
                        1_010_000_000 + index * 50_000_000, pose)
        midpoint = history.at(1.03)
        self.assertAlmostEqual(midpoint[0, 3], .01)
        self.assertAlmostEqual(Rotation.from_matrix(midpoint[:3, :3]).magnitude(), math.pi)
        with self.assertRaises(ValueError):
            history.at(1.2)

    def test_target_tracks_motion_only_after_manual_reference(self):
        self.teach()
        self.feed(1.2)
        result = self.preview.evaluate(packet(4, 1.18, x=-.08), 1.206)
        self.assertEqual(result['state'], 'PREVIEW_ONLY')
        np.testing.assert_allclose(result['target_delta_B_mm'], [10, 0, 0], atol=1e-10)
        self.assertFalse(result['motion_enabled'])

    def test_stale_pose_clears_reference_without_automatic_resume(self):
        self.teach()
        self.feed(1.5)
        result = self.preview.evaluate(packet(3, 1.13), 1.506)
        self.assertEqual(result['state'], 'PREVIEW_PAUSED')
        for frame in range(4, 7):
            stamp = 1.5 + (frame - 3) * .05
            self.feed(stamp)
            result = self.preview.evaluate(packet(frame, stamp - .02), stamp + .006)
        self.assertEqual(result['state'], 'READY_TO_TEACH')
        self.assertIsNone(self.preview.offset)

    def test_camera_restart_and_arm_motion_require_restart(self):
        self.teach()
        self.feed(1.2)
        result = self.preview.evaluate(packet(4, 1.18, source_session='camera-b'), 1.206)
        self.assertIn('SOURCE_RESTARTED', result['reason'])
        raw = feedback()
        raw['base']['tool_pose_x'] = .004
        other = PreviewState(np.eye(4), 1_000_000_000)
        other.feedback(1_000_000_000, 1_010_000_000, feedback())
        other.feedback(1_050_000_000, 1_060_000_000, raw)
        self.assertIn('ARM_MOVED', other.evaluate(None, 1.07)['reason'])

    def test_manual_local_rebaseline_after_motion_requires_new_poses_and_teach(self):
        self.teach()
        moving = feedback()
        moving['base']['tool_pose_x'] = .01
        moving['actuators'][0]['velocity'] = 2
        self.feed(1.2, moving)
        self.assertIn('ARM_MOVED', self.preview.evaluate(packet(4, 1.18), 1.206)['reason'])
        self.assertIn('R_REJECTED', self.preview.rebaseline(1.206)['reason'])
        moving['actuators'][0]['velocity'] = 0
        for i in range(12):
            self.feed(1.25 + i * .05, moving)
        self.assertIn('REFERENCE_RESET', self.preview.rebaseline(1.806)['reason'])
        self.assertIsNone(self.preview.offset)
        self.assertEqual(self.preview.evaluate(packet(4, 1.78), 1.807)['reason'], 'WAITING_FOR_POST_RESET_IMAGE')
        for frame in range(5, 8):
            now = 1.85 + (frame - 5) * .05
            self.feed(now, moving)
            result = self.preview.evaluate(packet(frame, now - .02), now + .006)
        self.assertEqual(result['state'], 'READY_TO_TEACH')
        self.assertNotIn('T_B_G_target_nominal', result)
        self.feed(2., moving)
        self.assertEqual(self.preview.evaluate(packet(8, 1.98), 2.006, teach=True)['state'], 'REFERENCE_SET')

    def test_rebaseline_does_not_bypass_alerts_stale_feedback_or_source_restart(self):
        self.teach()
        self.assertIn('R_REJECTED', self.preview.rebaseline(2.)['reason'])
        raw = feedback()
        raw['base']['warning_bank_a'] = 1
        for i in range(12):
            self.feed(1.2 + i * .05, raw)
        self.assertIn('R_REJECTED', self.preview.rebaseline(1.756)['reason'])
        self.preview.arm_problem = 'SOURCE_RESTARTED_RESTART_PREVIEW'
        for i in range(12):
            self.feed(1.8 + i * .05)
        self.assertEqual(self.preview.rebaseline(2.356)['reason'], 'SOURCE_RESTARTED_RESTART_PREVIEW')

    def test_source_frame_future_and_geometry_rejections(self):
        self.teach()
        self.feed(1.2)
        cases = []
        mismatched = packet(4, 1.18)
        mismatched['source']['frame'] = 42
        cases.append(mismatched)
        cases.append(packet(4, 2.))
        behind = packet(4, 1.18)
        behind['T_C_O'][2][3] = -.3
        cases.append(behind)
        for value in cases:
            self.assertEqual(self.preview.evaluate(value, 1.206)['state'], 'PREVIEW_PAUSED')

    def test_registration_is_never_used_to_teach(self):
        value = packet(1, 1.02)
        value['stage'] = 'register'
        result = self.preview.evaluate(value, 1.03, teach=True)
        self.assertIn('INITIALIZING', result['reason'])
        self.assertIsNone(self.preview.offset)

    def test_publisher_transport_and_close_keep_source_identity(self):
        value = packet(1, 1.02)
        rgb = np.zeros((480, 640, 3), np.uint8)
        depth = np.ones((480, 640), np.float32)
        frame = decode_frame(encode_frame(('1', rgb, depth, np.array(value['K']), None), value['source']))
        with tempfile.TemporaryDirectory() as temp, patch.object(socket, 'socket', side_effect=AssertionError('No network')):
            writer = PosePublisher(temp)
            writer.publish(frame, value['T_C_O'], 'track')
            saved = read_packet(Path(temp) / 'latest_pose.json')
            self.assertEqual(saved['source'], value['source'])
            self.assertEqual(saved['image_size'], [640, 480])
            writer.close()
            closed = read_packet(Path(temp) / 'latest_pose.json')
            self.assertEqual(closed['pose_session'], saved['pose_session'])
            self.assertEqual(closed['status'], 'closed')
            self.assertGreater(closed['sequence'], saved['sequence'])

    def test_reader_only_invokes_refresh_feedback(self):
        from types import SimpleNamespace
        class FakeCyclic:
            def RefreshFeedback(self, *, options):
                return 'feedback'
        reader = object.__new__(PreviewReader)
        reader.cyclic = FakeCyclic()
        reader.options = SimpleNamespace(timeout_ms=1000)
        with patch('follow_preview.as_dict', return_value=feedback()):
            start, end, result = reader.feedback()
        self.assertLessEqual(start, end)
        self.assertEqual(len(result['actuators']), 7)

    def test_sdk_angle_order_is_fixed_axes_xyz(self):
        raw = dict(x=.1, y=.2, z=.3, theta_x=90, theta_y=0, theta_z=90)
        pose = sdk_pose(raw, prefix='')
        # Local +Y -> after X rotation +Z -> unchanged by Z rotation.
        np.testing.assert_allclose(pose[:3, :3] @ [0, 1, 0], [0, 0, 1], atol=1e-12)

    def test_discovery_ignores_existing_runs_and_rejects_ambiguity(self):
        with tempfile.TemporaryDirectory() as temp:
            debug = Path(temp)
            old = debug / 'gen3-pose-old'
            (old / 'pose').mkdir(parents=True)
            (old / 'pose/latest_pose.json').write_text('{}')
            self.assertIsNone(find_new_run(debug, {old}))
            for name in ('a', 'b'):
                folder = debug / f'gen3-pose-{name}' / 'pose'
                folder.mkdir(parents=True)
                (folder / 'latest_pose.json').write_text('{}')
            with self.assertRaises(DiagnosticError):
                find_new_run(debug, {old})

    def test_changed_camera_calibration_is_not_silently_reused(self):
        vision = dict(color=dict(settings={'resolution': '640x480'}, intrinsics={'fx': 650}),
                      depth=dict(settings={'resolution': '480x270'}, intrinsics={'fx': 334}),
                      extrinsics_raw={'x': -.0275}, depth_units_option_raw={'value': .001})
        snapshot = dict(robot_ip='192.168.1.10', vision=copy.deepcopy(vision))
        validate_calibration(snapshot, {'vision': vision}, '192.168.1.10')
        vision['color']['intrinsics']['fx'] = 700
        with self.assertRaises(DiagnosticError):
            validate_calibration(snapshot, {'vision': vision}, '192.168.1.10')


if __name__ == '__main__':
    unittest.main()
