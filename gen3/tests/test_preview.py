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
from rgbd_stream import decode_frame, encode_frame
from follow_preview import PreviewReader, find_new_run, read_packet, validate_calibration
from read_state import DiagnosticError

BOUNDS = [[0.0, 0.0, 0.0], [0.18, 0.14, 0.038]]
CENTER = [0.09, 0.07, 0.019]


def feedback(fault_a=0, warn_a=0):
    return dict(
        base=dict(active_state='ARMSTATE_SERVOING_READY', tool_pose_x=0, tool_pose_y=0,
                  tool_pose_z=0, tool_pose_theta_x=0, tool_pose_theta_y=0, tool_pose_theta_z=0,
                  fault_bank_a=fault_a, warning_bank_a=warn_a),
        actuators=[dict(velocity=0, fault_bank_a=0, warning_bank_a=0) for _ in range(7)],
    )


def packet(frame, stamp, x=-0.09, pose_session='pose-a', source_session='camera-a'):
    pose = np.eye(4)
    pose[:3, 3] = [x, -0.07, 0.6]
    stamp_ns = round(stamp * 1e9)
    return dict(
        schema='foundationpose-preview-v1', pose_session=pose_session, sequence=frame,
        status='pose', stage='track', frame=str(frame), T_C_O=pose.tolist(),
        K=[[650, 0, 320], [0, 650, 240], [0, 0, 1]], image_size=[640, 480],
        convention='object_to_camera; OpenCV axes; translation in metres',
        source=dict(frame=frame, clock='host_monotonic', source_session=source_session,
                    pairing='host_receive_times_only', older_host_receive_ns=stamp_ns,
                    color=dict(host_receive_monotonic_ns=stamp_ns),
                    depth=dict(host_receive_monotonic_ns=stamp_ns)),
    )


class PreviewTests(unittest.TestCase):
    def setUp(self):
        self.preview = PreviewState(np.eye(4), 1_000_000_000, bounds_m=BOUNDS, center_m=CENTER)

    def feed(self, stamp, raw=None):
        self.preview.feedback(round((stamp - 0.005) * 1e9), round((stamp + 0.005) * 1e9), raw or feedback())

    def teach(self):
        self.feed(1.0)
        self.feed(1.05)
        result = self.preview.evaluate(packet(1, 1.03), 1.056, teach=True)
        self.assertEqual(result['state'], 'REFERENCE_SET')
        self.assertAlmostEqual(result['reference_camera_to_center_m'], 0.619)
        self.assertAlmostEqual(result['reference_tcp_to_center_m'], 0.619)

    def test_shortest_rotation_interpolation_and_no_extrapolation(self):
        history = FeedbackHistory()
        for index, angle in enumerate((179, -179)):
            pose = np.eye(4)
            pose[:3, :3] = Rotation.from_euler('z', angle, degrees=True).as_matrix()
            pose[0, 3] = index * 0.02
            history.add(1_000_000_000 + index * 50_000_000,
                        1_010_000_000 + index * 50_000_000, pose)
        midpoint = history.at(1.03)
        self.assertAlmostEqual(midpoint[0, 3], 0.01)
        self.assertAlmostEqual(Rotation.from_matrix(midpoint[:3, :3]).magnitude(), math.pi)
        with self.assertRaises(ValueError):
            history.at(1.2)

    def test_target_tracks_motion_after_teach(self):
        self.teach()
        self.feed(1.10)
        result = self.preview.evaluate(packet(2, 1.08, x=-0.08), 1.106)
        self.assertEqual(result['state'], 'PREVIEW_ONLY')
        np.testing.assert_allclose(result['target_delta_B_mm'], [10, 0, 0], atol=1e-10)
        self.assertFalse(result['motion_enabled'])

    def test_warnings_pass_while_faults_pause_preview(self):
        self.teach()
        self.feed(1.10, feedback(warn_a=32))
        ok = self.preview.evaluate(packet(2, 1.08), 1.106)
        self.assertEqual(ok['state'], 'PREVIEW_ONLY')
        self.feed(1.15, feedback(fault_a=1))
        paused = self.preview.evaluate(packet(3, 1.13), 1.156)
        self.assertEqual(paused['state'], 'PREVIEW_PAUSED')
        self.assertIn('ROBOT_FAULT', paused['reason'])

    def test_rebaseline_resets_session_and_reference(self):
        self.teach()
        res = self.preview.rebaseline(1.10)
        self.assertEqual(res['state'], 'PREVIEW_PAUSED')
        self.assertIsNone(self.preview.offset)
        self.feed(1.15)
        self.assertEqual(self.preview.evaluate(packet(2, 1.13, source_session='cam-b'), 1.156)['state'], 'READY_TO_TEACH')

    def test_discovery_accepts_any_custom_mesh(self):
        with tempfile.TemporaryDirectory() as temp:
            debug = Path(temp)
            run_dir = debug / 'gen3-pose-123' / 'pose'
            run_dir.mkdir(parents=True)
            (run_dir / 'latest_pose.json').write_text('{}')
            (run_dir / 'run.json').write_text(json.dumps(dict(
                mesh='/tmp/custom_screw_housing.stl', mesh_scale=1.0, source='stream')))
            found = find_new_run(debug, set())
            self.assertEqual(found, debug / 'gen3-pose-123')

    def test_changed_camera_calibration_rejected(self):
        vision = dict(color=dict(settings={'resolution': '640x480'}, intrinsics={'fx': 650}),
                      depth=dict(settings={'resolution': '480x270'}, intrinsics={'fx': 334}),
                      extrinsics_raw={'x': -0.0275}, depth_units_option_raw={'value': 0.001})
        snapshot = dict(robot_ip='192.168.1.10', vision=copy.deepcopy(vision))
        validate_calibration(snapshot, {'vision': vision}, '192.168.1.10')
        vision['color']['intrinsics']['fx'] = 700
        with self.assertRaises(DiagnosticError):
            validate_calibration(snapshot, {'vision': vision}, '192.168.1.10')

    def test_publisher_transport_and_sdk_angle_order(self):
        raw = dict(x=0.1, y=0.2, z=0.3, theta_x=90, theta_y=0, theta_z=90)
        pose = sdk_pose(raw, prefix='')
        np.testing.assert_allclose(pose[:3, :3] @ [0, 1, 0], [0, 0, 1], atol=1e-12)

        value = packet(1, 1.02)
        rgb = np.zeros((480, 640, 3), np.uint8)
        depth = np.ones((480, 640), np.float32)
        frame = decode_frame(encode_frame(('1', rgb, depth, np.array(value['K']), None), value['source']))
        with tempfile.TemporaryDirectory() as temp, patch.object(socket, 'socket', side_effect=AssertionError('No network')):
            writer = PosePublisher(temp)
            writer.publish(frame, value['T_C_O'], 'track')
            saved = read_packet(Path(temp) / 'latest_pose.json')
            self.assertEqual(saved['source'], value['source'])
            writer.close()
            self.assertEqual(read_packet(Path(temp) / 'latest_pose.json')['status'], 'closed')


if __name__ == '__main__':
    unittest.main()
