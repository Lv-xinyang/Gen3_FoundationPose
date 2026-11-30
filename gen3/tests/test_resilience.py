"""Fault-injection tests for partial-occlusion anti-jump gating and camera/robot comm resilience."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'gen3'), str(ROOT / 'upstream')]

from config import ControlConfig, FollowConfig, ObservationConfig, RobotConfig, RobotTwistLimits, resolve_control_limits
from follow_controller import FollowController
from follower import FollowerSession
from object_detector import RGBDAppearanceDetector
from pose_filter import SE3OneEuroFilter
from read_state import DiagnosticError
from relocalizer import TrackingStateMachine
import rgbd_stream
from rgbd_stream import SourceFrameId, StreamUnavailableError, encode_frame, stream_frames
from tracking_monitor import TrackingMonitor
import test_follow_demo as demo_cases
import test_relocalization as reloc_cases


class OcclusionAndJumpGateTests(unittest.TestCase):
    def test_one_euro_rejects_transient_flip_and_adopts_sustained_move_without_velocity_spike(self):
        filt = SE3OneEuroFilter(
            min_cutoff_pos_hz=1.0, beta_pos=20.0,
            min_cutoff_rot_hz=0.5, beta_rot=8.0,
            max_pos_jump_m=0.12, max_rot_jump_deg=45.0, jump_confirm_frames=3,
        )
        base = np.eye(4, dtype=np.float64)
        base[:3, 3] = [0.40, 0.05, 0.30]
        t = 10.0
        for _ in range(5):
            t += 0.05
            res = filt.update(base, t)
            self.assertFalse(res.outlier_rejected)

        # Inject a 2-frame violent 180-deg symmetry flip + 25 cm teleport glitch
        glitch = base.copy()
        glitch[:3, 3] += [0.25, -0.10, 0.0]
        glitch[:3, :3] = Rotation.from_euler('z', 180.0, degrees=True).as_matrix()
        for _ in range(2):
            t += 0.05
            r_g = filt.update(glitch, t)
            self.assertTrue(r_g.outlier_rejected)
            np.testing.assert_allclose(r_g.pose[:3, 3], base[:3, 3], atol=1e-4)
            np.testing.assert_allclose(r_g.pose[:3, :3], base[:3, :3], atol=1e-4)
            self.assertLess(float(np.linalg.norm(r_g.linear_vel_m_s)), 1e-3)

        # Next frame returns to normal -> glitch was 100% absorbed
        t += 0.05
        r_ok = filt.update(base, t)
        self.assertFalse(r_ok.outlier_rejected)

        # Now inject a genuine sustained shift for 3 consistent frames -> adopted on frame 3 with 0 velocity spike
        shifted = base.copy()
        shifted[:3, 3] += [0.20, 0.0, 0.0]
        t += 0.05; self.assertTrue(filt.update(shifted, t).outlier_rejected)
        t += 0.05; self.assertTrue(filt.update(shifted, t).outlier_rejected)
        t += 0.05; r_adopt = filt.update(shifted, t)
        self.assertFalse(r_adopt.outlier_rejected)
        np.testing.assert_allclose(r_adopt.pose[:3, 3], shifted[:3, 3], atol=1e-6)
        np.testing.assert_allclose(r_adopt.linear_vel_m_s, np.zeros(3), atol=1e-9)

    def test_tracking_monitor_distinguishes_partial_occlusion_from_missing_object(self):
        monitor = TrackingMonitor(reloc_cases.TOP_TRIS, reloc_cases.BOUNDS)
        rgb, depth, mask, pose = reloc_cases.render_box_scene([0.0, 0.0, 0.58])

        # Occlude left ~45% of object with a hand closer to camera (z=0.30 m vs 0.56 m)
        ys, xs = np.where(mask)
        x_mid = int((xs.min() + xs.max()) * 0.45)
        depth_partial = depth.copy()
        depth_partial[:, :x_mid] = 0.30
        res_part = monitor.assess(pose, depth_partial, reloc_cases.K)
        self.assertTrue(res_part['passed'], res_part)
        self.assertTrue(res_part['partially_occluded'])
        self.assertEqual(res_part['reason'], 'PARTIALLY_OCCLUDED')
        self.assertGreater(res_part['occluded_fraction'], 0.25)

        # Occlude >85% of object in front -> OCCLUDED (distinct from DEPTH_MISMATCH behind)
        depth_full_occ = depth.copy()
        depth_full_occ[mask] = 0.28
        res_occ = monitor.assess(pose, depth_full_occ, reloc_cases.K)
        self.assertFalse(res_occ['passed'])
        self.assertEqual(res_occ['reason'], 'OCCLUDED')

    def test_relocalizer_rolls_back_pose_last_on_single_frame_symmetry_flip(self):
        monitor = TrackingMonitor(reloc_cases.TOP_TRIS, reloc_cases.BOUNDS)
        detector = RGBDAppearanceDetector(reloc_cases.DIAMETER)
        est = reloc_cases.FakeEstimator()
        mgr = TrackingStateMachine(est, monitor, detector, lost_consecutive_frames=3)

        rgb, depth, mask, pose0 = reloc_cases.render_box_scene([0.0, 0.0, 0.58])
        est.next_register_pose = pose0
        mgr.initialize(rgb, depth, reloc_cases.K, mask)
        clean_pose_last = est.pose_last.copy()

        # Simulate track_one flipping 90 deg on a glitch frame and corrupting pose_last
        flipped = pose0.copy()
        flipped[:3, :3] = Rotation.from_euler('z', 90.0, degrees=True).as_matrix()
        est.next_track_pose = flipped
        est.pose_last = flipped.copy()  # simulate corrupted internal state
        res_flip = mgr.step(rgb, depth, reloc_cases.K)

        self.assertEqual(res_flip.state, 'TRACKING')
        self.assertTrue(res_flip.degraded)
        self.assertEqual(res_flip.reason, 'POSE_JUMP_REJECTED')
        # Output held clean pose AND est.pose_last was rolled back!
        np.testing.assert_allclose(res_flip.pose, pose0, atol=1e-5)
        np.testing.assert_allclose(est.pose_last, clean_pose_last, atol=1e-5)


class TransientConnectionResilienceTests(unittest.TestCase):
    def test_camera_stream_rides_out_transient_http_503_and_timeout_without_crashing(self):
        rgb = np.zeros((32, 32, 3), dtype=np.uint8)
        depth = np.full((32, 32), 0.5, dtype=np.float32)
        k = np.eye(3, dtype=np.float32)
        p1 = encode_frame((SourceFrameId('1'), rgb, depth, k, None), {'source_session': 's1'})
        p2 = encode_frame((SourceFrameId('2'), rgb, depth, k, None), {'source_session': 's1'})
        # Also test session restart where frame ID resets cleanly to 1 under new session s2
        p3 = encode_frame((SourceFrameId('1'), rgb, depth, k, None), {'source_session': 's2'})
        plan = [('200', p1), ('503', b''), ('timeout', b''), ('503', b''), ('200', p2), ('200', p3)]
        idx = [0]
        now = [0.0]

        class FakeResponse:
            def __init__(self, status, body):
                self.status = status
                self._body = body

            def getheader(self, name, default=None):
                return str(len(self._body)) if name.lower() == 'content-length' else default

            def read(self, _n=None):
                return self._body

            def close(self):
                pass

        class FakeHTTPConnection:
            def __init__(self, host, port, timeout=None):
                self._next = None

            def request(self, method, path):
                i = min(idx[0], len(plan) - 1)
                idx[0] += 1
                self._next = plan[i]

            def getresponse(self):
                code, body = self._next
                if code == 'timeout':
                    raise TimeoutError('Simulated RTSP/HTTP hiccup')
                return FakeResponse(int(code), body)

            def close(self):
                pass

        def fake_sleep(dt):
            now[0] += dt

        with patch.object(rgbd_stream, 'HTTPConnection', FakeHTTPConnection):
            gen = stream_frames('http://127.0.0.1:8765', timeout=1.0, reconnect_timeout_s=5.0,
                                sleep=fake_sleep, clock=lambda: now[0])
            f1 = next(gen)
            f2 = next(gen)
            f3 = next(gen)
            gen.close()
            self.assertEqual(str(f1[0]), '1')
            self.assertEqual(str(f2[0]), '2')
            self.assertEqual(str(f3[0]), '1')  # cleanly accepted new session after camera restart
            self.assertEqual(idx[0], 6)

        # Persistent outage past reconnect_timeout_s raises StreamUnavailableError cleanly
        plan_fail = [('503', b'')]
        idx[0] = 0
        now[0] = 0.0
        plan[:] = plan_fail
        with patch.object(rgbd_stream, 'HTTPConnection', FakeHTTPConnection):
            gen_fail = stream_frames('http://127.0.0.1:8765', timeout=1.0, reconnect_timeout_s=0.5,
                                     sleep=fake_sleep, clock=lambda: now[0])
            with self.assertRaises(StreamUnavailableError):
                next(gen_fail)

    def test_robot_transient_comm_glitch_and_sustained_drop_recover_while_hardware_fault_halts(self):
        case = demo_cases.FollowDemoTests()
        case.setUp()
        cfg = FollowConfig(
            robot=RobotConfig(comm_glitch_grace_ticks=2, comm_recovery_timeout_s=1.0),
            control=ControlConfig(follow_mode='pose', filter_min_cutoff_pos_hz=None, filter_min_cutoff_rot_hz=None),
            observation=ObservationConfig(camera_latency_s=0.0),
        )
        case.state = FollowController(
            np.eye(4), 9_000_000_000, cfg, case.control_limits,
            bounds_m=demo_cases.BOUNDS, center_m=demo_cases.CENTER, tool_transform=case.tool,
        )
        case.session = FollowerSession(case.io, case.state, True, case.rows.append, case.status, clock=case.io.clock)
        case.teach_enable()

        real_feedback = case.io.feedback
        fail_count = [0]

        def flaky_feedback():
            if fail_count[0] > 0:
                fail_count[0] -= 1
                raise TimeoutError('Simulated transient Kortex UDP timeout')
            return real_feedback()

        case.io.feedback = flaky_feedback

        # 1. Micro-glitch (2 ticks <= grace=2): stays alive and active, no crash!
        fail_count[0] = 2
        self.assertTrue(case.tick())
        self.assertTrue(case.tick())
        self.assertTrue(case.state.active)
        self.assertEqual(case.session.comm_error_ticks, 2)
        # Tick 3 recovers cleanly
        self.assertTrue(case.tick())
        self.assertEqual(case.session.comm_error_ticks, 0)
        self.assertTrue(case.state.active)

        # 2. Sustained drop (4 ticks > grace=2, elapsed 0.2s < 1.0s): pauses safely, does NOT crash
        fail_count[0] = 4
        for _ in range(4):
            self.assertTrue(case.tick())
        self.assertFalse(case.state.active)
        self.assertEqual(case.state.reason, 'ROBOT_COMM_INTERRUPTED')
        # Recovers cleanly when link returns with fault_bank == 0
        self.assertTrue(case.tick())
        self.assertEqual(case.session.comm_error_ticks, 0)

        # 3. Persistent outage past comm_recovery_timeout_s (1.0 s) -> raises DiagnosticError cleanly
        fail_count[0] = 50
        with self.assertRaises(DiagnosticError):
            for _ in range(30):
                case.tick()

        # 4. Real hardware fault (fault_bank_a != 0) -> ALWAYS raises DiagnosticError immediately!
        fail_count[0] = 0
        case.session.comm_error_ticks = 0
        case.session.comm_error_since = None
        case.io.fault_bank_a = 1
        with self.assertRaises(DiagnosticError):
            case.tick()


if __name__ == '__main__':
    unittest.main()
