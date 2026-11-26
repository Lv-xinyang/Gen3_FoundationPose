"""Relative-pose following, handheld rotation noise and preserved stop paths."""
import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from follow_core import inverse, pose_error
from follow_state import FollowState, DemoLimits
from orientation_filter import OrientationFilter
from read_state import DiagnosticError
import test_follow_demo as demo_cases


class PoseFollowTests(unittest.TestCase):
    def case(self, mode='pose'):
        case = demo_cases.FollowDemoTests(); case.setUp()
        case.state = FollowState(np.eye(4), 9_000_000_000, DemoLimits(follow_mode=mode))
        case.state.connection_id = case.io.connection_id
        case.session.state = case.state
        return case

    def test_live_follow_uses_outer_pixel_footprint_on_each_edge(self):
        # Fixture camera: front CAD face at 0.6 m, focal length 650 px.
        metres_per_pixel = .6 / 650
        for axis, principal_px, last_px, half_extent_m in (
                (0, 320, 639, .09), (1, 240, 479, .07)):
            for outward, edge_px in ((-1, 0), (1, last_px)):
                with self.subTest(axis=axis, edge_px=edge_px):
                    case = self.case()
                    corner_px = edge_px - 2 * outward
                    case.part[axis, 3] += ((corner_px - principal_px) * metres_per_pixel
                                           - outward * half_extent_m)
                    case.teach_enable()
                    case.tick()
                    self.assertTrue(case.state.active)
                    initial_part = case.part.copy()
                    for outside_center_px in (.29, .49):
                        moved = initial_part.copy()
                        moved[axis, 3] += outward * (2 + outside_center_px) * metres_per_pixel
                        case.tick(part=moved)
                        self.assertTrue(case.state.active, case.state.reason)
                    commands_before = case.status['commands_returned']
                    # Move from 0.49 to 0.51 px beyond the outer pixel center.
                    moved[axis, 3] += outward * .02 * metres_per_pixel
                    case.tick(part=moved)
                    self.assertFalse(case.state.active)
                    self.assertEqual(case.state.reason, 'OBJECT_BOX_OUTSIDE_VIEW')
                    self.assertEqual(case.status['commands_returned'], commands_before)
                    self.assertTrue(case.status['stops'][-1]['observed_stationary'])

    def depth_tick(self, case, overhang_px=None, key=None, *, valid=True, support=.9,
                   center_z=.619, roll_deg=0., source_age=.02):
        # Frontal 140 mm-high box. The near face's lower edge projects to
        # 479.5 + overhang_px. At 18 px about 11.4% of its projected box is cut.
        case.io.sleep(.05)
        case.number += 1
        packet = demo_cases.packet(case.number, case.io.now - source_age)
        pose = np.array(packet['T_C_O'])
        pose[2, 3] = center_z - .019
        if overhang_px is not None:
            pose[1, 3] = (479.5 + overhang_px - 240) * pose[2, 3] / 650 - .14
        if roll_deg:
            rotation = Rotation.from_euler('z', roll_deg, degrees=True).as_matrix()
            center = case.state.center[:3, 3]
            pose[:3, 3] += center - rotation @ center
            pose[:3, :3] = rotation
        packet['T_C_O'] = pose.tolist()
        quality = dict(method='cad_box_depth_band_v1', samples=1000,
                       valid_fraction=.95, support_fraction=.9, tolerance_m=.02)
        packet['quality'] = quality
        if case.state.limits.follow_mode == 'pose':
            field, method = 'surface_position', 'cad_surface_depth_position_v1'
        else:
            field, method = 'position', 'interior_depth_position_v1'
        if valid is not None:
            packet[field] = dict(method=method, valid=valid, reason='TEST_DEPTH',
                                 T_C_O=pose.tolist(), quality=dict(quality, support_fraction=support))
        case.latest = packet
        case.session.tick(packet, key)

    def enable_inside_bottom_edge(self, case):
        for key in (None, None, None, 't', 'g'):
            self.depth_tick(case, -1., key)
        self.assertTrue(case.state.active, case.state.reason)

    def test_depth_supported_partial_box_follows_then_excess_crop_stops(self):
        for mode in ('pose', 'position'):
            with self.subTest(mode=mode):
                case = self.case(mode)
                self.enable_inside_bottom_edge(case)
                for overhang_px in (8., 18.):
                    self.depth_tick(case, overhang_px)
                    self.assertTrue(case.state.active, case.state.reason)
                self.assertAlmostEqual(case.state.observation['visible_box_fraction'], .886, delta=.002)
                for _ in range(2):
                    self.depth_tick(case, 26.)  # Less than 85% visible.
                    self.assertTrue(case.state.active)
                    self.assertTrue(case.state.observation['boundary_pending'])
                    self.assertEqual(case.state.good_frames, 0)
                previous = case.status['commands_returned']
                self.depth_tick(case, 26.)
                self.assertFalse(case.state.active)
                self.assertEqual(case.state.reason, 'OBJECT_BOX_OUTSIDE_VIEW')
                self.assertEqual(case.status['commands_returned'], previous)
                self.assertTrue(case.status['stops'][-1]['observed_stationary'])

    def stop_at_bottom_edge(self, case):
        self.enable_inside_bottom_edge(case)
        for overhang in (8., 18., 26., 26., 26.):
            self.depth_tick(case, overhang)
        self.assertFalse(case.state.active)
        self.assertTrue(case.status['stops'][-1]['observed_stationary'])
        self.assertTrue(case.session.auto_resume_boundary)

    def test_confirmed_boundary_stop_resumes_only_after_three_new_good_frames(self):
        for mode in ('position', 'pose'):
            with self.subTest(mode=mode):
                case = self.case(mode)
                self.stop_at_bottom_edge(case)
                reference = case.state.offset.copy()
                sent = case.status['commands_returned']
                stops = len(case.status['stops'])
                for _ in range(6):
                    self.depth_tick(case, 26.)
                    self.assertFalse(case.state.active)
                    self.assertTrue(case.session.auto_resume_boundary)
                self.assertEqual(len(case.status['stops']), stops)
                self.depth_tick(case, 18.)
                case.tick(fresh=False)
                self.depth_tick(case, 18.)
                self.assertFalse(case.state.active)
                self.assertEqual(case.state.good_frames, 2)
                self.depth_tick(case, 18.)
                self.assertTrue(case.state.active, case.state.reason)
                self.assertFalse(case.session.auto_resume_boundary)
                self.assertEqual(case.rows[-1]['state'], 'AUTO_RESUMED')
                self.assertEqual(case.status['commands_returned'], sent)
                self.depth_tick(case, 18.)
                self.assertEqual(case.status['commands_returned'], sent + 1)
                self.assertLessEqual(np.linalg.norm(case.io.decisions[-1].linear_m_s), .015001)
                np.testing.assert_array_equal(case.state.offset, reference)

    def test_boundary_stop_requires_manual_resume_after_operator_input_or_lost_tracking(self):
        for cause in ('p', 'q', 't', 'r', 'depth', 'stale', 'outside_center'):
            with self.subTest(cause=cause):
                case = self.case()
                self.stop_at_bottom_edge(case)
                sent = case.status['commands_returned']
                if cause == 'r':
                    case.session.stop('MANUAL_TRACKING_RESET')
                    case.state.reset_tracking(case.io.clock())
                elif cause in ('p', 'q'):
                    self.assertEqual(case.session.tick(None, cause), cause != 'q')
                elif cause == 't':
                    self.depth_tick(case, 18., 't')
                elif cause == 'depth':
                    self.depth_tick(case, 26., valid=False)
                elif cause == 'stale':
                    self.depth_tick(case, 26., source_age=.41)
                else:
                    self.depth_tick(case, 140.)
                self.assertFalse(case.session.auto_resume_boundary)
                for _ in range(5):
                    self.depth_tick(case, 18.)
                self.assertFalse(case.state.active)
                self.assertEqual(case.status['commands_returned'], sent)

    def test_unconfirmed_stop_does_not_arm_boundary_recovery(self):
        case = self.case()
        self.enable_inside_bottom_edge(case)
        for overhang in (8., 18., 26., 26.):
            self.depth_tick(case, overhang)
        case.io.fail_initial_stop = True  # The post-Stop feedback has a foreign control ID.
        with self.assertRaisesRegex(DiagnosticError, 'Stop not confirmed'):
            self.depth_tick(case, 26.)
        self.assertFalse(case.session.auto_resume_boundary)
        self.assertFalse(case.status['stops'][-1]['observed_stationary'])

    def test_raw_pose_cannot_substitute_for_depth_during_boundary_recovery(self):
        for mode in ('position', 'pose'):
            for bad_frames in (1, 3):
                with self.subTest(mode=mode, bad_frames=bad_frames):
                    case = self.case(mode)
                    for key in (None, None, None, 't', 'g'):
                        self.depth_tick(case, center_z=.899, key=key)
                    for _ in range(bad_frames):
                        self.depth_tick(case, center_z=.901)
                    self.assertEqual(case.state.active, bad_frames == 1)
                    self.assertEqual(case.session.auto_resume_boundary, bad_frames == 3)
                    sent = case.status['commands_returned']
                    # Full in-frame raw pose with nominal Z and high box support;
                    # only the mode-specific depth correction is missing.
                    self.depth_tick(case, center_z=.899, valid=None)
                    self.assertFalse(case.state.active)
                    self.assertFalse(case.session.auto_resume_boundary)
                    self.assertIn('INVALID_INTERIOR_DEPTH', case.state.reason)
                    for _ in range(4):
                        self.depth_tick(case, center_z=.899)
                    self.assertFalse(case.state.active)
                    self.assertEqual(case.status['commands_returned'], sent)

    def test_manual_teach_and_enable_still_accept_full_in_frame_legacy_pose(self):
        for mode in ('position', 'pose'):
            with self.subTest(mode=mode):
                case = self.case(mode)
                for key in (None, None, None, 't', 'g'):
                    self.depth_tick(case, center_z=.55, key=key, valid=None)
                self.assertTrue(case.state.active, case.state.reason)
                self.assertEqual(case.state.observation['depth_source'], 'POSE')

    def test_partial_box_immediately_stops_on_bad_current_depth(self):
        for valid, support, reason in ((False, .9, 'INVALID_INTERIOR_DEPTH'),
                                       (True, .49, 'INSUFFICIENT_CAD_BOX_DEPTH_SUPPORT')):
            with self.subTest(reason=reason):
                case = self.case()
                self.enable_inside_bottom_edge(case)
                self.depth_tick(case, 8.)
                self.assertTrue(case.state.active, case.state.reason)
                previous = case.status['commands_returned']
                self.depth_tick(case, 18., valid=valid, support=support)
                self.assertFalse(case.state.active)
                self.assertIn(reason, case.state.reason)
                self.assertEqual(case.status['commands_returned'], previous)
                self.assertTrue(case.status['stops'][-1]['observed_stationary'])

    def test_partial_box_blocks_teach_but_three_fresh_frames_allow_manual_resume(self):
        case = self.case()
        for _ in range(4):
            self.depth_tick(case, 18.)
        self.depth_tick(case, 18., 't')
        self.assertIsNone(case.state.offset)
        self.assertFalse(case.status['last_key_result']['accepted'])
        self.enable_inside_bottom_edge(case)
        offset = case.state.offset.copy()
        case.session.tick(None, 'p')
        # A manual Stop can leave a gap in the control loop's feedback history.
        case.state.feedback(case.io.feedback(), case.io.clock())
        self.depth_tick(case, 18., 'g')
        case.tick(fresh=False, key='g')
        self.depth_tick(case, 18., 'g')
        self.assertFalse(case.state.active)
        self.assertFalse(case.status['last_key_result']['accepted'])
        self.depth_tick(case, 18., 't')
        self.assertFalse(case.status['last_key_result']['accepted'])
        self.assertEqual(case.status['last_key_result']['reason'], 'OBJECT_BOX_OUTSIDE_VIEW')
        np.testing.assert_array_equal(case.state.offset, offset)
        self.depth_tick(case, 18., 'g')
        self.assertTrue(case.state.active, case.state.reason)

    def test_depth_outside_nominal_band_blocks_teach_and_brakes_active_follow(self):
        for start, outside in ((.301, .299), (.899, .901)):
            with self.subTest(outside=outside):
                case = self.case()
                for key in (None, None, None, 't'):
                    self.depth_tick(case, center_z=outside, key=key)
                self.assertIsNone(case.state.offset)
                for key in (None, None, None, 't', 'g'):
                    self.depth_tick(case, center_z=start, key=key)
                self.assertTrue(case.state.active, case.state.reason)
                for _ in range(2):
                    self.depth_tick(case, center_z=outside)
                    self.assertTrue(case.state.observation['boundary_pending'])
                self.depth_tick(case, center_z=outside)
                self.assertFalse(case.state.active)

    def test_repeated_boundary_packet_times_out_without_counting_as_a_new_frame(self):
        case = self.case()
        self.enable_inside_bottom_edge(case)
        for x in (10., 19., 26.):
            self.depth_tick(case, x)
        for _ in range(5):  # 250 ms after first boundary crossing.
            case.tick(fresh=False)
            self.assertTrue(case.state.active, case.state.reason)
            self.assertEqual(case.state.good_frames, 0)
        case.io.sleep(.001)  # Avoid float rounding at exactly 300 ms.
        case.tick(fresh=False)
        self.assertFalse(case.state.active)
        self.assertEqual(case.state.reason, 'OBJECT_BOX_OUTSIDE_VIEW')

    def test_transient_boundary_brakes_linear_and_angular_without_updating_target_filters(self):
        case = self.case()
        for key in (None, None, None, 't', 'g'):
            self.depth_tick(case, center_z=.87, key=key)
        for i in range(1, 15):
            self.depth_tick(case, center_z=.87 + .002*i, roll_deg=.8*i)
        self.assertTrue(case.state.active, case.state.reason)
        previous = case.io.decisions[-1]
        self.assertGreater(np.linalg.norm(previous.linear_m_s), .001)
        self.assertGreater(np.linalg.norm(previous.angular_rad_s), .001)
        hold_stamp = case.state.target_hold.stamp
        filter_stamp = case.state.orientation_filter.stamp
        self.depth_tick(case, center_z=.903, roll_deg=12.)
        self.assertTrue(case.state.observation['boundary_pending'])
        self.assertIsNone(case.state.observation['target'])
        self.assertEqual(case.state.target_hold.stamp, hold_stamp)
        self.assertEqual(case.state.orientation_filter.stamp, filter_stamp)
        braking = case.io.decisions[-1]
        self.assertLess(np.linalg.norm(braking.linear_m_s), np.linalg.norm(previous.linear_m_s))
        self.assertLess(np.linalg.norm(braking.angular_rad_s), np.linalg.norm(previous.angular_rad_s))
        self.assertLessEqual(np.linalg.norm(braking.linear_m_s - previous.linear_m_s), .015001)
        self.assertLessEqual(np.rad2deg(np.linalg.norm(braking.angular_rad_s - previous.angular_rad_s)), 1.5001)
        self.depth_tick(case, center_z=.895, roll_deg=12.)
        self.assertTrue(case.state.active, case.state.reason)
        self.assertTrue(case.state.observation['boundary_pending'])
        self.assertEqual(case.state.good_frames, 1)
        case.tick(fresh=False)
        self.assertEqual(case.state.good_frames, 1)
        self.depth_tick(case, center_z=.895, roll_deg=12.)
        self.assertTrue(case.state.observation['boundary_pending'])
        self.depth_tick(case, center_z=.895, roll_deg=12.)
        self.assertFalse(case.state.observation['boundary_pending'])
        self.assertGreater(case.state.target_hold.stamp, hold_stamp)
        self.assertGreater(case.state.orientation_filter.stamp, filter_stamp)
        for _ in range(2):
            self.depth_tick(case, center_z=.903, roll_deg=12.)
            self.assertTrue(case.state.active)

    def test_immediate_rejection_of_unreliable_observations_during_boundary_confirmation(self):
        for error in ('OBJECT_POSE_JUMP', 'OBJECT_BOX_OUTSIDE_VIEW', 'INVALID_INTERIOR_DEPTH',
                      'INSUFFICIENT_CAD_BOX_DEPTH_SUPPORT', 'IMAGE_AGE_OVER_400MS'):
            with self.subTest(error=error):
                case = self.case()
                self.enable_inside_bottom_edge(case)
                for overhang in (10., 20., 30.):
                    self.depth_tick(case, overhang)
                self.assertTrue(case.state.observation['boundary_pending'])
                previous = case.status['commands_returned']
                if error == 'OBJECT_POSE_JUMP':
                    self.depth_tick(case, 38., center_z=.68)
                elif error == 'OBJECT_BOX_OUTSIDE_VIEW':
                    self.depth_tick(case, 140.)  # Projected center crosses the bottom.
                elif error == 'INVALID_INTERIOR_DEPTH':
                    self.depth_tick(case, 38., valid=False)
                elif error == 'INSUFFICIENT_CAD_BOX_DEPTH_SUPPORT':
                    self.depth_tick(case, 38., support=.4)
                else:
                    self.depth_tick(case, 38., source_age=.41)
                self.assertFalse(case.state.active)
                self.assertFalse(case.session.auto_resume_boundary)
                self.assertIn(error, case.state.reason)
                self.assertEqual(case.status['commands_returned'], previous)

    def test_filter_rejects_one_frame_spike_and_handles_angle_wrap(self):
        filt = OrientationFilter(.08)
        values = [179, 179, 179, -176, 179, 179]
        for i, angle in enumerate(values):
            result = Rotation.from_matrix(filt.update(Rotation.from_euler('z', angle, degrees=True).as_matrix(), 1+i*.1))
            self.assertLess(np.rad2deg((result*Rotation.from_euler('z', -179, degrees=True)).magnitude()), .001)
        # A sustained real tilt is accepted and converges, rather than frozen.
        for i in range(20):
            result = Rotation.from_matrix(filt.update(Rotation.from_euler('z', -161, degrees=True).as_matrix(), 2+i*.1))
        self.assertLess(np.rad2deg((result*Rotation.from_euler('z', 161, degrees=True)).magnitude()), .01)

    def test_repeated_packet_does_not_advance_filter_or_make_observation_newer(self):
        case = self.case(); case.teach_enable()
        moved = case.part.copy(); moved[:3,:3] = Rotation.from_euler('y', 5, degrees=True).as_matrix()
        case.tick(part=moved)
        saved = case.state.observation['part'].copy(), case.state.observation['observation_at']
        case.tick(fresh=False)
        np.testing.assert_array_equal(case.state.observation['part'], saved[0])
        self.assertEqual(case.state.observation['observation_at'], saved[1])

    def test_full_relative_pose_with_tilt_and_translation_beyond_old_radius(self):
        case = self.case(); case.teach_enable()
        origin = case.io.pose(); offset = case.state.offset.copy()
        for fraction in np.r_[np.linspace(0, 1, 170), np.ones(100)]:
            moved = case.part.copy()
            moved[:3,3] += [.025*fraction, -.015*fraction, .02*fraction]
            moved[:3,:3] = Rotation.from_euler('xyz', [8*fraction, 25*fraction, -6*fraction], degrees=True).as_matrix()
            case.tick(part=moved)
            self.assertTrue(case.state.active, case.state.reason)
        dp, dr = pose_error(inverse(moved) @ case.io.pose(), offset)
        self.assertLess(np.linalg.norm(dp), .005)
        self.assertLess(np.rad2deg(np.linalg.norm(dr)), 1.1)
        self.assertGreater(np.linalg.norm(case.io.pose()[:3,3]-origin[:3,3]), .15)
        self.assertGreater(max(np.linalg.norm(d.angular_rad_s) for d in case.io.decisions), np.deg2rad(2))
        self.assertLessEqual(max(np.linalg.norm(d.angular_rad_s) for d in case.io.decisions), np.deg2rad(10.00001))
        self.assertLessEqual(max(np.linalg.norm(d.linear_m_s) for d in case.io.decisions), .100001)
        for a, b in zip(case.io.decisions, case.io.decisions[1:]):
            self.assertLessEqual(np.linalg.norm(b.angular_rad_s-a.angular_rad_s), np.deg2rad(1.50001))
        for _ in range(10): case.tick(fresh=False)
        self.assertFalse(case.state.active)
        self.assertTrue(case.status['stops'][-1]['observed_stationary'])

    def test_sustained_small_rotation_produces_angular_response(self):
        case = self.case(); case.teach_enable()
        moved = case.part.copy(); moved[:3,:3] = Rotation.from_euler('z', 1.8, degrees=True).as_matrix()
        for _ in range(80): case.tick(part=moved)
        self.assertTrue(case.state.active)
        self.assertGreater(Rotation.from_matrix(case.io.pose()[:3,:3]).magnitude(), np.deg2rad(.7))

    def test_no_fixed_30_degree_rejection_but_large_interframe_jump_stops(self):
        case = self.case(); case.teach_enable()
        for angle in np.r_[np.linspace(0, 35, 150), np.full(70, 35)]:
            moved = case.part.copy(); moved[:3,:3] = Rotation.from_euler('z', angle, degrees=True).as_matrix()
            case.tick(part=moved)
            self.assertTrue(case.state.active, case.state.reason)
        self.assertGreater(Rotation.from_matrix(case.io.pose()[:3,:3]).magnitude(), np.deg2rad(30))
        moved[:3,:3] = Rotation.from_euler('z', 100, degrees=True).as_matrix()
        case.tick(part=moved)
        self.assertFalse(case.state.active)
        self.assertEqual(case.state.last_stop_reason, 'OBJECT_POSE_JUMP')

    def test_one_frame_5_degree_spike_does_not_orbit_tool(self):
        case = self.case(); case.teach_enable()
        origin = case.io.pose()
        for angle in (0, 0, 5, 0, 0, 0):
            moved = case.part.copy(); moved[:3,:3] = Rotation.from_euler('y', angle, degrees=True).as_matrix()
            case.tick(part=moved)
            self.assertTrue(case.state.active)
        self.assertLess(np.linalg.norm(case.io.pose()[:3,3]-origin[:3,3]), .001)


if __name__ == '__main__': unittest.main()
