"""6D relative-pose follow tests using the simplified baseline."""
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

import test_follow_demo as demo_cases
from config import ControlConfig, FollowConfig, ObservationConfig, RobotTwistLimits, resolve_control_limits
from follow_core import inverse, pose_error
from follow_state import FollowState


class PoseFollowTests(unittest.TestCase):
    def make_case(self, cfg=None):
        case = demo_cases.FollowDemoTests()
        case.setUp()
        cfg = cfg or FollowConfig(control=ControlConfig(follow_mode='pose'))
        limits, _ = resolve_control_limits(cfg.control, RobotTwistLimits(0.5, 60.0))
        case.state = FollowState(np.eye(4), 9_000_000_000, cfg, limits,
                                 bounds_m=demo_cases.BOUNDS, center_m=demo_cases.CENTER)
        case.session.state = case.state
        return case

    def test_tracks_6d_translation_and_rotation_preserving_taught_offset(self):
        case = self.make_case()
        case.teach_enable()
        desired = case.part.copy()
        desired[:3, 3] += [0.04, -0.03, 0.02]
        desired[:3, :3] = Rotation.from_euler('xyz', [12, -10, 15], degrees=True).as_matrix()
        for _ in range(80):
            case.tick(part=desired)
        self.assertTrue(case.state.active)
        dp, dr = pose_error(inverse(desired) @ case.io.pose(), case.state.offset)
        self.assertLess(np.linalg.norm(dp), 0.001)
        self.assertLess(np.rad2deg(np.linalg.norm(dr)), 0.5)

    def test_close_range_and_partial_visibility_allowed_by_default(self):
        case = self.make_case()
        case.teach_enable()
        # 12 cm distance and shifted sideways so box is partially outside image
        close_side = case.io.pose().copy()
        close_side[:3, 3] += [0.09, 0.0, 0.12]
        case.tick(part=close_side)
        self.assertTrue(case.state.active)

    def test_optional_min_visible_box_fraction_blocks_when_explicitly_set(self):
        cfg = FollowConfig(
            control=ControlConfig(follow_mode='pose'),
            observation=ObservationConfig(min_visible_box_fraction=0.95),
        )
        case = self.make_case(cfg)
        case.teach_enable()
        far_side = case.part.copy()
        far_side[0, 3] += 0.35  # Box mostly outside view
        case.tick(part=far_side)
        self.assertFalse(case.state.active)
        self.assertEqual(case.state.last_stop_reason, 'OBJECT_OUTSIDE_VIEW')

    def test_falls_back_to_raw_pose_when_surface_depth_is_invalid(self):
        case = self.make_case()
        case.teach_enable()
        case.io.sleep(0.05)
        case.number += 1
        pkt = demo_cases.packet(case.number, case.io.now - 0.02)
        pkt['surface_position'] = dict(method='cad_surface_depth_position_v1', valid=False, reason='MISSING')
        case.session.tick(pkt)
        self.assertTrue(case.state.active)
        self.assertEqual(case.state.observation['depth_source'], 'POSE')


if __name__ == '__main__':
    unittest.main()
