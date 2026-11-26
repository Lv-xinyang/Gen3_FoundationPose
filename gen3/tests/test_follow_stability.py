"""Stationary jitter, gradual real motion and reactive joint braking, offline."""
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

import test_follow_demo as demo_cases
from follow_core import VelocityPreview
from follow_state import DemoLimits, FollowState, ObservationError
from joint_governor import JointGovernor
from target_hold import TargetHold


class FollowStabilityTests(unittest.TestCase):
    def case(self):
        case = demo_cases.FollowDemoTests(); case.setUp()
        case.state = FollowState(np.eye(4), 9_000_000_000, DemoLimits(follow_mode='pose'))
        case.state.connection_id = case.io.connection_id
        case.session.state = case.state
        return case

    def test_handheld_subdegree_jitter_does_not_orbit_tool_after_g(self):
        case = self.case(); case.teach_enable()
        origin = case.io.pose()
        for i in range(160):
            moved = case.part.copy()
            moved[:3, 3] += np.array([1., .3, -.5]) * .001 * np.sin(i*.17)
            moved[:3, :3] = Rotation.from_euler('y', .9*np.sin(i*.13), degrees=True).as_matrix()
            case.tick(part=moved)
            self.assertTrue(case.state.active)
        np.testing.assert_allclose(case.io.pose(), origin, atol=1e-10)
        self.assertTrue(case.state.observation['target_hold']['rotation_held'])

    def test_slow_accumulated_motion_releases_hold_and_settles(self):
        case = self.case(); case.teach_enable()
        origin = case.io.pose()
        # Each step is far below 3 mm; compare against anchor, not previous frame.
        for shift in np.r_[np.linspace(0, .012, 100), np.full(150, .012)]:
            moved = case.part.copy(); moved[:3, 3] += [shift, 0, 0]
            case.tick(part=moved)
            self.assertTrue(case.state.active, case.state.reason)
        self.assertGreater(case.io.pose()[0, 3]-origin[0, 3], .008)
        self.assertLess(case.io.pose()[0, 3]-origin[0, 3], .0121)
        self.assertTrue(case.state.observation['target_hold']['position_held'])
        # Returning to rest keeps the accepted target; no creep on small jitter.
        for i in range(80):
            moved = case.part.copy(); moved[0, 3] += .012+.0002*np.sin(i)
            case.tick(part=moved)
            self.assertTrue(case.state.active, case.state.reason)

    def test_hold_releases_only_on_fresh_samples_and_bypass_is_explicit(self):
        hold = TargetHold()
        pose = np.eye(4); hold.update(pose, 1.)
        pose[0, 3] = .004
        self.assertEqual(hold.update(pose, 1.1)[0, 3], 0.)
        with self.assertRaises(ValueError): hold.update(pose, 1.1)
        self.assertEqual(hold.update(pose, 1.2)[0, 3], .004)
        hold = TargetHold(0, 0)
        np.testing.assert_array_equal(hold.update(pose, 1.), pose)

    def test_continuous_deadband_has_no_nine_mm_per_second_jump(self):
        limits = DemoLimits(follow_mode='pose').velocity_limits()
        speeds = []
        for error_mm in (2.99, 3., 3.01, 3.247285):
            controller = VelocityPreview(limits); controller.reset(1.)
            target = np.eye(4); target[0, 3] = error_mm/1000
            value = controller.step(target, np.eye(4), observation_at=1.05,
                                    feedback_at=1.05, now=1.05, observation_valid=True)
            speeds.append(value.linear_m_s[0]*1000)
        np.testing.assert_allclose(speeds, [0, 0, .03, .741855], atol=1e-9)

    def test_scaled_commands_and_recovery_use_emitted_velocity(self):
        controller = VelocityPreview(DemoLimits(follow_mode='pose').velocity_limits())
        controller.reset(1.)
        target = np.eye(4); target[:3, 3] = [.1, .2, -.1]
        last = np.zeros(3)
        for i, scale in enumerate([1.]*15+[.25]*15+list(np.linspace(.25, 1., 25))):
            now = 1+(i+1)*.05
            decision = controller.step(target, np.eye(4), observation_at=now,
                feedback_at=now, now=now, observation_valid=True, speed_scale=scale)
            self.assertFalse(decision.stop_requested)
            self.assertLessEqual(np.linalg.norm(decision.linear_m_s), .100001*scale)
            np.testing.assert_allclose(decision.linear_m_s/np.linalg.norm(decision.linear_m_s),
                                       target[:3, 3]/np.linalg.norm(target[:3, 3]), atol=1e-9)
            if i != 15:  # Immediate protective braking overrides comfort acceleration.
                self.assertLessEqual(np.linalg.norm(decision.linear_m_s-last), .015001)
            last = decision.linear_m_s.copy()
        self.assertGreater(np.linalg.norm(last), .099)

    def test_nominal_joint_bounds_wrap_and_directional_braking(self):
        q = np.zeros(7); q[3] = 213.995  # -146.005 deg, J4 lower boundary approaching
        dq = np.zeros(7); dq[3] = -10.
        governor = JointGovernor(40)
        status = governor.update(q, dq, 1.)
        self.assertAlmostEqual(status['nearest_margin_deg'], 1.795)
        self.assertEqual(status['reason'], 'JOINT_POSITION')
        self.assertLess(status['scale'], .4)
        # Same pose, retreating: restore gradually, do not freeze all directions.
        dq[3] = 10.
        old_scale = status['scale']
        status = governor.update(q, dq, 1.05)
        self.assertGreater(status['scale'], old_scale)
        self.assertLessEqual(status['scale']-old_scale, .012501)
        governor.reset()
        self.assertEqual(governor.update(q, dq, 1.)['scale'], 1.)
        # Continuous joints have no invented +/-180 position limit.
        q[:] = 0; q[[0, 2, 4, 6]] = [359, 180, 720, -190]
        self.assertEqual(governor.update(q, np.zeros(7), 1.1)['scale'], 1.)

    def test_close_joint_pause_preserves_rejected_sample_and_sends_no_next_velocity(self):
        case = self.case(); case.teach_enable()
        original = case.io.feedback
        def near_boundary():
            sample = original()
            sample['feedback']['actuators'][3].update(position=212.6, velocity=-1.)
            return sample
        case.io.feedback = near_boundary
        before = len(case.io.decisions)
        try:
            with self.assertRaisesRegex(ObservationError, 'JOINT_4_NEAR_POSITION_LIMIT'):
                case.tick()
        finally:
            case.io.feedback = original
            case.session.stop('TEST_EXIT')
        self.assertEqual(len(case.io.decisions), before)
        self.assertAlmostEqual(case.status['rejected_feedback']['feedback']['actuators'][3]['position'], 212.6)
        self.assertTrue(case.status['stops'][-1]['observed_stationary'])

    def test_wrist_speed_spike_scales_follow_command_and_remains_in_trace(self):
        case = self.case(); case.teach_enable()
        read_feedback = case.io.feedback
        def joint_speed_spike():
            sample = read_feedback()
            sample['feedback']['actuators'][4]['velocity'] = -43.068
            sample['feedback']['actuators'][6]['velocity'] = 42.360
            return sample
        case.io.feedback = joint_speed_spike
        commands_before = case.status['commands_returned']
        case.tick()
        self.assertTrue(case.state.active)
        self.assertEqual(case.status['commands_returned'], commands_before + 1)
        trace = case.rows[-1]
        self.assertEqual(trace['state'], 'FOLLOWING')
        self.assertEqual(trace['feedback']['actuators'][4]['velocity'], -43.068)
        governor = trace['joint_governor']
        self.assertEqual(governor['limiting_joint'], 5)
        self.assertEqual(governor['reason'], 'JOINT_SPEED')
        self.assertAlmostEqual(governor['scale'], 30 / 43.068)
        case.io.feedback = read_feedback
        case.tick()
        self.assertGreater(case.state.joint_governor.scale, governor['scale'])

    def test_stationary_at_position_boundary_does_not_keep_pushing(self):
        governor = JointGovernor(40)
        q = np.zeros(7); q[5] = 239.6  # -120.4, at/beyond nominal J6 lower limit
        dq = np.zeros(7)
        self.assertIn('JOINT_6_NEAR_POSITION_LIMIT', governor.update(q, dq, 1.)['stop_reason'])
        dq[5] = 1.  # Moving back into range, not farther out.
        self.assertIsNone(governor.update(q, dq, 1.05)['stop_reason'])

    def test_ready_hint_and_g_both_reject_stationary_boundary(self):
        case = self.case()
        for _ in range(4): case.tick()
        case.tick('t')
        sample = case.io.feedback()
        sample['feedback']['actuators'][3]['position'] = 212.6
        case.state.feedback(sample, case.io.now)
        reason = case.state.enable_blocker()
        self.assertIn('JOINT_4_NEAR_POSITION_LIMIT', reason)
        with self.assertRaisesRegex(ObservationError, 'JOINT_4_NEAR_POSITION_LIMIT'):
            case.state.enable(case.io.now)
        self.assertFalse(case.state.active)

    def test_low_speed_settling_is_not_a_false_stall_but_blocked_motion_stops(self):
        for displacement, expect_stall in ((.00305, False), (.012, True)):
            with self.subTest(displacement=displacement):
                case = self.case(); case.teach_enable()
                send = case.io.send_decision
                def blocked(decision):
                    send(decision)
                    case.io.velocity[:] = 0
                    case.io.angular[:] = 0
                case.io.send_decision = blocked
                moved = case.part.copy(); moved[0, 3] += displacement
                for _ in range(47): case.tick(part=moved)
                self.assertEqual(case.state.active, not expect_stall)
                if expect_stall:
                    self.assertEqual(case.state.last_stop_reason, 'NO_MEASURED_PROGRESS_FOR_2S')
                    self.assertTrue(case.status['stops'][-1]['observed_stationary'])

    def test_live_state_uses_joint_scale_and_can_still_pause_on_stale_input(self):
        case = self.case(); case.teach_enable()
        real_feedback = case.io.feedback
        def simulated_joint_speed():
            sample = real_feedback()
            # Hypothetical local mapping 450 deg per TCP metre.
            sample['feedback']['actuators'][2]['velocity'] = case.io.velocity[0]*450
            return sample
        case.io.feedback = simulated_joint_speed
        scales = []
        for shift in np.r_[np.linspace(0, .10, 12), np.full(90, .10)]:
            moved = case.part.copy(); moved[0, 3] += shift
            case.tick(part=moved)
            self.assertTrue(case.state.active, case.state.reason)
            scales.append(case.state.joint_governor.scale)
        self.assertLess(min(scales), .8)
        self.assertLessEqual(max(abs(d.linear_m_s[0])*450 for d in case.io.decisions), 40)
        for _ in range(10): case.tick(fresh=False)
        self.assertFalse(case.state.active)
        self.assertTrue(case.status['stops'][-1]['observed_stationary'])

    def test_governor_virtual_joint_slows_before_limit_and_allows_retreat(self):
        # A local linear joint response, not a seven-joint kinematic simulation.
        governor = JointGovernor(40)
        q, dq = np.zeros(7), np.zeros(7)
        q[3] = -138.
        values = []
        for i in range(500):
            status = governor.update(q, dq, 1+i*.05)
            values.append((status['scale'], q[3], dq[3]))
            if status['stop_reason']: break
            requested = -45*status['scale']
            dq[3] += np.clip(requested-dq[3], -4., 4.)
            q[3] += dq[3]*.05
        self.assertTrue(status['stop_reason'])
        self.assertGreater(q[3], -147.8)
        self.assertLess(max(abs(row[2]) for row in values), 40.)
        self.assertLess(min(row[0] for row in values), .1)


if __name__ == '__main__': unittest.main()
