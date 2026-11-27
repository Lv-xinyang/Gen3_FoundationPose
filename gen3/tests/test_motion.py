"""Offline tests for motion_test and motion_trial (no robot connection)."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np
from kortex_api.autogen.messages import Base_pb2

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'gen3'))

from config import RobotTwistLimits
import motion_test as cli
import motion_trial as motion
from read_state import DiagnosticError


class FakeTrialRobot:
    def __init__(self):
        self.now = 10.0
        self.pos = np.array([0.3, 0.0, 0.4], dtype=float)
        self.vel = np.zeros(3)
        self.stops = 0
        self.commands = []
        self.fault_bank_a = 0
        self.warning_bank_a = 0

    def clock(self):
        return self.now

    def sleep(self, dt):
        self.pos = self.pos + self.vel * dt
        self.now += dt

    def feedback(self):
        base = dict(
            fault_bank_a=self.fault_bank_a, fault_bank_b=0,
            warning_bank_a=self.warning_bank_a, warning_bank_b=0,
            active_state='ARMSTATE_SERVOING_READY',
            tool_pose_x=float(self.pos[0]), tool_pose_y=float(self.pos[1]), tool_pose_z=float(self.pos[2]),
            tool_pose_theta_x=0.0, tool_pose_theta_y=0.0, tool_pose_theta_z=0.0,
            tool_twist_linear_x=float(self.vel[0]), tool_twist_linear_y=float(self.vel[1]), tool_twist_linear_z=float(self.vel[2]),
            tool_twist_angular_x=0.0, tool_twist_angular_y=0.0, tool_twist_angular_z=0.0,
        )
        act = [dict(fault_bank_a=0, fault_bank_b=0, warning_bank_a=0, warning_bank_b=0,
                    position=0.0, velocity=0.0, torque=0.0) for _ in range(7)]
        return dict(request_s=self.now - 0.001, receive_s=self.now, feedback=dict(base=base, actuators=act))

    def send_twist(self, linear_m_s, *, max_linear_m_s=None):
        vec = np.asarray(linear_m_s, dtype=float)
        if max_linear_m_s is not None:
            assert np.linalg.norm(vec) <= max_linear_m_s + 1e-9
        self.vel = vec
        self.commands.append(vec.copy())

    def stop(self):
        self.stops += 1
        self.vel[:] = 0.0


class MotionTests(unittest.TestCase):
    def test_trial_plan_has_no_artificial_low_ceilings(self):
        fw = RobotTwistLimits(linear_m_s=0.5, angular_deg_s=60.0)
        default_plan = motion.TrialPlan('x', 'positive', distance_mm=50.0, speed_mm_s=None)
        self.assertAlmostEqual(default_plan.effective_speed_m_s(fw), 0.5)
        self.assertEqual(default_plan.token, 'MOVE +X 50 MM')

        override = motion.TrialPlan('z', 'negative', distance_mm=20.0, speed_mm_s=100.0)
        self.assertAlmostEqual(override.effective_speed_m_s(fw), 0.1)
        self.assertEqual(override.token, 'MOVE -Z 20 MM')

        # Higher than firmware limit gets capped by firmware limit
        high = motion.TrialPlan('y', 'positive', distance_mm=10.0, speed_mm_s=1000.0)
        self.assertAlmostEqual(high.effective_speed_m_s(fw), 0.5)

        for kwargs in (dict(distance_mm=0.0), dict(distance_mm=-5.0), dict(speed_mm_s=0.0)):
            with self.assertRaises(ValueError):
                motion.TrialPlan('x', **kwargs)

    def test_validate_configuration_works_without_robotiq_or_sdk_hardcodes(self):
        cfg = dict(
            sdk_version='3.0.0',
            metadata=dict(
                actuator_count=7,
                operating_mode=dict(operating_mode='RUN_MODE'),
                servoing_mode=dict(servoing_mode='SINGLE_LEVEL_SERVOING'),
                tool_configuration=dict(tool_transform=dict(x=0, y=0, z=0.25, theta_x=0, theta_y=0, theta_z=0)),
            ),
            control_mode=dict(control_mode='CARTESIAN_JOYSTICK'),
            hard_limits=dict(twist_linear=0.5, twist_angular=60.0),
            soft_limits=dict(kinematic_limits_list=[
                dict(control_mode='CARTESIAN_JOYSTICK', twist_linear=0.3, twist_angular=40.0),
            ]),
        )
        limits = motion.validate_configuration(cfg)
        self.assertAlmostEqual(limits.linear_m_s, 0.3)
        self.assertAlmostEqual(limits.angular_deg_s, 40.0)

    def test_run_trial_reaches_distance_and_stops(self):
        robot = FakeTrialRobot()
        fw = RobotTwistLimits(linear_m_s=0.5, angular_deg_s=60.0)
        plan = motion.TrialPlan('x', 'positive', distance_mm=20.0, speed_mm_s=50.0)
        logs = []
        result = motion.run_trial(robot, plan, robot.feedback(), fw, logs.append,
                                  clock=robot.clock, sleep=robot.sleep)
        self.assertTrue(result['passed'], result)
        self.assertEqual(robot.stops, 1)
        self.assertAlmostEqual(result['final_metrics']['along_mm'], 20.0, delta=1.5)

    def test_check_feedback_allows_warnings_blocks_faults(self):
        robot = FakeTrialRobot()
        robot.warning_bank_a = 32
        _, _, _, _, _, warnings = motion.check_feedback(robot.feedback(), robot.clock())
        self.assertEqual(warnings, {'base.warning_bank_a': 32})

        robot.fault_bank_a = 4
        with self.assertRaises(DiagnosticError):
            motion.check_feedback(robot.feedback(), robot.clock())

    def test_execute_if_confirmed_cancels_on_wrong_token_and_handles_stop_only(self):
        robot = FakeTrialRobot()
        fw = RobotTwistLimits(linear_m_s=0.5, angular_deg_s=60.0)
        plan = motion.TrialPlan('x', distance_mm=10.0, speed_mm_s=20.0)
        cancelled = cli.execute_if_confirmed(robot, plan, fw, lambda _: None, lambda _: 'NO', {})
        self.assertFalse(cancelled['passed'])
        self.assertEqual(robot.stops, 0)

        stopped = cli.execute_if_confirmed(robot, None, fw, lambda _: None, lambda t: t, {}, stop_only=True)
        self.assertTrue(stopped['passed'])
        self.assertEqual(robot.stops, 1)

    def test_normalize_ik_solution_accepts_default_zero_ids_and_explicit_ids(self):
        for ids in ([0] * 7, list(range(7))):
            sol = Base_pb2.JointAngles()
            for i, jid in enumerate(ids):
                j = sol.joint_angles.add()
                j.joint_identifier = jid
                j.value = float(i * 10)
            angles, canonical, _ = cli.normalize_ik_solution(sol)
            self.assertEqual(angles, [float(i * 10) for i in range(7)])
            self.assertEqual([j.joint_identifier for j in canonical.joint_angles], list(range(7)))

    def test_send_twist_enforces_optional_max_linear_only(self):
        sent = []
        robot = object.__new__(cli.TrialRobot)
        robot.motion_options = SimpleNamespace(timeout_ms=200)
        robot.base = SimpleNamespace(SendTwistCommand=lambda cmd, options: sent.append(cmd))
        robot.send_twist([0.1, 0.0, 0.0], max_linear_m_s=0.5)
        self.assertAlmostEqual(sent[-1].twist.linear_x, 0.1)
        with self.assertRaises(DiagnosticError):
            robot.send_twist([0.6, 0.0, 0.0], max_linear_m_s=0.5)


if __name__ == '__main__':
    unittest.main()
