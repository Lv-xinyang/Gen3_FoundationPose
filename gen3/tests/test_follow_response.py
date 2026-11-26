"""Response tuning and direction-preserving limits; no robot connection."""
import unittest
import numpy as np
from follow_core import limit_position_target
from follow_state import FollowState, DemoLimits
from follow_demo import validate_demo_configuration
from read_state import DiagnosticError
import test_follow_demo as demo_cases


class FollowResponseTests(unittest.TestCase):
    def case(self, limits):
        case=demo_cases.FollowDemoTests(); case.setUp()
        case.state=FollowState(np.eye(4),9_000_000_000,limits)
        case.state.connection_id=case.io.connection_id
        case.session.state=case.state
        return case

    def test_boundary_preserves_diagonal_direction_without_reversing_axis(self):
        origin=np.eye(4)
        current=origin.copy(); current[:3,3]=[.05,0,0]
        goal=origin.copy(); goal[:3,3]=[.08,.03,.04]
        limited,clipped=limit_position_target(goal,current,origin,.055)
        self.assertTrue(clipped)
        delta=limited[:3,3]-current[:3,3]
        wanted=goal[:3,3]-current[:3,3]
        self.assertTrue(np.all(delta>0))
        np.testing.assert_allclose(delta/np.linalg.norm(delta),wanted/np.linalg.norm(wanted),atol=1e-12)
        self.assertAlmostEqual(np.linalg.norm(limited[:3,3]),.055)

    def test_inside_target_is_exact_and_outside_inset_only_moves_inward(self):
        origin=np.eye(4); current=origin.copy(); current[0,3]=.058
        goal=origin.copy(); goal[0,3]=.08
        hold,_=limit_position_target(goal,current,origin,.055)
        np.testing.assert_allclose(hold,current)
        goal[0,3]=-.08
        inward,_=limit_position_target(goal,current,origin,.055)
        self.assertAlmostEqual(inward[0,3],-.055)
        goal[:3,3]=[.01,.02,.03]
        result,clipped=limit_position_target(goal,current,origin,.055)
        self.assertFalse(clipped)
        np.testing.assert_array_equal(result,goal)

    def test_responsive_defaults_catch_diagonal_target_faster_with_delayed_vision(self):
        times=[]; peak=[]
        for limits in (DemoLimits(speed_mm_s=50,position_gain=1.5,accel_mm_s2=60),DemoLimits()):
            case=self.case(limits); case.warm_up_delayed_input()
            origin=case.io.pose(); began=case.io.now
            shift=np.array([.06,.04,-.06])
            finish=None
            for _ in range(110):
                # At receipt the object is moving diagonally at 100 mm/s,
                # then holds. Control sees this motion 250 ms later.
                seen=case.io.now+.05-.25-began
                fraction=np.clip(seen/(np.linalg.norm(shift)/.1),0,1)
                moved=case.part.copy(); moved[:3,3]+=shift*fraction
                case.tick(part=moved,source_age=.25)
                self.assertTrue(case.state.active)
                if finish is None and fraction==1 and np.linalg.norm(case.io.pose()[:3,3]-origin[:3,3]-shift)<.003:
                    finish=case.io.now-began
            self.assertIsNotNone(finish)
            times.append(finish)
            peak.append(max(np.linalg.norm(d.linear_m_s) for d in case.io.decisions))
            np.testing.assert_allclose(case.io.pose()[:3,3],origin[:3,3]+shift,atol=.0021)
        self.assertLess(times[1],times[0]-.5)
        self.assertGreater(peak[1],.05)
        self.assertLessEqual(peak[1],.100001)
        self.response_comparison=dict(old_s=times[0],new_s=times[1],peak_m_s=peak)
        print('Delayed diagonal response:',self.response_comparison)

    def test_direction_reversal_and_boundary_stay_inside_measured_workspace(self):
        case=self.case(DemoLimits(radius_mm=150)); case.teach_enable()
        origin=case.io.pose()
        points=np.array([[0,0,0],[.16,0,-.02],[.11,.1,.05],[-.11,.1,-.05],[-.13,-.08,.05],[0,0,0]])
        for a,b in zip(points,points[1:]):
            for fraction in np.r_[np.linspace(0,1,35),np.ones(15)]:
                moved=case.part.copy(); moved[:3,3]+=(1-fraction)*a+fraction*b
                case.tick(part=moved)
                self.assertTrue(case.state.active)
                self.assertLess(np.linalg.norm(case.io.pose()[:3,3]-origin[:3,3]),.15)
        commands=case.io.decisions
        self.assertLessEqual(max(np.linalg.norm(d.linear_m_s) for d in commands),.100001)
        self.assertTrue(all(np.linalg.norm(b.linear_m_s-a.linear_m_s)<=.015001 for a,b in zip(commands,commands[1:])))

    def test_joint_speed_reference_is_checked_against_actual_robot_configuration(self):
        cfg=demo_cases.configuration()
        cfg['hard_limits'].update(twist_angular=100,joint_speed_limits=[70]*7)
        cfg['soft_limits']['kinematic_limits_list'][0].update(twist_angular=60,joint_speed_limits=[70]*7)
        validate_demo_configuration(cfg,DemoLimits())
        cfg['soft_limits']['kinematic_limits_list'][0]['joint_speed_limits'][3]=30
        with self.assertRaises(DiagnosticError): validate_demo_configuration(cfg,DemoLimits())


if __name__=='__main__': unittest.main()
