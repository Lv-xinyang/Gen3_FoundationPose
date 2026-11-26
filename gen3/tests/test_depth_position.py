"""Depth-assisted optical Z control and fast-object tests, no hardware."""
import unittest
from pathlib import Path
import sys
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'gen3'), str(ROOT / 'upstream')]
from depth_position import DepthPosition
from pose_output import depth_support
from follow_core import inverse
from follow_state import FollowState, DemoLimits
import test_follow_demo as demo_cases

K = np.array([[650,0,320],[0,650,240],[0,0,1.]])
BOUNDS = [[0,0,0],[.18,.14,.038]]
CENTER = np.eye(4); CENTER[:3,3] = [.09,.07,.019]


class DepthPositionTests(unittest.TestCase):
    def pose(self):
        center = np.eye(4); center[:3,3] = [.02,.01,.619]
        return center @ inverse(CENTER)

    def test_measured_distance_moves_center_while_raw_pose_depth_is_stuck(self):
        tracker=DepthPosition()
        pose=self.pose()
        for surface in (.600, .570, .630):
            result=tracker.observe(np.full((480,640),surface),K,pose,BOUNDS,np.eye(4))
            self.assertTrue(result['valid'])
            self.assertAlmostEqual(result['center_C_m'][2],surface+.019)
            np.testing.assert_allclose(np.array(result['center_C_m'])[:2]/result['center_C_m'][2],[.02/.619,.01/.619])
        np.testing.assert_array_equal(pose,self.pose())

    def test_missing_mixed_and_unrelated_depth_are_rejected(self):
        tracker=DepthPosition()
        depth=np.full((480,640),.6)
        self.assertTrue(tracker.observe(depth,K,self.pose(),BOUNDS,np.eye(4))['valid'])
        for invalid in (np.zeros_like(depth), np.full_like(depth,.9),
                        np.where(np.indices(depth.shape)[0]%2,.5,.7)):
            self.assertFalse(tracker.observe(invalid,K,self.pose(),BOUNDS,np.eye(4))['valid'])

    def test_minority_depth_outliers_do_not_move_the_goal(self):
        depth=np.full((480,640),.6); depth[::10]=.4
        result=DepthPosition().observe(depth,K,self.pose(),BOUNDS,np.eye(4))
        self.assertTrue(result['valid'])
        self.assertAlmostEqual(result['surface_depth_m'],.6)

    def case(self):
        case=demo_cases.FollowDemoTests(); case.setUp()
        case.state=FollowState(np.eye(4),9_000_000_000,DemoLimits())
        case.state.connection_id=case.io.connection_id
        case.session.state=case.state
        return case

    def test_optical_z_and_diagonal_motion_with_moving_camera(self):
        for shift_C in ([0,0,-.03], [0,0,.03], [.025,-.02,-.03], [-.025,.02,.03]):
            with self.subTest(shift_C=shift_C):
                case=self.case()
                # The real optical axis need not coincide with BASE Z.
                case.state.mount[:3,:3]=Rotation.from_euler('xyz',[15,25,20],degrees=True).as_matrix()
                optical_axis=case.state.mount[:3,2]
                motion_B=case.state.mount[:3,:3] @ np.array(shift_C)
                part=case.io.pose() @ case.state.mount
                part[:3,3] += optical_axis*.619
                origin=case.io.pose().copy()
                tracker=DepthPosition()
                def tick(index, fraction=0., key=None, missing=False):
                    case.io.sleep(.05)
                    camera=case.io.pose(); camera[:3,3]-=case.io.velocity*.02
                    camera=camera @ case.state.mount
                    actual=part.copy(); actual[:3,3]+=motion_B*fraction
                    actual=inverse(camera) @ actual
                    # Model estimator gets image ray right but holds stale Z.
                    raw=actual.copy(); raw[:3,3]*=.619/raw[2,3]
                    pose=raw @ inverse(CENTER)
                    depth=np.full((480,640),0 if missing else actual[2,3]-.019)
                    position=tracker.observe(depth,K,pose,BOUNDS,np.eye(4))
                    if position['valid']:
                        position['quality']=depth_support(depth,K,position['T_C_O'],BOUNDS,np.eye(4))
                    packet=demo_cases.packet(index,case.io.now-.02)
                    packet.update(T_C_O=pose.tolist(),position=position,K=K.tolist(),
                        quality=depth_support(depth,K,pose,BOUNDS,np.eye(4)))
                    case.session.tick(packet,key)
                for i in range(1,7): tick(i,key='t' if i==5 else 'g' if i==6 else None)
                for i in range(7,117): tick(i, min(1,(i-7)/30))
                self.assertTrue(case.state.active)
                delta=case.io.pose()[:3,3]-origin[:3,3]
                np.testing.assert_allclose(delta,motion_B,atol=.0021)
                self.assertEqual(case.state.observation['depth_source'],'RGBD')
                tick(117,1,missing=True)
                self.assertFalse(case.state.active)
                self.assertTrue(case.status['stops'][-1]['observed_stationary'])

    def test_100_mm_s_target_is_pursued_then_caught_after_it_stops(self):
        case=self.case(); case.teach_enable(); origin=case.io.pose()
        for fraction in np.r_[np.linspace(.1,1,10),np.ones(100)]:
            moved=case.part.copy(); moved[0,3]+=.05*fraction
            case.tick(part=moved)
            self.assertTrue(case.state.active)
        self.assertAlmostEqual(case.io.pose()[0,3]-origin[0,3],.05,delta=.0021)
        self.assertLessEqual(max(np.linalg.norm(d.linear_m_s) for d in case.io.decisions),.100001)

    def test_recorded_31mm_change_over_140ms_is_accepted_but_large_jump_stops(self):
        case=self.case(); case.teach_enable()
        for _ in range(2): case.tick(fresh=False)
        moved=case.part.copy(); moved[:3,3]+=[.026,.0135,-.0106]
        case.tick(part=moved)
        self.assertTrue(case.state.active)
        moved[0,3]+=.15
        case.tick(part=moved)
        self.assertFalse(case.state.active)
        self.assertEqual(case.state.last_stop_reason,'OBJECT_POSE_JUMP')


if __name__ == '__main__':
    unittest.main()
