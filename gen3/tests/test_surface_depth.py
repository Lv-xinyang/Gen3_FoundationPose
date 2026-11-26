"""Check CAD depth against independently calculated tilted plane intersections."""
import json
import tempfile
import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from surface_depth import SurfaceDepthPosition
from pose_output import PosePublisher
from follow_core import inverse
from follow_state import FollowState, DemoLimits
import test_follow_demo as demo_cases

K = np.array([[650.,0,320],[0,650,240],[0,0,1.]])
BOUNDS = [[0,0,0],[.18,.14,.038]]
CENTER = np.eye(4); CENTER[:3,3] = [.09,.07,.019]
TOP = np.array([[[0,0,0],[.18,0,0],[.18,.14,0]],[[0,0,0],[.18,.14,0],[0,.14,0]]])


def plane_depth(pose):
    y, x = np.indices((480,640))
    rays = np.stack(((x-320)/650, (y-240)/650, np.ones_like(x)), axis=-1)
    normal = pose[:3, 2]
    return (normal @ pose[:3,3]) / (rays @ normal)


class SurfaceDepthTests(unittest.TestCase):
    def pose(self, angles):
        center = np.eye(4)
        center[:3,:3] = Rotation.from_euler('xyz', angles, degrees=True).as_matrix()
        center[:3,3] = [0,0,.60]
        return center @ inverse(CENTER)

    def test_tilting_surface_has_no_frozen_center_offset_or_angle_cutoff(self):
        tracker = SurfaceDepthPosition(TOP)
        for angles in ([0,0,0],[20,-15,10],[-25,20,-10],[35,0,0]):
            with self.subTest(angles=angles):
                pose = self.pose(angles)
                result = tracker.observe(plane_depth(pose),K,pose,BOUNDS,np.eye(4))
                self.assertTrue(result['valid'], result)
                np.testing.assert_allclose(result['center_C_m'],[0,0,.6],atol=1e-10)
                np.testing.assert_allclose(result['T_C_O'],pose,atol=1e-10)

    def test_recovers_depth_when_pose_z_is_stale_during_tilt(self):
        tracker = SurfaceDepthPosition(TOP)
        raw = self.pose([20,-15,10])
        actual = raw.copy(); actual[2,3] -= .03
        result = tracker.observe(plane_depth(actual),K,raw,BOUNDS,np.eye(4))
        self.assertTrue(result['valid'],result)
        np.testing.assert_allclose(result['T_C_O'],actual,atol=.0002)

    def test_rejects_missing_depth_majority_mixed_residuals_and_wrong_surface(self):
        tracker=SurfaceDepthPosition(TOP); pose=self.pose([20,-15,10]); depth=plane_depth(pose)
        mixed=depth.copy(); mixed[:, :320]-=.035
        for values in (np.zeros_like(depth), depth+.15, mixed):
            self.assertFalse(tracker.observe(values,K,pose,BOUNDS,np.eye(4))['valid'])

    def test_publisher_and_controller_use_surface_depth_for_pose(self):
        case=demo_cases.FollowDemoTests(); case.setUp()
        case.state=FollowState(np.eye(4),9_000_000_000,DemoLimits(follow_mode='pose'))
        case.state.connection_id=case.io.connection_id; case.session.state=case.state
        case.teach_enable()
        raw=np.array(case.latest['T_C_O'])
        with tempfile.TemporaryDirectory() as folder:
            publisher=PosePublisher(folder, BOUNDS, mesh_triangles=TOP)
            publisher.publish(('1',np.zeros((480,640,3)),plane_depth(raw),K,None),raw,'track')
            saved=json.loads(publisher.path.read_text())
        self.assertTrue(saved['surface_position']['valid'])
        for _ in range(5):
            case.io.sleep(.05); case.number+=1
            packet=demo_cases.packet(case.number,case.io.now-.02)
            packet.update(T_C_O=raw.tolist(),quality=saved['quality'],surface_position=saved['surface_position'],K=K.tolist())
            case.session.tick(packet)
        self.assertTrue(case.state.active,case.state.reason)
        self.assertEqual(case.state.observation['depth_source'],'CAD_RGBD')
        packet['surface_position']=dict(method='cad_surface_depth_position_v1',valid=False,reason='MISSING')
        case.io.sleep(.05); case.number+=1
        fresh=demo_cases.packet(case.number,case.io.now-.02)
        fresh.update(T_C_O=raw.tolist(),quality=saved['quality'],surface_position=packet['surface_position'],K=K.tolist())
        case.session.tick(fresh)
        self.assertFalse(case.state.active)
        self.assertTrue(case.status['stops'][-1]['observed_stationary'])

    def test_surface_assisted_relative_pose_with_tilt_and_moving_camera(self):
        case=demo_cases.FollowDemoTests(); case.setUp()
        case.state=FollowState(np.eye(4),9_000_000_000,DemoLimits(follow_mode='pose'))
        case.state.connection_id=case.io.connection_id; case.session.state=case.state
        part_origin=case.part.copy()
        with tempfile.TemporaryDirectory() as folder:
            publisher=PosePublisher(folder,BOUNDS,mesh_triangles=TOP)
            for index in range(190):
                fraction=np.clip((index-10)/100,0,1)
                case.io.sleep(.05)
                part=part_origin.copy()
                part[:3,3]+=[.02*fraction,-.01*fraction,-.025*fraction]
                part[:3,:3]=Rotation.from_euler('xyz',[15*fraction,18*fraction,6*fraction],degrees=True).as_matrix()
                camera=case.io.pose()
                camera[:3,3]-=case.io.velocity*.02
                camera[:3,:3]=Rotation.from_rotvec(-case.io.angular*.02).as_matrix() @ camera[:3,:3]
                actual=inverse(camera) @ part @ inverse(CENTER)
                raw_center=actual @ CENTER
                raw_center[:3,3]*=(raw_center[2,3]+.015*fraction)/raw_center[2,3]
                raw=raw_center @ inverse(CENTER)
                publisher.publish((str(index),np.zeros((480,640,3)),plane_depth(actual),K,None),raw,'track')
                saved=json.loads(publisher.path.read_text())
                packet=demo_cases.packet(index+1,case.io.now-.02)
                for name in ('T_C_O','surface_position','quality','K'): packet[name]=saved[name]
                key='t' if index==5 else 'g' if index==6 else None
                case.session.tick(packet,key)
                if index>=6: self.assertTrue(case.state.active,case.state.reason)
        from follow_core import pose_error
        dp,dr=pose_error(inverse(part) @ case.io.pose(),case.state.offset)
        self.assertLess(np.linalg.norm(dp),.006)
        self.assertLess(np.rad2deg(np.linalg.norm(dr)),1.2)
        self.assertEqual(case.state.observation['depth_source'],'CAD_RGBD')


if __name__=='__main__': unittest.main()
