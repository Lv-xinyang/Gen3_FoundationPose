from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from alignment import DepthToColor
from rgbd import accept_pair


def calibration(size=(4, 3), color_size=None, color_factor=1, translation=(0, 0, 0), rotation=None):
    color_size = color_size or size
    def sensor(res, factor):
        resolution = f'RESOLUTION_{res[0]}x{res[1]}'
        return {'settings': {'resolution': resolution}, 'intrinsics': {
            'resolution': resolution, 'focal_length_x': factor, 'focal_length_y': factor,
            'principal_point_x': (factor - 1) / 2, 'principal_point_y': (factor - 1) / 2,
            'distortion_coeffs': dict(k1=0, k2=0, k3=0, p1=0, p2=0)}}
    r = np.eye(3) if rotation is None else rotation
    return {'depth_unit_m': .001, 'vision': {
        'depth': sensor(size, 1), 'color': sensor(color_size, color_factor),
        'extrinsics_raw': {'rotation': {f'row{i+1}': {f'column{j+1}': float(r[i,j]) for j in range(3)} for i in range(3)},
                           'translation': dict(zip(('t_x','t_y','t_z'), translation))}}}


class AlignmentTests(unittest.TestCase):
    def test_identity_preserves_invalid_pixels_and_metric_units(self):
        raw = np.array([[0, 500, 600, 65535], [700, 800, 900, 1000], [50, 1200, 1300, 4000]], np.uint16)
        expected = raw.astype(np.float32) * .001
        expected[(raw == 0) | (raw == 65535) | (raw < 100) | (raw > 3000)] = 0
        np.testing.assert_allclose(DepthToColor(calibration()).align(raw), expected, atol=1e-6)

    def test_pixel_footprints_fill_upsampling_without_inventing_missing_depth(self):
        raw = np.array([[500, 0], [1000, 1500]], np.uint16)
        geom = DepthToColor(calibration((2, 2), (4, 4), color_factor=2))
        expected = np.repeat(np.repeat(raw.astype(np.float32) * .001, 2, axis=0), 2, axis=1)
        np.testing.assert_allclose(geom.align(raw), expected, atol=1e-6)

    def test_extrinsic_translation_direction_and_color_camera_z(self):
        raw = np.full((1, 4), 1000, np.uint16)
        shifted = DepthToColor(calibration((4, 1), translation=(1, 0, 0))).align(raw)
        np.testing.assert_allclose(shifted, [[0, 1, 1, 1]])
        forward = DepthToColor(calibration((4, 1), translation=(0, 0, .5))).align(raw)
        np.testing.assert_allclose(forward[forward > 0], 1.5)

    def test_z_buffer_keeps_foreground_at_occlusion(self):
        raw = np.array([[0, 1000, 500]], np.uint16)
        aligned = DepthToColor(calibration((3, 1), translation=(-1, 0, 0))).align(raw)
        self.assertAlmostEqual(float(aligned[0, 0]), .5)

    def test_rotation_changes_pixel_location(self):
        r = np.array([[0,-1,0],[1,0,0],[0,0,1]], float)
        raw = np.array([[500,1000],[0,0]], np.uint16)
        aligned = DepthToColor(calibration((2,2), rotation=r)).align(raw)
        np.testing.assert_allclose(aligned[:,0], [.5, 1.])

    def test_reject_wrong_resolution_and_invalid_rotation(self):
        geom = DepthToColor(calibration())
        with self.assertRaises(ValueError):
            geom.align(np.ones((3, 3), np.uint16))
        with self.assertRaises(ValueError):
            DepthToColor(calibration(rotation=np.zeros((3,3))))
        bgr = np.zeros((3,4,3), np.uint8); bgr[0,0] = [10,20,30]
        np.testing.assert_array_equal(geom.rectify_color(bgr)[0,0], [30,20,10])

    def test_fast_calibration_path_matches_general_ray_intersections(self):
        raw = np.array([[600,800,1000,1200], [0,700,500,900], [400,850,1600,0]], np.uint16)
        geom = DepthToColor(calibration((4,3), (8,6), color_factor=2, translation=(-.0275,-.0096,.03)))
        fast = geom.align(raw)
        geom.rectilinear = False
        np.testing.assert_allclose(fast, geom.align(raw), atol=1e-6)


class PairingTests(unittest.TestCase):
    def test_reject_stale_reused_unwarmed_and_unpaired_frames(self):
        c = (None, {'measured_after_warmup': True, 'decoded_frame_index': 2, 'host_receive_monotonic_ns': 100_000_000})
        d = (None, {'measured_after_warmup': True, 'received_frame_index': 3, 'host_receive_monotonic_ns': 120_000_000})
        self.assertTrue(accept_pair(c,d,(1,2),130_000_000,50,500))
        self.assertFalse(accept_pair(c,d,(2,2),130_000_000,50,500))
        self.assertFalse(accept_pair(c,d,(1,2),800_000_000,50,500))
        self.assertFalse(accept_pair(c,d,(1,2),130_000_000,10,500))
        c[1]['measured_after_warmup'] = False
        self.assertFalse(accept_pair(c,d,(1,2),130_000_000,50,500))


if __name__ == '__main__':
    unittest.main()
