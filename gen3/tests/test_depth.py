"""Check raw sensor value preservation before using depth for geometry."""
from pathlib import Path
import sys
import tempfile
import unittest

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from camera import write_png
from depth import decode_depth, depth_stats


class DepthDataTests(unittest.TestCase):
    def test_padded_little_endian_frame_and_16bit_png_round_trip(self):
        # Two 3-pixel rows, with a prefix and two padding bytes after each row.
        payload = bytes.fromhex('eeee 0000 0101 1027 aaaa 3412 feff ffff bbbb')
        expected = np.array([[0, 257, 10000], [4660, 65534, 65535]], dtype=np.uint16)
        raw = decode_depth(payload, 3, 2, stride=8, offset=2)
        np.testing.assert_array_equal(raw, expected)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'depth.png'
            write_png(path, raw)
            decoded = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
            self.assertEqual(decoded.dtype, np.uint16)
            np.testing.assert_array_equal(decoded, expected)

    def test_missing_depth_is_excluded_from_distance_statistics(self):
        stats = depth_stats(np.array([[0, 0], [400, 600]], dtype=np.uint16), 0.001)
        self.assertEqual(stats['nonzero_fraction'], 0.5)
        self.assertAlmostEqual(stats['median_nonzero_m'], 0.5)
        empty = depth_stats(np.zeros((2, 2), dtype=np.uint16), 0.001)
        self.assertIsNone(empty['median_nonzero_m'])

    def test_reject_short_buffer_and_overlapping_rows(self):
        with self.assertRaises(ValueError):
            decode_depth(b'\x00' * 7, 2, 2, 4)
        with self.assertRaises(ValueError):
            decode_depth(b'\x00' * 8, 2, 2, 2)


if __name__ == '__main__':
    unittest.main()
