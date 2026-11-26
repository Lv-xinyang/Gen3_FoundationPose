"""Windows IPC regressions and executable end-to-end demo, without hardware."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'gen3'), str(ROOT / 'upstream')]
from local_json import LatestSnapshot, open_snapshot, read_snapshot, write_snapshot
from pose_output import normalize_pose, PosePublisher
from follow_core import rigid
from follow_offline import simulate
from read_state import detailed_error
import test_follow_demo as demo_cases


class ChannelTests(unittest.TestCase):
    @unittest.skipUnless(os.name == 'nt', 'Windows error code regression')
    def test_windows_1175_temporary_lock_is_retried(self):
        import ctypes
        import local_json
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'snapshot.json'
            actual = local_json.replace_snapshot
            count = []
            def once(temporary, destination):
                count.append(1)
                if len(count) == 1:
                    raise ctypes.WinError(1175)
                actual(temporary, destination)
            with patch('local_json.replace_snapshot', side_effect=once):
                write_snapshot(path, dict(sequence=1))
            self.assertEqual(len(count), 2)
            self.assertEqual(read_snapshot(path)['sequence'], 1)

    def test_replace_while_reader_handle_is_open(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'snapshot.json'
            write_snapshot(path, dict(frame=1))
            with open_snapshot(path) as stream:
                write_snapshot(path, dict(frame=2))
                self.assertEqual(json.loads(stream.read())['frame'], 1)
            self.assertEqual(read_snapshot(path)['frame'], 2)

    @unittest.skipUnless(os.name == 'nt', 'Windows sharing regression')
    def test_old_standard_reader_reproduces_rename_conflict(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'snapshot.json'
            write_snapshot(path, dict(frame=1))
            with path.open('rb'):
                with self.assertRaises(OSError):
                    write_snapshot(path, dict(frame=2))

    def test_real_subprocess_publication_and_reader(self):
        code = '''import sys,time
sys.path.insert(0, sys.argv[1])
from local_json import write_snapshot
from pathlib import Path
path=Path(sys.argv[2])
for frame in range(500):
 write_snapshot(path,dict(sequence=frame,original_stamp=frame,values=[frame]*300))
 time.sleep(.001)
'''
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'snapshot.json'
            child = subprocess.Popen([sys.executable, '-c', code, str(ROOT / 'upstream'), str(path)],
                                     stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            reader, seen = LatestSnapshot(path), []
            deadline = time.monotonic() + 15
            try:
                while child.poll() is None and time.monotonic() < deadline:
                    value = reader.read()
                    if value:
                        seen.append(value['sequence'])
                        self.assertEqual(value['values'], [value['sequence']] * 300)
                    time.sleep(.0005)
                _, error = child.communicate(timeout=2)
                self.assertEqual(child.returncode, 0, error.decode(errors='replace'))
            finally:
                if child.poll() is None:
                    child.kill()
                    child.communicate()
            self.assertGreater(len(set(seen)), 20)
            self.assertEqual(seen, sorted(seen))
            self.assertEqual(reader.read()['sequence'], 499)

    def test_transient_read_retains_exact_original_timestamp(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'snapshot.json'
            write_snapshot(path, dict(source=dict(older_host_receive_ns=123), sequence=1))
            reader = LatestSnapshot(path)
            original = reader.read()
            with patch('local_json.read_snapshot', side_effect=PermissionError(13, 'locked', str(path))):
                for _ in range(10):
                    self.assertIs(reader.read(), original)
            self.assertEqual(reader.last['source']['older_host_receive_ns'], 123)
            self.assertEqual(reader.read_failures, 10)
            self.assertIsNotNone(reader.last_error)
            reader.read()
            self.assertIsNone(reader.last_error)

    def test_invalid_or_oversize_snapshot_is_not_cached_as_valid(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'snapshot.json'
            for content in ('[]', '{', '{"v":"' + 'a' * 65536 + '"}'):
                path.write_text(content)
                with self.assertRaises(ValueError):
                    LatestSnapshot(path).read()

    def test_error_details_keep_location_but_not_arbitrary_exception_message(self):
        try:
            raise PermissionError(13, 'do-not-log-secret', 'latest_pose.json')
        except PermissionError as exc:
            result = detailed_error(exc)
        self.assertEqual(result['filename'], 'latest_pose.json')
        self.assertTrue(result['locations'])
        self.assertNotIn('do-not-log-secret', json.dumps(result))


class PoseBoundaryTests(unittest.TestCase):
    def test_publication_removes_small_shear_and_preserves_pose(self):
        fixture = json.loads((Path(__file__).parent / 'fixtures/rotation_drift.json').read_text(encoding='utf-8'))
        pose = np.array(fixture['T_C_O'])
        with self.assertRaises(ValueError):
            rigid(pose)
        corrected = normalize_pose(pose)
        rigid(corrected)
        np.testing.assert_array_equal(corrected[:3, 3], pose[:3, 3])
        # The fixture is a quarter-turn about Z times a small symmetric shear.
        expected_rotation = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
        np.testing.assert_allclose(corrected[:3, :3], expected_rotation, atol=1e-12)

    def test_normalization_rejects_scale_reflection_nan_and_bad_row(self):
        for choice in range(4):
            pose = np.eye(4)
            if choice == 0: pose[0, 0] = 1.1
            if choice == 1: pose[0, 0] = -1
            if choice == 2: pose[0, 3] = float('nan')
            if choice == 3: pose[3, 3] = 0
            with self.assertRaises(ValueError):
                normalize_pose(pose)

    def test_worker_cannot_republish_after_close(self):
        with tempfile.TemporaryDirectory() as folder:
            publisher = PosePublisher(folder)
            publisher.close()
            publisher.publish(('1', np.zeros((2, 2, 3)), np.ones((2, 2)), np.eye(3), None), np.eye(4), 'track')
            self.assertEqual(read_snapshot(publisher.path)['status'], 'closed')


class RecoveryTests(unittest.TestCase):
    def make_session(self):
        case = demo_cases.FollowDemoTests()
        case.setUp()
        case.teach_enable()
        return case

    def test_manual_reinitialization_preserves_offset_and_workspace(self):
        case = self.make_session()
        case.tick('p')
        offset, origin = case.state.offset.copy(), case.state.origin.copy()
        case.state.reset_tracking(case.io.now)
        for _ in range(12):
            case.tick()
        self.assertFalse(case.state.active)
        np.testing.assert_array_equal(case.state.offset, offset)
        np.testing.assert_array_equal(case.state.origin, origin)
        case.tick('g')
        self.assertTrue(case.state.active)

    def test_large_paused_target_can_be_reteached_but_cannot_be_chased(self):
        case = self.make_session()
        case.tick('p')
        moved = case.part.copy()
        moved[0, 3] += .07
        for _ in range(45):
            case.tick(part=moved)
        case.tick('g', part=moved)
        self.assertFalse(case.state.active)
        case.tick('t', part=moved)
        case.tick('g', part=moved)
        self.assertTrue(case.state.active)

    def test_closed_camera_pauses_without_discarding_control_reference(self):
        case = self.make_session()
        self.assertTrue(case.session.tick(dict(status='closed')))
        self.assertFalse(case.state.active)
        self.assertIsNotNone(case.state.offset)

    def test_unresponsive_robot_stops_instead_of_sending_forever(self):
        case = self.make_session()
        case.io.send_decision = lambda decision: None  # accepted commands, no measured motion
        moved = case.part.copy()
        moved[0, 3] += .008
        for _ in range(60):
            case.tick(part=moved)
        self.assertFalse(case.state.active)
        self.assertEqual(case.state.last_stop_reason, 'NO_MEASURED_PROGRESS_FOR_2S')

    def test_complete_offline_entry(self):
        with tempfile.TemporaryDirectory() as folder:
            self.assertEqual(simulate(folder), 0)
            report = read_snapshot(Path(folder) / 'report.json', limit=500000)
            self.assertEqual(report['robot_connections_opened'], 0)
            self.assertTrue(report['no_automatic_resume'])


if __name__ == '__main__':
    unittest.main()
