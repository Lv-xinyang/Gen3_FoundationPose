"""Offline checks for the credential-free read-only diagnostic request queue."""
import io
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import diagnose_warning as diagnosis
from kortex_api.autogen.messages import Common_pb2, DeviceConfig_pb2, ActuatorCyclic_pb2


class WarningSessionTests(unittest.TestCase):
    def test_rejects_mutation_and_arbitrary_request_arguments(self):
        for request in (
            {'operation': 'ClearSafetyStatus'}, {'operation': 'MoveToPosition'},
            {'operation': 'snapshot', 'method': 'ClearFaults'},
            {'operation': 'sample', 'device_id': 1},
            {'operation': 'sample', 'seconds': 61},
            {'operation': 'sample', 'seconds': True},
            {'operation': 'sample', 'rate': 1000},
            {'operation': 'sample', 'rate': 0},
            {'operation': 'sample', 'seconds': float('nan')},
            ['snapshot'],
        ):
            with self.subTest(request=request), self.assertRaises(diagnosis.DiagnosticError):
                diagnosis.validate_request(request)
        self.assertEqual(diagnosis.validate_request({'operation': 'sample', 'seconds': 15, 'rate': 10}), 'sample')

    def test_reads_only_specified_actuator_and_safety_handle(self):
        calls = []

        class DeviceClient:
            def GetSafetyStatus(self, handle, **kwargs):
                calls.append(('status', handle.identifier, kwargs['deviceId']))
                return DeviceConfig_pb2.SafetyStatus(value=Common_pb2.SAFETY_STATUS_WARNING)

        class ActuatorClient:
            def RefreshFeedback(self, identifier, **kwargs):
                calls.append(('feedback', identifier.identifier, kwargs['deviceId']))
                return ActuatorCyclic_pb2.Feedback(torque=2.4, warning_bank_a=32)

        robot = diagnosis.ReadOnlyRobot.__new__(diagnosis.ReadOnlyRobot)
        robot.clients = {diagnosis.DeviceConfigClient: DeviceClient(),
                         diagnosis.ActuatorCyclicClient: ActuatorClient()}
        robot.options = object()
        robot.unsupported = {}
        self.assertEqual(robot.read('torque_safety_status')['data']['value'], 'SAFETY_STATUS_WARNING')
        self.assertEqual(robot.read('direct_feedback')['data']['torque'], 2.4)
        self.assertEqual(calls, [('status', 32, 2), ('feedback', 0, 2)])
        with self.assertRaises(diagnosis.DiagnosticError):
            robot.read('ClearSafetyStatus')

    def test_keeps_base_and_direct_measurements_separate(self):
        base = {'actuators': [{'torque': 0} for _ in range(7)]}
        base['actuators'][1] = {'torque': 2.0, 'warning_bank_a': 32, 'fault_bank_a': 0}
        direct = {'torque': 3.0, 'warning_bank_a': 0, 'fault_bank_a': 0}
        result = diagnosis.summarize([
            {'base_feedback': {'data': base}, 'direct_feedback': {'data': direct}},
            {'base_feedback': {'data': base}, 'direct_feedback': {'error': {'type': 'Unsupported'}}},
        ])
        self.assertEqual(result['streams']['base_feedback']['torque']['mean'], 2)
        self.assertEqual(result['streams']['direct_feedback']['torque']['mean'], 3)
        self.assertEqual(result['streams']['direct_feedback']['read_count'], 1)
        self.assertEqual(result['streams']['base_feedback']['warning_bank_a'], {'32': 2})

    def test_offline_check_does_not_connect(self):
        with patch.object(diagnosis, 'TCPTransport', side_effect=AssertionError('Unexpected connection')):
            with patch('sys.stdout', new_callable=io.StringIO) as output:
                diagnosis.offline_check()
            self.assertIn('interfaces OK', output.getvalue())

    def test_transport_disconnects_even_when_session_close_times_out(self):
        transport, manager = Mock(), Mock()
        manager.CloseSession.side_effect = TimeoutError('simulated close timeout')
        with patch.object(diagnosis, 'TCPTransport', return_value=transport), \
                patch.object(diagnosis, 'RouterClient', return_value=object()), \
                patch.object(diagnosis, 'SessionManager', return_value=manager), \
                patch('builtins.input', return_value='offline-test-user'), \
                patch.object(diagnosis.getpass, 'getpass', return_value='offline-test-value'):
            with self.assertRaises(TimeoutError):
                with diagnosis.local_connection('192.168.1.10', {}):
                    pass
        transport.disconnect.assert_called_once()


if __name__ == '__main__':
    unittest.main()
