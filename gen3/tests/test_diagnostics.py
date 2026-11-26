"""Offline checks of wire parsing, read routing and fault visibility. No robot required."""
import io
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import probe
import read_state
from kortex_api.autogen.messages import BaseCyclic_pb2, DeviceConfig_pb2
from kortex_api.autogen.messages import VisionConfig_pb2


class FragmentedSocket:
    def __init__(self, chunks):
        self.chunks = iter(chunks)

    def recv(self, length):
        return next(self.chunks, b'')


class RtspTests(unittest.TestCase):
    def test_fragmented_headers_and_body(self):
        stream = FragmentedSocket([b'RTSP/1.0 200 OK\r\nContent-Len',
                                   b'gth: 5\r\nContent-Type: application/sdp\r\n\r\nhe', b'llo'])
        status, headers, body = probe.read_rtsp_response(stream)
        self.assertEqual((status, headers['content-type'], body), (200, 'application/sdp', 'hello'))

    def test_rejects_truncated_and_oversized_responses(self):
        for payload, error in (
            (b'RTSP/1.0 200 OK\r\nContent-Length: 5\r\n\r\nx', RuntimeError),
            (b'RTSP/1.0 200 OK\r\nContent-Length: 999999\r\n\r\n', ValueError),
            (b'RTSP/1.0 200 OK\r\nContent-Length: -1\r\n\r\n', ValueError),
            (b'HTTP/1.0 200 OK\r\n\r\n', ValueError),
        ):
            with self.subTest(payload=payload), self.assertRaises(error):
                probe.read_rtsp_response(FragmentedSocket([payload]))


class StateTests(unittest.TestCase):
    def test_actuator_alert_bitmask_and_one_based_joint_number(self):
        alerts = read_state.describe_actuator_alerts({
            'actuators[1].warning_bank_a': 32 | 2,
            'base.warning_bank_a': 32,
            'interconnect.warning_bank_a': 32,
        })
        self.assertEqual(len(alerts), 1)
        self.assertEqual(alerts[0]['joint_number'], 2)
        self.assertEqual(set(alerts[0]['names']), {'MAXIMUM_TORQUE', 'MAXIMUM_VELOCITY'})
        self.assertEqual(alerts[0]['unknown_bits'], 0)

    def test_safety_query_only_reads_target_device(self):
        calls = []

        class SafetyClient:
            def GetAllSafetyConfiguration(self, **kwargs):
                calls.append(('configuration', kwargs['deviceId']))
                return DeviceConfig_pb2.SafetyConfigurationList()

            def GetAllSafetyInformation(self, **kwargs):
                calls.append(('information', kwargs['deviceId']))
                return DeviceConfig_pb2.SafetyInformationList()

        details = read_state.read_safety_details(SafetyClient(), 2, object())
        self.assertEqual(calls, [('configuration', 2), ('information', 2)])
        self.assertEqual(details['errors'], {})

    def test_zero_and_nested_fault_banks_remain_visible(self):
        message = BaseCyclic_pb2.Feedback()
        message.base.fault_bank_a = 0
        message.actuators.add().fault_bank_b = 4
        message.actuators.add().warning_bank_a = 2
        raw = read_state.as_dict(message)
        self.assertEqual(raw['base']['fault_bank_a'], 0)
        raw['interconnect'] = {'gripper_feedback': {'fault_bank_a': 8}}
        summary = read_state.fault_summary(raw)
        self.assertEqual(summary['nonzero_faults'], {
            'actuators[0].fault_bank_b': 4, 'interconnect.gripper_feedback.fault_bank_a': 8})
        self.assertEqual(summary['nonzero_warnings'], {'actuators[1].warning_bank_a': 2})
        self.assertGreater(summary['banks_read'], 3)

    def test_error_report_omits_arbitrary_server_text(self):
        exc = RuntimeError('server echoed a secret credential')
        self.assertEqual(read_state.safe_error(exc), {'type': 'RuntimeError'})

    def test_metadata_reads_both_sensors_using_vision_device_id(self):
        calls = []

        class Client:
            def __init__(self, methods):
                self.methods = methods

            def __getattr__(self, name):
                if name not in self.methods:
                    raise AssertionError(f'Unexpected robot RPC: {name}')

                def invoke(*args, **kwargs):
                    calls.append((name, args, kwargs))
                    value = self.methods[name]
                    return value() if callable(value) else value
                return invoke

        count = SimpleNamespace(count=7)
        handles = SimpleNamespace(device_handle=[SimpleNamespace(
            device_type=DeviceConfig_pb2.VISION, device_identifier=99)])
        base = Client(dict(GetActuatorCount=count, GetProductConfiguration={},
                           GetOperatingMode={}, GetServoingMode={}, GetFirmwareBundleVersions={}))
        devices = Client(dict(ReadAllDevices=handles))
        config = Client(dict(GetFirmwareVersion={}, GetSerialNumber={}))
        control = Client(dict(GetToolConfiguration={}, GetPayloadInformation={}))
        vision = Client({name: {} for name in ('GetSensorSettings', 'GetIntrinsicParameters',
                                              'GetExtrinsicParameters', 'GetOptionValue')})
        with patch.object(read_state, 'as_dict', lambda value: value):
            report = read_state.read_metadata(base, devices, config, vision, control, object())
        self.assertEqual(report['actuator_count'], 7)
        for method in ('GetSensorSettings', 'GetIntrinsicParameters'):
            sensor_calls = [call for call in calls if call[0] == method]
            self.assertEqual([call[1][0].sensor for call in sensor_calls],
                             [VisionConfig_pb2.SENSOR_COLOR, VisionConfig_pb2.SENSOR_DEPTH])
            self.assertTrue(all(call[2]['deviceId'] == 99 for call in sensor_calls))

    def test_offline_check_does_not_open_transport(self):
        with patch.object(read_state, 'TCPTransport', side_effect=AssertionError('Unexpected connection')):
            with patch('sys.stdout', new_callable=io.StringIO) as output:
                read_state.offline_check()
            self.assertIn('Offline check OK', output.getvalue())


if __name__ == '__main__':
    unittest.main()
