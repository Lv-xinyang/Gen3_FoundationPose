"""Read Gen3 feedback and vision calibration; never issue motion or configuration RPCs."""
import argparse
import datetime as dt
import getpass
from importlib.metadata import version
import inspect
import json
from pathlib import Path
import re
import sys
import time
import warnings

from google.protobuf.json_format import MessageToDict
from kortex_api.RouterClient import RouterClient, RouterClientSendOptions
from kortex_api.SessionManager import SessionManager
from kortex_api.TCPTransport import TCPTransport
from kortex_api.Exceptions.KServerException import KServerException
from kortex_api.autogen.client_stubs.BaseClientRpc import BaseClient
from kortex_api.autogen.client_stubs.BaseCyclicClientRpc import BaseCyclicClient
from kortex_api.autogen.client_stubs.ControlConfigClientRpc import ControlConfigClient
from kortex_api.autogen.client_stubs.DeviceConfigClientRpc import DeviceConfigClient
from kortex_api.autogen.client_stubs.DeviceManagerClientRpc import DeviceManagerClient
from kortex_api.autogen.client_stubs.VisionConfigClientRpc import VisionConfigClient
from kortex_api.autogen.messages import ActuatorConfig_pb2, BaseCyclic_pb2, DeviceConfig_pb2, Errors_pb2
from kortex_api.autogen.messages import Session_pb2, VisionConfig_pb2

from probe import output_directory, robot_address, save_json


class DiagnosticError(RuntimeError):
    """Locally generated explanation, safe to include in a diagnostic report."""


def as_dict(message):
    return MessageToDict(message, preserving_proto_field_name=True,
                         including_default_value_fields=True)


def safe_error(exc, *, include_location=False):
    """Keep diagnostic codes, without logging server text or request credentials."""
    result = {'type': type(exc).__name__}
    if isinstance(exc, DiagnosticError):
        result['reason'] = str(exc)
    if include_location and isinstance(exc, OSError):
        result.update(errno=exc.errno, winerror=getattr(exc, 'winerror', None),
                      filename=str(exc.filename) if exc.filename else None)
    # Locations, not locals or arbitrary server messages, preserve the origin
    # of unexpected failures without storing credentials from exception context.
    import traceback
    if include_location:
        result['locations'] = [dict(file=f.filename, line=f.lineno, function=f.name)
                               for f in traceback.extract_tb(exc.__traceback__)[-6:]]
    for attr, enum in (('error_code', Errors_pb2.ErrorCodes),
                       ('error_sub_code', Errors_pb2.SubErrorCodes)):
        value = getattr(exc, attr, None)
        if isinstance(value, int):
            result[attr] = value
            try:
                result[attr + '_name'] = enum.Name(value)
            except ValueError:
                pass
    return result


def detailed_error(exc):
    return safe_error(exc, include_location=True)


def fault_summary(feedback):
    """Include base, every joint and nested interconnect/gripper fault banks."""
    result = {'nonzero_faults': {}, 'nonzero_warnings': {}, 'banks_read': 0}

    def visit(node, path):
        if isinstance(node, dict):
            for key, value in node.items():
                child = f'{path}.{key}' if path else key
                if key.startswith(('fault_bank_', 'warning_bank_')):
                    result['banks_read'] += 1
                    if int(value):
                        group = 'nonzero_faults' if key.startswith('fault_') else 'nonzero_warnings'
                        result[group][child] = int(value)
                else:
                    visit(value, child)
        elif isinstance(node, list):
            for index, value in enumerate(node):
                visit(value, f'{path}[{index}]')

    visit(feedback, '')
    return result


def describe_actuator_alerts(banks):
    """Decode actuator bank A only, using this installed SDK's bit definitions."""
    alerts = []
    for path, value in banks.items():
        match = re.fullmatch(r'actuators\[(\d+)\]\.(fault|warning)_bank_a', path)
        if not match:
            continue
        remaining = int(value)
        names = []
        for name, mask in ActuatorConfig_pb2.SafetyIdentifierBankA.items():
            if mask > 0 and mask & (mask - 1) == 0 and remaining & mask:
                names.append(name)
                remaining &= ~mask
        alerts.append({'joint_number': int(match[1]) + 1, 'severity': match[2],
                       'raw_value': int(value), 'names': names, 'unknown_bits': remaining})
    return alerts


def read_safety_details(device_config, device_id, options):
    """Read thresholds, units and current status; never clear or change them."""
    details = {'device_id': device_id, 'errors': {}}
    for key, method in (
        ('configuration', device_config.GetAllSafetyConfiguration),
        ('information', device_config.GetAllSafetyInformation),
    ):
        try:
            details[key] = as_dict(method(deviceId=device_id, options=options))
        except KServerException as exc:
            details['errors'][key] = safe_error(exc)
    return details


def read_metadata(base, devices, device_config, vision, control_config, options):
    """Only read RPCs. Unsupported optional reads are recorded, not hidden."""
    data = {}

    def read_optional(name, function, *args, **kwargs):
        try:
            return as_dict(function(*args, options=options, **kwargs))
        except Exception as exc:
            # A firmware-level rejection can affect an optional field. A lost
            # connection/timeout aborts the experiment instead of being ignored.
            if not isinstance(exc, KServerException):
                raise
            data.setdefault('read_errors', {})[name] = safe_error(exc)
            return None

    count = base.GetActuatorCount(options=options)
    data['actuator_count'] = count.count
    if count.count != 7:
        raise DiagnosticError('Expected seven actuators; stop to verify robot identity.')
    data['product_configuration'] = read_optional('product', base.GetProductConfiguration)
    data['operating_mode'] = read_optional('operating_mode', base.GetOperatingMode)
    data['servoing_mode'] = read_optional('servoing_mode', base.GetServoingMode)
    data['base_firmware_raw'] = read_optional('base_firmware', device_config.GetFirmwareVersion)
    data['firmware_bundle'] = read_optional('firmware_bundle', base.GetFirmwareBundleVersions)
    data['base_serial_number'] = read_optional('base_serial_number', device_config.GetSerialNumber)
    data['tool_configuration'] = read_optional('tool_configuration', control_config.GetToolConfiguration)
    data['payload_information'] = read_optional('payload_information', control_config.GetPayloadInformation)
    handles = devices.ReadAllDevices(options=options)
    data['devices'] = as_dict(handles)
    vision_ids = [handle.device_identifier for handle in handles.device_handle
                  if handle.device_type == DeviceConfig_pb2.VISION]
    data['vision_device_ids'] = vision_ids
    data['vision'] = {}
    if len(vision_ids) != 1:
        data.setdefault('read_errors', {})['vision_detection'] = {
            'type': 'ExpectedOneVisionModule', 'count': len(vision_ids)}
        return data
    device_id = vision_ids[0]
    for name, sensor in (('color', VisionConfig_pb2.SENSOR_COLOR),
                          ('depth', VisionConfig_pb2.SENSOR_DEPTH)):
        identifier = VisionConfig_pb2.SensorIdentifier(sensor=sensor)
        data['vision'][name] = {
            'settings': read_optional(f'{name}_settings', vision.GetSensorSettings,
                                      identifier, deviceId=device_id),
            'intrinsics': read_optional(f'{name}_intrinsics', vision.GetIntrinsicParameters,
                                        identifier, deviceId=device_id)}
    data['vision']['extrinsics_raw'] = read_optional(
        'extrinsics', vision.GetExtrinsicParameters, deviceId=device_id)
    depth_units = VisionConfig_pb2.OptionIdentifier(
        sensor=VisionConfig_pb2.SENSOR_DEPTH, option=VisionConfig_pb2.OPTION_DEPTH_UNITS)
    data['vision']['depth_units_option_raw'] = read_optional(
        'depth_units', vision.GetOptionValue, depth_units, deviceId=device_id)
    return data


def offline_check():
    """Check installed SDK interfaces without opening a robot connection."""
    expected = {
        BaseClient: ('GetActuatorCount', 'GetProductConfiguration', 'GetOperatingMode', 'GetServoingMode', 'GetFirmwareBundleVersions'),
        DeviceManagerClient: ('ReadAllDevices',),
        DeviceConfigClient: ('GetFirmwareVersion', 'GetSerialNumber', 'GetAllSafetyConfiguration', 'GetAllSafetyInformation'),
        ControlConfigClient: ('GetToolConfiguration', 'GetPayloadInformation'),
        VisionConfigClient: ('GetSensorSettings', 'GetIntrinsicParameters', 'GetExtrinsicParameters', 'GetOptionValue'),
        BaseCyclicClient: ('RefreshFeedback',),
    }
    for cls, names in expected.items():
        for name in names:
            if 'options' not in inspect.signature(getattr(cls, name)).parameters:
                raise RuntimeError(f'Unexpected SDK interface: {cls.__name__}.{name}')
    feedback = BaseCyclic_pb2.Feedback()
    feedback.base.fault_bank_a = 0
    feedback.actuators.add().position = 12.5
    converted = as_dict(feedback)
    if converted['base']['fault_bank_a'] != 0 or not fault_summary(converted)['banks_read']:
        raise RuntimeError('SDK serialization did not retain zero-valued fault banks.')
    print(f'Offline check OK: kortex-api {version("kortex-api")}, protobuf {version("protobuf")}')
    print('No connection to the robot was opened.')


def collect(args, username, password):
    out = output_directory(args.output, prefix='state')
    report = {
        'robot_ip': args.ip, 'host_time_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
        'scope': 'Session open/keepalive/close and read RPCs only; no motion or configuration',
        'sdk_version': version('kortex-api'), 'firmware_user_reported': '2.8.0-5',
        'completed': False, 'authenticated': False, 'sample_count': 0,
        'requested_poll_hz': args.rate, 'requested_seconds': args.seconds,
        'limitations': [
            'Host request/receive times are not camera exposure times.',
            'Polling rate is not device feedback freshness or image frame rate.',
            'Zero fault banks do not certify that movement is safe.',
            'Raw vision extrinsics are not a verified hand-eye calibration.',
        ],
    }
    print(f'Report folder: {out}', flush=True)
    save_json(out / 'report.json', report)
    transport = TCPTransport()
    connected = False
    manager = None
    options = RouterClientSendOptions()
    options.timeout_ms = 3000
    session_info = Session_pb2.CreateSessionInfo(
        username=username, password=password, session_inactivity_timeout=10000,
        connection_inactivity_timeout=2000)
    password = None
    try:
        # Bound the SDK's otherwise blocking TCP connect on Windows.
        transport.sock.settimeout(4)
        transport.connect(args.ip, 10000)
        connected = True
        transport.sock.settimeout(None)
        router = RouterClient(transport, lambda exc: report.setdefault('router_errors', []).append(safe_error(exc)))
        manager = SessionManager(router, lambda: report.update(connection_timeout_observed=True))
        try:
            manager.CreateSession(session_info, options=options)
            report['authenticated'] = True
        finally:
            session_info.ClearField('password')
            session_info.ClearField('username')
        print('Authenticated. Reading status and camera calibration; robot motion is not commanded.', flush=True)
        base = BaseClient(router)
        report['metadata'] = read_metadata(base, DeviceManagerClient(router),
                                           DeviceConfigClient(router), VisionConfigClient(router),
                                           ControlConfigClient(router), options)
        if args.safety_device is not None:
            handles = report['metadata']['devices']['device_handle']
            if not any(handle['device_identifier'] == args.safety_device
                       and handle['device_type'] in ('BIG_ACTUATOR', 'SMALL_ACTUATOR') for handle in handles):
                raise DiagnosticError('Requested safety device is not a detected Gen3 actuator.')
            report['safety_diagnostics'] = read_safety_details(
                DeviceConfigClient(router), args.safety_device, options)
        cyclic = BaseCyclicClient(router)
        started = time.monotonic()
        report['observed_nonzero_faults'] = {}
        report['observed_nonzero_warnings'] = {}
        with (out / 'feedback.jsonl').open('w', encoding='utf-8') as log:
            while time.monotonic() - started < args.seconds:
                request_ns = time.monotonic_ns()
                feedback = cyclic.RefreshFeedback(options=options)
                receive_ns = time.monotonic_ns()
                if len(feedback.actuators) != 7 or not feedback.HasField('base'):
                    raise DiagnosticError('Incomplete feedback: expected base and seven joints.')
                raw = as_dict(feedback)
                sample = {'host_request_monotonic_ns': request_ns,
                          'host_receive_monotonic_ns': receive_ns,
                          'round_trip_ms': (receive_ns - request_ns) / 1e6,
                          'feedback': raw}
                log.write(json.dumps(sample, ensure_ascii=False) + '\n')
                log.flush()
                report['sample_count'] += 1
                summary = fault_summary(raw)
                report['observed_nonzero_faults'].update(summary['nonzero_faults'])
                report['observed_nonzero_warnings'].update(summary['nonzero_warnings'])
                report['last_feedback_summary'] = {
                    'active_state': raw['base']['active_state'],
                    'joint_positions_deg': [joint.position for joint in feedback.actuators],
                    'tool_pose_raw': {key: value for key, value in raw['base'].items() if key.startswith('tool_pose_')},
                    **summary}
                remaining = args.seconds - (time.monotonic() - started)
                delay = 1 / args.rate - (time.monotonic_ns() - request_ns) / 1e9
                if remaining > 0 and delay > 0:
                    time.sleep(min(delay, remaining))
        report['elapsed_poll_seconds'] = time.monotonic() - started
        if report.get('connection_timeout_observed') or report.get('router_errors'):
            raise DiagnosticError('Communication errors occurred; inspect the saved report.')
        report['completed'] = report['sample_count'] > 0
    except KeyboardInterrupt:
        report['error'] = {'type': 'UserInterrupted'}
    except Exception as exc:
        report['error'] = safe_error(exc)
    finally:
        session_info.ClearField('password')
        session_info.ClearField('username')
        if manager is not None and report['authenticated']:
            close_options = RouterClientSendOptions()
            close_options.timeout_ms = 1000
            try:
                manager.CloseSession(options=close_options)
            except Exception as exc:
                report['session_close_error'] = safe_error(exc)
        if connected:
            try:
                transport.disconnect()
            except Exception as exc:
                report['disconnect_error'] = safe_error(exc)
        else:
            transport.sock.close()
        report['actuator_alert_descriptions'] = describe_actuator_alerts(
            {**report.get('observed_nonzero_faults', {}), **report.get('observed_nonzero_warnings', {})})
        save_json(out / 'report.json', report)
    print(f'Authenticated: {report["authenticated"]}; feedback samples: {report["sample_count"]}')
    if 'metadata' in report:
        print('Optional read errors:', json.dumps(report['metadata'].get('read_errors', {})))
    print('Nonzero faults:', json.dumps(report.get('observed_nonzero_faults', {})))
    print('Nonzero warnings:', json.dumps(report.get('observed_nonzero_warnings', {})))
    for alert in report['actuator_alert_descriptions']:
        print(f'Joint {alert["joint_number"]} {alert["severity"]}: {", ".join(alert["names"])} '
              f'(raw={alert["raw_value"]}, unknown_bits={alert["unknown_bits"]})')
    if 'safety_diagnostics' in report:
        print('Safety configuration/information read errors:', json.dumps(report['safety_diagnostics']['errors']))
    if 'error' in report:
        print('Read failed:', json.dumps(report['error']))
    print(f'Report: {out / "report.json"}', flush=True)
    if not report['completed']:
        return 1
    return 2 if (report.get('metadata', {}).get('read_errors')
                 or report.get('safety_diagnostics', {}).get('errors')) else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='Offline SDK interface check; no robot connection')
    parser.add_argument('--ip', type=robot_address, default='192.168.1.10')
    parser.add_argument('--username', help='Optional username; password is always entered privately in the terminal')
    parser.add_argument('--seconds', type=int, default=5, choices=range(1, 61), metavar='1..60')
    parser.add_argument('--rate', type=int, default=10, choices=range(1, 21), metavar='1..20')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--safety-device', type=int, choices=range(1, 8), metavar='1..7',
                        help='Also read safety thresholds/status for this actuator device ID; no settings are changed')
    args = parser.parse_args()
    if args.check:
        offline_check()
        return 0
    if not sys.stdin.isatty():
        parser.error('Open an interactive PowerShell terminal to enter your robot credentials locally.')
    username = args.username or input('Kinova username (same as web login): ').strip()
    if not username:
        parser.error('Username cannot be empty.')
    with warnings.catch_warnings():
        warnings.simplefilter('error', getpass.GetPassWarning)
        try:
            password = getpass.getpass('Kinova password (hidden; not saved): ')
        except getpass.GetPassWarning:
            parser.error('This terminal cannot hide password input. Use a local PowerShell terminal.')
    if not password:
        parser.error('Password cannot be empty.')
    try:
        return collect(args, username, password)
    finally:
        password = None


if __name__ == '__main__':
    raise SystemExit(main())
