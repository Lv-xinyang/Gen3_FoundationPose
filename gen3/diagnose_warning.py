"""Local, time-limited READ-ONLY diagnosis of Gen3 joint 2's torque warning.

Credentials are entered in the user's terminal. A local file queue accepts only
snapshot, sample, and close requests; it cannot issue arbitrary RPCs or motion.
"""
import argparse
from contextlib import contextmanager
import getpass
import inspect
import json
from pathlib import Path
import re
import sys
import time
import warnings

from kortex_api.RouterClient import RouterClient, RouterClientSendOptions
from kortex_api.SessionManager import SessionManager
from kortex_api.TCPTransport import TCPTransport
from kortex_api.Exceptions.KServerException import KServerException
from kortex_api.autogen.client_stubs.ActuatorConfigClientRpc import ActuatorConfigClient
from kortex_api.autogen.client_stubs.ActuatorCyclicClientRpc import ActuatorCyclicClient
from kortex_api.autogen.client_stubs.BaseClientRpc import BaseClient
from kortex_api.autogen.client_stubs.BaseCyclicClientRpc import BaseCyclicClient
from kortex_api.autogen.client_stubs.DeviceConfigClientRpc import DeviceConfigClient
from kortex_api.autogen.client_stubs.DeviceManagerClientRpc import DeviceManagerClient
from kortex_api.autogen.messages import ActuatorCyclic_pb2, Common_pb2, Session_pb2

from probe import output_directory, robot_address, save_json
from read_state import as_dict, safe_error, fault_summary, DiagnosticError

DEVICE_ID = 2
SAFETY_ID = 32
RPC_METHODS = {
    'base_feedback': (BaseCyclicClient, 'RefreshFeedback'),
    'direct_feedback': (ActuatorCyclicClient, 'RefreshFeedback'),
    'devices': (DeviceManagerClient, 'ReadAllDevices'),
    'actuator_count': (BaseClient, 'GetActuatorCount'),
    'firmware_bundle': (BaseClient, 'GetFirmwareBundleVersions'),
    'device_type': (DeviceConfigClient, 'GetDeviceType'),
    'serial_number': (DeviceConfigClient, 'GetSerialNumber'),
    'firmware_version': (DeviceConfigClient, 'GetFirmwareVersion'),
    'safety_configuration': (DeviceConfigClient, 'GetAllSafetyConfiguration'),
    'safety_information': (DeviceConfigClient, 'GetAllSafetyInformation'),
    'torque_safety_status': (DeviceConfigClient, 'GetSafetyStatus'),
    'control_mode': (ActuatorConfigClient, 'GetControlMode'),
    'torque_offset': (ActuatorConfigClient, 'GetTorqueOffset'),
    'servoing_state': (ActuatorConfigClient, 'GetServoing'),
}


def atomic_json(path, value):
    temporary = path.with_suffix('.tmp')
    save_json(temporary, value)
    temporary.replace(path)


class ReadOnlyRobot:
    def __init__(self, router):
        self.clients = {cls: cls(router) for cls in {entry[0] for entry in RPC_METHODS.values()}}
        self.options = RouterClientSendOptions()
        self.options.timeout_ms = 3000
        self.unsupported = {}

    def read(self, key):
        if key not in RPC_METHODS:
            raise DiagnosticError('RPC is not in the fixed read-only allowlist.')
        if key in self.unsupported:
            return {'error': self.unsupported[key]}
        cls, method_name = RPC_METHODS[key]
        args = []
        kwargs = {'options': self.options}
        if cls in (DeviceConfigClient, ActuatorConfigClient, ActuatorCyclicClient):
            kwargs['deviceId'] = DEVICE_ID
        if key == 'direct_feedback':
            args = [ActuatorCyclic_pb2.MessageId(identifier=0)]
        elif key == 'torque_safety_status':
            args = [Common_pb2.SafetyHandle(identifier=SAFETY_ID)]
        try:
            start = time.monotonic_ns()
            message = getattr(self.clients[cls], method_name)(*args, **kwargs)
            end = time.monotonic_ns()
            return {'host_request_monotonic_ns': start, 'host_receive_monotonic_ns': end,
                    'round_trip_ms': (end - start) / 1e6, 'data': as_dict(message)}
        except KServerException as exc:
            # Do not repeatedly call a read rejected by this firmware/session.
            self.unsupported[key] = safe_error(exc)
            return {'error': self.unsupported[key]}


def snapshot(robot):
    readings = {key: robot.read(key) for key in RPC_METHODS}
    count = readings['actuator_count'].get('data', {}).get('count')
    handles = readings['devices'].get('data', {}).get('device_handle', [])
    matched = [h for h in handles if h['device_identifier'] == DEVICE_ID]
    if count != 7 or len(matched) != 1 or matched[0]['device_type'] != 'BIG_ACTUATOR':
        raise DiagnosticError('Device identity does not match the expected Gen3 joint 2.')
    return {'device_id': DEVICE_ID, 'safety_id': SAFETY_ID, 'readings': readings,
            'limits': ['Host read times are not sensor acquisition times.',
                       'No calibration, warning reset, setting change, or movement is performed.']}


def summarize(samples):
    result = {'sample_count': len(samples), 'streams': {},
              'base_feedback_slot': 1, 'direct_device_id': DEVICE_ID,
              'note': 'Sequential reads, not synchronized measurements; intermittent peaks can be missed.'}
    for stream in ('base_feedback', 'direct_feedback'):
        rows = []
        for sample in samples:
            raw = sample.get(stream, {}).get('data')
            if raw is not None:
                if stream == 'base_feedback':
                    joints = raw.get('actuators', [])
                    raw = joints[1] if len(joints) == 7 else None
                if raw is not None:
                    rows.append(raw)
        info = {'read_count': len(rows)}
        for field in ('torque', 'velocity', 'position', 'temperature_motor', 'temperature_core', 'current_motor'):
            values = [row[field] for row in rows if field in row]
            if values:
                info[field] = {'min': min(values), 'max': max(values), 'mean': sum(values) / len(values)}
        for field in ('fault_bank_a', 'fault_bank_b', 'warning_bank_a', 'warning_bank_b', 'status_flags'):
            counts = {}
            for row in rows:
                if field in row:
                    key = str(row[field])
                    counts[key] = counts.get(key, 0) + 1
            info[field] = counts
        result['streams'][stream] = info
    result['torque_safety_status_counts'] = {}
    for sample in samples:
        value = sample.get('torque_safety_status', {}).get('data', {}).get('value')
        if value:
            counts = result['torque_safety_status_counts']
            counts[value] = counts.get(value, 0) + 1
    return result


def sample(robot, seconds, rate, output_path, deadline, health_check):
    samples = []
    start = time.monotonic()
    finish = min(start + seconds, deadline)
    end_reason = 'duration'
    with output_path.open('x', encoding='utf-8') as log:
        while time.monotonic() < finish:
            health_check()
            tick = time.monotonic()
            record = {'base_feedback': robot.read('base_feedback'),
                      'direct_feedback': robot.read('direct_feedback')}
            if len(samples) % rate == 0:
                record['torque_safety_status'] = robot.read('torque_safety_status')
            log.write(json.dumps(record, ensure_ascii=False) + '\n')
            log.flush()
            samples.append(record)
            raw = record['base_feedback'].get('data', {})
            if not raw or len(raw.get('actuators', [])) != 7:
                raise DiagnosticError('Base feedback is unavailable or incomplete.')
            if fault_summary(raw)['nonzero_faults']:
                end_reason = 'fault_observed_sampling_stopped'
                break
            time.sleep(max(0, min(1 / rate - (time.monotonic() - tick), finish - time.monotonic())))
    summary = summarize(samples)
    summary.update(elapsed_seconds=time.monotonic() - start, requested_rate_hz=rate,
                   end_reason=end_reason, raw_file=output_path.name)
    return summary


def validate_request(request):
    if not isinstance(request, dict) or request.get('operation') not in ('snapshot', 'sample', 'close'):
        raise DiagnosticError('Only snapshot, sample, and close requests are accepted.')
    operation = request['operation']
    allowed = {'operation', 'seconds', 'rate'} if operation == 'sample' else {'operation'}
    if set(request) - allowed:
        raise DiagnosticError('Unexpected request field.')
    if operation == 'sample':
        for key, maximum, default in (('seconds', 60, 15), ('rate', 20, 10)):
            value = request.get(key, default)
            if type(value) is not int or not 1 <= value <= maximum:
                raise DiagnosticError(f'{key} must be an integer from 1 to {maximum}.')
    return operation


@contextmanager
def local_connection(ip, status):
    transport = TCPTransport()
    connected = authenticated = False
    manager = None
    session_info = Session_pb2.CreateSessionInfo()
    try:
        username = input('Kinova username (same as web login): ').strip()
        if not username:
            raise DiagnosticError('Username cannot be empty.')
        with warnings.catch_warnings():
            warnings.simplefilter('error', getpass.GetPassWarning)
            password = getpass.getpass('Kinova password (hidden; not saved): ')
        if not password:
            raise DiagnosticError('Password cannot be empty.')
        session_info.username, session_info.password = username, password
        password = username = None
        session_info.session_inactivity_timeout = 10000
        session_info.connection_inactivity_timeout = 2000
        transport.sock.settimeout(4)
        transport.connect(ip, 10000)
        connected = True
        transport.sock.settimeout(None)
        router = RouterClient(transport, lambda exc: status.setdefault('router_errors', []).append(safe_error(exc)))
        manager = SessionManager(router, lambda: status.update(connection_timeout_observed=True))
        options = RouterClientSendOptions()
        options.timeout_ms = 3000
        try:
            manager.CreateSession(session_info, options=options)
            authenticated = True
        finally:
            session_info.ClearField('username')
            session_info.ClearField('password')
        yield router
    finally:
        session_info.ClearField('username')
        session_info.ClearField('password')
        try:
            if authenticated:
                options = RouterClientSendOptions()
                options.timeout_ms = 1000
                manager.CloseSession(options=options)
        finally:
            if connected:
                transport.disconnect()
            else:
                transport.sock.close()


def run_session(args):
    out = output_directory(prefix='diagnostic-session')
    requests, responses = out / 'requests', out / 'responses'
    requests.mkdir()
    responses.mkdir()
    status = {'state': 'awaiting_local_login', 'robot_ip': args.ip, 'device_id': DEVICE_ID,
              'read_only': True, 'session_folder': str(out), 'lifetime_minutes': args.minutes,
              'allowed_requests': ['snapshot', 'sample', 'close']}

    def update(state):
        status['state'] = state
        status['host_time_unix'] = time.time()
        atomic_json(out / 'status.json', status)

    def health_check():
        if status.get('connection_timeout_observed') or status.get('router_errors'):
            raise DiagnosticError('Communication error; this read-only session will close.')

    print('READ ONLY: joint 2 torque-warning diagnosis. Ctrl+C closes the session.', flush=True)
    print(f'Session folder: {out}', flush=True)
    update('awaiting_local_login')
    try:
        with local_connection(args.ip, status) as router:
            deadline = time.monotonic() + args.minutes * 60
            robot = ReadOnlyRobot(router)
            print('Authenticated. Initial diagnosis is running for about 30 seconds.', flush=True)
            update('initial_diagnosis')
            save_json(out / 'initial_snapshot.json', snapshot(robot))
            summary = sample(robot, 30, 10, out / 'initial_samples.jsonl', deadline, health_check)
            save_json(out / 'initial_summary.json', summary)
            save_json(out / 'after_initial_snapshot.json', snapshot(robot))
            print(f'Initial diagnosis complete: {summary["sample_count"]} samples.', flush=True)
            print('READY: keep this terminal open and tell the assistant it is ready.', flush=True)
            print(f'It accepts read-only requests for up to {args.minutes} minutes; Ctrl+C exits.', flush=True)
            update('ready')
            processed = set()
            last_update = time.monotonic()
            close_requested = False
            while time.monotonic() < deadline and not close_requested:
                health_check()
                for path in sorted(requests.glob('*.json')):
                    if path.name in processed:
                        continue
                    if not re.fullmatch(r'[a-zA-Z0-9_-]{1,64}', path.stem):
                        processed.add(path.name)
                        continue
                    processed.add(path.name)
                    try:
                        if path.stat().st_size > 4096:
                            raise DiagnosticError('Request exceeds the size limit.')
                        request = json.loads(path.read_text(encoding='utf-8-sig'))
                        operation = validate_request(request)
                    except (DiagnosticError, ValueError) as exc:
                        atomic_json(responses / path.name, {'ok': False, 'error': safe_error(exc)})
                        continue
                    print(f'Read-only request: {path.stem} / {operation}', flush=True)
                    update(operation)
                    if operation == 'snapshot':
                        result = snapshot(robot)
                    elif operation == 'sample':
                        result = sample(robot, request.get('seconds', 15), request.get('rate', 10),
                                        out / f'{path.stem}_samples.jsonl', deadline, health_check)
                    else:
                        result = {'closing': True}
                        close_requested = True
                    atomic_json(responses / path.name, {'ok': True, 'result': result})
                    update('ready' if not close_requested else 'closing')
                if time.monotonic() - last_update >= 2:
                    update('ready')
                    last_update = time.monotonic()
                time.sleep(0.2)
        update('closed')
        return 0
    except KeyboardInterrupt:
        update('closed_by_user')
        return 0
    except Exception as exc:
        status['error'] = safe_error(exc)
        update('failed')
        print('Diagnosis stopped:', json.dumps(status['error']), flush=True)
        return 1
    finally:
        print(f'Diagnostic files: {out}', flush=True)


def offline_check():
    for cls, method in RPC_METHODS.values():
        if 'options' not in inspect.signature(getattr(cls, method)).parameters:
            raise DiagnosticError('Installed SDK does not match a diagnostic read interface.')
    assert Common_pb2.SafetyHandle(identifier=SAFETY_ID).identifier == 32
    assert ActuatorCyclic_pb2.MessageId(identifier=0).identifier == 0
    print('Diagnostic SDK interfaces OK. No robot connection opened.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ip', type=robot_address, default='192.168.1.10')
    parser.add_argument('--minutes', type=int, choices=range(1, 31), default=15, metavar='1..30')
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    if args.check:
        offline_check()
        return 0
    if not sys.stdin.isatty():
        parser.error('Run this in a local interactive terminal to enter the password privately.')
    return run_session(args)


if __name__ == '__main__':
    raise SystemExit(main())
