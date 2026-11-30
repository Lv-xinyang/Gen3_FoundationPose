"""Read-only live target preview. Session/read RPCs only; no motion API."""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

from config import (DEFAULT_CONFIG_PATH, extract_robot_twist_limits,
                    load_config, resolve_control_limits)
from diagnose_warning import local_connection
from geometry_control import invert_se3, validate_se3
from platform_io import getwch, kbhit, launcher_hint, require_interactive, start_keyboard
from preview_state import FeedbackHistory, PreviewState, sdk_pose
from probe import ROOT, output_directory, robot_address, save_json
sys.path.insert(0, str(ROOT / 'upstream'))
from local_json import LatestSnapshot, read_snapshot
from read_state import (BaseClient, BaseCyclicClient, ControlConfigClient,
                        DeviceConfigClient, DeviceManagerClient,
                        DiagnosticError, RouterClientSendOptions,
                        VisionConfigClient, as_dict, read_metadata, safe_error)


class PreviewReader:
    """Read-only Kortex wrapper for live preview."""
    def __init__(self, router, timeout_ms=1000):
        self.router = router
        self.base = BaseClient(router)
        self.cyclic = BaseCyclicClient(router)
        self.control = ControlConfigClient(router)
        self.options = RouterClientSendOptions()
        self.options.timeout_ms = timeout_ms

    def configuration(self):
        metadata = read_metadata(
            self.base, DeviceManagerClient(self.router),
            DeviceConfigClient(self.router), VisionConfigClient(self.router),
            self.control, self.options,
        )
        return dict(
            metadata=metadata,
            hard_limits=as_dict(self.control.GetKinematicHardLimits(options=self.options)),
            soft_limits=as_dict(self.control.GetAllKinematicSoftLimits(options=self.options)),
        )

    def feedback(self):
        start = time.monotonic_ns()
        value = self.cyclic.RefreshFeedback(options=self.options)
        end = time.monotonic_ns()
        return start, end, as_dict(value)


def read_packet(path):
    try:
        return read_snapshot(path)
    except FileNotFoundError:
        return None
    except ValueError as exc:
        raise DiagnosticError('Invalid pose JSON snapshot: ' + str(exc)) from exc


def validate_calibration(snapshot, metadata, ip):
    if snapshot.get('robot_ip') != ip:
        raise DiagnosticError('Camera snapshot belongs to a different robot IP.')
    recorded, current = snapshot.get('vision', {}), metadata.get('vision', {})
    for sensor in ('color', 'depth'):
        for field in ('settings', 'intrinsics'):
            value = current.get(sensor, {}).get(field)
            if value is None or value != recorded.get(sensor, {}).get(field):
                raise DiagnosticError('Camera settings changed. Run read-state, then restart both terminals.')
    for field in ('extrinsics_raw', 'depth_units_option_raw'):
        if current.get(field) is None or current[field] != recorded.get(field):
            raise DiagnosticError('Depth calibration changed. Run read-state, then restart both terminals.')


def find_new_run(debug, existing):
    """Discover a newly started pose-publishing run (any mesh/scale)."""
    candidates = [path for path in debug.glob('gen3-pose-*')
                  if path not in existing and (path / 'pose/latest_pose.json').is_file()]
    if len(candidates) > 1:
        raise DiagnosticError('More than one new pose run; close extras and restart.')
    if not candidates:
        return None
    folder = candidates[0]
    settings = json.loads((folder / 'pose/run.json').read_text(encoding='utf-8'))
    if settings.get('source') != 'stream':
        raise DiagnosticError(f'Unexpected pose source={settings.get("source")!r}; expected "stream".')
    return folder


def print_state(result):
    state = result['state']
    if state == 'PREVIEW_ONLY':
        camera = ', '.join(f'{x:+.1f}' for x in result['center_delta_C_mm'])
        target = ', '.join(f'{x:+.1f}' for x in result['target_delta_B_mm'])
        xyz = np.array(result['T_B_G_target_nominal'])[:3, 3] * 1000.0
        xyz_text = ', '.join(f'{x:.1f}' for x in xyz)
        print(f'READ ONLY | dC mm [{camera}] | dTCP(base) mm [{target}] | '
              f'target XYZ mm [{xyz_text}] | rot {result["target_rotation_delta_deg"]:.1f} deg | '
              f'age {result["receipt_age_ms"]:.0f} ms', flush=True)
    else:
        print(f'READ ONLY | {state} | {result["reason"]}', flush=True)
        if state == 'REFERENCE_SET':
            print(f'Taught distances to PART CENTER: camera {result["reference_camera_to_center_m"]*100:.1f} cm; '
                  f'TCP {result["reference_tcp_to_center_m"]*100:.1f} cm.', flush=True)


def run(args, cfg):
    out = output_directory(prefix='follow-live')
    debug = ROOT / 'upstream/debug'
    existing = set(debug.glob('gen3-pose-*'))
    ip = args.ip or cfg.robot.ip
    start_ns = time.monotonic_ns()
    status = dict(read_only=True, motion_enabled=False, started_monotonic_ns=start_ns,
                  robot_ip=ip, feedback_samples=0, config=cfg.to_dict())
    mount_config = json.loads((Path(__file__).parent / 'config/nominal_mount.json').read_text(encoding='utf-8'))
    status['mount_reference'] = mount_config
    bounds_m, center_m = cfg.object.resolve_geometry(ROOT)
    print(f'Read-only preview report: {out}', flush=True)
    save_json(out / 'report.json', status)
    pose_run = None
    try:
        with local_connection(ip, status) as router:
            reader = PreviewReader(router, timeout_ms=cfg.robot.read_timeout_ms)
            robot_config = reader.configuration()
            metadata = robot_config['metadata']
            save_json(out / 'metadata.json', metadata)
            robot_limits = extract_robot_twist_limits(robot_config)
            control_limits, limit_summary = resolve_control_limits(cfg.control, robot_limits)
            status['limit_resolution'] = limit_summary
            tool = metadata.get('tool_configuration', {}).get('tool_transform')
            if not tool:
                raise DiagnosticError('Current tool configuration is unavailable.')
            mount = invert_se3(sdk_pose(tool, prefix='')) @ validate_se3(mount_config['T_E_C'])
            preview = PreviewState(mount, start_ns, cfg, control_limits,
                                   bounds_m=bounds_m, center_m=center_m)
            print('Authenticated (read-only preview). Start terminal B with:', flush=True)
            print(f'  {launcher_hint("pose", "--publish-pose")}', flush=True)
            print('Keys: T teach | R reset | Q exit', flush=True)
            last_print, last_discovery, prior_state = 0.0, 0.0, None
            began = time.monotonic()
            start_keyboard()
            with (out / 'feedback.jsonl').open('w', encoding='utf-8') as feedback_log, \
                    (out / 'targets.jsonl').open('w', encoding='utf-8') as target_log:
                while not args.seconds or time.monotonic() - began < args.seconds:
                    tick = time.monotonic()
                    key = getwch().lower() if kbhit() else None
                    if key == 'q':
                        status['exit_reason'] = 'user_q'
                        break
                    if status.get('router_errors') or status.get('connection_timeout_observed'):
                        raise DiagnosticError('Robot connection failed.')
                    request_ns, receive_ns, raw = reader.feedback()
                    preview.feedback(request_ns, receive_ns, raw)
                    status['feedback_samples'] += 1
                    feedback_log.write(json.dumps(dict(
                        host_request_monotonic_ns=request_ns,
                        host_receive_monotonic_ns=receive_ns,
                        feedback=raw)) + '\n')
                    feedback_log.flush()
                    now = time.monotonic()
                    if pose_run is None and now - last_discovery >= 0.5:
                        pose_run = find_new_run(debug, existing)
                        last_discovery = now
                        if pose_run:
                            snapshot = json.loads((pose_run / 'input/calibration_snapshot.json').read_text(encoding='utf-8'))
                            validate_calibration(snapshot, metadata, ip)
                            run_meta = json.loads((pose_run / 'pose/run.json').read_text(encoding='utf-8'))
                            if 'mesh' in run_meta and 'mesh_scale' in run_meta:
                                b, c = cfg.object.resolve_geometry(
                                    ROOT, mesh_override=run_meta['mesh'], scale_override=run_meta['mesh_scale'])
                                preview.set_object_geometry(b, c)
                            status['pose_run'] = str(pose_run)
                            print(f'Attached to new pose run: {pose_run.name}', flush=True)
                    packet = read_packet(pose_run / 'pose/latest_pose.json') if pose_run else None
                    result = (preview.rebaseline(now) if key == 'r' else
                              preview.evaluate(packet, now, teach=key == 't'))
                    target_log.write(json.dumps(dict(
                        host_monotonic_ns=time.monotonic_ns(),
                        pose_packet=packet, **result), allow_nan=False) + '\n')
                    target_log.flush()
                    current_state = result['state'], result['reason']
                    if now - last_print >= 1.0 or current_state != prior_state:
                        print_state(result)
                        last_print, prior_state = now, current_state
                    status['last_result'] = result
                    if packet and packet.get('status') == 'closed':
                        status['exit_reason'] = 'pose_process_closed'
                        break
                    time.sleep(max(0.0, cfg.robot.loop_period_s - (time.monotonic() - tick)))
            status['completed'] = True
    except KeyboardInterrupt:
        status['exit_reason'] = 'user_interrupt'
    except Exception as exc:
        status['error'] = safe_error(exc)
        print('Read-only preview ended:', json.dumps(status['error']), flush=True)
    finally:
        save_json(out / 'report.json', status)
    print(f'Report: {out / "report.json"}', flush=True)
    return 1 if 'error' in status else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=None, help=f'JSON config path (default: {DEFAULT_CONFIG_PATH})')
    parser.add_argument('--ip', type=robot_address, default=None)
    parser.add_argument('--seconds', type=int, default=0, help='0 waits for Q; otherwise stop after N seconds')
    parser.add_argument('--check', action='store_true', help='Offline import/math check without connection')
    args = parser.parse_args()
    if args.seconds < 0:
        parser.error('seconds must be nonnegative')
    try:
        cfg = load_config(args.config)
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))
    if args.check:
        history = FeedbackHistory()
        history.add(1_000_000_000, 1_010_000_000, np.eye(4))
        history.add(1_050_000_000, 1_060_000_000, np.eye(4))
        np.testing.assert_allclose(history.at(1.03), np.eye(4))
        print('Read-only preview imports, config and interpolation OK; no connection opened.')
        return 0
    require_interactive(parser, 'T/Q')
    return run(args, cfg)


if __name__ == '__main__':
    raise SystemExit(main())
