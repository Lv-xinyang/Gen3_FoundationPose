"""Stationary-arm live target preview. Session/read RPCs only; no movement API."""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

from diagnose_warning import local_connection
from follow_core import inverse, rigid
from preview_state import FeedbackHistory, PreviewState, sdk_pose
from probe import ROOT, output_directory, robot_address, save_json
sys.path.insert(0, str(ROOT / 'upstream'))
from local_json import LatestSnapshot, read_snapshot
from read_state import (BaseClient, BaseCyclicClient, ControlConfigClient, DeviceConfigClient,
                        DeviceManagerClient, VisionConfigClient, RouterClientSendOptions,
                        DiagnosticError, as_dict, read_metadata, safe_error)


class PreviewReader:
    """Small fixed read interface; no arbitrary RPC name or arguments accepted."""
    def __init__(self, router):
        self.router = router
        self.base = BaseClient(router)
        self.cyclic = BaseCyclicClient(router)
        self.options = RouterClientSendOptions()
        self.options.timeout_ms = 1000

    def metadata(self):
        return read_metadata(self.base, DeviceManagerClient(self.router),
                             DeviceConfigClient(self.router), VisionConfigClient(self.router),
                             ControlConfigClient(self.router), self.options)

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
                raise DiagnosticError('Camera settings changed. Run read-state, then restart both preview terminals.')
    for field in ('extrinsics_raw', 'depth_units_option_raw'):
        if current.get(field) is None or current[field] != recorded.get(field):
            raise DiagnosticError('Depth calibration changed. Run read-state, then restart both preview terminals.')


def find_new_run(debug, existing):
    candidates = [path for path in debug.glob("gen3-pose-*")
                  if path not in existing and (path / "pose/latest_pose.json").is_file()]
    if len(candidates) > 1:
        raise DiagnosticError("More than one new pose run; close them and restart this preview.")
    if not candidates:
        return None
    folder = candidates[0]
    settings = json.loads((folder / "pose/run.json").read_text(encoding="utf-8"))
    if (Path(settings["mesh"]).resolve() != (ROOT / "SR300_step_target_M4.stl").resolve()
            or settings["mesh_scale"] != .001 or settings["source"] != "stream"):
        raise DiagnosticError("This preview is configured only for the existing SR300 step target and Gen3 stream.")
    return folder


def print_state(result):
    state = result["state"]
    if state == "PREVIEW_ONLY":
        camera = ", ".join(f"{x:+.1f}" for x in result["center_delta_C_mm"])
        target = ", ".join(f"{x:+.1f}" for x in result["target_delta_B_mm"])
        xyz = np.array(result["T_B_G_target_nominal"])[:3, 3] * 1000
        xyz_text = ", ".join(f"{x:.1f}" for x in xyz)
        print(f"READ ONLY | dC mm [{camera}] | dTCP(base) mm [{target}] | "
              f"target XYZ mm [{xyz_text}] | rot {result['target_rotation_delta_deg']:.1f} deg | "
              f"receipt age {result['receipt_age_ms']:.0f} ms", flush=True)
    else:
        print(f"READ ONLY | {state} | {result['reason']}", flush=True)
        if state == 'REFERENCE_SET':
            print(f"Taught distances to PART CENTER: camera {result['reference_camera_to_center_m']*100:.1f} cm; "
                  f"nominal TCP {result['reference_tcp_to_center_m']*100:.1f} cm. "
                  "These are not gripper-to-surface clearance measurements.", flush=True)
        if result['reason'] in ('ARM_MOVED_RESTART_PREVIEW', 'ARM_NOT_IDLE_RESTART_PREVIEW',
                                'ROBOT_ALERT_RESTART_PREVIEW', 'INVALID_ROBOT_FEEDBACK'):
            print('Robot reset does not reset this preview. Once stationary/idle and alert-free, '
                  'press R here to reset the LOCAL reference, then wait for READY_TO_TEACH and press T. '
                  'R sends no robot command.', flush=True)


def run(args):
    import msvcrt
    out = output_directory(prefix="follow-live")
    debug = ROOT / "upstream/debug"
    existing = set(debug.glob("gen3-pose-*"))
    start_ns = time.monotonic_ns()
    status = dict(read_only=True, motion_enabled=False, validated_for_motion=False,
                  started_monotonic_ns=start_ns, robot_ip=args.ip, feedback_samples=0,
                  limitations=["Nominal mounting geometry; independent calibration is pending.",
                               "Image receipt time and feedback request/receive midpoint are approximate, not exposure synchronization.",
                               "Stationary arm only. Geometry passing does not establish tracking correctness."])
    mount_config = json.loads((Path(__file__).parent / "config/nominal_mount.json").read_text())
    status["mount_reference"] = mount_config
    print(f"Read-only preview report: {out}", flush=True)
    save_json(out / "report.json", status)
    pose_run = None
    try:
        with local_connection(args.ip, status) as router:
            reader = PreviewReader(router)
            metadata = reader.metadata()
            save_json(out / "metadata.json", metadata)
            tool = metadata.get("tool_configuration", {}).get("tool_transform")
            if not tool:
                raise DiagnosticError("Current tool configuration is unavailable.")
            mount = inverse(sdk_pose(tool, prefix="")) @ rigid(mount_config["T_E_C"])
            preview = PreviewState(mount, start_ns)
            print("Authenticated. Keep arm stationary; no motion commands exist in this program.", flush=True)
            print("Open a SECOND PowerShell at the project folder and run:", flush=True)
            print("  .\\run_gen3.ps1 pose -RunArgs @('--publish-pose')", flush=True)
            print("After the box fits the part: focus THIS terminal, press T to set the reference.", flush=True)
            print("After an accidental controller movement: keep the arm still, press R here, then T when ready. R only resets this preview.", flush=True)
            print("Q exits this reader. Camera window Q exits the pose process separately.", flush=True)
            last_print, last_discovery, prior_state = 0., 0., None
            began = time.monotonic()
            with (out / "feedback.jsonl").open("w", encoding="utf-8") as feedback_log, \
                    (out / "targets.jsonl").open("w", encoding="utf-8") as target_log:
                while not args.seconds or time.monotonic() - began < args.seconds:
                    tick = time.monotonic()
                    key = msvcrt.getwch().lower() if msvcrt.kbhit() else None
                    if key == "q":
                        status["exit_reason"] = "user_q"
                        break
                    if status.get("router_errors") or status.get("connection_timeout_observed"):
                        raise DiagnosticError("Robot connection failed; restart after checking the link.")
                    request_ns, receive_ns, raw = reader.feedback()
                    preview.feedback(request_ns, receive_ns, raw)
                    status["feedback_samples"] += 1
                    feedback_log.write(json.dumps(dict(host_request_monotonic_ns=request_ns,
                        host_receive_monotonic_ns=receive_ns, feedback=raw)) + "\n")
                    feedback_log.flush()
                    now = time.monotonic()
                    if pose_run is None and now - last_discovery >= .5:
                        pose_run = find_new_run(debug, existing)
                        last_discovery = now
                        if pose_run:
                            snapshot = json.loads((pose_run / 'input/calibration_snapshot.json').read_text(encoding='utf-8'))
                            validate_calibration(snapshot, metadata, args.ip)
                            status["pose_run"] = str(pose_run)
                            print(f"Attached to new pose run: {pose_run.name}", flush=True)
                    packet = read_packet(pose_run / "pose/latest_pose.json") if pose_run else None
                    result = (preview.rebaseline(now) if key == 'r' else
                              preview.evaluate(packet, now, teach=key == "t"))
                    # Retain the exact packet even while paused, so later review
                    # can distinguish robot-state locks from pose age/geometry.
                    target_log.write(json.dumps(dict(host_monotonic_ns=time.monotonic_ns(),
                                                     pose_packet=packet, **result), allow_nan=False) + "\n")
                    target_log.flush()
                    current_state = result["state"], result["reason"]
                    if now - last_print >= 1 or current_state != prior_state:
                        print_state(result)
                        last_print, prior_state = now, current_state
                    status["last_result"] = result
                    if packet and packet.get("status") == "closed":
                        status["exit_reason"] = "pose_process_closed"
                        break
                    time.sleep(max(0, .05 - (time.monotonic() - tick)))
            status["completed"] = True
    except KeyboardInterrupt:
        status["exit_reason"] = "user_interrupt"
    except Exception as exc:
        status["error"] = safe_error(exc)
        print("Read-only preview ended:", json.dumps(status["error"]), flush=True)
    finally:
        save_json(out / "report.json", status)
    print(f"Report: {out / 'report.json'}", flush=True)
    return 1 if "error" in status else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ip", type=robot_address, default="192.168.1.10")
    parser.add_argument("--seconds", type=int, default=0, help="0 waits for Q; otherwise stop after this many seconds")
    parser.add_argument("--check", action="store_true", help="Offline import/math check without credentials or a connection")
    args = parser.parse_args()
    if args.seconds < 0:
        parser.error("seconds must be nonnegative")
    if args.check:
        history = FeedbackHistory()
        history.add(1_000_000_000, 1_010_000_000, np.eye(4))
        history.add(1_050_000_000, 1_060_000_000, np.eye(4))
        np.testing.assert_allclose(history.at(1.03), np.eye(4))
        print("Read-only preview imports and interpolation OK; no connection opened.")
        return 0
    if sys.platform != "win32" or not sys.stdin.isatty():
        parser.error("Run in a local interactive Windows PowerShell for private login and T/Q keys.")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
