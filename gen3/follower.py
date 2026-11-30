"""Gen3 7-DOF pose follower with SE(3) One-Euro filtering and constrained QP-IK.

Default is read-only; pass --execute to enable sending SendJointSpeedsCommand
after pressing T (teach) and G (go).

Speed limits default to the robot firmware's current soft_limits (read at
startup from Kortex). Optional software overrides can be set in
gen3/config/follow_config.json or via CLI flags.
"""
import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import time

import numpy as np

from config import (DEFAULT_CONFIG_PATH, FollowConfig, load_config,
                    resolve_control_limits)
from diagnose_warning import local_connection
from follow_controller import FollowController, ObservationError, PoseLostError
from follow_preview import LatestSnapshot, find_new_run, validate_calibration
from geometry_control import invert_se3, pose_error, validate_se3
from kinematics import kortex_joint_speeds_message
from motion_test import TrialRobot
from motion_trial import stop_robot, validate_configuration
from platform_io import getwch, kbhit, launcher_hint, require_interactive, start_keyboard
from preview_state import sdk_pose
from probe import ROOT, output_directory, robot_address, save_json
from read_state import DiagnosticError, detailed_error as safe_error


class Gen3RobotClient(TrialRobot):
    """Kortex adapter sending 7-DOF joint speed commands bounded by resolved firmware/software limits."""

    def __init__(self, router, limits, robot_cfg=None, audit=None):
        super().__init__(router, audit, robot_cfg=robot_cfg)
        self.limits = limits

    def send_decision(self, command):
        msg = kortex_joint_speeds_message(
            command.joint_speeds_deg_s,
            self.limits.joint_speed_limits_deg_s,
        )
        self.base.SendJointSpeedsCommand(msg, options=self.motion_options)


class FollowerSession:
    """Control-loop orchestration shared by real runs and offline simulation."""

    def __init__(self, io, state, execute, log, status, *, clock=time.monotonic):
        self.io = io
        self.state = state
        self.execute = execute
        self.log = log
        self.status = status
        self.clock = clock
        self.stop_needed = False
        self.waiting_relocalize = False
        self.comm_error_ticks = 0
        self.comm_error_since = None
        status.update(command_attempts=0, commands_returned=0, stops=[], comm_glitches=0)

    @staticmethod
    def _is_transient_comm_error(exc):
        """Return True for transient transport/RPC timeouts, False for real robot faults."""
        if isinstance(exc, (DiagnosticError, ValueError, KeyError, TypeError)):
            return False
        if isinstance(exc, (TimeoutError, OSError, ConnectionError)):
            return True
        name = type(exc).__name__.lower()
        msg = str(exc).lower()
        return ('timeout' in name or 'timeout' in msg or 'transport' in name or 'disconnected' in msg)

    def _handle_transient_comm_error(self, exc, stage):
        now = self.clock()
        if self.comm_error_since is None:
            self.comm_error_since = now
        self.comm_error_ticks += 1
        self.status['comm_glitches'] = self.status.get('comm_glitches', 0) + 1
        robot_cfg = self.state.config.robot
        elapsed = now - self.comm_error_since
        if elapsed > robot_cfg.comm_recovery_timeout_s:
            self.waiting_relocalize = False
            raise DiagnosticError(
                f'Robot communication lost during {stage} for {elapsed:.1f}s '
                f'(> {robot_cfg.comm_recovery_timeout_s:g}s): {type(exc).__name__}'
            ) from exc

        if self.comm_error_ticks <= robot_cfg.comm_glitch_grace_ticks:
            self.log(dict(kind='robot_comm_glitch', stage=stage, ticks=self.comm_error_ticks,
                          elapsed_s=elapsed, error=safe_error(exc)))
            return True

        # Sustained drop (> grace ticks): safely pause motion without exiting process
        if self.state.active or self.stop_needed:
            self.waiting_relocalize = False
            self.state.pause('ROBOT_COMM_INTERRUPTED')
            if self.execute and self.stop_needed:
                self.stop_needed = False
                try:
                    self.io.stop()
                except Exception:
                    pass
            print(f'PAUSED: ROBOT_COMM_INTERRUPTED ({stage}); retrying connection for up to '
                  f'{robot_cfg.comm_recovery_timeout_s:g}s...', flush=True)
        self.log(dict(kind='robot_comm_interrupted', stage=stage, ticks=self.comm_error_ticks,
                      elapsed_s=elapsed, error=safe_error(exc)))
        return True

    def stop(self, reason, *, wait_relocalize=False):
        was_active = self.state.active or self.waiting_relocalize
        will_wait = bool(wait_relocalize and was_active and self.state.config.control.auto_resume_on_relocalize)
        self.waiting_relocalize = will_wait
        self.state.pause(reason)
        self.status['last_state'] = dict(active=False, reason=reason, waiting_relocalize=will_wait)
        if self.execute and self.stop_needed:
            self.stop_needed = False
            result = stop_robot(self.io, self.log, clock=self.clock)
            self.status['stops'].append(dict(reason=reason, **result))
            if not result['stop_rpc_returned']:
                raise DiagnosticError('Stop RPC failed. Use the physical E-stop if the arm is moving.')
            if was_active and reason not in ('USER_EXIT', 'SESSION_EXIT'):
                hint = ('Waiting for vision auto-relocalization (P cancels).'
                        if will_wait else 'Press G to resume when ready.')
                print(f'PAUSED: {reason}. Stop sent. {hint}', flush=True)

    def tick(self, packet, key=None):
        if key in ('t', 'r'):
            self.waiting_relocalize = False
        if key in ('p', ' ', 'q', '\x1b'):
            self.stop('USER_PAUSE' if key in ('p', ' ') else 'USER_EXIT')
            return key not in ('q', '\x1b')
        if self.status.get('router_errors'):
            self.waiting_relocalize = False
            raise DiagnosticError('Robot connection health changed.')

        try:
            sample = self.io.feedback()
        except Exception as exc:
            if self._is_transient_comm_error(exc):
                return self._handle_transient_comm_error(exc, 'feedback')
            raise

        try:
            self.state.feedback(sample, self.clock())
        except (DiagnosticError, ObservationError) as exc:
            self.waiting_relocalize = False
            self.status['rejected_feedback'] = dict(error=safe_error(exc), **sample)
            raise

        if self.comm_error_ticks > 0:
            prev_ticks = self.comm_error_ticks
            self.comm_error_ticks = 0
            self.comm_error_since = None
            self.status.pop('connection_timeout_observed', None)
            self.log(dict(kind='robot_comm_recovered', missed_ticks=prev_ticks))
            if prev_ticks > self.state.config.robot.comm_glitch_grace_ticks:
                print('Robot communication restored (faults=0). Press G to resume.', flush=True)

        if callable(packet):
            packet = packet()
        row = dict(kind='follow_tick', **sample, pose_packet=packet, key=key,
                   warnings=self.state.warnings)
        self.status['telemetry'] = {}
        source = packet.get('source') if isinstance(packet, dict) else None
        stamp = source.get('older_host_receive_ns') if isinstance(source, dict) else None
        if type(stamp) is int:
            row['receipt_age_ms'] = (self.clock() - stamp / 1e9) * 1000.0
            self.status['telemetry']['receipt_age_ms'] = row['receipt_age_ms']

        try:
            observation = self.state.process_observation(packet, self.clock())
        except DiagnosticError:
            self.waiting_relocalize = False
            raise
        except PoseLostError as exc:
            self.stop(str(exc), wait_relocalize=key not in ('t', 'r'))
            if key in ('t', 'g'):
                self.key_result(key, False, str(exc))
            self.log(dict(row, state='WAITING_RELOCALIZE' if self.waiting_relocalize else 'PAUSED',
                          reason=str(exc)))
            return True
        except ObservationError as exc:
            self.stop(str(exc))
            if key in ('t', 'g'):
                self.key_result(key, False, str(exc))
            self.log(dict(row, state='PAUSED', reason=str(exc)))
            return True

        row.update(
            frame=observation['frame'],
            T_B_P=observation['part'].tolist(),
            T_B_P_raw=observation['raw_part'].tolist(),
            target=observation['target'].tolist() if observation['target'] is not None else None,
            depth_source=observation['depth_source'],
            center_depth_m=observation['center_C_m'][2],
            receipt_age_ms=(self.clock() - observation['observation_at']) * 1000.0,
        )
        if observation['target'] is not None:
            dp, dr = pose_error(observation['target'], self.state.current)
            row.update(
                position_error_xyz_mm=(dp * 1000.0).tolist(),
                position_error_mm=float(np.linalg.norm(dp) * 1000.0),
                orientation_error_deg=float(np.rad2deg(np.linalg.norm(dr))),
            )
        self.status['telemetry'] = {
            k: row[k] for k in (
                'frame', 'receipt_age_ms', 'position_error_mm', 'position_error_xyz_mm',
                'orientation_error_deg', 'depth_source', 'center_depth_m', 'warnings',
            ) if k in row
        }

        if key == 't':
            try:
                reference = self.state.set_target_offset()
                self.status['reference'] = reference
                self.log(dict(kind='reference', **reference))
                self.key_result(key, True, 'REFERENCE_SET_PRESS_G')
                print(f"Reference set: camera->center {reference['camera_to_center_m']*100:.1f} cm; "
                      f"TCP->center {reference['tcp_to_center_m']*100:.1f} cm. Press G to follow.", flush=True)
            except ObservationError as exc:
                self.state.reason = str(exc)
                self.key_result(key, False, str(exc))

        if key == 'g' and self.state.active:
            self.key_result(key, True, 'ALREADY_FOLLOWING')
        if key == 'g' and not self.state.active:
            try:
                self.state.enable(self.clock())
                self.waiting_relocalize = False
                self.stop_needed = self.execute
                self.key_result(key, True, 'FOLLOWING' if self.execute else 'DRY_RUN')
                self.log(dict(row, state='ENABLED' if self.execute else 'DRY_RUN_ENABLED'))
                return True
            except ObservationError as exc:
                self.state.reason = str(exc)
                self.key_result(key, False, str(exc))

        if self.waiting_relocalize and not self.state.active:
            self.waiting_relocalize = False
            try:
                self.state.enable(self.clock())
                self.stop_needed = self.execute
                self.log(dict(row, state='AUTO_RESUMED_AFTER_RELOCALIZE'))
                print('Vision re-locked target. Auto-resuming follow.', flush=True)
                return True
            except ObservationError as exc:
                self.state.reason = str(exc)

        if self.state.active:
            try:
                cmd = self.state.compute_command(self.clock())
            except ObservationError as exc:
                self.stop(str(exc))
                self.log(dict(row, state='PAUSED', reason=str(exc)))
                return True
            qp = cmd.qp
            if qp.holding_unreachable:
                run_state = 'HOLDING_UNREACHABLE' if self.execute else 'DRY_RUN_HOLDING'
            elif qp.boundary_sliding:
                run_state = 'BOUNDARY_SLIDING' if self.execute else 'DRY_RUN'
            else:
                run_state = 'FOLLOWING' if self.execute else 'DRY_RUN'
            row.update(
                state=run_state,
                joint_speeds_deg_s=cmd.joint_speeds_deg_s.tolist(),
                desired_linear_m_s=cmd.desired_linear_m_s.tolist(),
                desired_angular_deg_s=np.rad2deg(cmd.desired_angular_rad_s).tolist(),
                linear_m_s=cmd.linear_m_s.tolist(),
                angular_deg_s=np.rad2deg(cmd.angular_rad_s).tolist(),
                boundary_sliding=qp.boundary_sliding,
                spatial_limited=qp.spatial_limited,
                holding_unreachable=qp.holding_unreachable,
                reachability_reason=qp.reachability_reason,
                nearest_joint=qp.nearest_joint,
                nearest_margin_deg=qp.nearest_margin_deg,
                manipulability=qp.manipulability,
            )
            self.status['telemetry'].update(
                boundary_sliding=qp.boundary_sliding,
                spatial_limited=qp.spatial_limited,
                holding_unreachable=qp.holding_unreachable,
                reachability_reason=qp.reachability_reason,
                nearest_joint=qp.nearest_joint,
                nearest_margin_deg=qp.nearest_margin_deg,
                manipulability=qp.manipulability,
            )
            self.log(row)
            if self.execute:
                self.stop_needed = True
                self.status['command_attempts'] += 1
                try:
                    self.io.send_decision(cmd)
                except Exception as exc:
                    if self._is_transient_comm_error(exc):
                        return self._handle_transient_comm_error(exc, 'send_command')
                    raise
                self.status['commands_returned'] += 1
        else:
            self.log(dict(row, state='READY_TO_TEACH' if self.state.offset is None else 'PAUSED',
                          reason=self.state.reason))
        return True

    def key_result(self, key, accepted, reason):
        result = dict(key=key.upper(), accepted=accepted, reason=reason, at_s=self.clock())
        self.status['last_key_result'] = result
        self.log(dict(kind='key_result', **result))
        print(f'{key.upper()} {"ACCEPTED" if accepted else "REJECTED"}: {reason}', flush=True)


def _print_startup_summary(cfg, limit_summary, fk_check, execute):
    eff = limit_summary['effective']
    fw = limit_summary['robot_firmware_limits']
    ov = limit_summary['software_overrides']
    print('Startup checks complete. ' +
          ('MOTION ENABLED BY G (--execute).' if execute else 'READ ONLY (omit --execute): no motion commands sent.'),
          flush=True)
    print(f'Controller: 7-DOF constrained QP-IK (SendJointSpeedsCommand) | mode={cfg.control.follow_mode} | '
          f'loop={cfg.robot.loop_period_s*1000:g} ms | gains: pos {cfg.control.position_gain:g}/s, '
          f'rot {cfg.control.rotation_gain:g}/s | ff={cfg.control.feedforward_gain:g}', flush=True)
    print(f'SE(3) One-Euro filter: pos={cfg.control.filter_min_cutoff_pos_hz} Hz (beta={cfg.control.filter_beta_pos:g}), '
          f'rot={cfg.control.filter_min_cutoff_rot_hz} Hz (beta={cfg.control.filter_beta_rot:g}) | '
          f'camera_latency={cfg.observation.camera_latency_s*1000:g} ms', flush=True)
    print(f'Deadzone & reachability guard: enabled={cfg.control.enable_reachability_guard} | '
          f'stop_margin={cfg.control.limit_stop_margin_deg:g} deg (braking_scale={cfg.control.braking_accel_scale:g}) | '
          f'reach_margin={cfg.control.reach_safety_margin_m*100:g} cm | base_radius={cfg.control.min_base_radius_m*100:g} cm | '
          f'min_z={cfg.control.min_z_m}', flush=True)
    print(f'FK model verification vs live robot: pos diff {fk_check["pos_error_mm"]:.2f} mm, '
          f'rot diff {fk_check["rot_error_deg"]:.2f} deg', flush=True)
    if fw:
        print(f'Robot firmware limits: Cartesian {fw["linear_m_s"]:g} m/s & {fw["angular_deg_s"]:g} deg/s '
              f'({fw["source"]}); joints min={min(fw["joint_speed_limits_deg_s"]):g} deg/s '
              f'({fw["joint_limits_source"]})', flush=True)
    print(f'Software overrides: linear={ov["linear_speed_limit_m_s"]}, angular={ov["angular_speed_limit_deg_s"]}, '
          f'joint={ov["joint_speed_limit_deg_s"]}, accel={ov["linear_accel_limit_m_s2"]} m/s^2 / '
          f'{ov["angular_accel_limit_deg_s2"]} deg/s^2', flush=True)
    print(f'Effective limits: linear {eff["linear_speed_m_s"]:g} m/s ({eff["linear_speed_source"]}), '
          f'angular {eff["angular_speed_deg_s"]:g} deg/s ({eff["angular_speed_source"]}), '
          f'joints min={min(eff["joint_speed_limits_deg_s"]):g} deg/s ({eff["joint_speed_source"]})', flush=True)
    for note in limit_summary['clamped_by_robot_firmware']:
        print(f'NOTE: {note}', flush=True)
    print('Use a SECOND terminal: ' + launcher_hint('pose', '--publish-pose'), flush=True)
    print('Keys: T teach | G start/resume | P/SPACE pause | R wait for new pose run | Q/Esc exit', flush=True)


def run(cfg, execute):
    out = output_directory(prefix='follow-demo')
    debug = ROOT / 'upstream/debug'
    existing = set(debug.glob('gen3-pose-*'))
    start_ns = time.monotonic_ns()
    status = dict(robot_ip=cfg.robot.ip, execute=execute, config=cfg.to_dict(),
                  started_monotonic_ns=start_ns)
    mount_config = json.loads((Path(__file__).parent / 'config/nominal_mount.json').read_text(encoding='utf-8'))
    status['mount_reference'] = mount_config
    print(f'Report: {out / "report.json"}', flush=True)
    save_json(out / 'report.json', status)

    bounds_m, center_m = cfg.object.resolve_geometry(ROOT)
    try:
        with (out / 'events.jsonl').open('w', encoding='utf-8') as events:
            def log(row):
                events.write(json.dumps(dict(row, logged_s=time.monotonic()), allow_nan=False) + '\n')
                events.flush()

            with local_connection(cfg.robot.ip, status) as router:
                probe_io = TrialRobot(router, log, robot_cfg=cfg.robot)
                robot_config = probe_io.configuration()
                save_json(out / 'configuration.json', robot_config)
                robot_limits = validate_configuration(robot_config)
                control_limits, limit_summary = resolve_control_limits(cfg.control, robot_limits)
                status['limit_resolution'] = limit_summary
                status['effective_control_limits'] = asdict(control_limits)

                io = Gen3RobotClient(router, control_limits, robot_cfg=cfg.robot, audit=log)
                tool_dict = robot_config['metadata']['tool_configuration']['tool_transform']
                tool_tf = sdk_pose(tool_dict, prefix='')
                mount = invert_se3(tool_tf) @ validate_se3(mount_config['T_E_C'])
                state = FollowController(
                    mount, start_ns, cfg, control_limits,
                    bounds_m=bounds_m, center_m=center_m, tool_transform=tool_tf,
                )

                # Startup FK cross-check against real robot feedback
                init_sample = io.feedback()
                state.feedback(init_sample, time.monotonic())
                fk_check = state.kinematics.verify_fk(state.joints_deg, state.current)
                status['fk_verification'] = fk_check
                if fk_check['pos_error_mm'] > 50.0 or fk_check['rot_error_deg'] > 15.0:
                    raise DiagnosticError(
                        f'Gen3 URDF FK diverges from live robot feedback ({fk_check}); check tool_transform or model.')

                session = FollowerSession(io, state, execute, log, status)
                try:
                    _print_startup_summary(cfg, limit_summary, fk_check, execute)
                    pose_run = None
                    pose_reader = None
                    discovery_at = print_at = 0.0
                    previous = None
                    start_keyboard()
                    while True:
                        tick = time.monotonic()
                        key = getwch().lower() if kbhit() else None
                        if key == 'r':
                            session.stop('MANUAL_TRACKING_RESET')
                            state.reset_tracking(time.monotonic())
                            existing = set(debug.glob('gen3-pose-*'))
                            pose_run = pose_reader = None
                            log(dict(kind='manual_tracking_reset', reference_preserved=state.offset is not None))
                            print('Offset preserved. Restart terminal B and select the part again; press G to resume.',
                                  flush=True)
                        if pose_run is None and tick - discovery_at >= 0.5:
                            pose_run = find_new_run(debug, existing)
                            discovery_at = tick
                            if pose_run:
                                snapshot = json.loads((pose_run / 'input/calibration_snapshot.json').read_text(encoding='utf-8'))
                                validate_calibration(snapshot, robot_config['metadata'], cfg.robot.ip)
                                run_meta = json.loads((pose_run / 'pose/run.json').read_text(encoding='utf-8'))
                                if 'mesh' in run_meta and 'mesh_scale' in run_meta:
                                    b, c = cfg.object.resolve_geometry(
                                        ROOT, mesh_override=run_meta['mesh'], scale_override=run_meta['mesh_scale'])
                                    state.set_object_geometry(b, c)
                                status['pose_run'] = str(pose_run)
                                pose_reader = LatestSnapshot(pose_run / 'pose/latest_pose.json')
                                print(f'Pose input attached: {pose_run.name}', flush=True)
                        packet = pose_reader.read if pose_reader else None
                        keep_going = session.tick(packet, key)
                        if pose_reader:
                            status['pose_channel'] = dict(read_failures=pose_reader.read_failures,
                                                          last_error=pose_reader.last_error)
                        status['last_state'] = dict(active=state.active, reason=state.reason)
                        if not keep_going:
                            status['outcome'] = 'user_exit'
                            break
                        view = (state.active, state.reason, state.offset is not None, session.waiting_relocalize)
                        if tick - print_at >= 1.0 or view != previous:
                            t = status.get('telemetry', {})
                            if session.waiting_relocalize:
                                label = 'WAITING_RELOCALIZE'
                                hint = 'auto-resume on vision re-lock (P cancels)'
                            elif state.active and t.get('holding_unreachable'):
                                label = 'HOLDING_UNREACHABLE' if execute else 'DRY_RUN_HOLDING'
                                hint = f'{t.get("reachability_reason", "UNREACHABLE")} (auto-resumes in safe zone)'
                            elif state.active and t.get('boundary_sliding'):
                                label = 'BOUNDARY_SLIDING' if execute else 'DRY_RUN_SLIDING'
                                hint = f'J{t.get("nearest_joint", "?")} {t.get("nearest_margin_deg", 0):.1f} deg'
                            else:
                                label = ('FOLLOWING' if execute else 'DRY_RUN') if state.active else 'PAUSED'
                                hint = 'T ready' if state.offset is None else (state.enable_blocker() or 'G ready')
                            age = f'{t["receipt_age_ms"]:.0f} ms' if 'receipt_age_ms' in t else 'n/a'
                            j_txt = (f' | J{t["nearest_joint"]} margin {t["nearest_margin_deg"]:.1f} deg'
                                     if 'nearest_joint' in t else '')
                            warn_txt = f' | warnings {len(t["warnings"])}' if t.get('warnings') else ''
                            print(f'{label} | {state.reason} | {hint} | age {age} | '
                                  f'err {t.get("position_error_mm", 0):.1f} mm / {t.get("orientation_error_deg", 0):.1f} deg | '
                                  f'Z {t.get("depth_source", "n/a")} {t.get("center_depth_m", 0)*100:.1f} cm'
                                  f'{j_txt} | cmds {status["commands_returned"]}{warn_txt}', flush=True)
                            previous, print_at = view, tick
                        time.sleep(max(0.0, cfg.robot.loop_period_s - (time.monotonic() - tick)))
                except BaseException as exc:
                    status['control_exit_reason'] = safe_error(exc)
                    raise
                finally:
                    session.stop('SESSION_EXIT')
    except KeyboardInterrupt:
        status['outcome'] = 'user_interrupt'
    except Exception as exc:
        status['error'] = safe_error(exc)
        print('Follow demo ended:', json.dumps(status['error']), flush=True)
    finally:
        save_json(out / 'report.json', status)
    print(f'Velocity command attempts: {status.get("command_attempts", 0)}', flush=True)
    print(f'Report: {out / "report.json"}', flush=True)
    return 1 if 'error' in status else 0


def build_config_from_args(args):
    cfg = load_config(args.config)
    robot = cfg.robot
    control = cfg.control
    obs = cfg.observation

    if args.ip is not None:
        robot = replace(robot, ip=args.ip)
    if args.loop_period_s is not None:
        robot = replace(robot, loop_period_s=args.loop_period_s)

    ctrl_updates = {}
    if args.follow_mode is not None:
        ctrl_updates['follow_mode'] = args.follow_mode
    if args.position_gain is not None:
        ctrl_updates['position_gain'] = args.position_gain
    if args.rotation_gain is not None:
        ctrl_updates['rotation_gain'] = args.rotation_gain
    if args.position_deadband_mm is not None:
        ctrl_updates['position_deadband_m'] = args.position_deadband_mm / 1000.0
    if args.rotation_deadband_deg is not None:
        ctrl_updates['rotation_deadband_deg'] = args.rotation_deadband_deg
    if args.speed_mm_s is not None:
        ctrl_updates['linear_speed_limit_m_s'] = args.speed_mm_s / 1000.0
    if args.angular_deg_s is not None:
        ctrl_updates['angular_speed_limit_deg_s'] = args.angular_deg_s
    if getattr(args, 'joint_speed_deg_s', None) is not None:
        ctrl_updates['joint_speed_limit_deg_s'] = args.joint_speed_deg_s
    if args.accel_mm_s2 is not None:
        ctrl_updates['linear_accel_limit_m_s2'] = args.accel_mm_s2 / 1000.0
    if args.angular_accel_deg_s2 is not None:
        ctrl_updates['angular_accel_limit_deg_s2'] = args.angular_accel_deg_s2
    if args.image_age_ms is not None:
        ctrl_updates['observation_timeout_s'] = args.image_age_ms / 1000.0
    if getattr(args, 'feedforward_gain', None) is not None:
        ctrl_updates['feedforward_gain'] = args.feedforward_gain
    if getattr(args, 'no_auto_resume', False):
        ctrl_updates['auto_resume_on_relocalize'] = False
    if ctrl_updates:
        control = replace(control, **ctrl_updates)

    obs_updates = {}
    if args.no_depth_correction:
        obs_updates['use_depth_correction'] = False
    if getattr(args, 'camera_latency_ms', None) is not None:
        obs_updates['camera_latency_s'] = args.camera_latency_ms / 1000.0
    if obs_updates:
        obs = replace(obs, **obs_updates)

    return FollowConfig(robot=robot, object=cfg.object, control=control, observation=obs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=None,
                        help=f'JSON config path (default: {DEFAULT_CONFIG_PATH})')
    parser.add_argument('--ip', type=robot_address, default=None)
    parser.add_argument('--execute', action='store_true', help='Enable real motion commands after T and G')
    parser.add_argument('--check', action='store_true', help='Offline imports, config, QP-IK, and Kortex message check only')
    parser.add_argument('--simulate', action='store_true', help='Offline 7-DOF closed-loop simulation; no robot connection')
    parser.add_argument('--follow-mode', choices=('position', 'pose'), default=None)
    parser.add_argument('--loop-period-s', type=float, default=None, help='Control loop period in seconds')
    parser.add_argument('--speed-mm-s', type=float, default=None,
                        help='Optional software linear speed cap in mm/s (omit to use robot firmware soft_limits)')
    parser.add_argument('--angular-deg-s', type=float, default=None,
                        help='Optional software angular speed cap in deg/s (omit to use robot firmware soft_limits)')
    parser.add_argument('--joint-speed-deg-s', type=float, default=None,
                        help='Optional software joint speed cap in deg/s (omit to use robot firmware soft_limits)')
    parser.add_argument('--accel-mm-s2', type=float, default=None,
                        help='Optional software linear acceleration cap in mm/s^2')
    parser.add_argument('--angular-accel-deg-s2', type=float, default=None,
                        help='Optional software angular acceleration cap in deg/s^2')
    parser.add_argument('--position-gain', type=float, default=None, help='Position P gain (1/s)')
    parser.add_argument('--rotation-gain', type=float, default=None, help='Rotation P gain (1/s)')
    parser.add_argument('--position-deadband-mm', type=float, default=None, help='Position deadband (mm)')
    parser.add_argument('--rotation-deadband-deg', type=float, default=None, help='Rotation deadband (deg)')
    parser.add_argument('--feedforward-gain', type=float, default=None, help='Object velocity feedforward gain (default 0)')
    parser.add_argument('--camera-latency-ms', type=float, default=None, help='RTSP exposure-to-receive latency compensation (ms)')
    parser.add_argument('--image-age-ms', type=float, default=None, help='Max image age timeout (ms)')
    parser.add_argument('--no-depth-correction', action='store_true', help='Use raw FoundationPose T_C_O without depth patch correction')
    parser.add_argument('--no-auto-resume', action='store_true', help='Require manual G after vision re-localizes a lost target')
    args = parser.parse_args()

    try:
        cfg = build_config_from_args(args)
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))

    if args.simulate:
        if args.execute:
            parser.error('--simulate cannot be combined with --execute')
        from offline_sim import simulate
        return simulate(config=cfg)

    if args.check:
        limits, _ = resolve_control_limits(cfg.control, robot_limits=None)
        msg = kortex_joint_speeds_message([0.0, 1.0, 0.0, -1.0, 0.0, 0.0, 0.0], limits.joint_speed_limits_deg_s)
        assert len(msg.joint_speeds) == 7 and hasattr(Gen3RobotClient, 'send_decision')
        print(f'{cfg.control.follow_mode} 7-DOF QP-IK imports, config and Kortex JointSpeeds message OK. No robot connection opened.')
        return 0

    require_interactive(parser, 'T/G/P/Q')
    return run(cfg, args.execute)


if __name__ == '__main__':
    raise SystemExit(main())
