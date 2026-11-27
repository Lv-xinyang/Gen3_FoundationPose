"""Offline executable integration scenario. Never creates a network transport."""
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from config import FollowConfig, RobotTwistLimits, resolve_control_limits
from follow_core import inverse, kortex_twist_message, pose_error
from follow_demo import FollowSession
from follow_preview import LatestSnapshot
from follow_state import FollowState
from pose_output import PosePublisher
from probe import ROOT, output_directory, save_json
from rgbd_stream import SourceFrameId

DEFAULT_SIM_ROBOT_LIMITS = RobotTwistLimits(
    linear_m_s=0.5,
    angular_deg_s=60.0,
    source='simulated_robot_soft_limits:CARTESIAN_JOYSTICK',
)


class VirtualRobot:
    def __init__(self, control_limits):
        self.now = 10.0
        self.connection_id = 16
        self.commanded = False
        self.pose = np.eye(4)
        self.pose[:3, 3] = [0.2, 0.1, 0.4]
        self.linear = np.zeros(3)
        self.angular = np.zeros(3)
        self.limits = control_limits
        self.stop_count = 0

    def clock(self):
        return self.now

    def sleep(self, seconds):
        self.pose[:3, 3] += self.linear * seconds
        self.pose[:3, :3] = Rotation.from_rotvec(self.angular * seconds).as_matrix() @ self.pose[:3, :3]
        self.now += seconds

    def feedback(self):
        banks = dict(fault_bank_a=0, fault_bank_b=0, warning_bank_a=0, warning_bank_b=0)
        base = dict(banks,
                    active_state='ARMSTATE_SERVOING_MANUALLY_CONTROLLED' if self.commanded else 'ARMSTATE_SERVOING_READY',
                    active_state_connection_identifier=16 if self.commanded else 15)
        angles = Rotation.from_matrix(self.pose[:3, :3]).as_euler('xyz', degrees=True)
        for i, axis in enumerate('xyz'):
            base['tool_pose_' + axis] = float(self.pose[i, 3])
            base['tool_pose_theta_' + axis] = float(angles[i])
            base['tool_twist_linear_' + axis] = float(self.linear[i])
            base['tool_twist_angular_' + axis] = float(np.rad2deg(self.angular[i]))
        return dict(request_s=self.now - 0.001, receive_s=self.now,
                    feedback=dict(base=base, actuators=[dict(banks, position=0.0, velocity=0.0, torque=0.0) for _ in range(7)]))

    def send_decision(self, decision):
        msg = kortex_twist_message(decision, self.limits)
        self.linear = np.array([getattr(msg.twist, 'linear_' + a) for a in 'xyz'])
        self.angular = np.deg2rad([getattr(msg.twist, 'angular_' + a) for a in 'xyz'])
        self.commanded = True

    def stop(self):
        self.commanded = True
        self.stop_count += 1
        self.linear[:] = 0
        self.angular[:] = 0


def simulate(directory=None, config=None, robot_limits=None):
    out = Path(directory) if directory else output_directory(prefix='follow-simulation')
    out.mkdir(parents=True, exist_ok=True)
    cfg = config or FollowConfig()
    fw_limits = robot_limits or DEFAULT_SIM_ROBOT_LIMITS
    control_limits, limit_summary = resolve_control_limits(cfg.control, fw_limits)
    bounds_m, center_m = cfg.object.resolve_geometry(ROOT)

    io = VirtualRobot(control_limits)
    state = FollowState(np.eye(4), 0, cfg, control_limits, bounds_m=bounds_m, center_m=center_m)
    status = dict(
        simulated=True,
        robot_connections_opened=0,
        follow_mode=cfg.control.follow_mode,
        config=cfg.to_dict(),
        limit_resolution=limit_summary,
        effective_control_limits=asdict(control_limits),
    )
    publisher = PosePublisher(out, state.bounds)
    reader = LatestSnapshot(out / 'latest_pose.json')
    origin = io.pose.copy()
    part_origin = origin.copy()
    part_origin[2, 3] += 0.619
    keys = {5: 't', 7: 'g', 110: 'g', 180: 'p', 199: 'q'}
    with (out / 'events.jsonl').open('w', encoding='utf-8') as stream:
        def log(row):
            stream.write(json.dumps(row, allow_nan=False) + '\n')

        session = FollowSession(io, state, True, log, status, clock=io.clock)
        resumed = False
        try:
            for frame in range(200):
                io.sleep(cfg.robot.loop_period_s)
                part = part_origin.copy()
                phase = max(0, frame - 10) * 0.025
                part[:3, 3] += [0.008 * np.sin(phase), 0.004 * np.sin(phase), 0.004 * np.sin(phase)]
                part[:3, :3] = Rotation.from_euler('xyz', np.array([2.5, 2.5, 3.0]) * np.sin(phase), degrees=True).as_matrix()
                camera = io.pose.copy()
                camera[:3, 3] -= io.linear * 0.02
                camera[:3, :3] = Rotation.from_rotvec(-io.angular * 0.02).as_matrix() @ camera[:3, :3]
                pose = inverse(camera) @ part @ inverse(state.center)
                pose[:3, :3] *= 1.00004  # small numerical drift
                stamp = round((io.now - 0.02) * 1e9)
                metadata = dict(
                    clock='host_monotonic', pairing='host_receive_times_only',
                    source_session='synthetic-camera', frame=frame, older_host_receive_ns=stamp,
                    color=dict(host_receive_monotonic_ns=stamp),
                    depth=dict(host_receive_monotonic_ns=stamp),
                )
                k = np.array([[650, 0, 320], [0, 650, 240], [0, 0, 1.0]])
                rgb = np.zeros((480, 640, 3), dtype=np.uint8)
                depth = np.full((480, 640), pose[2, 3] + 0.019, dtype=np.float32)
                # Producer stall long enough to exceed observation_timeout_s.
                if not 80 <= frame < 95:
                    publisher.publish((SourceFrameId(str(frame), metadata), rgb, depth, k, None), pose, 'track')
                if not session.tick(reader.read(), keys.get(frame)):
                    break
                if frame == 94:
                    status['stale_input_paused'] = not state.active
                    status['commands_after_stall'] = status['command_attempts']
                if frame == 109:
                    status['no_automatic_resume'] = status['command_attempts'] == status['commands_after_stall']
                if frame == 111:
                    resumed = state.active
        finally:
            session.stop('SIMULATION_EXIT')
            publisher.close()

    dp, dr = pose_error(io.pose, origin)
    status.update(
        manual_resume_worked=resumed,
        tcp_displacement_mm=float(np.linalg.norm(dp) * 1000.0),
        rotation_deg=float(np.rad2deg(np.linalg.norm(dr))),
        stop_count=io.stop_count,
        passed=bool(status.get('stale_input_paused') and status.get('no_automatic_resume') and resumed
                    and status['commands_returned'] > 0 and all(s['stop_rpc_returned'] for s in status['stops'])),
    )
    save_json(out / 'report.json', status)
    print(f'OFFLINE simulation: passed={status["passed"]}; virtual commands={status["commands_returned"]}; '
          f'robot connections=0. Report: {out / "report.json"}', flush=True)
    return 0 if status['passed'] else 1
