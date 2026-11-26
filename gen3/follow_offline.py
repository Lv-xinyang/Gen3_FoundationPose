"""Offline executable integration scenario. Never creates a network transport."""
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from follow_core import inverse, kortex_preview_message, pose_error
from follow_state import DemoLimits, FollowState
from follow_demo import FollowSession, observe_demo_stationary
from follow_preview import LatestSnapshot
from probe import output_directory, save_json
from pose_output import PosePublisher
from rgbd_stream import SourceFrameId


class VirtualRobot:
    def __init__(self, limits):
        self.now = 10.
        self.connection_id = 16
        self.commanded = False
        self.pose = np.eye(4)
        self.pose[:3, 3] = [.2, .1, .4]
        self.linear = np.zeros(3)
        self.angular = np.zeros(3)
        self.limits = limits.velocity_limits()
        self.stop_count = 0

    def clock(self):
        return self.now

    def sleep(self, seconds):
        self.pose[:3, 3] += self.linear * seconds
        self.pose[:3, :3] = Rotation.from_rotvec(self.angular * seconds).as_matrix() @ self.pose[:3, :3]
        self.now += seconds

    def feedback(self):
        banks = dict(fault_bank_a=0, fault_bank_b=0, warning_bank_a=0, warning_bank_b=0)
        base = dict(banks, active_state='ARMSTATE_SERVOING_MANUALLY_CONTROLLED' if self.commanded else 'ARMSTATE_SERVOING_READY',
                    active_state_connection_identifier=16 if self.commanded else 15)
        angles = Rotation.from_matrix(self.pose[:3, :3]).as_euler('xyz', degrees=True)
        for i, axis in enumerate('xyz'):
            base['tool_pose_' + axis] = float(self.pose[i, 3])
            base['tool_pose_theta_' + axis] = float(angles[i])
            base['tool_twist_linear_' + axis] = float(self.linear[i])
            base['tool_twist_angular_' + axis] = float(np.rad2deg(self.angular[i]))
        return dict(request_s=self.now - .001, receive_s=self.now,
                    feedback=dict(base=base, actuators=[dict(banks, position=0., velocity=0., torque=0.) for _ in range(7)]))

    def send_decision(self, decision):
        # Real installed protobuf encoder and unit conversion, but no RPC client.
        msg = kortex_preview_message(decision, self.limits)
        self.linear = np.array([getattr(msg.twist, 'linear_' + a) for a in 'xyz'])
        self.angular = np.deg2rad([getattr(msg.twist, 'angular_' + a) for a in 'xyz'])
        self.commanded = True

    def stop(self):
        self.commanded = True
        self.stop_count += 1
        self.linear[:] = 0
        self.angular[:] = 0


def simulate(directory=None, limits=None):
    out = Path(directory) if directory else output_directory(prefix='follow-simulation')
    out.mkdir(parents=True, exist_ok=True)
    limits = limits or DemoLimits()
    io = VirtualRobot(limits)
    state = FollowState(np.eye(4), 0, limits)
    status = dict(simulated=True, robot_connections_opened=0, hardware_validated=False,
                  follow_mode=limits.follow_mode, limits=asdict(limits),
                  effective_velocity_limits=asdict(limits.velocity_limits()),
                  joint_speed_reference_deg_s=limits.joint_speed_reference_deg_s(),
                  joint_governor_configuration=state.joint_governor.configuration())
    publisher = PosePublisher(out, state.bounds)
    reader = LatestSnapshot(out / 'latest_pose.json')
    origin = io.pose.copy()
    part_origin = origin.copy()
    part_origin[2, 3] += .619
    keys = {10: 't', 12: 'g', 110: 'g', 180: 'p', 199: 'q'}
    with (out / 'events.jsonl').open('w', encoding='utf-8') as stream:
        def log(row):
            stream.write(json.dumps(row, allow_nan=False) + '\n')
        session = FollowSession(io, state, True, log, status, clock=io.clock, sleep=io.sleep)
        observe_demo_stationary(io, log, clock=io.clock, sleep=io.sleep)
        session.initialize_stop()
        resumed = False
        try:
            for frame in range(200):
                io.sleep(.05)
                part = part_origin.copy()
                phase = max(0, frame - 15) * .025
                part[:3, 3] += [.008 * np.sin(phase), .004 * np.sin(phase), .004 * np.sin(phase)]
                part[:3, :3] = Rotation.from_euler('xyz', np.array([2.5, 2.5, 3.]) * np.sin(phase), degrees=True).as_matrix()
                camera = io.pose.copy()
                camera[:3, 3] -= io.linear * .02
                camera[:3, :3] = Rotation.from_rotvec(-io.angular * .02).as_matrix() @ camera[:3, :3]
                pose = inverse(camera) @ part @ inverse(state.center)
                # Model the small drift actually observed in the saved FP run.
                pose[:3, :3] *= 1.00004
                stamp = round((io.now - .02) * 1e9)
                metadata = dict(clock='host_monotonic', pairing='host_receive_times_only',
                    source_session='synthetic-camera', frame=frame, older_host_receive_ns=stamp,
                    color=dict(host_receive_monotonic_ns=stamp), depth=dict(host_receive_monotonic_ns=stamp))
                k = np.array([[650, 0, 320], [0, 650, 240], [0, 0, 1.]])
                rgb = np.zeros((480, 640, 3), dtype=np.uint8)
                depth = np.full((480, 640), pose[2, 3] + .019, dtype=np.float32)
                if not 80 <= frame < 90:  # producer stall: consumer must stop by age
                    publisher.publish((SourceFrameId(str(frame), metadata), rgb, depth, k, None), pose, 'track')
                if not session.tick(reader.read(), keys.get(frame)):
                    break
                if frame == 89:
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
    status.update(manual_resume_worked=resumed, tcp_displacement_mm=float(np.linalg.norm(dp) * 1000),
                  rotation_deg=float(np.rad2deg(np.linalg.norm(dr))), stop_count=io.stop_count,
                  passed=bool(status.get('stale_input_paused') and status.get('no_automatic_resume') and resumed
                              and status['commands_returned'] > 0 and all(s['observed_stationary'] for s in status['stops'])))
    save_json(out / 'report.json', status)
    print(f'OFFLINE simulation: passed={status["passed"]}; virtual commands={status["commands_returned"]}; '
          f'robot connections=0. Report: {out / "report.json"}', flush=True)
    return 0 if status['passed'] else 1
