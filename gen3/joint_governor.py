"""Reactive whole-twist slowdown from measured joints, not an IK/path planner.

Nominal Gen3 7-DOF position ranges: Kinova User Guide Gen3 R07, table 39.
https://www.kinovarobotics.com/uploads/User-Guide-Gen3-R07.pdf
Continuous joints have no artificial position bounds. Device protections remain
in force. Feedback latency means this cannot guarantee avoidance of a limit.
"""
import math

import numpy as np


POSITION_LIMITS_DEG = {2: 128.9, 4: 147.8, 6: 120.3}


class JointGovernor:
    def __init__(self, reference_speed_deg_s):
        self.soft_speed = reference_speed_deg_s * .75
        self.reserve_deg = .5
        self.lookahead_s = .4
        self.recovery_per_s = .25
        self.reset()

    def reset(self):
        self.scale = 1.
        self.stamp = None
        self.status = {}

    def update(self, positions, speeds, now):
        positions, speeds = np.asarray(positions, float), np.asarray(speeds, float)
        if (positions.shape != (7,) or speeds.shape != (7,) or
                not np.isfinite(np.r_[positions, speeds, now]).all()):
            raise ValueError('Governor requires seven finite joint positions and speeds')
        dt = 0. if self.stamp is None else max(0., min(.1, now-self.stamp))
        self.stamp = now
        margins, ratio, reason, limiting_joint, stop_reason = [], math.inf, 'NORMAL', None, None
        for index, speed in enumerate(speeds):
            joint = index+1
            budget, candidate_reason = self.soft_speed, 'JOINT_SPEED'
            if joint in POSITION_LIMITS_DEG:
                angle = (positions[index]+180.) % 360. - 180.
                margin = POSITION_LIMITS_DEG[joint] - abs(angle)
                toward = angle * speed > 0 and abs(speed) > .05
                retreating = angle * speed < 0 and abs(speed) > .05
                margins.append(dict(joint=joint, margin_deg=float(margin), approaching=bool(toward)))
                if toward:
                    position_budget = max(0., (margin-self.reserve_deg)/self.lookahead_s)
                    if position_budget < budget:
                        budget, candidate_reason = position_budget, 'JOINT_POSITION'
                # At the boundary, zero speed may mean the firmware has already
                # stopped the joint. Do not keep pushing or probe a direction
                # with a fresh twist. A measured retreat remains permitted.
                if margin <= self.reserve_deg and not retreating:
                    stop_reason = f'JOINT_{joint}_NEAR_POSITION_LIMIT_{margin:.2f}_DEG'
            candidate_ratio = budget / abs(speed) if abs(speed) > .05 else math.inf
            if candidate_ratio < ratio:
                ratio, reason, limiting_joint = candidate_ratio, candidate_reason, joint
        # Multiplicative braking, slow additive recovery. Multiplication keeps
        # the reduced setting stable when measured speed has reached its budget.
        # This uses the prior command scale; it is not a Jacobian prediction.
        if ratio < 1.:
            self.scale = max(.02, self.scale*ratio)
        elif ratio > 1.1:
            self.scale = min(1., self.scale+self.recovery_per_s*dt)
        nearest = min(margins, key=lambda row: row['margin_deg'])
        self.status = dict(scale=float(self.scale), reason=reason if ratio <= 1.1 else
                           ('RECOVERING' if self.scale < 1. else 'NORMAL'),
                           limiting_joint=limiting_joint if ratio <= 1.1 else None,
                           nearest_joint=nearest['joint'], nearest_margin_deg=nearest['margin_deg'],
                           margins=margins, max_speed_deg_s=float(np.max(np.abs(speeds))),
                           soft_speed_deg_s=self.soft_speed, stop_reason=stop_reason)
        return self.status

    def configuration(self):
        return dict(nominal_position_limits_deg=POSITION_LIMITS_DEG,
                    soft_speed_deg_s=self.soft_speed, reserve_deg=self.reserve_deg,
                    approach_lookahead_s=self.lookahead_s, recovery_per_s=self.recovery_per_s,
                    source='Kinova Gen3 User Guide R07 table 39; nominal, not read from firmware')
