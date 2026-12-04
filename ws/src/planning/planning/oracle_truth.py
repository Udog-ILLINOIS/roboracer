"""SIM ONLY. Ground-truth helpers for the oracle detector (oracle_detector_node.py).

The oracle reports another car's true pose as a detection, so the planner can race a real
opponent in the simulator before a lidar detector exists. Nothing here may run on the car:
oracle_detector_node refuses to start unless it is told it is sim-only (require_sim_only).

This module imports no ROS, so it is unit tested without a workspace.
"""

import math
import os

from planning.opponent_models import MotionModel, OpponentState

ORIGIN_KEYS = ('x_m', 'y_m', 'yaw_rad')


def require_sim_only(flag):
    """Refuse to run unless the launch says this is a simulator run."""
    if flag is not True:
        raise RuntimeError(
            'oracle_detector_node is SIM ONLY (ground truth as a detection). Pass '
            'sim_only:=true, and only in the simulator. On the car use the real detector.')


def world_to_map(origin, x, y, yaw):
    """Pose in the sim world -> pose in the map frame. origin = world_T_map as (x, y, yaw).

    Same convention as perception/localization_gate.world_to_map (map_to_world.yaml).
    """
    ox, oy, oyaw = origin
    c, s = math.cos(-oyaw), math.sin(-oyaw)
    dx, dy = x - ox, y - oy
    return (c * dx - s * dy, s * dx + c * dy, math.atan2(math.sin(yaw - oyaw), math.cos(yaw - oyaw)))


def load_map_origin(path):
    """Read tracks/<name>/map_to_world.yaml, written by perception save_map (sim only).

    The file is flat `key: value` lines, so it is parsed directly; no YAML dependency.
    """
    if not os.path.isfile(path):
        raise FileNotFoundError(f'{path} not found: map the track in the simulator first')
    values = {}
    with open(path) as f:
        for line in f:
            line = line.split('#', 1)[0].strip()
            if ':' in line:
                key, val = line.split(':', 1)
                values[key.strip()] = val.strip()
    missing = [k for k in ORIGIN_KEYS if k not in values]
    if missing:
        raise ValueError(f'{path} lacks {missing}')
    return tuple(float(values[k]) for k in ORIGIN_KEYS)


class TruthMotion(MotionModel):
    """The other car's true (s, d) as a MotionModel, so observe() can report it unchanged.

    update() is called with each truth sample; vs and vd are finite differences between the
    last two samples (ground truth, so no filter). state_at() ignores t: the latest sample is
    the truth, and latency is 0 for the oracle.
    """

    def __init__(self, lap_length):
        self.lap = float(lap_length)
        self._last = None      # (t, s, d)
        self._state = None

    def update(self, t, s, d):
        s = s % self.lap
        vs = vd = 0.0
        if self._last is not None:
            t0, s0, d0 = self._last
            dt = t - t0
            if dt > 0.0:
                # wrap the step to (-lap/2, lap/2] so the start line is not a jump
                ds = ((s - s0 + self.lap / 2.0) % self.lap) - self.lap / 2.0
                vs = ds / dt
                vd = (d - d0) / dt
        self._last = (t, s, d)
        self._state = OpponentState(s=s, d=float(d), vs=float(vs), vd=float(vd))

    @property
    def has_state(self):
        return self._state is not None

    def state_at(self, t):
        if self._state is None:
            raise RuntimeError('TruthMotion has no sample yet')
        return self._state
