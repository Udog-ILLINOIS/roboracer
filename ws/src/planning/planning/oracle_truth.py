"""SIM ONLY. Ground-truth helpers for the oracle detector (oracle_detector_node.py).

The oracle reports another car's true pose as a detection, so the planner can race a real
opponent in the simulator before a lidar detector exists. Nothing here may run on the car:
oracle_detector_node refuses to start unless it is told it is sim-only (require_sim_only).

This module imports no ROS, so it is unit tested without a workspace.
"""

import json
import math
import os
import socket
import threading

from planning.opponent_models import MotionModel, OpponentState

ORIGIN_KEYS = ('x_m', 'y_m', 'yaw_rad')


def parse_cars_reply(line, car=2):
    """One line of the simulator control port's `cars` reply (JSON), for one car (1-based).

    Returns (x, y, yaw) in the SIM WORLD frame, metres and radians. The reply has no timestamp:
    the caller stamps it on receipt.
    """
    obj = json.loads(line)
    if obj.get('ok') is not True:
        raise ValueError(f'ctl cars not ok: {line[:200]!r}')
    for c in obj.get('cars', []):
        if c.get('car') == car:
            vals = (float(c['x']), float(c['y']), float(c['yaw']))
            if not all(math.isfinite(v) for v in vals):
                raise ValueError(f'car {car} pose not finite: {vals}')
            return vals
    raise ValueError(f'car {car} not in ctl cars reply')


def parse_ghost(line):
    """The top-level "ghost" flag of a `cars` reply. True: the other cars are not physically there
    (no contact, invisible to lidars), so the oracle must publish none. Absent means False."""
    obj = json.loads(line)
    return obj.get('ghost') is True


def fetch_cars_line(host, port, timeout=0.1):
    """Send `cars` to the control port and read one JSON line back. Raises on timeout or EOF."""
    with socket.create_connection((host, port), timeout=timeout) as sock:
        sock.sendall(b'cars\n')
        buf = b''
        while not buf.endswith(b'\n'):
            chunk = sock.recv(4096)
            if not chunk:
                break
            buf += chunk
    if not buf:
        raise ConnectionError('ctl closed without a reply')
    return buf.decode('utf-8').strip()


class CtlPoller:
    """Latest car pose from the simulator control port, stamped on receipt (sim only).

    poll_once() does one `cars` round trip and keeps the pose with the caller's receipt time.
    A failed poll keeps the previous sample, so fresh() goes stale instead of repeating a
    failure as if it were new. Thread-safe: the node runs poll_once on its own thread so a
    slow port never stalls the detector's tick.
    """

    def __init__(self, host, port, car=2, timeout=0.1, fetch=fetch_cars_line):
        self.host, self.port, self.car = host, int(port), int(car)
        self.timeout = float(timeout)
        self._fetch = fetch
        self._lock = threading.Lock()
        self._latest = None        # (t_receipt, x, y, yaw) in the sim world frame
        self.ghost = False         # the last reply's global ghost flag (ghost: no physical cars)
        self.errors = 0
        self.polls = 0             # every poll, ok or not
        self.last_error = ''

    def poll_once(self, t):
        """One round trip. Returns True if a new sample was stored."""
        try:
            line = self._fetch(self.host, self.port, self.timeout)
            x, y, yaw = parse_cars_reply(line, self.car)
            ghost = parse_ghost(line)
        except (OSError, ValueError) as err:
            with self._lock:
                self.polls += 1
                self.errors += 1
                self.last_error = f'{type(err).__name__}: {err}'
            return False
        with self._lock:
            self.polls += 1
            self.ghost = ghost
            # A ghost is not physically there: keep no sample, so nothing is published for it.
            self._latest = None if ghost else (float(t), x, y, yaw)
        return True

    def fresh(self, now, max_age):
        """The latest sample if it was received within max_age seconds of now, else None."""
        with self._lock:
            latest = self._latest
        if latest is None or now - latest[0] > max_age:
            return None
        return latest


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
