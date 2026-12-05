"""FSDP planner block: the lateral corridor, the Frenet MPC plan, and the fallback chain. No ROS.

Clean-room from the paper's text (arXiv 2503.06075) and our own design (designer_20261203_fsdp_design.md).

The chain, one cycle (choose_output):
  1. MPC solved: publish the MPC plan (fsdp_mpc.solve).
  2. MPC infeasible or failed: hold the last valid MPC plan, trimmed to the car, while it is
     at most hold_age old.
  3. Otherwise: the spliner's plan for this cycle, if it is collision-free (CLEAR, EVADING,
     FOLLOWING).
  4. Otherwise (the spliner says NO_ROOM or TOO_CLOSE, or has no plan): the raceline at the
     speed floor v_min, status CLEAR, flagged degraded. It never commands zero speed: a stop
     on track counts as a critical failure.

Known limits of this first version, stated so they are not forgotten:
- The ego heading error theta is not in the Frenet odometry, so x0 uses theta = 0.
- Obstacles are taken as static at their current d. Moving opponents are not predicted here.
- One side per cycle, the one with more room at the obstacle's centre. No hysteresis yet.
- The corridor is the nearest obstacle only (the same one the spliner plans round).
"""

from dataclasses import dataclass

import numpy as np

from planning import fsdp_mpc
from planning.spliner import CLEAR, COLLISION_FREE, EVADING


@dataclass
class FsdpParams:
    horizon: int = 30              # steps N
    dt: float = 0.1                # s
    wheelbase: float = 0.33        # m
    car_width: float = 0.30        # m
    margin: float = 0.10           # m, clearance from an obstacle edge
    car_rear: float = 0.10         # m, buffer behind an obstacle's s_start
    car_front: float = 0.45        # m, buffer ahead of an obstacle's s_end
    v_min: float = 1.0             # m/s: the floor. The fallback never commands less
    v_max: float = 8.0             # m/s
    max_accel: float = 4.0         # m/s^2, the grip ramp used by the spliner
    max_decel: float = 4.0         # m/s^2
    max_steer: float = 0.4         # rad
    max_steer_rate: float = 2.0    # rad/s
    hold_age: float = 0.3          # s, longest a held MPC plan is reused


@dataclass
class Output:
    source: str                    # 'mpc', 'hold', 'spliner' or 'raceline'
    status: str                    # CLEAR or EVADING (or the spliner's own status)
    note: str
    s: np.ndarray
    d: np.ndarray
    v: np.ndarray
    degraded: bool = False         # True when the raceline fallback is in use
    side: str = None               # 'left' or 'right' when planned round an obstacle, else None


def _track_edges(conv, s, p):
    """(lb, ub) on n at arc length s: the track edges shrunk by half a car."""
    hi, lo = conv.width_at(s)
    half = p.car_width / 2.0
    return np.asarray(lo, float) + half, np.asarray(hi, float) - half


def nearest_obstacle(obstacles, ego_s, conv, p):
    """The first obstacle still ahead of the car (its far edge ahead of the rear), or None."""
    best = None
    for o in obstacles:
        if o.s_end < ego_s - p.car_rear:
            continue
        if best is None or o.s_start < best.s_start:
            best = o
    return best


def corridor(obstacle, s_k, conv, p):
    """Lateral bounds (lb, ub) per step s_k for one obstacle, with the side picked by room.

    Outside the obstacle's s-window the bounds are the track edges. Inside it the car must
    pass on the side with more room at the obstacle's centre: left means n >= d_left + clearance,
    right means n <= d_right - clearance. If the obstacle covers the track, the chosen bound
    crosses the other one and the QP is infeasible (the caller falls back).
    Returns (lb, ub, side) with side 'left', 'right' or None (no obstacle).
    """
    lb, ub = _track_edges(conv, s_k, p)
    if obstacle is None:
        return lb, ub, None
    hi_c, lo_c = conv.width_at(obstacle.s_center)
    left_room = float(hi_c) - float(obstacle.d_left)
    right_room = float(obstacle.d_right) - float(lo_c)
    clear = p.car_width / 2.0 + p.margin
    side = 'left' if left_room >= right_room else 'right'
    inside = (s_k >= obstacle.s_start - p.car_rear) & (s_k <= obstacle.s_end + p.car_front)
    if side == 'left':
        lb = np.where(inside, obstacle.d_left + clear, lb)
    else:
        ub = np.where(inside, obstacle.d_right - clear, ub)
    return lb, ub, side


def plan_mpc(ego_s, ego_d, ego_v, obstacles, conv, p):
    """One Frenet MPC plan from the car. Returns a dict: status ('solved', 'infeasible', 'failed'),
    s, d, v (arrays, length horizon, when solved), side (or None), obstacle, and s_ref (the
    reference arc length each bound is evaluated at, Eq 12c; the plan's s lags it slightly).
    """
    N = p.horizon
    v0 = float(np.clip(ego_v if ego_v is not None else p.v_min, p.v_min, p.v_max))
    # reference: the raceline (n = 0, theta = 0) at the reference speed, step by step
    s_ref = np.empty(N)
    s_prev = float(ego_s)
    v_ref = np.empty(N)
    for k in range(N):
        v_k = float(np.clip(conv.speed_at(s_prev), p.v_min, p.v_max))
        v_ref[k] = v_k
        s_prev = s_prev + v_k * p.dt
        s_ref[k] = s_prev
    X_ref = np.column_stack([s_ref, np.zeros(N), np.zeros(N)])
    U_ref = np.column_stack([v_ref, np.zeros(N)])
    # the start of each step: the car, then the reference
    s_lin = np.concatenate([[float(ego_s)], s_ref[:-1]])
    kappa = np.asarray(conv.curvature_at(s_lin), float)

    obs = nearest_obstacle(obstacles, ego_s, conv, p)
    lb, ub, side = corridor(obs, s_ref, conv, p)

    # the car's current offset: the MPC starts from it; theta is not measured (see module doc)
    x0 = np.array([float(ego_s), float(ego_d), 0.0])
    res = fsdp_mpc.solve(
        x0, X_ref, U_ref, kappa, lb, ub, p.wheelbase, p.dt,
        u_min=np.array([p.v_min, -p.max_steer]), u_max=np.array([p.v_max, p.max_steer]),
        du_min=np.array([-p.max_decel * p.dt, -p.max_steer_rate * p.dt]),
        du_max=np.array([p.max_accel * p.dt, p.max_steer_rate * p.dt]),
        u_prev=np.array([v0, 0.0]))
    out = {'status': res['status'], 'side': side, 'obstacle': obs, 's_ref': s_ref}
    if res['status'] == 'solved':
        out.update(s=res['X'][:, 0], d=res['X'][:, 1], v=res['U'][:, 0])
    return out


def _trim(s, d, v, ego_s):
    """Points at or ahead of the car: a held plan is behind the car once the car has moved on."""
    keep = s >= ego_s
    if not np.any(keep):
        return None
    return s[keep], d[keep], v[keep]


def choose_output(mpc, held, spliner, ego_s, p, age_of_held=None):
    """The fallback chain (see the module doc). Returns an Output.

    mpc: plan_mpc's dict. held: the last valid Output of source 'mpc' or None.
    spliner: the spliner's PlanResult for this cycle, or None if it was not asked.
    age_of_held: seconds since the held plan was made (None if no hold).
    """
    if mpc['status'] == 'solved':
        status = EVADING if mpc['obstacle'] is not None else CLEAR
        return Output('mpc', status, f"mpc {mpc['status']}", mpc['s'], mpc['d'], mpc['v'],
                      side=mpc['side'])

    why = f"mpc {mpc['status']}"
    if held is not None and age_of_held is not None and age_of_held <= p.hold_age:
        trimmed = _trim(held.s, held.d, held.v, ego_s)
        if trimmed is not None:
            s, d, v = trimmed
            return Output('hold', held.status, f'{why}: holding the last plan', s, d, v,
                          side=held.side)

    if spliner is not None and spliner.status in COLLISION_FREE and len(spliner.s):
        return Output('spliner', spliner.status, f'{why}: spliner {spliner.status}',
                      np.asarray(spliner.s, float), np.asarray(spliner.d, float),
                      np.asarray(spliner.v, float), side=spliner.side)

    # last resort: the raceline at the floor speed. Degraded, but never a zero-speed plan
    n = p.horizon
    s = float(ego_s) + np.cumsum(np.full(n, p.v_min * p.dt))
    d = np.zeros(n)
    v = np.full(n, p.v_min)
    status_note = (f"{why}; spliner {spliner.status if spliner is not None else 'not asked'}: "
                   f"raceline at the floor speed {p.v_min:.1f} m/s")
    return Output('raceline', CLEAR, status_note, s, d, v, degraded=True)
