"""FSDP planner block: the lateral corridor, the Frenet MPC plan, and the fallback chain. No ROS.

Clean-room from the paper's text (arXiv 2503.06075) and our own design (designer_20261203_fsdp_design.md).

The chain, one cycle (choose_output):
  1. MPC solved: publish the MPC plan (fsdp_mpc.solve).
  2. MPC infeasible or failed: hold the last valid MPC plan, trimmed to the car, while it is
     at most hold_age old.
  3. Otherwise: the spliner's plan for this cycle, if it is collision-free (CLEAR, EVADING,
     FOLLOWING).
  4. Otherwise, by what is in the way (the rule the spliner already uses):
     - a confirmed static obstacle with no room (MPC infeasible, or the spliner says NO_ROOM or
       TOO_CLOSE): NO_ROOM with an empty trajectory, a stop. The consumer ramps it at 4 m/s^2
       with steering held (33f0f25).
     - a moving obstacle: FOLLOWING at the speed cap (the obstacle's speed, never zero), unless
       the time to contact is under ttc_min, which is a stop.
     - a failed or unknown plan with no obstacle, or a static obstacle when the solve only
       failed: FOLLOWING at the car's current speed (clipped to the floor and the cap).
     A clear road is CLEAR with an empty trajectory, because local_path rejects a non-empty
     CLEAR. The stop and follow outputs are never a non-empty trajectory with zero speed.

Known limits of this first version, stated so they are not forgotten:
- The ego heading error theta is not in the Frenet odometry, so x0 uses theta = 0.
- Obstacles are taken as static at their current d. Moving opponents are not predicted here.
- One side per cycle, the one with more room at the obstacle's centre. No hysteresis yet.
- The corridor is the nearest obstacle only (the same one the spliner plans round).
"""

from dataclasses import dataclass

import numpy as np

from planning import fsdp_mpc
from planning.spliner import CLEAR, COLLISION_FREE, EVADING, FOLLOWING, NO_ROOM, TOO_CLOSE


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
    track_clear: float = 0.0       # m, extra clearance from each track edge (the node sets it from bound_margin)
    ttc_min: float = 1.5           # s: closing on a moving obstacle faster than this to contact stops


@dataclass
class Output:
    source: str                    # 'mpc', 'clear', 'hold', 'spliner', 'stop' or 'follow'
    status: str                    # CLEAR, EVADING, NO_ROOM or FOLLOWING (the spliner's contract)
    note: str
    s: np.ndarray
    d: np.ndarray
    v: np.ndarray
    degraded: bool = False         # True on a fallback (not the MPC plan, nor a clear road)
    side: str = None               # 'left' or 'right' when planned round an obstacle, else None
    speed_cap: float = 0.0         # m/s while FOLLOWING; 0 = none


def _track_edges(conv, s, p):
    """(lb, ub) on n at arc length s: the track edges shrunk by half a car and track_clear."""
    hi, lo = conv.width_at(s)
    half = p.car_width / 2.0 + p.track_clear
    return np.asarray(lo, float) + half, np.asarray(hi, float) - half


def _rel(s, ego_s, lap):
    """Signed arc distance from ego_s to s on a closed lap, in [-lap/2, lap/2). Positive is ahead.

    The lap wraps: an obstacle just past the start line is ahead of a car just before it.
    """
    return np.mod(np.asarray(s, float) - float(ego_s) + lap / 2.0, lap) - lap / 2.0


def nearest_obstacle(obstacles, ego_s, conv, p):
    """The first obstacle still ahead, or the one the car is inside, or None.

    Ranked by its near edge relative to the car (signed, lap-aware). An obstacle whose far edge
    is already behind the car's tail is dropped.
    """
    lap = float(conv.length)
    best, best_rel = None, None
    for o in obstacles:
        rel_start = float(_rel(o.s_start, ego_s, lap))
        rel_end = rel_start + (float(o.s_end) - float(o.s_start))
        if rel_end < -p.car_rear:
            continue
        if best is None or rel_start < best_rel:
            best, best_rel = o, rel_start
    return best


def corridor(obstacle, s_k, conv, p, t=None, ego_s=0.0):
    """Lateral bounds (lb, ub) per step s_k for one obstacle, with the side picked by room.

    Outside the obstacle's s-window the bounds are the track edges. Inside it the car must
    pass on the side with more room at the obstacle's centre: left means n >= d_left + clearance,
    right means n <= d_right - clearance. If the obstacle covers the track, the chosen bound
    crosses the other one and the QP is infeasible (the caller falls back).

    Prediction (constant velocity, moving obstacles only): at time t_k (seconds from now, one per
    step; default 0) the window moves by vs t_k along s and the edges by vd t_k across. A static
    obstacle has no shift. The side is picked from the present room, as before.
    Arc distances are relative to ego_s and wrap on the lap, so an obstacle just past the start
    line is ahead of a car approaching it.
    Returns (lb, ub, side) with side 'left', 'right' or None (no obstacle).
    """
    lb, ub = _track_edges(conv, s_k, p)
    if obstacle is None:
        return lb, ub, None
    lap = float(conv.length)
    s_k = np.asarray(s_k, float)
    t = np.zeros_like(s_k) if t is None else np.asarray(t, float)
    hi_c, lo_c = conv.width_at(obstacle.s_center)
    left_room = float(hi_c) - float(obstacle.d_left)
    right_room = float(obstacle.d_right) - float(lo_c)
    clear = p.car_width / 2.0 + p.margin
    side = 'left' if left_room >= right_room else 'right'
    if obstacle.is_static:
        vs = vd = 0.0
    else:
        vs = float(obstacle.vs)
        vd = float(getattr(obstacle, 'vd', 0.0))
    rel_k = _rel(s_k, ego_s, lap)
    s0 = _rel(obstacle.s_start, ego_s, lap) + vs * t
    s1 = s0 + (float(obstacle.s_end) - float(obstacle.s_start))
    inside = (rel_k >= s0 - p.car_rear) & (rel_k <= s1 + p.car_front)
    if side == 'left':
        lb = np.where(inside, obstacle.d_left + vd * t + clear, lb)
    else:
        ub = np.where(inside, obstacle.d_right + vd * t - clear, ub)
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
    t = p.dt * np.arange(1, N + 1)
    lb, ub, side = corridor(obs, s_ref, conv, p, t, ego_s=ego_s)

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


EMPTY = np.empty(0)


def choose_output(mpc, held, spliner, ego_s, ego_v, conv, p, age_of_held=None):
    """The fallback chain (see the module doc). Returns an Output.

    The status contract (planning.local_path) decides the shape of each output:
      CLEAR and FOLLOWING carry an empty trajectory; EVADING carries one. NO_ROOM is a stop,
      and its empty trajectory is what pure pursuit reads as a stop (ramped, steering held).

    mpc: plan_mpc's dict. held: the last valid EVADING Output or None. spliner: its PlanResult
    for this cycle, or None if it was not asked. age_of_held: seconds since the held plan was made.
    """
    obs = mpc['obstacle']
    if mpc['status'] == 'solved':
        if obs is None:
            return Output('clear', CLEAR, 'mpc: nothing in the way', EMPTY, EMPTY, EMPTY)
        return Output('mpc', EVADING, 'mpc solved', mpc['s'], mpc['d'], mpc['v'], side=mpc['side'])

    why = f"mpc {mpc['status']}"
    if held is not None and age_of_held is not None and age_of_held <= p.hold_age:
        trimmed = _trim(held.s, held.d, held.v, ego_s)
        if trimmed is not None:
            s, d, v = trimmed
            return Output('hold', EVADING, f'{why}: holding the last plan', s, d, v,
                          side=held.side)

    if spliner is not None and spliner.status in COLLISION_FREE:
        return Output('spliner', spliner.status, f'{why}: spliner {spliner.status}',
                      np.asarray(spliner.s, float), np.asarray(spliner.d, float),
                      np.asarray(spliner.v, float), side=spliner.side,
                      speed_cap=float(spliner.speed_cap))

    # No plan we can use. Decide stop or follow by what is in the way (never a non-empty
    # CLEAR here: local_path would reject it, and pure pursuit would stop).
    spliner_says = spliner.status if spliner is not None else 'not asked'
    if obs is not None and obs.is_static:
        if mpc['status'] == 'infeasible' or spliner_says in (NO_ROOM, TOO_CLOSE):
            return Output('stop', NO_ROOM, f'{why}; spliner {spliner_says}: a static obstacle with '
                          'no room: stop (the consumer ramps the stop)', EMPTY, EMPTY, EMPTY,
                          degraded=True)
        # a failed solve, not a proven absence of room: keep moving at the current speed
    elif obs is not None:
        rel_start = float(_rel(obs.s_start, ego_s, float(conv.length)))
        gap = max(rel_start, 0.0)                 # overlapping or just passed: gap 0, never negative
        closing = (float(ego_v) if ego_v is not None else p.v_min) - float(obs.vs)
        # overlapping (rel_start < 0) is a follow, not a stop beside the opponent
        if rel_start > 0.0 and closing > 0.0 and gap / closing < p.ttc_min:
            return Output('stop', NO_ROOM, f'{why}: moving obstacle {gap:.1f} m ahead, time to '
                          f'contact {gap / closing:.1f} s under {p.ttc_min:.1f} s: stop',
                          EMPTY, EMPTY, EMPTY, degraded=True)
        cap = float(np.clip(max(float(obs.vs), p.v_min), p.v_min, p.v_max))
        return Output('follow', FOLLOWING, f'{why}; moving obstacle: following at {cap:.1f} m/s',
                      EMPTY, EMPTY, EMPTY, degraded=True, speed_cap=cap)

    cap = float(np.clip(ego_v if ego_v is not None else p.v_min, p.v_min, p.v_max))
    return Output('follow', FOLLOWING, f'{why}; spliner {spliner_says}: following the raceline at '
                  f'{cap:.1f} m/s', EMPTY, EMPTY, EMPTY, degraded=True, speed_cap=cap)
