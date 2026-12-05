"""Reactive overtaking: pick a side, spline around the obstacle, rejoin the raceline.

This is the non-predictive baseline. It assumes an obstacle stays where it was
last seen, which is wrong for a moving opponent and is exactly the assumption
Predictive Spliner replaces with a Gaussian process over the opponent's past
laps. Having the baseline matters for the comparison: it is the floor that
prediction has to beat, and it is most of the scaffolding prediction plugs into.

No rclpy here, so it runs under plain pytest. spliner_node.py is the wrapper.

Everything works in arc length measured FORWARD FROM THE CAR, written u, with
u = ds(ego_s, s). That sidesteps the start/finish line entirely: u is monotonic
over the manoeuvre whether or not it crosses s = 0, and the wrap happens once at
the end when u is converted back to s.

THE PATH (build_evasion). Three quintic smoothsteps in d over u: from the car's d
to the apex, the apex held across the obstacle, and from the apex back to the
raceline (d = 0). The smoothstep S(t) = 10t^3 - 15t^4 + 6t^5 is monotone on
[0, 1] with zero slope and curvature at both ends, so:

  * d only ever moves from the car's d TOWARD the apex. It cannot start the wrong
    way. The five-knot cubic spline this replaces bulged up to 0.3 m away from the
    chosen side at the start, because a cubic spline couples every knot to every
    other; with replanning, the car executed nothing but those wrong-way starts.
  * curvature is continuous, so pure pursuit gets no kink, and each piece depends
    only on its own two ends.
  * it is the easing obstacle_spliner_node uses, so the two planners shape paths
    alike.

The car's footprint sets where the apex must hold: ego s is the rear axle
(base_link), the nose is car_front ahead of it and the tail car_rear behind. The
full offset is reached apex_margin before the nose reaches the obstacle and held
until the tail is apex_margin past it. A transition may be no steeper than
max_lateral_slope (dd/ds; S peaks at 1.875 x the mean slope); if the car is too
close for that, the status is TOO_CLOSE.

COMMITMENT (Spliner). plan() derives a path from the car's current state. Called
every cycle it re-derives the lead-in each time, and the lead-in shrinks to
nothing as the car approaches: the replay found it giving up 0.25 m short of the
obstacle. Spliner instead keeps the path it started, fixed in absolute s, and
reports what is left of it from the car on. It releases the commitment, and plans
afresh, on exactly these conditions (Spliner.release_reason, checked in order):

  passed        the car is past the end of the committed path
  gone          the committed obstacle is no longer in the array, while it is still
                ahead of the car's nose (once alongside, a forward sensor loses it;
                that is held until 'passed'). For obstacles without an id: no
                obstacle matches it within match_tolerance.
  no room on the committed side, too close
                the committed obstacle moved and the re-plan on the committed side
                failed (RE-PLAN ON THE COMMITTED SIDE)
  blocked       the rest of the committed path is no longer collision-free
                against the current obstacles (path_clear). Once the car's nose
                has reached the committed obstacle, the committed obstacle
                itself no longer blocks (it is beside the car, on a path planned
                round it); before that, it does.
  off line      the car is more than max_commit_offset from the committed d

"The committed obstacle", once alongside, is the one with its id
(collision_prediction's region is always id 0; the tracker's ids are per object), or,
for obstacles without one, matching it within match_tolerance or overlapping its s
span: on porto the recomputed region slid 1.3 m in 0.7 s, clear of its old span.
Releasing alongside was the clearance violation (the replan steered back into the
opponent), so alongside the committed obstacle neither goes nor blocks.

RE-PLAN ON THE COMMITTED SIDE (Spliner._replan). A collision_prediction region is
recomputed every cycle and moves. In AutoDRIVE run 4 every evasion was dropped
before the car reached it: 77 'gone' (moved more than match_tolerance) and 42
'blocked' (moved onto the path). Holding the stale path instead was tried and is
not kept: it planned through the opponent (a region moving onto the path says the
opponent will be on it), and a held path is only re-checked at evasion_dist / 2.

So before the car's nose reaches it, when the committed obstacle (same id) has
moved beyond match_tolerance, or the rest of the committed path no longer clears
it, the evasion is re-planned: build_evasion from the car's current s and d,
round the CURRENT obstacle, on the committed side only (choose_side force_side),
at full evasion_dist, and checked against every obstacle. What carries across the
update is the side, not the geometry, so the plan always respects the current
prediction. If the committed side has no room, the car is too close for the lead
in, or the new path is blocked, the commitment is released with that reason and
the cycle plans afresh. Obstacles without an id are never re-planned (they are
not identifiable across updates): they keep 'gone' by match_tolerance and
'blocked' by the committed path.

REJOIN (Spliner, build_rejoin). When an evasion ends (passed or released) with the
car still more than rejoin_threshold off the raceline, a "clear" plan would snap the
planned line back to d = 0 at the car: 30 to 48 cm in AutoDRIVE, a step pure
pursuit then chases. Instead the result is a rejoin path from the car's actual d
to the raceline, within max_lateral_slope, collision-checked like any other, and
re-derived each cycle from where the car is (never committed). It is reported as
EVADING with the note "rejoining the raceline" (no obstacle), and stops once the
car is within rejoin_threshold. Plain raceline driving, with no evasion behind it,
is unchanged.

TRAILING (trailing_mode, trail). Planning on collision_prediction's regions, as
Predictive Spliner does, leaves a gap at the start: no region exists until the
opponent GP has published, and until it has a whole lap (force_trailing True)
the regions are not trustworthy, so "no region" does not mean "clear". In that
mode the planner works from the tracked obstacles instead and never starts an
evasion around a moving one: it plans around static obstacles as usual, and
refuses (NO_ROOM) when a moving obstacle's near edge is within trail_gap of the
car's nose, or when the way round a static one would cross a moving one. CLEAR
there means the tracked obstacles show nothing moving within trail_gap and
nothing static in the way: what perception currently sees, not a guess.

STATUS. plan() returns a PlanResult whose status says which case it is, because
an empty trajectory means two opposite things: "nothing in the way, follow the
raceline" (CLEAR) and "something is in the way and I cannot get round it"
(NO_ROOM, TOO_CLOSE). A consumer that read the empty list as "follow the
raceline" would drive into an obstacle the planner had refused. Branch on
status, never on len(s). collision_free is True only for CLEAR and EVADING.
"""

import dataclasses
from dataclasses import dataclass, field

import math

import numpy as np

LEFT, RIGHT = 'left', 'right'

CLEAR = 'clear'          # nothing in the way: follow the raceline
EVADING = 'evading'      # s, d, v is the way round
NO_ROOM = 'no room'      # in the way, and neither side has room: do not drive on
TOO_CLOSE = 'too close'  # in the way, and too close to spline round: do not drive on
FOLLOWING = 'following'  # trailing a moving obstacle: raceline, speed capped to its speed
STATUSES = (CLEAR, EVADING, FOLLOWING, NO_ROOM, TOO_CLOSE)
COLLISION_FREE = (CLEAR, EVADING, FOLLOWING)


@dataclass
class SplinerParams:
    """Tuning. Defaults are deliberately timid; a baseline that crashes is not a baseline."""

    lookahead: float = 10.0          # only plan around obstacles within this many metres
    on_line_threshold: float = 1.0   # |d_center| beyond this and it is not in our way
    car_width: float = 0.30
    # Clearances are BODY clearances: the gap between the car's edge (centre +- car_width/2)
    # and the thing it must not touch. One definition, used by side choice, the apex, the
    # clamp and the path check. Full tier: wall 0.10, obstacle 0.35. Reduced tier (squeeze,
    # used only when neither side fits at full): wall 0.10, obstacle 0.20. The reduced wall
    # was 0.05, but the car tracked ~3.5 cm off its planned line at porto s 15.2 (run
    # c92889f chain: body 1.5 cm from the wall), so 0.05 was inside the tracking error.
    evasion_dist: float = 0.35       # body clearance from the obstacle's (inflated) edge
    bound_margin: float = 0.10       # body clearance from the track edge
    reduced_bound_margin: float = 0.10     # squeeze tier, wall (was 0.05; see the tier note above)
    reduced_evasion_dist: float = 0.20     # squeeze tier, obstacle
    back_to_raceline_after: float = 2.0    # metres of rejoin after it, at least
    car_front: float = 0.45          # m, rear axle (base_link, ego s) to the nose
    car_rear: float = 0.10           # m, rear axle to the tail
    apex_margin: float = 0.15        # m: full offset this far before the nose meets it and
                                     # after the tail leaves it
    max_lateral_slope: float = 0.5   # dd/ds at the steepest point of a transition
    max_commit_offset: float = 0.30  # m off the committed line before it is abandoned
    match_tolerance: float = 0.5     # m an obstacle may move and still be the committed one
    speed_scale: float = 0.8         # fraction of raceline speed through the manoeuvre
    resolution: float = 0.10         # spacing of published waypoints, metres
    switch_hysteresis: float = 0.25  # the other side must be this much roomier to flip
    follow_gain: float = 1.0         # 1/s: speed cap drop per metre the gap is inside trail_gap
    follow_min_speed: float = 0.5    # m/s: the cap's floor is this, or the obstacle's speed if slower
    follow_creep_speed: float = 0.2  # m/s: the lowest cap for a moving obstacle at ~0 m/s (never 0:
                                     # 0 on the wire means "no cap")
    ttc_min: float = 1.5             # s: closing on a moving obstacle faster than this to contact stops
    rejoin_threshold: float = 0.10   # m off the raceline after an evasion before rejoining
                                     # on a path (REJOIN); above steady tracking error


@dataclass
class SideChoice:
    side: str or None
    d_apex: float
    space_left: float
    space_right: float
    reason: str


def obstacles_ahead(obstacles, ego_s, conv, params):
    """Obstacles in our way, nearest first.

    'In our way' means the car has not fully passed it (its far edge, s_end, is
    still ahead of the rear axle), its near edge (s_start) is inside the
    lookahead, and it is laterally close enough to the reference line to matter.
    Nearest means nearest near edge, which is behind the car for one it is inside.

    The far edge, because both centre and near edge were wrong. s_center missed a
    long obstacle starting in front of the car (a collision_prediction region can
    run 10 m or more). s_start missed one the car is inside: after an evasion was
    released mid-pass, the replan declared "clear" beside the opponent and steered
    back into it. An obstacle the car is inside now gets planned around, which
    build_evasion refuses as too close: the car stops rather than drive into it.

    Comparison uses signed lap distance, never subtraction, so a car just past the
    start line is correctly seen as ahead rather than a lap behind.
    """
    out = []
    for o in obstacles:
        gap = conv.ds(ego_s, o.s_start)
        if not (conv.ds(ego_s, o.s_end) > 0.0 and gap < params.lookahead):
            continue
        if abs(o.d_center) > params.on_line_threshold:
            continue
        out.append((gap, o))
    out.sort(key=lambda p: p[0])
    return [o for _, o in out]


FULL = 'full'
REDUCED = 'reduced'


def reduced_params(params):
    """The squeeze tier: the same parameters with the reduced margins."""
    return dataclasses.replace(params, bound_margin=params.reduced_bound_margin,
                               evasion_dist=params.reduced_evasion_dist)


def choose_side_tiered(obs, conv, params, current_side=None, force_side=None, tier=None):
    """choose_side with the margin tiers. Returns (choice, tier_used, params_used).

    Full margins are the first choice. The reduced tier is tried only when neither side fits
    at full margins, so the squeeze happens only where the car would otherwise stop on track.
    tier=REDUCED starts from the reduced tier (a committed evasion already on it).
    """
    if tier == REDUCED:
        p = reduced_params(params)
        return choose_side(obs, conv, p, current_side, force_side), REDUCED, p
    choice = choose_side(obs, conv, params, current_side, force_side)
    if choice.side is not None:
        return choice, FULL, params
    p = reduced_params(params)
    squeezed = choose_side(obs, conv, p, current_side, force_side)
    if squeezed.side is not None:
        return squeezed, REDUCED, p
    return choice, FULL, params


def side_limits(obs, conv, params):
    """Centre-line limits for each side, from body clearances. The car's centre (d) must lie in:

      LEFT:  [obs.d_left + car_width/2 + evasion_dist,  left_edge - car_width/2 - bound_margin]
      RIGHT: [right_edge + car_width/2 + bound_margin,  obs.d_right - car_width/2 - evasion_dist]

    Returns (left_lo, left_hi, right_lo, right_hi). A side has room when lo <= hi.
    """
    half = params.car_width / 2.0
    left_edge, right_edge = conv.width_at(obs.s_center)
    left_edge, right_edge = float(left_edge), float(right_edge)
    return (obs.d_left + half + params.evasion_dist, left_edge - half - params.bound_margin,
            right_edge + half + params.bound_margin, obs.d_right - half - params.evasion_dist)


def choose_side(obs, conv, params, current_side=None, force_side=None):
    """Which way round. Returns a SideChoice; side is None when neither fits.

    Room is measured with side_limits: the centre-line range that keeps the body clear of
    the wall and of the obstacle by the body clearances. force_side considers only that side
    (RE-PLAN ON THE COMMITTED SIDE).
    """
    left_lo, left_hi, right_lo, right_hi = side_limits(obs, conv, params)
    space_left = left_hi - left_lo          # >= 0 means the car fits on that side
    space_right = right_hi - right_lo
    left_ok = space_left >= 0.0
    right_ok = space_right >= 0.0
    if force_side is not None:
        left_ok, right_ok = left_ok and force_side == LEFT, right_ok and force_side == RIGHT
        if not (left_ok or right_ok):
            return SideChoice(None, 0.0, space_left, space_right,
                              f'no room on the committed side ({force_side})')

    if not left_ok and not right_ok:
        return SideChoice(None, 0.0, space_left, space_right, 'no feasible side')

    if left_ok and right_ok:
        if current_side == LEFT and space_right - space_left < params.switch_hysteresis:
            side = LEFT
        elif current_side == RIGHT and space_left - space_right < params.switch_hysteresis:
            side = RIGHT
        else:
            side = LEFT if space_left >= space_right else RIGHT
        reason = 'both sides clear'
    else:
        side = LEFT if left_ok else RIGHT
        reason = 'only side with room'

    # The apex: the centre-line position that gives exactly the obstacle clearance.
    d_apex = left_lo if side == LEFT else right_hi
    return SideChoice(side, float(d_apex), space_left, space_right, reason)


def smoothstep(t):
    """Quintic smoothstep: 0 -> 1 on [0, 1], monotone, zero slope and curvature at both ends."""
    t = np.clip(t, 0.0, 1.0)
    return t * t * t * (10.0 + t * (-15.0 + 6.0 * t))


SMOOTHSTEP_PEAK_SLOPE = 1.875   # max of S'(t), at t = 1/2


def transition_length(delta_d, params):
    """Shortest distance over which a smoothstep moves delta_d within max_lateral_slope."""
    return SMOOTHSTEP_PEAK_SLOPE * abs(delta_d) / params.max_lateral_slope


def arc(s, lap):
    """Arc length along s from its first sample, through the wrap."""
    return np.concatenate(([0.0], np.cumsum(np.diff(s) % lap)))


def build_evasion(ego_s, ego_d, obs, side_choice, conv, params, late=False):
    """Sample the three-smoothstep path (see THE PATH). Returns (s, d, v) arrays, or None.

    None means too close: the apex cannot be reached before the nose meets the obstacle
    without a transition steeper than max_lateral_slope.

    late=False: the ramp spreads over the whole approach (the wide-section path).
    late=True: the car holds its line and ramps at the steepest allowed slope just before the
    apex point. Used only when the early ramp fails the body check (a narrow stretch before
    the obstacle), so the ramp starts after that stretch.
    """
    if side_choice.side is None:
        return None
    apex = side_choice.d_apex

    u_obs_start = conv.ds(ego_s, obs.s_start)
    u_obs_end = u_obs_start + max(conv.ds(obs.s_start, obs.s_end), 0.0)
    u_reach = u_obs_start - params.car_front - params.apex_margin   # full offset by here
    u_leave = u_obs_end + params.car_rear + params.apex_margin      # held until here
    if u_reach <= 0.0 or u_reach < transition_length(apex - ego_d, params):
        return None
    if late:
        ramp = transition_length(apex - ego_d, params)              # steepest allowed
        u0 = u_reach - ramp
    else:
        ramp, u0 = u_reach, 0.0
    u_end = u_leave + max(params.back_to_raceline_after, transition_length(apex, params))

    n = max(int(np.ceil(u_end / params.resolution)) + 1, 2)
    u = np.linspace(0.0, u_end, n)
    d = np.where(u <= u0, ego_d,
                 np.where(u <= u_reach, ego_d + (apex - ego_d) * smoothstep((u - u0) / ramp),
                          np.where(u <= u_leave, apex,
                                   apex * (1.0 - smoothstep((u - u_leave) / (u_end - u_leave))))))

    # No clamp here: a planned path that does not fit the track is refused by body_fits in
    # the caller, not quietly pushed into the wall.
    s = np.mod(ego_s + u, conv.length)
    v = np.asarray(conv.speed_at(s), dtype=float) * params.speed_scale
    return s, d, v


def body_fits(s, d, conv, params):
    """True when the car's body, at every path point, keeps bound_margin from both track edges.

    The planned centre-line d must lie within [edge + car_width/2 + bound_margin] on both
    sides at each sample's s. A path that needs more than that is refused, never clamped.
    """
    if len(s) == 0:
        return True
    half = params.car_width / 2.0
    left, right = conv.width_at(np.asarray(s, dtype=float))
    left, right = np.asarray(left, dtype=float), np.asarray(right, dtype=float)
    d = np.asarray(d, dtype=float)
    eps = 1e-9
    return bool(np.all(d >= right + half + params.bound_margin - eps)
                and np.all(d <= left - half - params.bound_margin + eps))


def build_rejoin(ego_s, ego_d, conv, params, clamp=True):
    """From the car's d back to the raceline, as one smoothstep within max_lateral_slope.

    Returns (s, d, v). See REJOIN. clamp=False gives the raw smoothstep (for the body_fits test).
    """
    u_end = max(transition_length(ego_d, params), 4 * params.resolution)
    n = max(int(np.ceil(u_end / params.resolution)) + 1, 2)
    u = np.linspace(0.0, u_end, n)
    d = ego_d * (1.0 - smoothstep(u / u_end))
    s = np.mod(ego_s + u, conv.length)
    # Clamped into the track, as the live-validated baseline (33f0f25). A car already outside the body
    # band gets a clamped path that _rejoin counts and drives at the follow cap, never a NO_ROOM stop.
    if clamp:
        hi, lo = conv.width_at(s)
        half = params.car_width / 2.0
        d = np.clip(d, np.asarray(lo) + half + params.bound_margin,
                    np.asarray(hi) - half - params.bound_margin)
    v = np.asarray(conv.speed_at(s), dtype=float) * params.speed_scale
    return s, d, v


def path_clear(s, d, obstacles, conv, params):
    """True when the path (s, d) keeps clear of every obstacle.

    Wherever the car's footprint along the path (car_rear behind to car_front ahead of a
    sample) overlaps an obstacle's s span, the car's near edge must be at least
    evasion_dist / 2 beyond the obstacle's edge: half the planning clearance, so a committed
    path is not dropped for the noise of a re-detection, but is dropped for a real change.
    """
    if len(s) == 0:
        return True
    c = params.car_width / 2.0 + params.evasion_dist / 2.0
    u = arc(s, conv.length)
    for o in obstacles:
        lo = conv.ds(s[0], o.s_start) - params.car_front
        hi = conv.ds(s[0], o.s_end) + params.car_rear
        near = (u >= lo) & (u <= hi)
        if not np.any(near):
            continue
        dn = d[near]
        if not np.all((dn >= o.d_left + c) | (dn <= o.d_right - c)):
            return False
    return True


def _empty():
    return np.array([])


@dataclass
class PlanResult:
    """One planning cycle's answer. s, d, v are non-empty exactly when status is EVADING."""

    status: str
    note: str
    side: str = None
    obstacle: object = None          # the obstacle planned around or refused, None when CLEAR
    s: np.ndarray = field(default_factory=_empty)
    d: np.ndarray = field(default_factory=_empty)
    v: np.ndarray = field(default_factory=_empty)
    committed: bool = False          # Spliner: continuing an evasion started earlier
    released: str = None             # Spliner: the release condition met this cycle, if any
    replanned: bool = False          # Spliner: the committed evasion was re-planned this cycle
    speed_cap: float = 0.0           # m/s while FOLLOWING (matching a moving obstacle); 0 = none
    tier: str = None                 # EVADING: 'full' margins, or 'reduced' (the squeeze)

    @property
    def collision_free(self):
        """True when driving on is fine: the raceline (CLEAR) or the evasion (EVADING)."""
        return self.status in COLLISION_FREE


def _evade(obs, ego_s, ego_d, obstacles, conv, params, current_side=None, force_side=None,
           start_tier=FULL):
    """Try every way round, in order: full tier then reduced, preferred side then the other.

    A side is refused (and the next one tried) when its apex is too close to reach, its path
    does not keep the body clear of the track edges (body_fits), or another obstacle is on it.
    Returns (PlanResult or None, reasons, too_close). force_side restricts to that side.
    """
    tiers = [(REDUCED, reduced_params(params))] if start_tier == REDUCED else \
        [(FULL, params), (REDUCED, reduced_params(params))]
    reasons, too_close = [], False
    for tier, p in tiers:
        choice = choose_side(obs, conv, p, current_side, force_side)
        if choice.side is None:
            reasons.append(choice.reason)
            continue
        candidates = [choice]
        if force_side is None:
            other = RIGHT if choice.side == LEFT else LEFT
            left_lo, left_hi, right_lo, right_hi = side_limits(obs, conv, p)
            if (left_hi - left_lo if other == LEFT else right_hi - right_lo) >= 0.0:
                apex = left_lo if other == LEFT else right_hi
                candidates.append(SideChoice(other, float(apex), choice.space_left,
                                             choice.space_right, 'other side'))
        for c in candidates:
            built = build_evasion(ego_s, ego_d, obs, c, conv, p)
            if built is None:
                too_close = True
                reasons.append(f'too close to reach the {c.side} apex')
                continue
            if not body_fits(built[0], built[1], conv, p):
                # A narrow stretch before the obstacle: hold the line, ramp just before the apex.
                late = build_evasion(ego_s, ego_d, obs, c, conv, p, late=True)
                if late is not None and body_fits(late[0], late[1], conv, p):
                    built = late
                else:
                    reasons.append(f'the body does not fit the {c.side} side of the track')
                    continue
            s, d, v = built
            if not path_clear(s, d, obstacles, conv, p):
                reasons.append(f'the way {c.side} is blocked by another obstacle')
                continue
            note = f'overtaking {c.side} ({c.reason}'
            note += '; reduced margins)' if tier == REDUCED else ')'
            return PlanResult(EVADING, note, side=c.side, obstacle=obs, s=s, d=d, v=v,
                              tier=tier), reasons, too_close
    return None, reasons, too_close


def plan(ego_s, ego_d, obstacles, conv, params, current_side=None):
    """One planning cycle from the car's current state, with no memory. See STATUS.

    Drive a car with Spliner: called every cycle this re-derives the lead-in from the car
    and gives up as the car closes in (see COMMITMENT).
    """
    ahead = obstacles_ahead(obstacles, ego_s, conv, params)
    if not ahead:
        return PlanResult(CLEAR, 'clear')

    obs = ahead[0]
    result, reasons, too_close = _evade(obs, ego_s, ego_d, obstacles, conv, params,
                                        current_side)
    if result is not None:
        return result
    if too_close and not any(r.startswith('the ') or r.startswith('the way') for r in reasons):
        return PlanResult(TOO_CLOSE, 'too close to plan an evasion', obstacle=obs)
    last = reasons[-1] if reasons else 'no feasible side'
    return PlanResult(NO_ROOM, f'trailing: {last} (full and reduced margins)', obstacle=obs)


REGIONS = 'regions'                               # plan on collision regions
TRAIL_COLD = 'no collision prediction yet'         # trailing reasons
TRAIL_FORCED = 'collision_prediction forces trailing'


def trailing_mode(regions_seen, force_trailing):
    """REGIONS, or why to trail. force_trailing is the latest fresh value, or None.

    Before collision_prediction has delivered anything there is nothing to plan on but
    what perception sees. Afterwards its own force_trailing (fewer than one opponent lap
    learned, or the opponent off its predicted line) says when its regions cannot be
    trusted. A stale or absent force_trailing is no reason to trail: collision_prediction
    publishes it only while it has an opponent.
    """
    if not regions_seen:
        return TRAIL_COLD
    if force_trailing:
        return TRAIL_FORCED
    return REGIONS


def _age_problem(what, received, now, max_age):
    if received is None:
        return f'no {what} yet'
    if now - received > max_age:
        return f'{what} {now - received:.2f} s old'
    return None


def plan_inputs(now, max_age, ego_received, regions_received, trailing=False,
                perceived_received=None, force_trailing=None, force_received=None):
    """(mode, why not planning or None) for one cycle. Times are arrival times, or None.

    Without trailing this is the old rule: the ego state and the obstacle array must
    both be fresh. With it, the mode comes from trailing_mode, and every mode still needs
    fresh inputs: REGIONS the regions, TRAIL_COLD the perceived obstacles, TRAIL_FORCED
    both (collision_prediction must still be alive). Once collision_prediction has
    delivered, its going stale stops planning; nothing falls back to perception then.
    """
    problem = _age_problem('ego state', ego_received, now, max_age)
    if problem:
        return None, problem
    if not trailing:
        return REGIONS, _age_problem('obstacle array', regions_received, now, max_age)
    fresh_force = (force_trailing if force_received is not None
                   and now - force_received <= max_age else None)
    mode = trailing_mode(regions_received is not None, fresh_force)
    needs = {REGIONS: ('obstacle array',), TRAIL_COLD: ('perceived obstacles',),
             TRAIL_FORCED: ('obstacle array', 'perceived obstacles')}[mode]
    times = {'obstacle array': regions_received, 'perceived obstacles': perceived_received}
    for what in needs:
        problem = _age_problem(what, times[what], now, max_age)
        if problem:
            return mode, problem
    return mode, None


def _follow(nearest, gap, trail_gap, params, reason, ego_v):
    """FOLLOWING behind a moving obstacle, or NO_ROOM only for a time to contact under ttc_min."""
    gap = max(0.0, float(gap))   # overlapped (the nose is past its start): a follow, not a negative TTC
    if ego_v is not None:
        closing = float(ego_v) - float(nearest.vs)
        if closing > 0.0 and gap > 0.0 and gap / closing < params.ttc_min:
            return PlanResult(NO_ROOM, f'trailing: {reason}; time to contact {gap / closing:.1f} s '
                                       f'with a moving obstacle {gap:.1f} m ahead',
                              obstacle=nearest)
    vs = float(nearest.vs)
    cap = vs - params.follow_gain * max(0.0, trail_gap - gap)
    # Floor: match a slow opponent (never faster than it), and never zero
    floor = min(params.follow_min_speed, max(vs, params.follow_creep_speed))
    cap = max(cap, floor)
    return PlanResult(FOLLOWING, f'trailing: {reason}; following a moving obstacle {gap:.1f} m '
                                 f'ahead at {cap:.1f} m/s', obstacle=nearest, speed_cap=cap)


_FINITE_FIELDS = ('s_start', 's_end', 'd_left', 'd_right', 'd_center', 'vs', 'vd')


def _finite(o):
    # a field the caller's object lacks reads as 0.0 (test stand-ins carry no vs/vd); the message has all
    return all(math.isfinite(float(getattr(o, name, 0.0))) for name in _FINITE_FIELDS)


def non_finite(obstacles):
    """True when any obstacle has a non-finite field the planner reads."""
    return not all(_finite(o) for o in obstacles)


def finite_obstacles(obstacles):
    """The obstacles with every field the planner reads finite. A non-finite one is dropped: its
    comparisons would all be False, so it would vanish silently. The caller warns, and the status
    rules in degrade_for_dropped() stop a CLEAR plan from being trusted (never a NO_ROOM stop)."""
    return [o for o in obstacles if _finite(o)]


def degrade_for_dropped(status, note, speed_cap, dropped_recent, known_cap):
    """A non-finite obstacle was dropped recently, so an empty CLEAR plan is not trusted. Then FOLLOWING
    at the last known speed cap if there is one, else CLEAR (the spliner's own note says why). Only a
    CLEAR plan is changed: an evasion or a follow already planned keeps its own verdict."""
    if not dropped_recent or status != CLEAR:
        return status, note, speed_cap
    if known_cap is None:
        return status, note + '; an obstacle with non-finite extents was dropped, no speed cap known', speed_cap
    return (FOLLOWING, note + f'; an obstacle with non-finite extents was dropped: following at the '
                              f'last known speed cap {known_cap:.1f} m/s', float(known_cap))


def degraded_follow(ego_v, follow_min_speed, reason):
    """The ego state cannot be planned from (wrong frame): FOLLOWING with an empty trajectory, at the
    car's own speed (never zero). A stop here would be a phantom stop: local_path would go stale."""
    v = float(ego_v) if ego_v is not None and math.isfinite(float(ego_v)) else 0.0
    cap = max(v, float(follow_min_speed))
    return PlanResult(FOLLOWING, f'degraded: {reason}; following at {cap:.1f} m/s', speed_cap=cap)


def trail(result, ego_s, perceived, conv, params, trail_gap, reason, ego_v=None):
    """Trailing's verdict on result, a plan made on the static perceived obstacles only.

    A moving obstacle inside trail_gap of the nose is FOLLOWED, not stopped for: the car keeps
    the raceline and its speed is capped to the obstacle's along-track speed, pulled down while
    the gap is inside trail_gap (adaptive cruise). The cap never falls below follow_min_speed,
    so a moving obstacle never commands a stop. The stop (NO_ROOM) is kept for the two cases
    that need it: a static obstacle on the way round, and a time to contact under ttc_min
    (ego_v, the car's along-track speed, needed for that check). An evasion already planned
    into a moving obstacle is still NO_ROOM.
    """
    # Unlike obstacles_ahead, a moving obstacle counts until it is wholly behind the
    # car's tail: one alongside is still in the way.
    perceived = finite_obstacles(perceived)
    tail = ego_s - params.car_rear
    moving = sorted((o for o in perceived
                     if not o.is_static and abs(o.d_center) <= params.on_line_threshold
                     and conv.ds(tail, o.s_end) > 0
                     and conv.ds(ego_s, o.s_start) < params.lookahead),
                    key=lambda o: float(conv.ds(ego_s, o.s_start)))
    if not moving:
        return result
    nearest = moving[0]
    gap = float(conv.ds(ego_s + params.car_front, nearest.s_start))
    # A refusal (NO_ROOM: sides do not fit, no feasible side) round a MOVING obstacle is a follow,
    # wherever the obstacle is in the lookahead. Only a static obstacle, or a time to contact under
    # ttc_min (inside _follow), stops the car. Porto run 33f0f25: 11 such stops at 986-998 s, each
    # with the car 2 moving at 0.8-1.7 m/s and 2.7-7.5 m ahead, beyond trail_gap, so the old gate
    # (gap < trail_gap) let them through as zero-speed stops.
    if result.status == NO_ROOM and result.obstacle is not None and not result.obstacle.is_static:
        return _follow(nearest, gap, trail_gap, params, reason, ego_v)
    # TOO_CLOSE behind a MOVING obstacle is a follow, not a stop: the apex is out of reach only
    # because the car is behind a car that is itself moving, so the car keeps the gap and the
    # evasion is retried each cycle. A static obstacle, or a time to contact under ttc_min
    # (checked below), is still a stop.
    too_close_moving = (result.status == TOO_CLOSE and result.obstacle is not None
                        and not result.obstacle.is_static)
    # An evasion round a STATIC obstacle is not abandoned for a moving car: following would
    # drive the raceline into the static one. It stops (NO_ROOM) as before.
    static_evasion = (result.status == EVADING and result.obstacle is not None
                      and result.obstacle.is_static)
    if gap < trail_gap or too_close_moving:
        if result.status == NO_ROOM or (result.status == TOO_CLOSE and not too_close_moving):
            return result          # already a stop: never turn a stop into a follow
        if static_evasion:
            return PlanResult(NO_ROOM, f'trailing: {reason}; moving obstacle {gap:.1f} m ahead '
                                       f'on a round a static obstacle', obstacle=nearest)
        return _follow(nearest, gap, trail_gap, params, reason, ego_v)
    if result.status == EVADING and not path_clear(result.s, result.d, moving, conv, params):
        if static_evasion:         # a static obstacle round which a moving car is on the way: stop
            return PlanResult(NO_ROOM, f'trailing: {reason}; a moving obstacle is on the way '
                                       f'{result.side}', obstacle=nearest)
        # A moving car on the evasion path of a moving obstacle: abandon it and follow
        return _follow(nearest, gap, trail_gap, params, reason, ego_v)
    return result


@dataclass
class Commitment:
    """An evasion in progress, fixed in absolute s from when it started."""

    s: np.ndarray
    d: np.ndarray
    v: np.ndarray
    side: str
    obstacle: object
    note: str
    tier: str = FULL


class Spliner:
    """plan() with memory: commits to an evasion once it starts. See COMMITMENT.

    step() returns a PlanResult. result.committed is True while continuing an evasion
    started earlier; result.released names the release condition met this cycle (passed,
    gone, blocked, off line), else None.
    """

    def __init__(self, conv, params):
        self.conv = conv
        self.params = params
        self.committed = None
        self.clamped_rejoins = 0    # rejoin paths that did not fit the track: driven clamped, counted
        self.side = None            # last side taken, for choose_side's hysteresis
        self.rejoining = False      # an evasion ended off the raceline (REJOIN)
        self._current = None        # the committed obstacle as last seen, for _replan

    def _remaining(self, ego_s):
        """Index of the first committed sample at or ahead of the car, or None past the end."""
        c = self.committed
        u = arc(c.s, self.conv.length)
        u_car = self.conv.ds(c.s[0], ego_s)
        if u_car > u[-1]:
            return None
        return min(int(np.searchsorted(u, max(u_car, 0.0), side='left')), len(u) - 1)

    def _matches(self, o):
        c = self.committed.obstacle
        tol = self.params.match_tolerance
        return (abs(self.conv.ds(c.s_center, o.s_center)) <= tol
                and abs(o.d_center - c.d_center) <= tol)

    def _is_committed_one(self, o):
        """The committed obstacle, as recomputed: its id, else matching it or overlapping it."""
        c = self.committed.obstacle
        cid, oid = getattr(c, 'id', None), getattr(o, 'id', None)
        if cid is not None and oid is not None:
            return cid == oid
        return (self._matches(o) or (self.conv.ds(c.s_start, o.s_end) > 0
                                     and self.conv.ds(o.s_start, c.s_end) > 0))

    def _same_id(self, o):
        cid = getattr(self.committed.obstacle, 'id', None)
        return cid is not None and getattr(o, 'id', None) == cid

    def release_reason(self, ego_s, ego_d, obstacles):
        """Why the commitment must go now, 'replan', or None to keep it. See COMMITMENT."""
        c = self.committed
        i = self._remaining(ego_s)
        if i is None:
            return 'passed'
        # Alongside means the nose has reached the obstacle as it is NOW. For an obstacle
        # with an id that is the current one of that id: a collision region can slide
        # metres ahead after the commit (porto, constant-speed opponent at 2 m/s: committed
        # on s 1.7..5.7, the catch came at s 8.1..9.2), and judging "alongside" by the
        # committed copy held a path whose rejoin then steered into the opponent.
        ref = c.obstacle
        if getattr(c.obstacle, 'id', None) is not None:
            ref = next((o for o in obstacles if self._same_id(o)), c.obstacle)
        nose_reached_it = self.conv.ds(ego_s + self.params.car_front, ref.s_start) <= 0
        if not nose_reached_it and getattr(c.obstacle, 'id', None) is not None:
            return self._region_reason(ego_s, ego_d, obstacles, i)
        if not nose_reached_it and not any(self._matches(o) for o in obstacles):
            # Only while it is still ahead of the nose: a forward sensor loses an obstacle
            # once it is beside or behind the car, and releasing then would steer the car
            # back into it. Alongside, its disappearance is held until 'passed'.
            return 'gone'
        # Alongside, the committed obstacle itself cannot block (see COMMITMENT). Before
        # that it can: moving onto the path means the opponent will be there.
        check = ([o for o in obstacles if not self._is_committed_one(o)] if nose_reached_it
                 else obstacles)
        if not path_clear(c.s[i:], c.d[i:], check, self.conv, self.params):
            return 'blocked'
        u = arc(c.s, self.conv.length)
        d_here = float(np.interp(max(self.conv.ds(c.s[0], ego_s), 0.0), u, c.d))
        if abs(ego_d - d_here) > self.params.max_commit_offset:
            return 'off line'
        return None

    def _off_line(self, ego_s, ego_d):
        c = self.committed
        u = arc(c.s, self.conv.length)
        d_here = float(np.interp(max(self.conv.ds(c.s[0], ego_s), 0.0), u, c.d))
        return abs(ego_d - d_here) > self.params.max_commit_offset

    def _region_reason(self, ego_s, ego_d, obstacles, i):
        """Before alongside, for an obstacle with an id: gone, blocked by another, off
        line, 'replan' when it moved (RE-PLAN ON THE COMMITTED SIDE), or None."""
        c = self.committed
        current = next((o for o in obstacles if self._same_id(o)), None)
        if current is None:
            return 'gone'
        others = [o for o in obstacles if not self._same_id(o)]
        if not path_clear(c.s[i:], c.d[i:], others, self.conv, self.params):
            return 'blocked'
        if self._off_line(ego_s, ego_d):
            return 'off line'
        moved = (not self._matches(current)
                 or not path_clear(c.s[i:], c.d[i:], [current], self.conv, self.params))
        if moved:
            self._current = current
            return 'replan'
        return None

    def _replan(self, ego_s, ego_d, obstacles):
        """RE-PLAN ON THE COMMITTED SIDE, on the committed tier. A PlanResult, or the release reason."""
        c, obs = self.committed, self._current
        result, reasons, too_close = _evade(obs, ego_s, ego_d, obstacles, self.conv, self.params,
                                            force_side=c.side, start_tier=c.tier)
        if result is None:
            if too_close:
                return 'too close'
            if any(r.startswith('the way') for r in reasons):
                return 'blocked'
            return 'no room on the committed side'
        note = f'overtaking {c.side} (re-planned: the region moved' + \
            ('; reduced margins)' if result.tier == REDUCED else ')')
        self.committed = Commitment(result.s, result.d, result.v, c.side, obs, note, result.tier)
        return PlanResult(EVADING, note, side=c.side, obstacle=obs, s=result.s, d=result.d,
                          v=result.v, committed=True, replanned=True, tier=result.tier)

    def step(self, ego_s, ego_d, obstacles):
        obstacles = finite_obstacles(obstacles)
        released = None
        if self.committed is not None:
            released = self.release_reason(ego_s, ego_d, obstacles)
            if released == 'replan':
                replanned = self._replan(ego_s, ego_d, obstacles)
                if isinstance(replanned, PlanResult):
                    return replanned
                released = replanned
            if released is None:
                c = self.committed
                i = self._remaining(ego_s)
                return PlanResult(EVADING, c.note, side=c.side, obstacle=c.obstacle,
                                  s=c.s[i:], d=c.d[i:], v=c.v[i:], committed=True)
            self.committed = None
            self.rejoining = True

        result = plan(ego_s, ego_d, obstacles, self.conv, self.params, self.side)
        result.released = released
        if result.status == EVADING:
            self.committed = Commitment(result.s, result.d, result.v, result.side,
                                        result.obstacle, result.note, result.tier)
            self.side = result.side
            self.rejoining = False
        elif result.status == CLEAR and self.rejoining:
            if abs(ego_d) <= self.params.rejoin_threshold:
                self.rejoining = False
            else:
                result = self._rejoin(ego_s, ego_d, obstacles, released)
        return result

    def _rejoin(self, ego_s, ego_d, obstacles, released):
        """The REJOIN path from where the car is, or a refusal if something is on it."""
        raw_s, raw_d, _ = build_rejoin(ego_s, ego_d, self.conv, self.params, clamp=False)
        s, d, v = build_rejoin(ego_s, ego_d, self.conv, self.params)
        if not body_fits(raw_s, raw_d, self.conv, self.params):
            # Driven, not refused: a refusal here left the car stopped off the line (live run, c1ad110).
            # The clamped path is driven at the follow floor, and counted so the rate is visible.
            self.clamped_rejoins += 1
            cap = float(self.params.follow_min_speed)
            v = np.minimum(v, cap)
            note = (f'rejoining the raceline from d {ego_d:+.2f}, clamped to the track (the body does '
                    f'not fit): at {cap:.1f} m/s')
            if not path_clear(s, d, obstacles, self.conv, self.params):
                return PlanResult(NO_ROOM, 'trailing: the way back to the raceline is blocked',
                                  released=released)
            return PlanResult(EVADING, note, s=s, d=d, v=v, released=released)
        if not path_clear(s, d, obstacles, self.conv, self.params):
            return PlanResult(NO_ROOM, 'trailing: the way back to the raceline is blocked',
                              released=released)
        return PlanResult(EVADING, f'rejoining the raceline from d {ego_d:+.2f}', s=s, d=d, v=v,
                          released=released)
