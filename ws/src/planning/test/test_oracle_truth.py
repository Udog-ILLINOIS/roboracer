"""SIM ONLY oracle detector: the pure ground-truth helpers (planning/oracle_truth.py)."""
import math

import numpy as np
import pytest

from planning.opponent_models import SensorModel, observe
from planning.oracle_truth import TruthMotion, load_map_origin, require_sim_only, world_to_map


def test_world_to_map_uses_the_map_to_world_convention():
    # Same convention as perception's localization_gate.world_to_map: map_to_world.yaml holds
    # world_T_map, so a point at the origin maps to (0, 0), and a rotated map rotates back.
    origin = (2.0, -1.0, math.pi / 2)            # map x axis = world y axis
    x, y, yaw = world_to_map(origin, 2.0, 1.0, math.pi / 2 + 0.3)
    assert (x, y, yaw) == pytest.approx((2.0, 0.0, 0.3))
    assert world_to_map(origin, *origin) == pytest.approx((0.0, 0.0, 0.0))


def test_world_to_map_wraps_yaw():
    # relative yaw crosses +-pi: pi+0.05 against pi-0.1 is +0.15, not -2pi+0.15
    _, _, yaw = world_to_map((0.0, 0.0, math.pi - 0.1), 0.0, 0.0, -math.pi + 0.05)
    assert yaw == pytest.approx(0.15, abs=1e-9)
    # and the other way: pi-0.05 against -pi+0.1 is -0.15
    _, _, yaw = world_to_map((0.0, 0.0, -math.pi + 0.1), 0.0, 0.0, math.pi - 0.05)
    assert yaw == pytest.approx(-0.15, abs=1e-9)


def test_load_map_origin_reads_save_map_format(tmp_path):
    p = tmp_path / 'map_to_world.yaml'
    p.write_text('# ground-truth pose of the map origin in the sim world frame (debugging only)\n'
                 'frame_id: map\nx_m: 1.2345\ny_m: -0.5000\nyaw_rad: 0.12345\n')
    assert load_map_origin(str(p)) == pytest.approx((1.2345, -0.5, 0.12345))


def test_load_map_origin_refuses_missing_and_incomplete(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_map_origin(str(tmp_path / 'nope.yaml'))
    p = tmp_path / 'map_to_world.yaml'
    p.write_text('x_m: 1.0\ny_m: 2.0\n')
    with pytest.raises(ValueError):
        load_map_origin(str(p))


def test_sim_only_guard_refuses_anything_but_true():
    require_sim_only(True)
    for bad in (False, None, 'true', 1, 0):
        with pytest.raises(RuntimeError):
            require_sim_only(bad)


def test_truth_velocity_is_a_finite_difference():
    m = TruthMotion(lap_length=100.0)
    m.update(0.0, 10.0, 0.2)
    m.update(0.1, 10.5, 0.1)
    st = m.state_at(0.1)
    assert st.s == pytest.approx(10.5)
    assert st.vs == pytest.approx(5.0)
    assert st.vd == pytest.approx(-1.0)


def test_truth_velocity_is_not_a_jump_across_the_start_line():
    m = TruthMotion(lap_length=100.0)
    m.update(0.0, 99.8, 0.0)
    m.update(0.1, 0.1, 0.0)          # crossed the line: +0.3 m, not -99.7 m
    st = m.state_at(0.1)
    assert st.s == pytest.approx(0.1)
    assert st.vs == pytest.approx(3.0)


def test_truth_motion_refuses_to_answer_before_a_sample():
    with pytest.raises(RuntimeError):
        TruthMotion(100.0).state_at(0.0)


def test_observe_reports_the_truth_exactly_within_range_and_nothing_beyond():
    lap = 100.0
    m = TruthMotion(lap)
    m.update(0.0, 15.0, 0.4)
    m.update(0.025, 15.0, 0.4)
    sensor = SensorModel(max_range=10.0)          # ideal: no noise, no dropouts, no latency
    rng = np.random.default_rng(0)
    obs = observe(m, 0.025, ego_s=8.0, lap_length=lap, sensor=sensor, rng=rng)
    assert obs is not None
    assert obs.s_center == pytest.approx(15.0)
    assert obs.d_center == pytest.approx(0.4)
    assert observe(m, 0.025, ego_s=1.0, lap_length=lap, sensor=sensor, rng=rng) is None


# ------------------------------------------------------------------ ctl port (sim only)

import json as _json  # noqa: E402
import os as _os  # noqa: E402
import socket as _socket  # noqa: E402
import threading as _threading  # noqa: E402

from planning.oracle_truth import (CtlPoller, fetch_cars_line,  # noqa: E402
                                   parse_cars_reply)

_FIXTURE = _os.path.join(_os.path.dirname(__file__), 'fixtures', 'ctl_cars_reply.json')


def _sample_line():
    with open(_FIXTURE) as f:
        return f.read().strip()


def test_parse_reads_car_2_from_the_real_reply():
    obj = _json.loads(_sample_line())
    want = next(c for c in obj['cars'] if c['car'] == 2)
    assert parse_cars_reply(_sample_line(), car=2) == (want['x'], want['y'], want['yaw'])


def test_parse_refuses_a_reply_that_is_not_ok():
    bad = _json.dumps({'ok': False, 'cars': []})
    with pytest.raises(ValueError, match='not ok'):
        parse_cars_reply(bad, car=2)


def test_parse_refuses_a_missing_car():
    with pytest.raises(ValueError, match='not in ctl cars reply'):
        parse_cars_reply(_json.dumps({'ok': True, 'cars': [{'car': 1, 'x': 0, 'y': 0, 'yaw': 0}]}),
                         car=2)


def test_parse_refuses_a_non_finite_pose():
    line = _json.dumps({'ok': True, 'cars': [{'car': 2, 'x': 'nan', 'y': 0.0, 'yaw': 0.0}]})
    with pytest.raises(ValueError, match='not finite'):
        parse_cars_reply(line, car=2)


def test_parse_refuses_malformed_json():
    with pytest.raises(ValueError):
        parse_cars_reply('{"ok": tru', car=2)


def _serve_once(reply):
    """A local TCP server that answers one `cars` request with `reply` bytes, then closes."""
    srv = _socket.socket()
    srv.bind(('127.0.0.1', 0))
    srv.listen(1)
    seen = {}

    def run():
        conn, _ = srv.accept()
        with conn:
            seen['req'] = conn.recv(64)
            if reply is not None:
                conn.sendall(reply)
        srv.close()

    _threading.Thread(target=run, daemon=True).start()
    return srv.getsockname()[1], seen


def test_fetch_sends_cars_and_reads_one_line():
    port, seen = _serve_once(_sample_line().encode() + b'\n')
    line = fetch_cars_line('127.0.0.1', port, timeout=2.0)
    assert seen['req'] == b'cars\n'
    assert _json.loads(line)['ok'] is True


def test_fetch_without_a_reply_raises():
    port, _ = _serve_once(None)
    with pytest.raises(ConnectionError):
        fetch_cars_line('127.0.0.1', port, timeout=2.0)


def test_poller_stores_the_pose_with_the_receipt_time():
    poller = CtlPoller('h', 1, car=2, fetch=lambda *a: _sample_line())
    assert poller.poll_once(5.0) is True
    t, x, y, yaw = poller.fresh(5.1, max_age=0.2)
    assert t == 5.0 and math.isfinite(x) and math.isfinite(yaw)


def test_a_stale_sample_is_not_fresh():
    poller = CtlPoller('h', 1, car=2, fetch=lambda *a: _sample_line())
    poller.poll_once(5.0)
    assert poller.fresh(5.25, max_age=0.2) is None


def test_a_failed_poll_keeps_the_old_sample_and_goes_stale():
    replies = [_sample_line(), OSError('timed out')]

    def fetch(*a):
        r = replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return r

    poller = CtlPoller('h', 1, car=2, fetch=fetch)
    assert poller.poll_once(5.0) is True
    assert poller.poll_once(5.1) is False           # a timeout is not a new sample
    assert poller.errors == 1
    assert poller.fresh(5.1, max_age=0.2)[0] == 5.0
    assert poller.fresh(5.3, max_age=0.2) is None   # then it goes stale, nothing repeats


def test_a_bad_reply_is_not_stored_as_a_pose():
    poller = CtlPoller('h', 1, car=2, fetch=lambda *a: '{"ok": false}')
    assert poller.poll_once(5.0) is False
    assert poller.fresh(5.0, max_age=0.2) is None
    assert poller.errors == 1


def test_the_poller_counts_polls_and_names_the_last_error():
    """A silent port must be visible in the log, not look like an empty track."""
    replies = [_sample_line(), TimeoutError('timed out')]

    def fetch(*a):
        r = replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return r

    poller = CtlPoller('h', 1, car=2, fetch=fetch)
    poller.poll_once(1.0)
    poller.poll_once(1.1)
    assert poller.polls == 2 and poller.errors == 1
    assert 'TimeoutError' in poller.last_error and 'timed out' in poller.last_error


# ------------------------------------------------------------------ ghost: no physical cars

def _reply(ghost, x=1.0):
    import json as _json
    return _json.dumps({'ok': True, 'ghost': ghost, 'cars': [
        {'car': 2, 'x': x, 'y': 0.5, 'yaw': 0.1}]})


def test_parse_ghost_reads_the_top_level_flag_and_defaults_to_false():
    from planning.oracle_truth import parse_ghost
    assert parse_ghost(_reply(True)) is True
    assert parse_ghost(_reply(False)) is False
    assert parse_ghost('{"ok": true, "cars": []}') is False


def test_a_ghost_reply_keeps_no_sample_so_nothing_is_published():
    from planning.oracle_truth import CtlPoller
    poller = CtlPoller('h', 1, car=2, fetch=lambda *a: _reply(True))
    assert poller.poll_once(10.0) is True
    assert poller.ghost is True
    assert poller.fresh(10.0, 0.2) is None


def test_a_non_ghost_reply_keeps_the_sample():
    from planning.oracle_truth import CtlPoller
    poller = CtlPoller('h', 1, car=2, fetch=lambda *a: _reply(False, x=2.0))
    poller.poll_once(10.0)
    assert poller.ghost is False
    assert poller.fresh(10.0, 0.2) == (10.0, 2.0, 0.5, 0.1)


def test_a_ghost_after_a_real_pose_drops_the_old_sample():
    from planning.oracle_truth import CtlPoller
    replies = iter([_reply(False), _reply(True)])
    poller = CtlPoller('h', 1, car=2, fetch=lambda *a: next(replies))
    poller.poll_once(10.0)
    assert poller.fresh(10.0, 0.2) is not None
    poller.poll_once(10.05)
    assert poller.fresh(10.05, 0.2) is None
