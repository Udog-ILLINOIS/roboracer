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
