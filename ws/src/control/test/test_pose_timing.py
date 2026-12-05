from control.pose_timing import pose_timing_report


def test_a_fresh_pose_after_a_short_gap_is_silent():
    assert pose_timing_report(10.00, 9.98, 9.95) is None


def test_a_pose_already_old_on_arrival_is_reported_as_late_on_arrival():
    r = pose_timing_report(10.00, 9.70, 9.95)
    assert r.startswith('pose timing: late on arrival')
    assert 'arrival age 0.300 s' in r


def test_no_pose_for_longer_than_the_limit_is_reported_as_a_gap():
    r = pose_timing_report(10.00, 9.99, 9.70)
    assert r.startswith('pose timing: arrived after a gap')
    assert 'gap since last pose 0.300 s' in r


def test_both_late_and_gapped_are_reported_together():
    r = pose_timing_report(10.00, 9.60, 9.70)
    assert r.startswith('pose timing: late and after a gap')


def test_the_first_pose_has_no_gap_to_check():
    assert pose_timing_report(10.00, 9.99, None) is None


def test_an_unstamped_pose_reports_the_gap_but_not_an_age():
    r = pose_timing_report(10.00, 0.0, 9.70)
    assert 'arrival age unknown' in r and 'gap since last pose 0.300 s' in r


def test_the_limit_is_strict():
    assert pose_timing_report(10.00, 9.80, 9.80) is None
