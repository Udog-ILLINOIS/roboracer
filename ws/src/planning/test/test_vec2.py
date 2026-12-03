"""cross2 is the z component of np.cross on 3-vectors, without np.cross (deprecated on 2-vectors since NumPy 2.0,
an error on NumPy 2.5). The affected call sites must run on any NumPy."""
import numpy as np

from planning.vec2 import cross2


def test_matches_np_cross_z_component():
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=(50, 2)), rng.normal(size=(50, 2))
    ref = np.cross(np.column_stack((a, np.zeros(50))), np.column_stack((b, np.zeros(50))))[:, 2]
    np.testing.assert_allclose(cross2(a, b), ref)


def test_single_vectors_and_broadcasting():
    assert cross2([1.0, 0.0], [0.0, 1.0]) == 1.0
    assert cross2([0.0, 1.0], [1.0, 0.0]) == -1.0
    np.testing.assert_allclose(cross2(np.array([[1.0, 0.0], [0.0, 2.0]]), [0.0, 1.0]), [1.0, 0.0])


def test_no_np_cross_on_two_vectors_in_planning():
    """Guard: the 2-D np.cross calls must not come back (they break on NumPy 2.5)."""
    import pathlib
    root = pathlib.Path(__file__).resolve().parents[1] / 'planning'
    hits = [p.name for p in root.glob('*.py') if 'np.cross(' in p.read_text()]
    assert hits == []


def test_segment_projection_works_on_numpy_2():
    from planning import segment_geometry as sg
    xy = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]])
    s_line = np.array([0.0, 10.0, 20.0, 30.0])
    s, d = sg.project_point(xy, s_line, (5.0, 1.0))
    assert abs(s - 5.0) < 1e-9 and abs(d - 1.0) < 1e-9
