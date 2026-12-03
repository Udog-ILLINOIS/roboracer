"""2-D cross product without np.cross.

np.cross on 2-vectors is deprecated since NumPy 2.0 and raises on NumPy 2.5. This returns the z component
(a.x * b.y - a.y * b.x), the same value np.cross gives for 3-vectors with z = 0, for 1-D vectors or arrays of
vectors (last axis = x, y), with broadcasting.
"""

import numpy as np


def cross2(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]
