#!/usr/bin/env bash
# Planning dependencies, run once at image build (see the root Dockerfile).
#  1. apt: Python libs the planning package uses from ROS's Python (centerline extraction, preview).
#  2. TUM global_racetrajectory_optimization (mintime) in its own venv, /opt/tum_venv, so its
#     pinned numpy/casadi/scipy never touch ROS's Python. build_raceline calls it via subprocess.
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
TUM_REPO=https://github.com/TUMFTM/global_racetrajectory_optimization.git
TUM_COMMIT=a9995e2f5407f22eb7fb9dceac2b71a35276bb41   # master, 2021-04-01 (latest upstream)
TUM_DIR=/opt/tum_optimizer
VENV=/opt/tum_venv

apt-get update
apt-get install -y --no-install-recommends \
    python3-scipy python3-skimage python3-matplotlib python3-yaml python3-pytest \
    python3-venv python3-dev build-essential git
rm -rf /var/lib/apt/lists/*

# scikit-learn for predictor_opponent_trajectory (ROS's Python, not the TUM venv). Not apt's
# python3-sklearn: 0.23.2 returns the GP mean as (n, 1), on which upstream's code fails, and only
# from 1.1 does the port match upstream. --no-deps keeps apt's numpy and scipy; 1.3.2 accepts them
# (numpy >= 1.17.3, scipy >= 1.5) and is the version the TUM venv pins.
pip3 install --no-cache-dir --no-deps scikit-learn==1.3.2 joblib==1.3.2 threadpoolctl==3.2.0
python3 -c "
import numpy, scipy, sklearn
from sklearn.gaussian_process import GaussianProcessRegressor
assert sklearn.__version__ == '1.3.2', sklearn.__version__
print('ROS Python: scikit-learn', sklearn.__version__, 'numpy', numpy.__version__, 'scipy', scipy.__version__)
"

# OSQP for the FSDP MPC QP (planning/fsdp_*), in ROS's Python. Pinned to 0.6.3 with qdldl
# 0.1.7.post0: both have cp310 manylinux wheels built before NumPy 2 (2024), so they load on apt's
# numpy 1.21. osqp 0.6.7 and qdldl 0.1.9 post-date that and are not used. --no-deps keeps apt's
# numpy and scipy; the wheels' own requirements (numpy >= 1.7, scipy >= 0.13.2) are met.
pip3 install --no-cache-dir --no-deps osqp==0.6.3 qdldl==0.1.7.post0
python3 -c "
import osqp, numpy as np, scipy.sparse as sp
assert osqp.__version__ == '0.6.3', osqp.__version__
# min 0.5 x^2 - x  s.t.  0 <= x <= 1 has x = 1
prob = osqp.OSQP()
# eps 1e-8 and polish: osqp's default 1e-3 stops at ~0.999; polish gives the exact vertex
prob.setup(P=sp.csc_matrix([[1.0]]), q=np.array([-1.0]), A=sp.csc_matrix([[1.0]]),
           l=np.array([0.0]), u=np.array([1.0]), verbose=False, eps_abs=1e-8, eps_rel=1e-8, polish=True)
res = prob.solve()
x = res.x
assert res.info.status == 'solved', res.info.status
assert abs(x[0] - 1.0) < 1e-6, x
print('ROS Python: osqp', osqp.__version__, 'solves the bound-constrained test QP, x =', x[0])
"

git clone --quiet "$TUM_REPO" "$TUM_DIR"
git -C "$TUM_DIR" checkout --quiet "$TUM_COMMIT"
# Scaling factors / yaw-rate bound configurable for a 1/10 car, the yaw-moment arm fix, and open
# segments (pars optim_opts segment: fixed start state, terminal cost, no lap closure) for planning/tum_segment.py.
git -C "$TUM_DIR" apply "$HERE/tum_mintime.patch"

python3 -m venv "$VENV"
"$VENV/bin/pip" install --no-cache-dir --upgrade pip
"$VENV/bin/pip" install --no-cache-dir -r "$HERE/tum_requirements.txt"
# tph pins quadprog==0.1.7 (no py3.10 build); quadprog comes from tum_requirements.txt instead.
"$VENV/bin/pip" install --no-cache-dir --no-deps trajectory-planning-helpers==0.79
# tph 0.79 vs scipy 1.11: one-line fix in spline_approximation.dist_to_p
patch -p1 -d "$VENV/lib/python3.10/site-packages" < "$HERE/tph_scipy.patch"

# Smoke test: imports and a trivial IPOPT solve (casadi wheels bundle IPOPT + MUMPS).
cd "$TUM_DIR"
MPLBACKEND=Agg "$VENV/bin/python" -c "
import casadi as ca, quadprog, sklearn, trajectory_planning_helpers, opt_mintime_traj, helper_funcs_glob
x = ca.SX.sym('x')
s = ca.nlpsol('s', 'ipopt', {'x': x, 'f': (x - 1) ** 2}, {'ipopt.print_level': 0, 'print_time': 0})
assert abs(float(s(x0=0)['x']) - 1) < 1e-6
print('TUM mintime venv OK, casadi', ca.__version__)
"
