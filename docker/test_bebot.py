"""pytest wrapper around BeBOT's bundled Tests/ scripts (they are plain scripts with
``if __name__ == '__main__'`` blocks, not pytest tests) plus checks of the Bernstein
properties the paper relies on, each compared against dense sampling of the curve.

Run inside the image:  cd /opt/BeBOT && pytest -v docker/test_bebot.py
"""
import importlib.util
import os
import runpy

import matplotlib
matplotlib.use('Agg')
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from polynomial.bernstein import Bernstein  # noqa: E402
from optimization.Speed import speed  # noqa: E402
from optimization.AngularRate import angularRate  # noqa: E402
from optimization.TemporalSeparation import temporalSeparation  # noqa: E402
from optimization.ObstacleAvoidance import obstacleAvoidance  # noqa: E402

REPO = os.environ.get('BEBOT_ROOT', '/opt/BeBOT')
TESTS = os.path.join(REPO, 'Tests')
rng = np.random.default_rng(0)

C1 = np.array([[0, 1, 2, 3, 4, 5], [33, 6, 7, 2, 4, 5]], dtype=float)


def _load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(TESTS, name + '.py'))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _dense(bp, n=20001):
    return bp(np.linspace(bp.t0, bp.tf, n))


# --- bundled Tests/ scripts, run as-is -------------------------------------------------
@pytest.mark.parametrize('script', ['BernsteinTests.py', 'TrueMinimum.py'])
def test_bundled_script_runs(script, monkeypatch):
    monkeypatch.chdir(TESTS)
    runpy.run_path(os.path.join(TESTS, script), run_name='__main__')


def test_bundled_sequential_planning_script(monkeypatch):
    # builds 1000 straight-line 3D trajectories from Examples/HawksLogo_1000pts.csv and plots them
    monkeypatch.chdir(TESTS)
    g = runpy.run_path(os.path.join(TESTS, 'SequentialPlanning.py'), run_name='__main__')
    assert len(g['trajs']) == 1000
    d = g['minDist'](g['trajs'][:50])   # the script's minDist helper on a subset
    assert len(d) == 49


# --- Tests/BernsteinTests._min and Tests/TrueMinimum.trueMin vs dense sampling ---------
@pytest.mark.parametrize('t0,tf', [(0., 1.), (10., 20.)])
@pytest.mark.parametrize('dim', [0, 1])
def test_bernsteintests_min(t0, tf, dim):
    mod = _load('BernsteinTests')
    bp = Bernstein(C1, t0=t0, tf=tf)
    assert mod._min(bp, dim=dim) == pytest.approx(_dense(bp)[dim].min(), abs=1e-4)
    assert bp.min(dim) == pytest.approx(_dense(bp)[dim].min(), abs=1e-4)


def test_truemin_random():
    mod = _load('TrueMinimum')
    for _ in range(10):
        bp = Bernstein(rng.normal(size=(1, 8)) * 5, t0=0., tf=3.)
        assert mod.trueMin(bp, tol=1e-8) == pytest.approx(_dense(bp)[0].min(), abs=1e-4)


# --- core Bernstein properties used by BeBOT -------------------------------------------
def test_endpoints_and_convex_hull():
    for _ in range(20):
        cp = rng.normal(size=(2, 7))
        bp = Bernstein(cp, t0=1., tf=4.)
        c = _dense(bp, 2001)
        assert np.allclose(c[:, 0], cp[:, 0]) and np.allclose(c[:, -1], cp[:, -1])
        assert (c.min(axis=1) >= cp.min(axis=1) - 1e-12).all()
        assert (c.max(axis=1) <= cp.max(axis=1) + 1e-12).all()


def test_derivative_split_elevation_arithmetic():
    a = Bernstein(rng.normal(size=(2, 6)), t0=0., tf=2.)
    b = Bernstein(rng.normal(size=(2, 6)), t0=0., tf=2.)
    t = np.linspace(0, 2, 401)
    h = 1e-6
    fd = (a(t[1:-1] + h) - a(t[1:-1] - h)) / (2*h)
    assert np.allclose(a.diff()(t[1:-1]), fd, atol=1e-5)
    assert np.allclose(a.elev(10)(t), a(t))
    assert np.allclose((a + b)(t), a(t) + b(t))
    assert np.allclose((a - b)(t), a(t) - b(t))
    assert np.allclose((a * b)(t), a(t) * b(t))
    assert np.allclose(a.normSquare()(t), (a(t)**2).sum(0))
    c1, c2 = a.split(0.7)
    assert np.allclose(c1(np.linspace(0, .7, 50)), a(np.linspace(0, .7, 50)))
    assert np.allclose(c2(np.linspace(.7, 2, 50)), a(np.linspace(.7, 2, 50)))


def test_constraint_functions_are_conservative():
    """Speed / temporal separation / obstacle constraints from optimization/ are lower
    bounds (convex hull of elevated control points) of the sampled quantities."""
    a = Bernstein(rng.normal(size=(2, 6)) * 3, t0=0., tf=5.)
    b = Bernstein(rng.normal(size=(2, 6)) * 3 + 10, t0=0., tf=5.)
    t = np.linspace(0, 5, 5001)
    v2 = (a.diff()(t)**2).sum(0)
    sp = speed(a)
    assert sp.min() <= v2.min() + 1e-9 and sp.max() >= v2.max() - 1e-9
    ts = temporalSeparation([a, b])
    assert ts.min() <= ((a(t) - b(t))**2).sum(0).min() + 1e-9
    obs = np.array([[1., 2.]])
    oa = obstacleAvoidance([a], obs)
    assert oa.min() <= ((a(t) - obs.T)**2).sum(0).min() + 1e-9
    w = angularRate(a)
    assert np.all(np.isfinite(w))


def test_opengjk_min_distance():
    """Optional openGJK Cython extension: Bernstein.minDist between two curves."""
    pytest.importorskip('openGJK_cython')
    a = Bernstein(np.array([[0., 1, 2, 3], [0, 1, 1, 0]]))
    b = Bernstein(np.array([[0., 1, 2, 3], [3, 2, 2, 3]]))
    ta = _dense(a, 4001)
    tb = _dense(b, 4001)
    true = min(np.linalg.norm(ta - p[:, None], axis=0).min() for p in tb.T[::20])
    md = a.minDist(b)
    md = md[0] if isinstance(md, tuple) else md
    assert md == pytest.approx(true, abs=1e-2)
