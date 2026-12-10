#!/usr/bin/env python3
"""Headless evaluation of BeBOT's trajectory-optimisation examples.

Imports the upstream example modules (Examples/DubinsCarTimeOptimal.py,
Examples/ClutteredEnvironment.py, Examples/AirTrafficControl.py) unmodified, sets up
each problem exactly as in its ``__main__`` block (same initial guess, bounds, SLSQP
options), solves it, and reports:
  * cost, SLSQP exit status, iterations, wall-clock solve time;
  * the constraints as BeBOT enforces them (min of the degree-elevated control-point
    constraint vector nonlcon(x), should be >= 0 up to the solver tolerance);
  * constraint satisfaction checked independently by densely sampling the resulting
    continuous-time curves (speed, angular rate, obstacle and inter-vehicle distances).
Figures (trajectories) are written to $OUT_DIR (default /out/figures).

Prints one ``[eval] <name>: ...`` line per problem and ``[demo] EVAL: PASS|FAIL``.
"""
import importlib.util
import os
import sys
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.optimize import Bounds, minimize  # noqa: E402

REPO = os.environ.get('BEBOT_ROOT', '/opt/BeBOT')
EX_DIR = os.path.join(REPO, 'Examples')
OUT_DIR = os.environ.get('OUT_DIR', '/out/figures')
sys.path.insert(0, EX_DIR)
os.makedirs(OUT_DIR, exist_ok=True)

NS = 2001          # samples per trajectory for the independent check
REL_TOL = 1e-3     # relative tolerance on sampled constraint violations


def load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(EX_DIR, name + '.py'))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def sample(traj, t):
    p = traj(t)
    v = traj.diff()(t)
    a = traj.diff().diff()(t)
    spd = np.linalg.norm(v, axis=0)
    w = (a[1]*v[0] - a[0]*v[1]) / np.maximum(v[0]**2 + v[1]**2, 1e-12)
    return p, spd, w


def check(trajs, vmax, wmax, vmin=None, obstacles=None, dobs=None, dsafe=None):
    """Dense-sampling check of the continuous-time constraints. Returns (ok, dict)."""
    m = {}
    ok = True
    pts = []
    spds, ws = [], []
    for tr in trajs:
        t = np.linspace(tr.t0, tr.tf, NS)
        p, s, w = sample(tr, t)
        pts.append((t, p))
        spds.append(s)
        ws.append(w)
    s = np.concatenate(spds)
    w = np.abs(np.concatenate(ws))
    m['vmax'] = s.max()
    ok &= m['vmax'] <= vmax*(1 + REL_TOL)
    if vmin is not None:
        m['vmin'] = s.min()
        ok &= m['vmin'] >= vmin*(1 - REL_TOL)
    m['|w|max'] = w.max()
    ok &= m['|w|max'] <= wmax*(1 + REL_TOL)
    if obstacles is not None:
        d = min(np.linalg.norm(p - np.asarray(o, float)[:, None], axis=0).min()
                for _, p in pts for o in obstacles)
        m['min_obs_dist'] = d
        ok &= d >= dobs*(1 - REL_TOL)
    if dsafe is not None and len(trajs) > 1:
        dmin = np.inf
        for i in range(len(trajs)):
            for j in range(i + 1, len(trajs)):
                t1 = max(trajs[i].t0, trajs[j].t0)
                t2 = min(trajs[i].tf, trajs[j].tf)
                t = np.linspace(t1, t2, NS)
                dmin = min(dmin, np.linalg.norm(trajs[i](t) - trajs[j](t), axis=0).min())
        m['min_veh_dist'] = dmin
        ok &= dmin >= dsafe*(1 - REL_TOL)
    return bool(ok), m


def fmt(m):
    return ', '.join(f'{k}={v:.4g}' for k, v in m.items())


def report(name, res, dt, ncon_min, ok, m, results):
    # PASS = SLSQP converged and the continuous-time constraints hold on dense samples
    # (rel. tol. 1e-3). min(nonlcon) is reported for information: SLSQP may leave tiny
    # violations of the control-point constraints in absolute units (e.g. ATC: speed^2 in
    # (m/s)^2 off by ~4 out of 260^2 with the example's loose ftol=60).
    status = 'PASS' if (ok and res.success) else 'FAIL'
    print(f'[eval] {name}: {status} | cost={res.fun:.6g} | slsqp success={res.success} '
          f'nit={res.nit} msg="{res.message}" | solve_time={dt:.2f}s | '
          f'min(nonlcon)={ncon_min:.3g} | sampled: {fmt(m)}', flush=True)
    results.append(status == 'PASS')


def run_dubins(results):
    mod = load('DubinsCarTimeOptimal')
    params = mod.Parameters()
    x0 = mod.initGuess(params)
    lb = np.array([-300]*2*(params.deg-3) + [0.001])
    ub = np.array([300]*2*(params.deg-3) + [np.inf])
    bounds = Bounds(lb, ub)
    fig, ax = plt.subplots(figsize=(8, 6))
    for degElev in [0, 30, 100, np.inf]:
        params.degElev = degElev
        cons = [{'type': 'ineq', 'fun': lambda x: mod.nonlcon(x, params)}]
        t0 = time.time()
        res = minimize(mod.cost, x0, constraints=cons, bounds=bounds, method='SLSQP',
                       options={'maxiter': 250, 'disp': False})
        dt = time.time() - t0
        y, tf = mod.reshape(res.x, params.deg, params.inipt, params.finalpt, params.inispeed,
                            params.finalspeed, params.inipsi, params.finalpsi)
        traj = mod.Bernstein(y, t0=0., tf=tf)
        ok, m = check([traj], params.vmax, params.wmax, obstacles=params.obstacles,
                      dobs=params.dsafe)
        m = {'tf': tf, **m}
        ncon = np.min(mod.nonlcon(res.x, params))
        # degElev=0 uses only the raw control points (conservativeness not guaranteed):
        # report it but do not require the sampled check to pass for it.
        name = f'Dubins time-optimal (degElev={degElev})'
        if degElev == 0:
            print(f'[eval] {name}: INFO (no elevation, approximate constraints) | '
                  f'cost={res.fun:.6g} | slsqp success={res.success} nit={res.nit} | '
                  f'solve_time={dt:.2f}s | min(nonlcon)={ncon:.3g} | sampled: {fmt(m)} '
                  f'| sampled_ok={ok}', flush=True)
        else:
            report(name, res, dt, ncon, ok, m, results)
        t = np.linspace(0, tf, 500)
        p = traj(t)
        ax.plot(p[0], p[1], label=f'degElev={degElev}')
        x0 = res.x
    for o in params.obstacles:
        ax.add_artist(plt.Circle(o, radius=params.dsafe, ec='k', fc='r', alpha=0.4))
    ax.set_aspect('equal')
    ax.legend()
    ax.set_title('Dubins car time optimal')
    fig.savefig(os.path.join(OUT_DIR, 'dubins_time_optimal.png'), dpi=100)
    plt.close(fig)


def run_cluttered(results):
    mod = load('ClutteredEnvironment')
    params = mod.Parameters()
    x0 = mod.initGuess(params)
    cons = [{'type': 'ineq', 'fun': lambda x: mod.nonlcon(x, params)}]
    t0 = time.time()
    res = minimize(lambda x: mod.cost(x, params), x0, constraints=cons,
                   bounds=Bounds(-1000, 1000), method='SLSQP',
                   options={'maxiter': 250, 'disp': False})
    dt = time.time() - t0
    y = mod.reshape(res.x, params.deg, params.nveh, params.tf, params.inipts,
                    params.finalpts, params.inispeeds, params.finalspeeds,
                    params.inipsis, params.finalpsis)
    trajs = mod.buildTrajList(y, params.nveh, params.tf)
    ok, m = check(trajs, params.vmax, params.wmax, obstacles=params.obstacles,
                  dobs=params.dobs, dsafe=params.dsafe)
    report(f'Cluttered environment ({params.nveh} vehicles, {len(params.obstacles)} obstacles)',
           res, dt, np.min(mod.nonlcon(res.x, params)), ok, m, results)
    fig, ax = plt.subplots(figsize=(8, 8))
    for i, tr in enumerate(trajs):
        p = tr(np.linspace(tr.t0, tr.tf, 500))
        ax.plot(p[0], p[1], label=f'vehicle {i+1}')
    for o in params.obstacles:
        ax.add_artist(plt.Circle(o, radius=params.dobs, ec='k', fc='gray', alpha=0.5))
    ax.set_aspect('equal')
    ax.legend()
    ax.set_title('Cluttered environment')
    fig.savefig(os.path.join(OUT_DIR, 'cluttered_environment.png'), dpi=100)
    plt.close(fig)


def run_atc(results):
    mod = load('AirTrafficControl')
    params = mod.Parameters()
    x0 = mod.initGuess(params)
    cons = [{'type': 'ineq', 'fun': lambda x: mod.nonlcon(x, params)}]
    lb = np.array([-np.inf]*2*params.nveh*(params.deg-3) + params.nveh*[0.001])
    ub = np.array([np.inf]*2*params.nveh*(params.deg-3) + params.nveh*[np.inf])
    t0 = time.time()
    res = minimize(lambda x: mod.cost(x, params.nveh), x0, constraints=cons,
                   bounds=Bounds(lb, ub), method='SLSQP',
                   options={'maxiter': 300, 'disp': False, 'ftol': 60})
    dt = time.time() - t0
    y, times = mod.reshape(res.x, params.deg, params.nveh, params.inipts,
                           params.finalpts, params.inispeeds, params.finalspeeds,
                           params.inipsis, params.finalpsis)
    trajs = mod.buildTrajList(y, params.nveh, times)
    ok, m = check(trajs, params.vmax, params.wmax, vmin=params.vmin, dsafe=params.dsafe)
    m = {'flight_times_h': 0, **m}
    m['flight_times_h'] = float(np.sum(times)) / 3600
    report(f'Air traffic control ({params.nveh} flights, US cities)', res, dt,
           np.min(mod.nonlcon(res.x, params)), ok, m, results)
    fig, ax = plt.subplots(figsize=(10, 6))
    for i, tr in enumerate(trajs):
        p = tr(np.linspace(tr.t0, tr.tf, 500))
        ax.plot(p[0], p[1], label=f'flight {i+1} ({tr.tf/3600:.2f} h)')
    ax.legend()
    ax.set_title('Air traffic control (Web Mercator, m)')
    fig.savefig(os.path.join(OUT_DIR, 'air_traffic_control.png'), dpi=100)
    plt.close(fig)


RUNNERS = {'Dubins': run_dubins, 'Cluttered': run_cluttered, 'ATC': run_atc}

if __name__ == '__main__':
    which = os.environ.get('DEMO_EXAMPLES', 'Dubins Cluttered ATC').split()
    results = []
    for w in which:
        try:
            RUNNERS[w](results)
        except Exception as e:  # report and continue
            import traceback
            traceback.print_exc()
            print(f'[eval] {w}: FAIL (exception: {e})', flush=True)
            results.append(False)
    ok = bool(results) and all(results)
    print(f'[demo] EVAL: {"PASS" if ok else "FAIL"} ({sum(results)}/{len(results)} problems)')
    sys.exit(0 if ok else 1)
