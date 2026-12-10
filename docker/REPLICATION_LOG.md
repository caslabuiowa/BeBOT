---
venue: IROS
year: 2019
repo: caslabuiowa__BeBOT
url: https://github.com/caslabuiowa/BeBOT
commit: 374b648
paper: "BeBOT: Bernstein Polynomial Toolkit for Trajectory Generation"
languages: Python (C openGJK extension, MATLAB example of openGJK only)
ros: none
upstream_docker: none
replication_files: Dockerfile, .dockerignore, docker/run_demo.sh, docker/demo_eval.py, docker/test_bebot.py, docker/headless/sitecustomize.py
base_image: python:3.9-slim-bookworm
gpu_required: "no"
data: bundled (example parameters, HawksLogo CSV)
demo: pytest on bundled Tests scripts + Bernstein property checks; SLSQP solves of Dubins time-optimal (4 degree elevations), 3-vehicle cluttered environment, 4-flight air traffic control with cost/solve time/constraint checks on dense samples; unmodified Examples scripts run headless saving figures
run_command: docker build --progress=plain -t osrr/caslabuiowa__bebot:demo . && docker run --rm --name osrr_bebot -u $(id -u):$(id -g) -v $PWD/bebot_out:/out osrr/caslabuiowa__bebot:demo
result: success
result_detail: pytest 12 passed; 5/5 optimisations converged with all sampled constraints satisfied (Dubins tf 7.64/7.12/6.45 s for degElev 30/100/exact, 0.03-0.27 s; cluttered 3 veh cost 109.4, 3.0 s, min obs dist 2.54>=2, min veh dist 3.08>=1; ATC 4 flights 17.03 h total, 2.9 s); 4 unmodified example scripts exit 0, 24 figures
fixes: pinned Python 3.9 + numpy/scipy/numba/matplotlib/cartopy of the 2020-22 era (bebotenv.yml unpinned); repo copied to /opt/BeBOT with PYTHONPATH=/opt:/opt/BeBOT for the mixed 'BeBOT.polynomial' / 'polynomial' imports; openGJK Cython wrapper built with its own setup.py; Examples/utils.saveFigs os.mkdir needs existing Figures/ dir; plt.show patched (sitecustomize) to save PNGs headless
image_size: 1.02 GB
build_minutes: 2
work_minutes: 30
date: "2026-12-05"
---

## Summary

BeBOT transcribes trajectory-generation optimal control problems into NLPs over Bernstein
polynomial control points, solved with SciPy SLSQP; constraints are imposed on degree-elevated
control points (convex hull property). The replication builds a CPU-only Python 3.9 image,
runs the bundled `Tests/` scripts under pytest together with property checks, solves three of
the paper's example problems while independently verifying the constraints by dense sampling of
the continuous-time curves, and runs the unmodified example scripts headless. Everything passes
in about 30 s.

## Repository

- Pure Python package (`polynomial/`, `optimization/`, `constants.py`), `Examples/` (paper
  examples, plain scripts with `plt.show()`), `Tests/` (three plain scripts, not pytest),
  `ext/openGJK` (frozen C GJK library with Cython wrapper, optional for `minDist`/`collCheck`).
- Dependencies: `bebotenv.yml` conda env (cartopy, matplotlib, numba, numpy, pandas, scipy,
  spyder), unpinned. No Docker, no ROS, no GPU. Last commit 2023-06 (code from 2020-21).
- Imports mix `from polynomial.bernstein import` and `from BeBOT.polynomial.base import`, so the
  checkout must be named `BeBOT` with both it and its parent on `PYTHONPATH`.

## Steps

1. Read README, `bebotenv.yml`, Tests, Examples. Tests are scripts with `__main__` blocks; the
   examples call `plt.show()` and some save SVGs via `Examples/utils.saveFigs`.
2. Dockerfile: `python:3.9-slim-bookworm` (f-string `=` needs >= 3.8), numpy 1.23.5, scipy 1.9.3,
   numba 0.56.4, matplotlib 3.6.3, pandas 1.5.3, shapely 2.0.1, pyproj 3.5.0, cartopy 0.22.0 (wheels,
   only used for the ATC Mercator projection), Cython<3, pytest 7.4.4. Repo copied to `/opt/BeBOT`,
   `PYTHONPATH=/opt:/opt/BeBOT`.
3. openGJK: the Cython wrapper is built with the upstream `ext/openGJK/examples/cython/setup.py`
   (the `.pyx` pulls in `../../openGJK.c` through its `# distutils:` directives); the build checks
   `pygjk` (distance between two parallel segments 2 apart -> `openGJK dist 2.0`).
   First build ~2 min (pip layer 58 s).
4. `docker/test_bebot.py` (pytest): runs `Tests/BernsteinTests.py`, `Tests/TrueMinimum.py`,
   `Tests/SequentialPlanning.py` as `__main__`; compares `_min`, `trueMin` and `Bernstein.min`
   to dense sampling; checks end points / convex hull, derivative (finite differences), degree
   elevation, split, arithmetic, normSquare; checks that the `optimization/` constraint vectors are
   conservative bounds; openGJK `minDist` vs sampled distance.
5. `docker/demo_eval.py`: imports the unmodified example modules and reproduces their `__main__`
   setup (initial guess, bounds, SLSQP options). First run: ATC flagged FAIL because
   `min(nonlcon) = -4.02` - this is the max-speed-squared constraint in (m/s)^2 (260^2 = 67600),
   i.e. a 0.003 % violation left by SLSQP with the example's `ftol=60`; the sampled speed max is
   258 m/s. Changed the PASS criterion to "SLSQP success and all continuous-time constraints hold on
   2001 samples per curve (rel. tol 1e-3)", min(nonlcon) is reported.
6. Unmodified scripts: `DubinsCarTimeOptimal.py` crashed in `saveFigs('Figures/Dubins')`
   (`FileNotFoundError`, `os.mkdir` of a nested dir; the repo's `Examples/Figures` exists
   upstream) -> run_demo.sh creates `Figures/` in each script's working dir.
   `docker/headless/sitecustomize.py` (only on PYTHONPATH for this step) forces Agg and makes
   `plt.show()` save every open figure as PNG.
7. Matplotlib cache warning with `-u uid` -> `MPLCONFIGDIR=/tmp/matplotlib`.

## Result

```
[demo] === 1/3 pytest (bundled Tests/ + property checks) ===
docker/test_bebot.py::test_bundled_script_runs[BernsteinTests.py] PASSED [  8%]
docker/test_bebot.py::test_bundled_script_runs[TrueMinimum.py] PASSED    [ 16%]
docker/test_bebot.py::test_bundled_sequential_planning_script PASSED     [ 25%]
docker/test_bebot.py::test_bernsteintests_min[0-0.0-1.0] PASSED          [ 33%]
docker/test_bebot.py::test_bernsteintests_min[0-10.0-20.0] PASSED        [ 41%]
docker/test_bebot.py::test_bernsteintests_min[1-0.0-1.0] PASSED          [ 50%]
docker/test_bebot.py::test_bernsteintests_min[1-10.0-20.0] PASSED        [ 58%]
docker/test_bebot.py::test_truemin_random PASSED                         [ 66%]
docker/test_bebot.py::test_endpoints_and_convex_hull PASSED              [ 75%]
docker/test_bebot.py::test_derivative_split_elevation_arithmetic PASSED  [ 83%]
docker/test_bebot.py::test_constraint_functions_are_conservative PASSED  [ 91%]
docker/test_bebot.py::test_opengjk_min_distance PASSED                   [100%]
============================== 12 passed in 5.66s ==============================
[demo] PYTEST: PASS
[demo] === 2/3 trajectory optimisation examples ===
[eval] Dubins time-optimal (degElev=0): INFO (no elevation, approximate constraints) | cost=9.13804 | slsqp success=True nit=17 | solve_time=0.52s | min(nonlcon)=-1.05e-07 | sampled: tf=9.138, vmax=1.794, |w|max=1, min_obs_dist=1.109 | sampled_ok=True
[eval] Dubins time-optimal (degElev=30): PASS | cost=7.63738 | slsqp success=True nit=23 msg="Optimization terminated successfully" | solve_time=0.08s | min(nonlcon)=-2.53e-07 | sampled: tf=7.637, vmax=2.199, |w|max=1, min_obs_dist=1.094
[eval] Dubins time-optimal (degElev=100): PASS | cost=7.1201 | slsqp success=True nit=6 msg="Optimization terminated successfully" | solve_time=0.03s | min(nonlcon)=-2.32e-11 | sampled: tf=7.12, vmax=2.348, |w|max=1, min_obs_dist=1.049
[eval] Dubins time-optimal (degElev=inf): PASS | cost=6.44957 | slsqp success=True nit=35 msg="Optimization terminated successfully" | solve_time=0.27s | min(nonlcon)=-5.61e-12 | sampled: tf=6.45, vmax=2.734, |w|max=1, min_obs_dist=1
[eval] Cluttered environment (3 vehicles, 6 obstacles): PASS | cost=109.391 | slsqp success=True nit=96 msg="Optimization terminated successfully" | solve_time=3.05s | min(nonlcon)=-7.33e-08 | sampled: vmax=1.483, |w|max=0.5061, min_obs_dist=2.543, min_veh_dist=3.083
[eval] Air traffic control (4 flights, US cities): PASS | cost=61307.4 | slsqp success=True nit=140 msg="Optimization terminated successfully" | solve_time=2.91s | min(nonlcon)=-4.02 | sampled: flight_times_h=17.03, vmax=258, vmin=202.1, |w|max=0.0006915, min_veh_dist=3.102e+05
[demo] EVAL: PASS (5/5 problems)
[demo] === 3/3 unmodified Examples/*.py scripts (Agg backend) ===
[demo] script BernsteinProperties: exit=0 figures_saved=9  ()
[demo] script DubinsCarTimeOptimal: exit=0 figures_saved=8  (Optimization terminated successfully    (Exit mode 0);Computation time: 0.12897300720214844;Optimization terminated successfully    (Exit mode 0);Computation time: 0.08204793930053711;)
[demo] script ClutteredEnvironment: exit=0 figures_saved=1  (Optimization terminated successfully    (Exit mode 0);)
[demo] script AirTrafficControl: exit=0 figures_saved=6  (Optimization terminated successfully    (Exit mode 0);)
[demo] RESULT: PASS
```

Figures: `/out/figures/{dubins_time_optimal,cluttered_environment,air_traffic_control}.png`
plus the scripts' own SVGs (`scripts/DubinsCarTimeOptimal/Figures/Dubins/*.svg`,
`scripts/AirTrafficControl/ATC_Figures/*.svg`) and PNGs of every `plt.show()`. The cluttered
environment plot shows 3 vehicles crossing between 6 obstacles without entering the
radius-2 discs. Dubins: higher degree elevation gives less conservative constraints and a
shorter final time (9.14 s no elevation, 7.64 s elev 30, 7.12 s elev 100, 6.45 s exact extrema).

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/caslabuiowa__BeBOT.git
cd caslabuiowa__BeBOT
docker build --progress=plain -t osrr/caslabuiowa__bebot:demo .
docker run --rm --name osrr_bebot -u $(id -u):$(id -g) -v $PWD/bebot_out:/out osrr/caslabuiowa__bebot:demo
# subsets: -e DEMO_EXAMPLES="Dubins" -e DEMO_RUN_SCRIPTS=0
```

## Limitations / notes

- CPU only, no GPU path needed. Total runtime ~30 s.
- The large examples (`3D_CAS_101veh_*`, `3D_HawksLogo_1000veh_sequential`, `HawksLogoSequentialNew`,
  `SequentialSwarm`, `AirTrafficControlSpatial`) were not run in the default demo (long runtimes);
  they can be added with `DEMO_SCRIPTS=...`.
- Bundled `Tests/` are not pytest tests; they are executed via a pytest wrapper and checked
  against sampling. Solve times are on this host's CPU (paper timings are not directly comparable).
- The ATC example leaves a tiny control-point constraint violation (0.003 % of vmax^2) due to its
  loose `ftol=60`; the continuous-time constraints are satisfied.
- `bernstein.py` emits harmless DeprecationWarnings (invalid escape sequences in docstrings).
