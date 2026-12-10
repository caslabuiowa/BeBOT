# BeBOT (IROS 2019) - Bernstein/Bezier Optimal Trajectories toolkit, headless replication.
#
# Build:
#   docker build --progress=plain -t osrr/caslabuiowa__bebot:demo .
# Run the demo (pytest on the bundled Tests + paper examples solved with SLSQP, figures saved):
#   docker run --rm --name osrr_bebot -u $(id -u):$(id -g) -v $PWD/bebot_out:/out osrr/caslabuiowa__bebot:demo
# Outputs in /out: pytest.log, eval.log, figures/*.png, scripts/<Example>/ (logs + figures).
# Options (env): DEMO_EXAMPLES="Dubins Cluttered ATC" (subset of optimisation examples),
#                DEMO_RUN_SCRIPTS=1 (default; 0 skips running the unmodified Examples/*.py scripts),
#                DEMO_SCRIPTS="BernsteinProperties DubinsCarTimeOptimal ClutteredEnvironment AirTrafficControl"
# Interactive shell:
#   docker run --rm -it --name osrr_bebot osrr/caslabuiowa__bebot:demo bash
#
# The repo uses both `from polynomial.bernstein import ...` and `from BeBOT.polynomial...`
# imports, so it is copied to /opt/BeBOT and both /opt and /opt/BeBOT are on PYTHONPATH.
# Versions pinned to the 2020-2022 era of the code (bebotenv.yml is unpinned).
FROM python:3.9-slim-bookworm

ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1 MPLBACKEND=Agg \
    PYTHONPATH=/opt:/opt/BeBOT NUMBA_CACHE_DIR=/tmp/numba_cache MPLCONFIGDIR=/tmp/matplotlib
RUN apt-get update && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir numpy==1.23.5 scipy==1.9.3 numba==0.56.4 matplotlib==3.6.3 \
        pandas==1.5.3 shapely==2.0.1 pyproj==3.5.0 cartopy==0.22.0 "Cython<3" pytest==7.4.4

COPY . /opt/BeBOT
# openGJK Cython extension (optional dependency of polynomial/bernstein.py: minDist/collCheck)
RUN cd /opt/BeBOT/ext/openGJK/examples/cython \
    && pip install --no-cache-dir . -v 2>&1 | tail -5 \
    && cd / && python -c "from openGJK_cython import pygjk; import numpy as np; \
print('openGJK dist', pygjk(np.array([[0.,0,0],[1,0,0]]), np.array([[0.,2,0],[1,2,0]])))"

WORKDIR /out
CMD ["bash", "/opt/BeBOT/docker/run_demo.sh"]
