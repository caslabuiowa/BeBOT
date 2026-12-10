#!/usr/bin/env bash
# Headless BeBOT demo: (1) pytest on the bundled Tests/ scripts + Bernstein property
# checks, (2) the paper's optimisation examples solved with SLSQP and verified by dense
# sampling (docker/demo_eval.py), (3) optionally the unmodified Examples/*.py scripts
# (DEMO_RUN_SCRIPTS=1) with the Agg backend, figures saved under /out/scripts/<name>.
# Prints "[demo] RESULT: PASS|FAIL".
set -u
OUT=${OUT:-/out}
mkdir -p "$OUT/figures"
cd /opt/BeBOT
rc=0

echo "[demo] === 1/3 pytest (bundled Tests/ + property checks) ==="
python -m pytest -v -p no:cacheprovider -p no:warnings docker/test_bebot.py 2>&1 | tee "$OUT/pytest.log" | grep -v "^$"
[ "${PIPESTATUS[0]}" -eq 0 ] && echo "[demo] PYTEST: PASS" || { echo "[demo] PYTEST: FAIL"; rc=1; }

echo "[demo] === 2/3 trajectory optimisation examples ==="
OUT_DIR="$OUT/figures" python docker/demo_eval.py 2>&1 | tee "$OUT/eval.log"
[ "${PIPESTATUS[0]}" -eq 0 ] || rc=1

if [ "${DEMO_RUN_SCRIPTS:-1}" = "1" ]; then
  echo "[demo] === 3/3 unmodified Examples/*.py scripts (Agg backend) ==="
  for s in ${DEMO_SCRIPTS:-BernsteinProperties DubinsCarTimeOptimal ClutteredEnvironment AirTrafficControl}; do
    mkdir -p "$OUT/scripts/$s/Figures"  # Examples/utils.saveFigs uses os.mkdir (expects Figures/ to exist, as in Examples/)
    ( cd "$OUT/scripts/$s" && PYTHONPATH=/opt/BeBOT/docker/headless:$PYTHONPATH timeout "${DEMO_SCRIPT_TIMEOUT:-600}" python "/opt/BeBOT/Examples/$s.py" > log.txt 2>&1 )
    r=$?
    n=$(find "$OUT/scripts/$s" -type f \( -name '*.svg' -o -name '*.png' -o -name '*.eps' -o -name '*.pdf' \) | wc -l)
    echo "[demo] script $s: exit=$r figures_saved=$n  ($(grep -E 'Optimization terminated|Iteration limit|Positive directional|Computation time' "$OUT/scripts/$s/log.txt" | head -4 | tr '\n' ';'))"
    [ $r -eq 0 ] || rc=1
  done
fi

[ $rc -eq 0 ] && echo "[demo] RESULT: PASS" || echo "[demo] RESULT: FAIL"
exit $rc
