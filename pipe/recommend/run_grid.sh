#!/usr/bin/env bash
# Constant grid: recommendations for 45 settings × 7 rows of our recommender × 2 seasons → evalc per setting (no shuffle z). Heavy-computation lock, nice 19, 15 workers.
set -u
cd ${REPO_ROOT:?}/pipe/recommend
O=${DATA_ROOT:?}/pipe/recommend; L=${REPO_ROOT:?}/.heavy.lock
export PY=${PYTHON:-python} OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 NW=15
echo "격자 추천 시작 $(date +%T)"
flock $L nice -n 19 $PY grid_run.py || exit 1
echo "격자 평가 시작 $(date +%T)"
for d in $O/grid/rec/*/; do
  k=$(basename $d)
  [ -s $O/grid/eval/$k.csv ] && continue
  flock $L nice -n 19 $PY evalc/evalc.py --rec-dir $d --out $O/grid/eval --tag $k > /dev/null || exit 1
done
echo "모두 끝 $(date +%T)"
