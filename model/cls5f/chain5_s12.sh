#!/bin/bash
# Rerun only the s12 (check) steps of chain5.sh.
# Why the run stopped: val/sc_vis*.parquet was missing -> build it first with sc_vis5.py. The other commands are the same as in chain5.sh.
# Changes: process cap SSAC_WORKERS 20 -> 12 (shared-machine rule: at most 16), no bytecode files are written.
# Usage: SSAC5_SPLIT=y24 flock <REPO_ROOT>/.heavy.lock ./chain5_s12.sh
set -uo pipefail
cd ${REPO_ROOT:?}/model/cls5f
PY=${PYTHON:-python}; R=${REPO_ROOT:?}/tracking/phase_v2/sc_rep
export SSAC5_SPLIT SSAC5_K=5 SSAC_OUT=${DATA_ROOT:?}/cls5f/$SSAC5_SPLIT/out SSAC_WORKERS=12 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
L=logs/$SSAC5_SPLIT; mkdir -p $L
step () { local n=$1; shift; local t0=$(date +%s); echo "== $n $(date +%T)"; "$@" > $L/$n.log 2>&1 || { echo "!! $n 실패"; tail -5 $L/$n.log; exit 1; }; echo "   $n $(( $(date +%s) - t0 ))s · $(tail -1 $L/$n.log | cut -c1-160)"; }
r5 () { nice -n 19 $PY -W ignore run5.py "$@"; }
[ -f $SSAC_OUT/tracking/sc_rep/val/sc_vis.parquet ] || step s12_scvis nice -n 19 $PY -W ignore sc_vis5.py --workers 12
step s12_tableA r5 $R/final_eval_v5.py table A
step s12_runB r5 $R/final_eval_v5.py run B
step s12_tableB r5 $R/final_eval_v5.py table B
echo "5폴드 탐지기 점검 끝 $SSAC5_SPLIT $(date +%T)"
