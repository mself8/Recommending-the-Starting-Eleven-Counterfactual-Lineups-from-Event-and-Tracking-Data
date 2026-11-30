#!/bin/bash
# (1) rebuild the appearance spans with the substitution-record errors corrected from tracking → reattach the players on the pitch to the attempt tables of three variants
# (2) attempt table, team terms and checks of the option 'merge segments shorter than 1 s into the previous segment'
# flock $REPO_ROOT/.heavy.lock nice -n 19 bash run_merge.sh
set -uo pipefail
cd ${REPO_ROOT:?}/pipe/labels; mkdir -p logs
PY=${PYTHON:-python}
step () { local n=$1; shift; local t0=$(date +%s); echo "== $n $(date +%T)"; "$@" > logs/$n.log 2>&1 || { echo "!! $n 실패"; tail -5 logs/$n.log; exit 1; }; echo "   $n $(( $(date +%s) - t0 ))s · $(tail -1 logs/$n.log | cut -c1-200)"; }
step lineups2 $PY -W ignore lineups.py --workers 8
step attempts_raw2 $PY -W ignore attempts.py --variant raw --workers 16
step attempts_smooth2 $PY -W ignore attempts.py --variant smooth --workers 16
step attempts_merge $PY -W ignore attempts.py --variant merge --workers 16
step team_terms_merge $PY -W ignore team_terms.py --variant merge
step sc_outcome_merge $PY -W ignore check_sc_outcomes.py --variant merge
step g1_raw2 $PY -W ignore report_g1.py --items 7,8 --variant raw
step g1_smooth2 $PY -W ignore report_g1.py --items 7 --variant smooth
step g1_merge $PY -W ignore report_g1.py --items 2,3,4,x,6,7,9 --variant merge
echo "끝 $(date +%T)"
