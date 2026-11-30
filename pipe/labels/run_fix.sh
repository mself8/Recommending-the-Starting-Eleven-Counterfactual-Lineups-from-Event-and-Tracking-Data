#!/bin/bash
# After the fix for G1 condition 1 (a team possession ends where its last player possession ends), rebuilds the attempts, team terms and checks for all variants. Also builds the new clear variant (clear possessions).
# flock $REPO_ROOT/.heavy.lock nice -n 19 bash run_fix.sh
set -uo pipefail
cd ${REPO_ROOT:?}/pipe/labels; mkdir -p logs
PY=${PYTHON:-python}
step () { local n=$1; shift; local t0=$(date +%s); echo "== $n $(date +%T)"; "$@" > logs/$n.log 2>&1 || { echo "!! $n 실패"; tail -5 logs/$n.log; exit 1; }; echo "   $n $(( $(date +%s) - t0 ))s · $(tail -1 logs/$n.log | cut -c1-200)"; }
for v in raw smooth merge clear; do step fix_attempts_$v $PY -W ignore attempts.py --variant $v --workers 16; done
for v in raw smooth merge clear; do step fix_team_terms_$v $PY -W ignore team_terms.py --variant $v; done
for v in raw smooth merge clear; do step fix_sc_outcome_$v $PY -W ignore check_sc_outcomes.py --variant $v; done
step fix_phase_merge $PY -W ignore phase_smooth.py --variant merge --workers 16
step fix_phase_clear $PY -W ignore phase_smooth.py --variant clear --workers 16
for v in raw smooth merge clear; do step fix_g1_$v $PY -W ignore report_g1.py --items 2,3,4,x,lost,6,7,9 --variant $v; done
echo "끝 $(date +%T)"
