#!/bin/bash
# Runs the steps after phase_all.py in order (computations over the full data, so under a single flock). Logs: logs/<step>.log
# flock $REPO_ROOT/.heavy.lock nice -n 19 bash run_after_phase.sh
set -uo pipefail
cd ${REPO_ROOT:?}/pipe/labels; mkdir -p logs
PY=${PYTHON:-python}
step () { local n=$1; shift; local t0=$(date +%s); echo "== $n $(date +%T)"; "$@" > logs/$n.log 2>&1 || { echo "!! $n 실패"; tail -5 logs/$n.log; exit 1; }; echo "   $n $(( $(date +%s) - t0 ))s · $(tail -1 logs/$n.log | cut -c1-200)"; }
step mark $PY -W ignore mark_excluded.py
step repro $PY -W ignore check_repro.py
step lineups $PY -W ignore lineups.py --workers 8
step phase_smooth $PY -W ignore phase_smooth.py --workers 16
step attempts_raw $PY -W ignore attempts.py --variant raw --workers 16
step attempts_smooth $PY -W ignore attempts.py --variant smooth --workers 16
step team_terms_raw $PY -W ignore team_terms.py --variant raw
step team_terms_smooth $PY -W ignore team_terms.py --variant smooth
step sc_counts $PY -W ignore check_sc_counts.py
step merge $PY -W ignore select_merge.py
step sc_outcome_raw $PY -W ignore check_sc_outcomes.py --variant raw
step sc_outcome_smooth $PY -W ignore check_sc_outcomes.py --variant smooth
step g1_raw $PY -W ignore report_g1.py --items 1,2,2b,3,4,x,6,7,9,10,11 --variant raw
step g1_smooth $PY -W ignore report_g1.py --items 2,3,4,x,6,7,9 --variant smooth
step g1_subs $PY -W ignore report_g1.py --items 8
echo "끝 $(date +%T)"
