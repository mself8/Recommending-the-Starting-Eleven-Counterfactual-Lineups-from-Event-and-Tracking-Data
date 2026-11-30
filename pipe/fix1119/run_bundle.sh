#!/usr/bin/env bash
# fix1119 label bundle (labels26_fix1119): runs the copy of the label-step code (labels_fix, only the paths changed) as it is, with the redirect switched on.
#   flock $REPO_ROOT/.heavy.lock nice -n 19 bash $REPO_ROOT/pipe/fix1119/run_bundle.sh [step ...]
# Steps (default: all): lineups attempts team_terms exp_share points points_eval  (same arguments as pipe/ingest26/run_bundle.sh)
set -euo pipefail
D=${REPO_ROOT:?}/pipe/fix1119; LF=$D/labels_fix; PYL=${PYTHON:-python}
L=${DATA_ROOT:?}/pipe/fix1119/logs; mkdir -p "$L"
export PYTHONDONTWRITEBYTECODE=1
STEPS=${*:-lineups attempts team_terms exp_share points points_eval}
for s in $STEPS; do
  t0=$(date +%s); echo "== $s $(date -u +%T) UTC"
  case $s in
    lineups)     $PYL -W ignore $D/run_script.py $LF/lineups.py --workers 12 > "$L/b_lineups.log" 2>&1 ;;
    attempts)    $PYL -W ignore $D/run_script.py $LF/attempts.py --variant clear --workers 12 > "$L/b_attempts.log" 2>&1 ;;
    team_terms)  $PYL -W ignore $D/run_script.py $LF/team_terms.py --variant clear > "$L/b_team_terms.log" 2>&1 ;;
    exp_share)   $PYL -W ignore $D/run_script.py $LF/exp_share.py --variant clear > "$L/b_exp_share.log" 2>&1 ;;
    points)      $PYL -W ignore $D/run_script.py $LF/points.py --workers 4 > "$L/b_points.log" 2>&1 ;;
    points_eval) $PYL -W ignore $D/run_script.py $LF/points_eval.py > "$L/b_points_eval.log" 2>&1 ;;
    *) echo "모르는 단계 $s"; exit 1 ;;
  esac
  echo "   $s $(( $(date +%s) - t0 ))s"
done
