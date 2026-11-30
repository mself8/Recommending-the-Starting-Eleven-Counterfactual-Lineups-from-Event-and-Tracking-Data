#!/usr/bin/env bash
# ingest26: bundling step for the two leagues (label bundle + tensor). Run in one go under the shared lock:
#   flock $REPO_ROOT/.heavy.lock nice -n 19 bash $REPO_ROOT/pipe/ingest26/run_bundle.sh [step ...]
# labels = copies of the label code (labels_main: output model_data/pipe/labels26; labels_ctrl: labels26/control_add_new). Only path strings are changed (code_diff.txt).
# tensor = copy of the tensor code (tensor_copy: unit tables model_data/pipe/tensor26/units, tensor model_data/pipe/tensor_v2_26). Same settings as tensor_v2.
# steps (default: all): lineups attempts team_terms exp_share points points_eval control units tensor compare
set -euo pipefail
D=${REPO_ROOT:?}/pipe/ingest26; LM=$D/labels_main; LC=$D/labels_ctrl; TC=$D/tensor_copy
PYL=${PYTHON:-python}; PYT=${PYTHON:-python}
L=${DATA_ROOT:?}/pipe/ingest26/logs; mkdir -p "$L"
export PYTHONDONTWRITEBYTECODE=1
STEPS=${*:-lineups attempts team_terms exp_share points points_eval control units tensor compare}
for s in $STEPS; do
  t0=$(date +%s); echo "== $s $(date -u +%T) UTC"
  case $s in
    lineups)     $PYL -W ignore $LM/lineups.py --workers 12 > "$L/b_lineups.log" 2>&1 ;;
    attempts)    $PYL -W ignore $LM/attempts.py --variant clear --workers 16 > "$L/b_attempts.log" 2>&1 ;;
    team_terms)  $PYL -W ignore $LM/team_terms.py --variant clear > "$L/b_team_terms.log" 2>&1 ;;
    exp_share)   $PYL -W ignore $LM/exp_share.py --variant clear > "$L/b_exp_share.log" 2>&1 ;;
    points)      $PYL -W ignore $LM/points.py --workers 4 > "$L/b_points.log" 2>&1 ;;
    points_eval) $PYL -W ignore $LM/points_eval.py > "$L/b_points_eval.log" 2>&1 ;;
    control)     ( $PYL $D/bundle26_setup.py control && $PYL -W ignore $LC/team_terms.py --variant clear && $PYL -W ignore $LC/exp_share.py --variant clear \
                   && $PYL -W ignore $LC/points_eval.py ) > "$L/b_control.log" 2>&1 ;;
    units)       (cd $TC && $PYT build.py units --workers 12) > "$L/b_units.log" 2>&1 ;;
    tensor)      (cd $TC && $PYT build.py tensor --stage v1 --out ${DATA_ROOT:?}/pipe/tensor_v2_26 --recovery-gap 3 --duel-value-situation --workers 12) > "$L/b_tensor.log" 2>&1 ;;
    compare)     $PYL $D/compare_bundle26.py labels tensor > "$L/b_compare.log" 2>&1 ;;
    *) echo "모르는 단계 $s"; exit 1 ;;
  esac
  echo "   $s $(( $(date +%s) - t0 ))s"
done
