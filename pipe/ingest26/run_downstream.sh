#!/usr/bin/env bash
# ingest26: match-level downstream steps for the new matches (K League 1 and 2). Runs in one go under the shared lock:
#   flock $REPO_ROOT/.heavy.lock nice -n 19 bash $REPO_ROOT/pipe/ingest26/run_downstream.sh [step ...]
# steps (default: all): tag merge labels det po runs gk compare
#   tag         alignment table of the new matches (src/phase_v2/tag_events.py, the same command as the tag step of the 2026 chain
#               of the earlier pipeline)                                                                  → ingest26/phase/
#   merge       merged view (merge_view.py)                                                               → ingest26/a26_merged/
#   labels      per-match phase labels (base, smooth, merge, clear): the new matches (without those excluded at the tracking step)
#               + 12 existing matches for the check                                                       → ingest26/labels/
#   det         2026 detection (det26_m2425 path), all 2026 matches with alignment status ok (existing matches serve as a check)
#                                                                                                         → ingest26/det26_m2425/
#   po, runs, gk  values (passing options, run OBSO, goalkeeper)                                          → ingest26/values/
#   compare     check the values of the existing matches against the existing outputs                    → ingest26/downstream_check.json
# The code of the other steps is not changed (downstream26.py imports it and switches only the paths inside the process). At most 16 processes.
set -euo pipefail
I=${DATA_ROOT:?}/pipe/ingest26; D=${REPO_ROOT:?}/pipe/ingest26; PY=${PYTHON:-python}
L=$I/logs; mkdir -p "$L"
export PYTHONDONTWRITEBYTECODE=1 NUMBA_CACHE_DIR=${TMPDIR:-/tmp}/ingest26/numba_cache
CHECK=219063,219078,219092,219106,219120,219134,219148,219162,219261,219300,219337,219374   # existing matches for the label check (K League 1: 8, K League 2: 4)
STEPS=${*:-tag merge labels det po runs gk compare}
for s in $STEPS; do
  t0=$(date +%s); echo "== $s $(date -u +%T) UTC"
  case $s in
    tag)     (cd ${REPO_ROOT:?}/src/phase_v2 && PH_DIR=$I/phase PH_EX=$I/vaep_new PH_SEASONS=2026 PH_LEGACY=$I/raw-data-2026 \
              PH_EXCLUDED_EXTRA=$I/excluded_tracking_2026_new.json OMP_NUM_THREADS=1 $PY -W ignore tag_events.py --workers 12) > "$L/tag.log" 2>&1 ;;
    merge)   $PY $D/merge_view.py $I/a26_merged > "$L/merge.log" 2>&1 ;;
    labels)  $PY -W ignore $D/downstream26.py labels --workers 14 --check $CHECK > "$L/labels.log" 2>&1 ;;
    det)     $PY -W ignore $D/downstream26.py det --workers 16 > "$L/det.log" 2>&1 ;;
    po)      $PY -W ignore $D/downstream26.py po --workers 12 > "$L/po.log" 2>&1 ;;
    runs)    $PY -W ignore $D/downstream26.py runs --workers 16 > "$L/runs.log" 2>&1 ;;
    gk)      $PY -W ignore $D/downstream26.py gk --workers 12 > "$L/gk.log" 2>&1 ;;
    compare) $PY $D/compare26.py > "$L/compare.log" 2>&1 ;;
    *) echo "모르는 단계 $s"; exit 1 ;;
  esac
  echo "   $s $(( $(date +%s) - t0 ))s"
done
