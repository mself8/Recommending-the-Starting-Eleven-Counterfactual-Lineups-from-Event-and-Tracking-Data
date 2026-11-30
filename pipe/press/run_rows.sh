#!/bin/bash
# Run the situation-based pressing rows. Starts after the running full run (run_full.sh: 7 fits -> value assembly -> new 2026 matches) has finished.
#   1) sitx: added situation values (counter-press clock, forced backward, zone, largest pressure intensity per defender). 12 CPUs, flock .heavy.lock, nice 19
#   2) rows_da: defender-situation table, cell table, checks. 1 CPU, flock .heavy.lock
#   3) render_rows: values/press/rows_results.md
# The body sits inside a main function and the last line exits (safe to edit the file while it runs).
main() {
  set -uo pipefail
  D=${REPO_ROOT:?}/pipe/press; O=${DATA_ROOT:?}/pipe/values/press; LOG=$O/logs; PY=${PYTHON:-python}
  mkdir -p "$LOG"
  echo "[$(date +%T)] rows: waiting for run_full.sh (fits, values, new 2026) to finish"
  while pgrep -f "press/run_full.sh" > /dev/null || pgrep -f "press/run_new2026.sh" > /dev/null; do sleep 120; done
  echo "[$(date +%T)] rows: sitx waiting for heavy lock"
  flock ${REPO_ROOT:?}/.heavy.lock nice -n 19 $PY $D/sitx.py 2024,2025,2026 --workers 12 --log "$LOG/sitx.jsonl" > "$LOG/sitx.out" 2>&1
  echo "[$(date +%T)] rows: sitx end: $(tail -1 "$LOG/sitx.out")"
  flock ${REPO_ROOT:?}/.heavy.lock nice -n 19 $PY $D/rows_da.py > "$LOG/rows_da.out" 2>&1
  $PY $D/render_rows.py > "$LOG/render_rows.out" 2>&1
  echo "[$(date +%T)] rows: done: $(grep -c '^20' "$LOG/rows_da.out") seasons; see $O/rows_results.md"
}
main "$@"; exit $?
