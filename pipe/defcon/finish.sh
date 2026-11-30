#!/bin/bash
# End of the full run: once full_pipeline prints ALL_DONE, score the new 2026 matches (run_new2026.sh score) -> summary -> delivery bundle.
set -uo pipefail
D=${REPO_ROOT:?}/pipe/defcon; F=${DATA_ROOT:?}/pipe/defcon/full; PY=$D/.venv/bin/python
until grep -q "ALL_DONE" $F/logs/pipeline_main.log 2>/dev/null; do sleep 120; done
echo "[$(date +%T)] pipeline ALL_DONE seen"
$D/run_new2026.sh score
echo "[$(date +%T)] summary + deliver waiting for heavy lock"
flock ${REPO_ROOT:?}/.heavy.lock bash -c "nice -n 19 $PY $D/full_summary.py > $F/logs/full_summary.out 2>&1; nice -n 19 $PY $D/deliver.py > $F/logs/deliver.out 2>&1"
echo "[$(date +%T)] FINISH_DONE"
