#!/bin/bash
# Scores of the apply matches of one fit (12 CPUs x 2 threads) + two-row tables. Called with .heavy.lock already held by the caller.
# Usage: score_fit.sh <fit> <trial>
set -uo pipefail
D=${REPO_ROOT:?}/pipe/defcon
F=${DATA_ROOT:?}/pipe/defcon/full
SP=${DATA_ROOT:?}/pipe/defcon/splits/full_splits_v2.json
PY=$D/.venv/bin/python
RUN=$F/run
FIT=$1; T=$2; NP=${NP:-12}
MS=($($PY -c "import json; print(' '.join(map(str, json.load(open('$SP'))['$FIT']['apply'])))"))
for k in $(seq 0 $((NP-1))); do
  chunk=()
  for i in "${!MS[@]}"; do
    if [ $((i % NP)) -eq "$k" ]; then chunk+=("${MS[$i]}"); fi
  done
  [ ${#chunk[@]} -gt 0 ] || continue
  CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 nice -n 19 $PY $D/ssac_score.py --run $RUN --trial $T --root $F --out $F/scores --skip_done --matches "${chunk[@]}" > $RUN/logs/score_${FIT}_$k.log 2>&1 &
done
wait
nice -n 19 $PY $D/make_units.py --full $F --split_file $SP --workers 8 --matches "${MS[@]}" > $RUN/logs/units_$FIT.log 2>&1
echo "score $FIT: scored $(cat $RUN/logs/score_${FIT}_*.log | grep -c '"n_scored"'), errors $(cat $RUN/logs/score_${FIT}_*.log | grep -c '"status": "error"'), units errors $(grep -c '"status": "error"' $RUN/logs/units_$FIT.log)"
