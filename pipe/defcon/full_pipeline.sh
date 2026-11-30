#!/bin/bash
# Full DEFCON run. Stages and locks
#   1) features: make_features --compact by season (2024 -> 2025 -> 2026), 12 CPUs, flock .heavy.lock (a marker file when each season is done)
#   2) training: 7 models per fit on GPU 1, flock .gpu_defcon.lock (the 2024 folds and the 2025 fit after the 2024 features, the 2026 fit after the 2025 features)
#   3) scores + two-row tables: once a fit has finished training, its apply matches on 12 CPUs, flock .heavy.lock (runs in the background while the next fit trains)
# Usage: full_pipeline.sh [features|train|all]
set -uo pipefail
D=${REPO_ROOT:?}/pipe/defcon
F=${DATA_ROOT:?}/pipe/defcon/full
SP=${DATA_ROOT:?}/pipe/defcon/splits/full_splits_v2.json
PY=$D/.venv/bin/python
RUN=$F/run
mkdir -p $F/logs $RUN/saved $RUN/logs $F/scores
STAGE=${1:-all}

season_ids() {  # usable match ids of a season
  $PY -c "import pandas as pd; i=pd.read_csv('${DATA_ROOT:?}/pipe/defcon/splits/inventory_$1.csv'); print(' '.join(map(str, i[i.usable].match_id)))"
}
fit_ids() {     # apply match ids of a fit
  $PY -c "import json; print(' '.join(map(str, json.load(open('$SP'))['$1']['apply'])))"
}

features() {
  for s in 2024 2025 2026; do
    [ -f $F/logs/features_$s.done ] && continue
    echo "[$(date +%T)] features $s start"
    flock ${REPO_ROOT:?}/.heavy.lock nice -n 19 $PY $D/make_features.py --compact --workers 12 --root $F --conv $F/conv \
      --log $F/logs/features_$s.jsonl --matches $(season_ids $s) > $F/logs/features_$s.out 2>&1
    echo "[$(date +%T)] features $s end: ok $(grep -c '"ok"' $F/logs/features_$s.jsonl), error $(grep -c '"error"' $F/logs/features_$s.jsonl)"
    touch $F/logs/features_$s.done
  done
}

train_fit() {   # $1 = fit key, $2 = trial
  local fit=$1 T=$2
  echo "[$(date +%T)] train $fit (trial $T) waiting for GPU lock"
  flock ${REPO_ROOT:?}/.gpu_defcon.lock bash -c "
    cd $RUN
    export GPU_FIXED=1 FAST=1 NOLOCK=1 FEAT_ROOT=$F
    $D/train_components.sh $RUN $SP $fit $T 20
  " >> $RUN/logs/train_$fit.out 2>&1
  echo "[$(date +%T)] train $fit end"
}

score_fit() {   # $1 = fit key, $2 = trial. Runs in the background; training of the next fit continues
  local fit=$1 T=$2
  ( echo "[$(date +%T)] score $fit waiting for heavy lock"
    flock ${REPO_ROOT:?}/.heavy.lock $D/score_fit.sh $fit $T
    echo "[$(date +%T)] score $fit end" ) >> $F/logs/pipeline.log 2>&1 &
}

train_all() {
  until [ -f $F/logs/features_2024.done ]; do sleep 60; done
  for fit in f2024_1 f2024_2 f2024_3 f2024_4 f2024_5 s2025; do
    case $fit in f2024_*) T=1${fit: -1};; s2025) T=25;; esac
    train_fit $fit $T
    score_fit $fit $T
  done
  until [ -f $F/logs/features_2025.done ]; do sleep 60; done
  train_fit s2026 26
  until [ -f $F/logs/features_2026.done ]; do sleep 60; done
  score_fit s2026 26
  wait
  echo "[$(date +%T)] ALL_DONE"
}

case $STAGE in
  features) features ;;
  train) train_all ;;
  all) features & train_all; wait ;;
esac
