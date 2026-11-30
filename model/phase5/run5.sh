#!/bin/bash
# 5-class classifier: train twice in season order (y24 -> y2425), then score in a fresh process. The jobs run one after another.
cd ${REPO_ROOT:?}/model/phase5; mkdir -p logs
PY=${PYTHON:-python}; export SSAC_SPLIT=new SSAC_WORKERS=20
for s in y24 y2425; do nice -n 19 $PY -W ignore train5.py $s > logs/train_$s.log 2>&1 || { echo "!! $s 실패"; tail -5 logs/train_$s.log; exit 1; }; tail -3 logs/train_$s.log; done
nice -n 19 $PY -W ignore eval5.py > logs/eval5.log 2>&1 || { echo "!! 채점 실패"; tail -5 logs/eval5.log; exit 1; }
tail -12 logs/eval5.log | cut -c1-300
