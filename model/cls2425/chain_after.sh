#!/bin/bash
# After retraining: apply to 2026 -> check tables. (Does nothing if a training chain failed.)
cd ${REPO_ROOT:?}/model/cls2425
PY=${PYTHON:-python}; export SSAC_SPLIT=new SSAC_WORKERS=20
until /usr/bin/grep -qE "탐지기 학습 끝|실패" logs/chain_det.out 2>/dev/null || /usr/bin/grep -q "실패" logs/chain_phase.out 2>/dev/null; do sleep 60; done
if /usr/bin/grep -q "페이즈 학습 끝" logs/chain_phase.out; then
  nice -n 19 $PY -W ignore check_phase.py > logs/check_phase.log 2>&1; echo "페이즈 확인 $?"
  nice -n 19 $PY -W ignore prod26.py phase > logs/prod26_phase.log 2>&1; echo "페이즈 2026 적용 $? · $(tail -1 logs/prod26_phase.log | cut -c1-120)"
fi
if /usr/bin/grep -q "탐지기 학습 끝" logs/chain_det.out; then
  nice -n 19 $PY -W ignore prod26.py det > logs/prod26_det.log 2>&1; echo "탐지기 2026 적용 $? · $(tail -1 logs/prod26_det.log | cut -c1-120)"
  nice -n 19 $PY -W ignore check_b.py ${DATA_ROOT:?}/det26_m2425/sc_rep/events_v5 M2425 B > logs/check_det_B_M2425.log 2>&1; echo "탐지기 확인 $?"
fi
echo "---- 학습 체인"; cat logs/chain_phase.out logs/chain_det.out | cut -c1-200
echo "---- 페이즈 확인"; tail -9 logs/check_phase.log | cut -c1-220
echo "---- 탐지기 확인(새 모델, 2026 22경기)"; tail -27 logs/check_det_B_M2425.log | cut -c1-160
