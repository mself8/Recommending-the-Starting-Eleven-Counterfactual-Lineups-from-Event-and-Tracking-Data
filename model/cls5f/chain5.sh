#!/bin/bash
# Step 4: retrain the run, passing-option and engagement detectors and the attribute classifiers with 5 folds.
# Procedure, features and settings are the same as in cls2425/chain_det.sh (the procedure of the earlier pipeline); only the number of folds and the A/B split differ (env5.py).
# Usage: SSAC5_SPLIT=y24 ./chain5.sh   or   SSAC5_SPLIT=y2425 ./chain5.sh
set -uo pipefail
cd ${REPO_ROOT:?}/model/cls5f
PY=${PYTHON:-python}; R=${REPO_ROOT:?}/tracking/phase_v2/sc_rep; VR=${REPO_ROOT:?}/model/cls2425/val_run2425.py
export SSAC5_SPLIT SSAC5_K=5 SSAC_OUT=${DATA_ROOT:?}/cls5f/$SSAC5_SPLIT/out SSAC_WORKERS=20
V=$SSAC_OUT/tracking/sc_rep/val; L=logs/$SSAC5_SPLIT; mkdir -p $L
step () { local n=$1; shift; local t0=$(date +%s); echo "== $n $(date +%T)"; "$@" > $L/$n.log 2>&1 || { echo "!! $n 실패"; tail -5 $L/$n.log; exit 1; }; echo "   $n $(( $(date +%s) - t0 ))s · $(tail -1 $L/$n.log | cut -c1-160)"; }
r5 () { nice -n 19 $PY -W ignore run5.py "$@"; }
step s0_setup nice -n 19 $PY ${REPO_ROOT:?}/model/cls2425/setup_root.py $SSAC_OUT
step s1_obe env OBE_PRM='{"KEEP_ALL": true}' nice -n 19 $PY -W ignore run5.py $VR --stage obe --half AB --tag v2
cp $V/obe_v2_sc.parquet $V/obe_base_sc.parquet
step s2_pof r5 $VR --stage pof --half AB --tag base
step s3_po_train env OMP_NUM_THREADS=20 nice -n 19 $PY -W ignore run5.py $R/po_train.py
step s4_po env PO_THR=0.1 nice -n 19 $PY -W ignore run5.py $VR --stage po --half AB --tag v2
step s5_po_event env OMP_NUM_THREADS=20 nice -n 19 $PY -W ignore run5.py $R/po_event_train_v2.py v2
cp $V/po_v2_obr.parquet $V/obr_vA_obr.parquet; cp $V/po_v2_sc.parquet $V/obr_vA_sc.parquet
step s6_obr env OMP_NUM_THREADS=20 nice -n 19 $PY -W ignore run5.py $R/obr_train_v2.py vA v2 '{}'
step s7_obe env OMP_NUM_THREADS=20 REGAIN_LABEL=v1 OBE_SAVE=v2 nice -n 19 $PY -W ignore run5.py $R/obe_train_v2.py v2
step s8_runA_v2f r5 $R/final_eval_v2.py run A v2f
step s8_calib r5 $R/final_eval_v2.py calib v2f
step s9_runA_v5 r5 $R/final_eval_v5.py run A
step s9_checkA r5 $R/final_eval_v5.py check A
for kind in po obe obr; do
  step s10_${kind}_base env V5_SRC=v2f OMP_NUM_THREADS=20 nice -n 19 $PY -W ignore run5.py $R/attr_train_v5.py $kind
  step s10_${kind}_ext env V5_SRC=v5 V5_FEAT_TAG=ext OMP_NUM_THREADS=20 nice -n 19 $PY -W ignore run5.py $R/attr_train_v5.py $kind
  step s10_${kind}_ext2 env V5_SRC=v5 V5_FEAT_TAG=ext2 V5_BIG=1 OMP_NUM_THREADS=20 nice -n 19 $PY -W ignore run5.py $R/attr_train_v5.py $kind
done
step s11_merge r5 $R/attr_merge_v5.py
# Check: A uses the fold models (models that did not see the match), B the model trained on all of A
step s12_tableA r5 $R/final_eval_v5.py table A
step s12_runB r5 $R/final_eval_v5.py run B
step s12_tableB r5 $R/final_eval_v5.py table B
echo "5폴드 탐지기 학습 끝 $SSAC5_SPLIT $(date +%T)"
