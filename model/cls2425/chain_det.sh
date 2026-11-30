#!/bin/bash
# Retrain the detectors (on-ball engagement, passing option, off-ball run) and the attribute classifiers: same procedure as the earlier pipeline; only the training matches grow to the 307 labelled matches of 2024+2025.
set -uo pipefail
cd ${REPO_ROOT:?}/model/cls2425
PY=${PYTHON:-python}; R=${REPO_ROOT:?}/tracking/phase_v2/sc_rep
export SSAC_SPLIT=new SSAC_OUT=${DATA_ROOT:?}/cls2425/out SSAC_WORKERS=20
V=$SSAC_OUT/tracking/sc_rep/val; L=logs
step () { local n=$1; shift; local t0=$(date +%s); echo "== $n $(date +%T)"; "$@" > $L/$n.log 2>&1 || { echo "!! $n 실패"; tail -5 $L/$n.log; exit 1; }; echo "   $n $(( $(date +%s) - t0 ))s · $(tail -1 $L/$n.log | cut -c1-160)"; }
run () { nice -n 19 $PY -W ignore run.py "$@"; }
vrun () { nice -n 19 $PY -W ignore val_run2425.py "$@"; }
step s1_obe env OBE_PRM='{"KEEP_ALL": true}' nice -n 19 $PY -W ignore val_run2425.py --stage obe --half AB --tag v2
cp $V/obe_v2_sc.parquet $V/obe_base_sc.parquet
step s2_pof vrun --stage pof --half AB --tag base
step s3_po_train env OMP_NUM_THREADS=20 nice -n 19 $PY -W ignore run.py $R/po_train.py
step s4_po env PO_THR=0.1 nice -n 19 $PY -W ignore val_run2425.py --stage po --half AB --tag v2
step s5_po_event env OMP_NUM_THREADS=20 nice -n 19 $PY -W ignore run.py $R/po_event_train_v2.py v2
cp $V/po_v2_obr.parquet $V/obr_vA_obr.parquet; cp $V/po_v2_sc.parquet $V/obr_vA_sc.parquet
step s6_obr env OMP_NUM_THREADS=20 nice -n 19 $PY -W ignore run.py $R/obr_train_v2.py vA v2 '{}'
step s7_obe env OMP_NUM_THREADS=20 REGAIN_LABEL=v1 OBE_SAVE=v2 nice -n 19 $PY -W ignore run.py $R/obe_train_v2.py v2
step s8_runA_v2f run $R/final_eval_v2.py run A v2f
step s8_calib run $R/final_eval_v2.py calib v2f
step s9_runA_v5 run $R/final_eval_v5.py run A
step s9_checkA run $R/final_eval_v5.py check A
for kind in po obe obr; do
  step s10_${kind}_base env V5_SRC=v2f OMP_NUM_THREADS=20 nice -n 19 $PY -W ignore run.py $R/attr_train_v5.py $kind
  step s10_${kind}_ext env V5_SRC=v5 V5_FEAT_TAG=ext OMP_NUM_THREADS=20 nice -n 19 $PY -W ignore run.py $R/attr_train_v5.py $kind
  step s10_${kind}_ext2 env V5_SRC=v5 V5_FEAT_TAG=ext2 V5_BIG=1 OMP_NUM_THREADS=20 nice -n 19 $PY -W ignore run.py $R/attr_train_v5.py $kind
done
step s11_merge run $R/attr_merge_v5.py
echo "탐지기 학습 끝 $(date +%T)"
