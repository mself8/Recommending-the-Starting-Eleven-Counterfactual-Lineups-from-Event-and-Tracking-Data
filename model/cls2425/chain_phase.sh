#!/bin/bash
# Retrain the phase classifier: same v4 procedure as the earlier pipeline (features, hyperparameters, 4-fold cross-fitting, bias selection, segment averaging); only the training matches grow to the 307 labelled matches of 2024+2025.
set -uo pipefail
cd ${REPO_ROOT:?}/model/cls2425
PY=${PYTHON:-python}; T=${REPO_ROOT:?}/tracking
export SSAC_SPLIT=new SSAC_OUT=${DATA_ROOT:?}/cls2425/out SSAC_WORKERS=20
O=$SSAC_OUT/tracking; L=logs
step () { local n=$1; shift; local t0=$(date +%s); echo "== $n $(date +%T)"; "$@" > $L/$n.log 2>&1 || { echo "!! $n 실패"; tail -5 $L/$n.log; exit 1; }; echo "   $n $(( $(date +%s) - t0 ))s · $(tail -1 $L/$n.log | cut -c1-160)"; }
run () { nice -n 19 $PY -W ignore run.py "$@"; }
mkdir -p $O/phase_v3/cache $O/phase_v4/cache
step p1_cache_phase run $T/phase_v3/cache_phase.py --workers 20
step p2_cache_org run $T/phase_v4/cache_org.py --workers 20
step p3_feat run $T/phase_v4/build_feat_cache.py --workers 20
step p4_cv run $T/phase_v4/learn_v4.py --tag f3h --folds 4 --params '{"rounds": 600, "stride": 2, "lgb": {"learning_rate": 0.05, "num_leaves": 127, "min_data_in_leaf": 300}}'
step p5_bias run $T/phase_v4/select_bias.py f3h ppavg
BIAS=$($PY -c "import json;print(json.dumps(json.load(open('$O/phase_v4/cv/f3h/bias_ppavg.json'))['bias']))")
step p6_final run $T/phase_v4/train_final_v4.py --cfg "{\"tag\": \"f3h\", \"params\": {\"rounds\": 600, \"stride\": 2, \"lgb\": {\"learning_rate\": 0.05, \"num_leaves\": 127, \"min_data_in_leaf\": 300}}, \"bias\": $BIAS, \"mode\": \"ppavg\"}" --threads 20
echo "페이즈 학습 끝 $(date +%T)"
