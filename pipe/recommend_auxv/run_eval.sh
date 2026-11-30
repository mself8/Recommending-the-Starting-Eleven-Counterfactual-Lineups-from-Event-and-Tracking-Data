#!/usr/bin/env bash
# Evaluation for Tables 3, D3/D6 and D8 (after the recommendation dumps). Output: recommend_$AUXTAG/evalc/table3_$AUXTAG.{csv,json,log}, _boot.npz, post_eval.json
set -u
export AUXTAG=${AUXTAG:-auxv} PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=""
O=${DATA_ROOT:?}/pipe/recommend_$AUXTAG; PY=${PYTHON:-python}; H=${REPO_ROOT:?}/pipe/recommend_auxv
nice -n 19 $PY $H/link_recdir_aux.py || exit 1
nice -n 19 $PY ${REPO_ROOT:?}/pipe/recommend/evalc/evalc.py --rec-dir $O/rec_grid_$AUXTAG --out $O/evalc --tag table3_$AUXTAG --nboot 2000 --nperm 200 || exit 1
nice -n 19 $PY $H/post_eval.py
