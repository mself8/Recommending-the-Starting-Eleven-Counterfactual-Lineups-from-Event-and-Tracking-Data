#!/usr/bin/env bash
# Setting m2_b0.5_t0.3 chosen from the constant grid: 24 shuffle nulls of the proposed model → full Table 3 (with shuffle z) under the new name table3_grid_m2_b0.5_t0.3.
# The recommendation dumps reuse the grid dumps (grid/rec/m2_b0.5_t0.3) linked into rec_grid_best; only the nulls are computed anew (--nulls-only).
set -u
cd ${REPO_ROOT:?}/pipe/recommend
O=${DATA_ROOT:?}/pipe/recommend; L=${REPO_ROOT:?}/.heavy.lock; BIO=$O/nationality/player_bio_aug_20261119.parquet
export PY=${PYTHON:-python} OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 NW=12
echo "귀무 시작 $(date +%T)"
flock $L nice -n 19 $PY rec_run.py --part test --const-json $O/grid/best_const.json --bio $BIO --sd train --outdir rec_grid_best --nulls 24 --nulls-only --families prop || exit 1
echo "평가 시작 $(date +%T)"
flock $L nice -n 19 $PY evalc/evalc.py --rec-dir $O/rec_grid_best --out $O/evalc --tag table3_grid_m2_b0.5_t0.3 || exit 1
echo "모두 끝 $(date +%T)"
