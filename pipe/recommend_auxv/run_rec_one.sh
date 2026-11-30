#!/usr/bin/env bash
# Run one family and one season only (test A = 2025, B = 2026). Usage: AUXTAG=auxv FAM=prop_notrk TESTS=A ./run_rec_one.sh
set -u
export AUXTAG=${AUXTAG:-auxv}
cd ${REPO_ROOT:?}/pipe/recommend_auxv
O=${DATA_ROOT:?}/pipe/recommend_$AUXTAG; BIO=$O/nationality/player_bio_aug_20261119_v2.parquet
export PY=${PYTHON:-python} OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 NW=${NW:-18} CUDA_VISIBLE_DEVICES=""
flock ${REPO_ROOT:?}/.heavy.lock nice -n 19 $PY rec_run_aux.py --part test --const-json $O/grid/best_const.json --bio $BIO --sd train --outdir rec_grid_$AUXTAG --nulls 24 --families $FAM --tests $TESTS || exit 1
echo "$FAM $TESTS 끝 $(date +%T)"
