#!/usr/bin/env bash
# Recommendation dumps of the proposed model and of the version without the tracking rows (tests 2025 and 2026), with 24 shuffle nulls. Output: recommend_$AUXTAG/rec_grid_$AUXTAG/{prop,prop_notrk}_{2025,2026}.pkl, *_nulls.npy
set -u
export AUXTAG=${AUXTAG:-auxv}
cd ${REPO_ROOT:?}/pipe/recommend_auxv
O=${DATA_ROOT:?}/pipe/recommend_$AUXTAG; BIO=$O/nationality/player_bio_aug_20261119_v2.parquet
export PY=${PYTHON:-python} OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 NW=${NW:-18} CUDA_VISIBLE_DEVICES=""
for FAM in ${FAMS:-prop prop_notrk}; do
  flock ${REPO_ROOT:?}/.heavy.lock nice -n 19 $PY rec_run_aux.py --part test --const-json $O/grid/best_const.json --bio $BIO --sd train --outdir rec_grid_$AUXTAG --nulls 24 --families $FAM || exit 1
  echo "$FAM 끝 $(date +%T)"
done
