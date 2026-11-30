#!/usr/bin/env bash
# Re-runs only HIGFormer on the points_v3 sample. Setting (a): choose from the 81-configuration grid of the earlier pipeline on our validation period, then 5 seeds with the chosen values.
# Sample = points_v3/{A,B}_full/splits.json (4 faulty matches excluded); targets and squads = points_v3/root/labels (→ labels26). HIGFormer does not use the tensor (graphs from the a26_merged SPADL actions, history from the sample matches).
# Takes the heavy-computation lock and the GPU lock once and runs the 2025 and 2026 seasons together on two cards (GPU 1 excluded; the least busy cards), nice 19, 4 threads. Output: points_v3/hig_tuned/ (existing points_v3 files are not overwritten)
set -u
cd ${REPO_ROOT:?}/pipe/model
O=${DATA_ROOT:?}/pipe/model/points_v3; H=$O/hig_tuned; PY=${PY:-${PYTHON:-python}}; mkdir -p $H
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 O H PY
exec flock ${REPO_ROOT:?}/.heavy.lock flock ${REPO_ROOT:?}/.gpu.lock bash -c '
GPUS=($(nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader,nounits | tr -d " " | awk -F, "\$1 != 1" | sort -t, -k2n -k3n | head -2 | cut -d, -f1))
echo "락 잡음 $(date +%T) · 쓰는 장 ${GPUS[*]}"
i=0; for te in B A; do g=${GPUS[$i]}; i=$((i + 1))
  ( echo "HIGFormer $te 시작 $(date +%T) (GPU $g)"; CUDA_VISIBLE_DEVICES=$g nice -n 19 $PY -W ignore higformer_points.py --test $te --splits $O/${te}_full/splits.json --root $O/root --out $H > $H/higformer_$te.out 2>&1; echo "HIGFormer $te 끝 $(date +%T) (코드 $?)" ) &
  sleep 20; done; wait; echo "모두 끝 $(date +%T)"
'
