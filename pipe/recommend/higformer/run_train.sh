#!/usr/bin/env bash
# HIGFormer retraining for the recommendation step (HIGFormer row of table 3): trains 5 seeds without the grid, with the setting chosen by the earlier grid run
# (points_v3/hig_tuned), and saves the models.
# 1) graphs: builds only the A and B graph pkl files under the heavy-computation lock (nice 19, no GPU). Only this part, which reads the full SPADL, holds the lock.
# 2) training: under the GPU lock, on the least busy GPU except GPU 1 (DEFCON), A then B (nice 19, 4 threads).
# Samples = points_v3/{A,B}_full/splits.json, label root = points_v3/root (-> labels26). Output = <DATA_ROOT>/pipe/recommend/higformer/
set -euo pipefail
cd ${REPO_ROOT:?}/pipe/recommend/higformer
V3=${DATA_ROOT:?}/pipe/model/points_v3; O=${DATA_ROOT:?}/pipe/recommend/higformer; PY=${PY:-${PYTHON:-python}}
mkdir -p $O
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 V3 O PY
for te in A B; do
  echo "그래프 $te 시작 $(date +%T)"
  CUDA_VISIBLE_DEVICES= flock ${REPO_ROOT:?}/.heavy.lock nice -n 19 $PY -W ignore higformer_points.py --test $te --splits $V3/${te}_full/splits.json --root $V3/root --out $O --graphs-only
done
flock ${REPO_ROOT:?}/.gpu.lock bash -c '
G=$(nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader,nounits | tr -d " " | awk -F, "\$1 != 1" | sort -t, -k2n -k3n | head -1 | cut -d, -f1)
echo "GPU 락 잡음 $(date +%T) · 쓰는 장 $G"
for te in A B; do
  echo "학습 $te 시작 $(date +%T)"
  CUDA_VISIBLE_DEVICES=$G nice -n 19 $PY -W ignore higformer_points.py --test $te --splits $V3/${te}_full/splits.json --root $V3/root --out $O \
    --graphs $O/higformer_graphs_$te.pkl --hp $V3/hig_tuned/${te}_higformer.json --save $O/model_$te.pt > $O/train_$te.out 2>&1
  echo "학습 $te 끝 $(date +%T) (코드 $?)"
done
'
echo "모두 끝 $(date +%T)"
