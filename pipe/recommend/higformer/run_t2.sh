#!/usr/bin/env bash
# HIGFormer T2 swap search (HIGFormer row of table 3): under the GPU lock, on the least busy GPU except GPU 1 (DEFCON), A (2025) then B (2026) (nice 19, 4 threads).
# Input = model_{A,B}.pt (run_train.sh) + recommend/cases/cases_{A,B}.pkl (READY). Output = recommend/rec/higformer_{2025,2026}.pkl, summary = recommend/higformer/t2_{A,B}.log and .json
set -euo pipefail
cd ${REPO_ROOT:?}/pipe/recommend/higformer
O=${DATA_ROOT:?}/pipe/recommend/higformer; PY=${PY:-${PYTHON:-python}}
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 O PY
flock ${REPO_ROOT:?}/.gpu.lock bash -c '
G=$(nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader,nounits | tr -d " " | awk -F, "\$1 != 1" | sort -t, -k2n -k3n | head -1 | cut -d, -f1)
echo "GPU 락 잡음 $(date +%T) · 쓰는 장 $G"
for te in ${TESTS:-A B}; do
  echo "T2 $te 시작 $(date +%T)"
  CUDA_VISIBLE_DEVICES=$G nice -n 19 $PY -W ignore t2_swap.py --test $te > $O/t2_$te.out 2>&1
  echo "T2 $te 끝 $(date +%T) (코드 $?)"
done
'
echo "모두 끝 $(date +%T)"
