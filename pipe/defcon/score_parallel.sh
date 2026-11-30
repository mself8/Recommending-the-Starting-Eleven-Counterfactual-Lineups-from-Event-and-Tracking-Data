#!/bin/bash
# Split the scoring over several CPU processes. Usage: score_parallel.sh <run_dir> <trial> <n_proc> <threads> <match ...>
set -euo pipefail
RUN=$1; TR=$2; NP=$3; TH=$4; shift 4
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$RUN/logs"
MS=("$@")
for k in $(seq 0 $((NP-1))); do
  chunk=()
  for i in "${!MS[@]}"; do
    if [ $((i % NP)) -eq "$k" ]; then chunk+=("${MS[$i]}"); fi
  done
  [ ${#chunk[@]} -gt 0 ] || continue
  CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=$TH MKL_NUM_THREADS=$TH nice -n 19 "$HERE/.venv/bin/python" "$HERE/ssac_score.py" --run "$RUN" --trial "$TR" --matches "${chunk[@]}" > "$RUN/logs/score_$k.log" 2>&1 &
done
wait
echo SCORE_DONE
