#!/usr/bin/env bash
# Defensive split experiment: 10 player auxiliary heads (5 attack + 5 defence, train_points_def.py). Targets = final_vaep_def/{A,B}. The other settings are the same as in the VAEP version (λ {0.1, 0.3, 1.0} × learning rate {1e-4, 3e-4, 1e-3}, chosen with seed 0, then 5 seeds; set block included; deterministic).
# Order: (1) check the md5 of the target files → (2) leakage tests A and B (short setting) → only if both pass, (3) main training for A and B. If a test does not pass, stop and exit.
# GPU: at most 2 cards, and only cards with at least 36 GB free and mean utilization below 50% over 5 readings (cards that others use heavily are not shared). If no card qualifies, check again every 5 minutes without taking the lock. Memory cap 60% (GPU_MEM_FRAC), nice 19, 4 threads per job. Every 10 s the free memory is read; below 6 GB only this job is stopped.
# Usage: bash auxd_run.sh   environment variable STAGE=leak|main|all (default all)
set -uo pipefail
cd ${REPO_ROOT:?}/pipe/model
B=${DATA_ROOT:?}/pipe/model; DIR=${DATA_ROOT:?}/pipe/player_phase_points/final_vaep_def; UNIT=v; STAGE=${STAGE:-all}
PYV=${PYTHON:-python}; CAP=${REPO_ROOT:?}/pipe/model/py_capped.sh; LK=$B/points_v3_auxd_leak; O=$B/points_v3_auxd; mkdir -p $LK/logs $O/logs
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 CUBLAS_WORKSPACE_CONFIG=:4096:8 PY=$CAP GPU_MEM_FRAC=${GPU_MEM_FRAC:-0.6}
R=$B/points_v3/root; TEN=${DATA_ROOT:?}/pipe/tensor_v3_prov1119
BASE="--root $R --tensor-dir $TEN --team-terms team_terms_points_clear --tt-own pp_ --tt-opp pc_ --tt-log --exclude-matches $R/exclude_v3.csv --force-set --deterministic --aux-unit $UNIT --aux-dist poisson"
echo "시작 $(date +%F' '%T) · STAGE=$STAGE · 메모리 상한 $GPU_MEM_FRAC"; (cd $DIR && md5sum -c MD5SUMS.txt) || { echo "정답 파일 md5가 다르다: 멈춘다"; exit 1; }
md5sum train_points_def.py leak_check_def.py capped.py | tee $O/logs/code_md5.txt
pick () { for i in 1 2 3 4 5; do nvidia-smi --query-gpu=index,memory.free,memory.used,utilization.gpu --format=csv,noheader,nounits | tr -d " "; sleep 3; done | awk -F, '{f[$1] = (!($1 in f) || $2 < f[$1]) ? $2 : f[$1]; m[$1] = (!($1 in m) || $3 > m[$1]) ? $3 : m[$1]; u[$1] += $4; n[$1]++} END {for (g in f) if (f[g] >= 36864 && u[g] / n[g] < 50) printf "%s %.0f %d\n", g, u[g] / n[g], m[g]}' | sort -k3n -k2n | head -2; }
guard () { local pid=$1 g=$2 free
  while kill -0 $pid 2>/dev/null; do
    free=$(nvidia-smi -i $g --query-gpu=memory.free --format=csv,noheader,nounits | tr -d " ")
    if [ -n "$free" ] && [ "$free" -lt 6144 ]; then echo "남은 메모리 ${free}MiB < 6144MiB(GPU $g): 이 일을 멈춘다 $(date +%T)"; kill -TERM -- -$pid 2>/dev/null; sleep 5; kill -KILL -- -$pid 2>/dev/null; return 1; fi
    sleep 10; done; return 0; }
job () { local kind=$1 te=$2 g=$3 rc pid
  echo "$kind $te 시작 $(date +%F' '%T) (GPU $g)"
  case $kind in
    leak) CUDA_VISIBLE_DEVICES=$g setsid nice -n 19 $CAP leak_check_def.py --test $te --work $LK/$te --stage0 $DIR/$te --unit $UNIT -- --test $te $BASE --max-epochs 4 --patience 3 --seeds 1 --lr-grid 1e-3 --aux-lam 0.3 > $LK/logs/$te.out 2>&1 & ;;
    main) CUDA_VISIBLE_DEVICES=$g setsid nice -n 19 $CAP train_points_def.py --test $te $BASE --seeds 5 --player-aux $DIR/$te --aux-lam 0.1,0.3,1.0 --out $O/${te}_aux > $O/logs/${te}_aux.out 2>&1 & ;;
  esac
  pid=$!; guard $pid $g; wait $pid; rc=$?; [ $kind = main ] && echo "$R" > $O/${te}_aux/root.txt 2>/dev/null
  echo "$kind $te 끝 $(date +%F' '%T) (코드 $rc)"; return $rc; }
both () { local kind=$1 G n fail=0 p1 p2
  while true; do
    mapfile -t G < <(pick | cut -d" " -f1); n=${#G[@]}
    if [ $n -eq 0 ]; then echo "자리 없음 $(date +%F' '%T): 5분 뒤 다시 본다"; sleep 300; continue; fi
    exec 9>${REPO_ROOT:?}/.gpu.lock; flock 9; mapfile -t G < <(pick | cut -d" " -f1); n=${#G[@]}
    if [ $n -eq 0 ]; then flock -u 9; exec 9>&-; sleep 60; continue; fi
    echo "GPU 락 잡음 $(date +%F' '%T) · 쓰는 장 ${G[*]} · 일 $kind A·B"
    if [ $n -ge 2 ]; then job $kind A ${G[0]} & p1=$!; sleep 15; job $kind B ${G[1]} & p2=$!; wait $p1 || fail=1; wait $p2 || fail=1
    else job $kind A ${G[0]} || fail=1; job $kind B ${G[0]} || fail=1; fi
    flock -u 9; exec 9>&-; return $fail
  done; }
passed () { $PYV -c "import json,sys; d=json.load(open('$LK/$1/leak_check.json')); print('$1 누수 시험', '통과' if d['pass'] else '통과 못 함', d['selection'], '시험 정답 바뀐 칸', d['y_changed'], '선수 정답 바뀐 행', d.get('stage0_rows_changed')); sys.exit(0 if d['pass'] else 1)"; }
if [ "$STAGE" = leak ] || [ "$STAGE" = all ]; then
  both leak || { echo "누수 시험 실행 실패: 본 학습을 시작하지 않는다"; exit 1; }
  for te in A B; do passed $te || { echo "누수 시험 통과 못 함($te): 본 학습을 시작하지 않는다"; exit 1; }; done
fi
if [ "$STAGE" = main ] || [ "$STAGE" = all ]; then
  for te in A B; do passed $te || { echo "누수 시험 통과 못 함($te): 본 학습을 시작하지 않는다"; exit 1; }; done
  both main || { echo "본 학습 실패"; exit 1; }
fi
echo "모두 끝 $(date +%F' '%T)"
