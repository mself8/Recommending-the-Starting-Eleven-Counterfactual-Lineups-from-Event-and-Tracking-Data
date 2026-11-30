#!/usr/bin/env bash
# Two more defence-version ablations (terms of the model equation in Figure 1 of the paper): nomc = without the match-condition terms (home, Elo difference); notr = without the team-record terms (P̄⁺, P̄⁻). Uses train_points_def_abl.py (a copy of train_points_def.py that only adds two --team-cols groups). Settings are the same as in auxd_abl.sh.
#   nomc = --team-cols nomc (only the two team-record columns, initialized from Btr); notr = --team-cols notr (only Elo difference and home, initialized from B1).
#   Grid λ {0.1, 0.3, 1.0} × learning rate {1e-4, 3e-4, 1e-3}, chosen by the seed-0 validation team deviance; 5 seeds; set block included (--force-set); deterministic; default epoch cap and patience (60, 10). Same as the VAEP-version ablations.
# GPU: same rule as the main training (auxd_run.sh): over 5 readings, cards with at least 36 GB free and mean utilization below 50% (cards that others use heavily are not shared). At most 2 cards if any card is in use, 3 if none is. If no card qualifies, check again every 5 minutes without taking the lock.
#   Memory cap 60%, nice 19, 4 threads per job; every 10 s, if free memory falls below 6 GB, only that job is stopped. Longest jobs first: B home, B notrk, A home, A notrk. Output: points_v3_auxd_abl/ (existing folders are not touched).
set -uo pipefail
cd ${REPO_ROOT:?}/pipe/model
B=${DATA_ROOT:?}/pipe/model; DIR=${DATA_ROOT:?}/pipe/player_phase_points/final_vaep_def; O=$B/points_v3_auxd_abl; mkdir -p $O/logs
CAP=${REPO_ROOT:?}/pipe/model/py_capped.sh; export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 CUBLAS_WORKSPACE_CONFIG=:4096:8 GPU_MEM_FRAC=${GPU_MEM_FRAC:-0.6}
R=$B/points_v3/root; TEN=${DATA_ROOT:?}/pipe/tensor_v3_prov1119
BASE="--root $R --tensor-dir $TEN --team-terms team_terms_points_clear --tt-own pp_ --tt-opp pc_ --tt-log --exclude-matches $R/exclude_v3.csv --force-set --deterministic --seeds 5 --aux-unit v --aux-dist poisson --aux-lam 0.1,0.3,1.0"
JOBS=("B nomc" "B notr" "A nomc" "A notr")
echo "시작 $(date +%F' '%T) · 메모리 상한 $GPU_MEM_FRAC"; (cd $DIR && md5sum -c --quiet MD5SUMS.txt) && echo "정답 md5 같음" || { echo "정답 파일 md5가 다르다: 멈춘다"; exit 1; }
md5sum train_points_def_abl.py capped.py | tee -a $O/logs/code_md5_2.txt
pick () { for i in 1 2 3 4 5; do nvidia-smi --query-gpu=index,memory.free,memory.used,utilization.gpu --format=csv,noheader,nounits | tr -d " "; sleep 3; done | awk -F, '{f[$1] = (!($1 in f) || $2 < f[$1]) ? $2 : f[$1]; m[$1] = (!($1 in m) || $3 > m[$1]) ? $3 : m[$1]; u[$1] += $4; n[$1]++} END {busy = 0; for (g in m) if (m[g] >= 1000) busy = 1; cap = busy ? 2 : 3; for (g in f) if (f[g] >= 36864 && u[g] / n[g] < 50) printf "%s %d %.0f\n", g, m[g], u[g] / n[g]; print "cap " cap}' | { read_cap=""; rows=(); while read -r a b c; do if [ "$a" = cap ]; then read_cap=$b; else rows+=("$a $b $c"); fi; done; printf "%s\n" "${rows[@]}" | grep -v '^$' | sort -k2n -k3n | head -${read_cap:-2} | cut -d" " -f1; }; }
guard () { local pid=$1 g=$2 free
  while kill -0 $pid 2>/dev/null; do
    free=$(nvidia-smi -i $g --query-gpu=memory.free --format=csv,noheader,nounits | tr -d " ")
    if [ -n "$free" ] && [ "$free" -lt 6144 ]; then echo "남은 메모리 ${free}MiB < 6144MiB(GPU $g): 이 일을 멈춘다 $(date +%T)"; kill -TERM -- -$pid 2>/dev/null; sleep 5; kill -KILL -- -$pid 2>/dev/null; return 1; fi
    sleep 10; done; return 0; }
job () { local te=$1 nm=$2 g=$3 EX rc pid
  case $nm in nomc) EX="--team-cols nomc";; notr) EX="--team-cols notr";; esac
  echo "$te $nm 시작 $(date +%F' '%T) (GPU $g)"
  CUDA_VISIBLE_DEVICES=$g setsid nice -n 19 $CAP train_points_def_abl.py --test $te $BASE --player-aux $DIR/$te $EX --out $O/${te}_$nm > $O/logs/${te}_$nm.out 2>&1 &
  pid=$!; guard $pid $g; wait $pid; rc=$?; echo "$R" > $O/${te}_$nm/root.txt 2>/dev/null
  echo "$te $nm 끝 $(date +%F' '%T) (코드 $rc)"; return $rc; }
worker () { local w=$1 g=$2 n=$3 i f=0; for ((i = w; i < ${#JOBS[@]}; i += n)); do job ${JOBS[$i]} $g || f=1; done; return $f; }
while true; do
  mapfile -t G < <(pick); n=${#G[@]}
  if [ $n -eq 0 ]; then echo "자리 없음 $(date +%F' '%T): 5분 뒤 다시 본다"; sleep 300; continue; fi
  exec 9>${REPO_ROOT:?}/.gpu.lock; flock 9; mapfile -t G < <(pick); n=${#G[@]}
  if [ $n -eq 0 ]; then flock -u 9; exec 9>&-; sleep 60; continue; fi
  echo "GPU 락 잡음 $(date +%F' '%T) · 쓰는 장 ${G[*]}"; P=(); for ((w = 0; w < n; w++)); do worker $w ${G[$w]} $n & P+=($!); sleep 15; done
  fail=0; for p in "${P[@]}"; do wait $p || fail=1; done; flock -u 9; exec 9>&-; break
done
[ $fail -eq 0 ] && echo "모두 끝 $(date +%F' '%T)" || { echo "실패한 일이 있다 $(date +%F' '%T)"; exit 1; }
