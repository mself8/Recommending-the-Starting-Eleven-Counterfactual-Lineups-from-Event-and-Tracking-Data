#!/usr/bin/env bash
# Optional input ablations for R² of D: history decay, zones, phases (train_points_def_abl5.py), test seasons 2025 (A) and 2026 (B).
#   Same settings as the other versions of Table 4: grid lambda {0.1, 0.3, 1.0} x learning rate {1e-4, 3e-4, 1e-3} by the seed-0
#   validation team deviance, 5 seeds, --force-set, deterministic, same targets, splits and excluded matches.
# GPU: only the cards in ALLOWED; a job starts when a card has its memory free (A 19.5 GiB, B 23 GiB),
#   nice 19, 4 threads; a job that stops without a result is started again, at most 3 times. Output: points_v3_auxd_abl5/{A,B}_{decay,zones,phases}.
set -uo pipefail
cd ${REPO_ROOT:?}/pipe/model
B=${DATA_ROOT:?}/pipe/model; DIR=${DATA_ROOT:?}/pipe/player_phase_points/final_vaep_def; O=$B/points_v3_auxd_abl5; mkdir -p $O/logs
PY=${PYTHON:-python}; CAP=${REPO_ROOT:?}/pipe/model/capped.py
export PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
R=$B/points_v3/root; TEN=${DATA_ROOT:?}/pipe/tensor_v3_prov1119
BASE="--root $R --tensor-dir $TEN --team-terms team_terms_points_clear --tt-own pp_ --tt-opp pc_ --tt-log --exclude-matches $R/exclude_v3.csv --force-set --deterministic --seeds 5 --aux-unit v --aux-dist poisson --aux-lam 0.1,0.3,1.0"
JOBS="B_zones B_phases B_decay A_zones A_phases A_decay"; ALLOWED="0 1"
done_ () { [ -e $O/$1/result.json ]; }
alive () { [ -s $1 ] && kill -0 $(cat $1) 2>/dev/null; }
for j in $JOBS; do done_ $j && { echo "$O/$j exists: stop"; exit 1; }; done
echo "start $(date +%F' '%T)"; (cd $DIR && md5sum -c --quiet MD5SUMS.txt) && echo "target md5 unchanged" || { echo "target md5 changed: stop"; exit 1; }
md5sum train_points_def.py train_points_def_abl5.py capped.py | tee $O/logs/code_md5.txt
start () { local j=$1 out=$2 log=$3 te=${1%%_*} nm=${1#*_}
  setsid nice -n 19 $PY $CAP train_points_def_abl5.py --abl5 $nm --test $te $BASE --player-aux $DIR/$te --out $out > $log 2>&1 &
  echo $! > $4; echo "$j start $(date +%F' '%T) (pid $!)"; }
declare -A TRY=(); total=$(nvidia-smi -i 0 --query-gpu=memory.total --format=csv,noheader,nounits | tr -d " ")
while true; do
  todo=""; busy=0
  for j in $JOBS; do
    done_ $j && continue
    alive $O/logs/$j.pid && { busy=1; continue; }
    [ ${TRY[$j]:-0} -ge 3 ] && { [ -e $O/logs/$j.gave_up ] || { echo "$j: no result after 3 attempts"; touch $O/logs/$j.gave_up; }; continue; }
    todo="$todo $j"
  done
  [ -z "$todo" ] && [ $busy -eq 0 ] && break
  declare -A F=(); while IFS=, read -r k f; do F[$k]=$f; done < <(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | tr -d " ")
  for j in $todo; do
    te=${j%%_*}; need=$([ $te = A ] && echo 19968 || echo 23552); g=""; best=0
    for k in $ALLOWED; do [ ${F[$k]:-0} -ge $need ] && [ ${F[$k]} -gt $best ] && { g=$k; best=${F[$k]}; }; done
    [ -z "$g" ] && continue
    allot=$(( best - 1024 < need + 4096 ? best - 1024 : need + 4096 )); frac=$(awk -v a=$allot -v t=$total 'BEGIN {printf "%.3f", a / t}')
    F[$g]=$(( best - allot )); TRY[$j]=$(( ${TRY[$j]:-0} + 1 )); echo "$j attempt ${TRY[$j]} on GPU $g (free $best MiB, cap $frac)"
    CUDA_VISIBLE_DEVICES=$g GPU_MEM_FRAC=$frac OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 start $j $O/$j $O/logs/${j}_try${TRY[$j]}.out $O/logs/$j.pid
  done
  sleep 60
done; echo "all done $(date +%F' '%T)"
