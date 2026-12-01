#!/usr/bin/env bash
# Second launcher for the input ablations of auxd_abl5.sh, one job per card: when several jobs share a card the zone runs can run out
#   of memory. Runs B_zones, A_zones, A_phases, A_decay; waits for B_phases and B_decay if the first launcher is still running them
#   (they are also re-run here if they stop without a result). A job starts on a card (CARDS) that has none of these jobs and enough
#   free memory (A 19.5 GiB, B 23 GiB); nice 19, 4 threads; at most 3 attempts. Same settings as auxd_abl5.sh.
set -uo pipefail
cd ${REPO_ROOT:?}/pipe/model
B=${DATA_ROOT:?}/pipe/model; DIR=${DATA_ROOT:?}/pipe/player_phase_points/final_vaep_def; O=$B/points_v3_auxd_abl5
PY=${PYTHON:-python}; CAP=${REPO_ROOT:?}/pipe/model/capped.py
export PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
R=$B/points_v3/root; TEN=${DATA_ROOT:?}/pipe/tensor_v3_prov1119
BASE="--root $R --tensor-dir $TEN --team-terms team_terms_points_clear --tt-own pp_ --tt-opp pc_ --tt-log --exclude-matches $R/exclude_v3.csv --force-set --deterministic --seeds 5 --aux-unit v --aux-dist poisson --aux-lam 0.1,0.3,1.0"
TODO="B_zones A_zones A_phases A_decay B_phases B_decay"; ALL="$TODO"; CARDS="0 1"
done_ () { [ -e $O/$1/result.json ]; }
alive () { [ -s $O/logs/$1.pid ] && kill -0 $(cat $O/logs/$1.pid) 2>/dev/null; }
echo "launcher 2 start $(date +%F' '%T)"; md5sum train_points_def.py train_points_def_abl5.py capped.py | tee -a $O/logs/code_md5.txt
declare -A TRY=(); total=$(nvidia-smi -i 0 --query-gpu=memory.total --format=csv,noheader,nounits | tr -d " ")
while true; do
  left=0; for j in $ALL; do done_ $j || { alive $j || [ ${TRY[$j]:-0} -lt 3 ] || [[ " B_phases B_decay " == *" $j "* ]] && left=1; }; done
  pending=0; for j in $ALL; do done_ $j && continue; alive $j && pending=1; done
  todo=""; for j in $TODO; do done_ $j || alive $j || [ ${TRY[$j]:-0} -ge 3 ] || todo="$todo $j"; done
  [ -z "$todo" ] && [ $pending -eq 0 ] && break
  for g in $CARDS; do
    busy=0; for j in $ALL; do alive $j && [ "$(cat $O/logs/$j.gpu 2>/dev/null)" = "$g" ] && busy=1; done
    [ $busy -eq 1 ] && continue
    free=$(nvidia-smi -i $g --query-gpu=memory.free --format=csv,noheader,nounits | tr -d " ")
    for j in $todo; do
      done_ $j || alive $j && continue
      te=${j%%_*}; nm=${j#*_}; need=$([ $te = A ] && echo 19968 || echo 23552)
      [ "$free" -ge $need ] || continue
      allot=$(( free - 1024 < need + 4096 ? free - 1024 : need + 4096 )); frac=$(awk -v a=$allot -v t=$total 'BEGIN {printf "%.3f", a / t}')
      TRY[$j]=$(( ${TRY[$j]:-0} + 1 )); rm -rf "${O:?}/${j:?}"; echo $g > $O/logs/$j.gpu
      CUDA_VISIBLE_DEVICES=$g GPU_MEM_FRAC=$frac OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 setsid nice -n 19 $PY $CAP train_points_def_abl5.py --abl5 $nm --test $te $BASE --player-aux $DIR/$te --out $O/$j > $O/logs/${j}_v2_try${TRY[$j]}.out 2>&1 &
      echo $! > $O/logs/$j.pid; echo "$j attempt ${TRY[$j]} on GPU $g (free $free MiB, cap $frac) $(date +%T)"
      break
    done
  done
  sleep 60
done
for j in $ALL; do done_ $j || echo "$j: no result"; done
echo "all done $(date +%F' '%T)" | tee -a $O/logs/launcher.out
