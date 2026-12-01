#!/usr/bin/env bash
# Fourth launcher (w/o event data, Table 4 of the paper): runs B_events and A_events (train_points_def_abl5.py --abl5 events) with the
#   settings of auxd_abl5.sh. A card in CARDS is used only when none of the ablation jobs in logs/ runs on it, and only after the
#   second and third launchers have started or finished all of their eight jobs, so the two launchers never share a card.
#   nice 19, 4 threads, at most 3 attempts. Output: points_v3_auxd_abl5/{A,B}_events; "events all done" in logs/launcher4.out.
set -uo pipefail
cd ${REPO_ROOT:?}/pipe/model
B=${DATA_ROOT:?}/pipe/model; DIR=${DATA_ROOT:?}/pipe/player_phase_points/final_vaep_def; O=$B/points_v3_auxd_abl5
PY=${PYTHON:-python}; CAP=${REPO_ROOT:?}/pipe/model/capped.py
export PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
R=$B/points_v3/root; TEN=${DATA_ROOT:?}/pipe/tensor_v3_prov1119
BASE="--root $R --tensor-dir $TEN --team-terms team_terms_points_clear --tt-own pp_ --tt-opp pc_ --tt-log --exclude-matches $R/exclude_v3.csv --force-set --deterministic --seeds 5 --aux-unit v --aux-dist poisson --aux-lam 0.1,0.3,1.0"
TODO="B_events A_events"; PREV="B_zones A_zones A_phases A_decay B_phases B_decay B_values A_values"; CARDS="0 1"
done_ () { [ -e $O/$1/result.json ]; }
alive () { [ -s $O/logs/$1.pid ] && kill -0 $(cat $O/logs/$1.pid) 2>/dev/null; }
echo "launcher 4 start $(date +%F' '%T)"; md5sum train_points_def.py train_points_def_abl5.py capped.py | tee -a $O/logs/code_md5.txt
declare -A TRY=(); total=$(nvidia-smi -i 0 --query-gpu=memory.total --format=csv,noheader,nounits | tr -d " ")
while true; do
  todo=""; pending=0
  for j in $TODO; do done_ $j && continue; alive $j && { pending=1; continue; }; [ ${TRY[$j]:-0} -ge 3 ] || todo="$todo $j"; done
  [ -z "$todo" ] && [ $pending -eq 0 ] && break
  prev_open=0; for j in $PREV; do done_ $j || alive $j || [ -e $O/logs/$j.gave_up ] || prev_open=1; done
  if [ $prev_open -eq 0 ]; then
    for g in $CARDS; do
      busy=0; for f in $O/logs/*.pid; do j=$(basename $f .pid); alive $j && [ "$(cat $O/logs/$j.gpu 2>/dev/null)" = "$g" ] && busy=1; done
      [ $busy -eq 1 ] && continue
      free=$(nvidia-smi -i $g --query-gpu=memory.free --format=csv,noheader,nounits | tr -d " ")
      for j in $todo; do
        done_ $j || alive $j && continue
        te=${j%%_*}; nm=${j#*_}; need=$([ $te = A ] && echo 19968 || echo 23552); [ "$free" -ge $need ] || continue
        allot=$(( free - 1024 < need + 4096 ? free - 1024 : need + 4096 )); frac=$(awk -v a=$allot -v t=$total 'BEGIN {printf "%.3f", a / t}')
        TRY[$j]=$(( ${TRY[$j]:-0} + 1 )); rm -rf "${O:?}/${j:?}"; echo $g > $O/logs/$j.gpu
        CUDA_VISIBLE_DEVICES=$g GPU_MEM_FRAC=$frac OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 setsid nice -n 19 $PY $CAP train_points_def_abl5.py --abl5 $nm --test $te $BASE --player-aux $DIR/$te --out $O/$j > $O/logs/${j}_try${TRY[$j]}.out 2>&1 &
        echo $! > $O/logs/$j.pid; echo "$j attempt ${TRY[$j]} on GPU $g (free $free MiB, cap $frac) $(date +%T)"; break
      done
    done
  fi
  sleep 60
done
for j in $TODO; do done_ $j || echo "$j: no result"; done
echo "events all done $(date +%F' '%T)"
