#!/usr/bin/env bash
# Model without tracking data (notrkall), test seasons 2025 (A) and 2026 (B): train_points_def_notrkall.py = the ablation script with
#   the phase slots of the 51 event and goalkeeper rows merged into one, run with --zero-family T (no tracking rows) and
#   --team-cols notr (no team records). Everything else as in the other versions of Table 4 (auxd_abl.sh, auxd_abl2.sh): grid
#   lambda {0.1, 0.3, 1.0} x learning rate {1e-4, 3e-4, 1e-3} chosen by the seed-0 validation team deviance, 5 seeds, set block
#   included (--force-set), deterministic, default epoch cap and patience (60, 10), same targets, splits and excluded matches.
# bash auxd_abl3.sh [race | gpu | cpu]
#   gpu : each season starts as soon as a card has its memory free (A 19.5 GiB, B 23 GiB; checked every minute; both may share a
#         card); the memory cap of the job is set from the free memory (GPU_MEM_FRAC). Output points_v3_auxd_abl/{A,B}_notrkall.
#   cpu : both seasons at once on the CPU, NOTRKALL_THREADS threads each (default 16). Output points_v3_auxd_abl/{A,B}_notrkall_cpu.
#   race: both; for each season the run that finishes first is kept and the other one is stopped.
set -uo pipefail
MODE=${1:-race}
cd ${REPO_ROOT:?}/pipe/model
B=${DATA_ROOT:?}/pipe/model; DIR=${DATA_ROOT:?}/pipe/player_phase_points/final_vaep_def; O=$B/points_v3_auxd_abl; mkdir -p $O/logs
PY=${PYTHON:-python}; CAP=${REPO_ROOT:?}/pipe/model/capped.py
export PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
R=$B/points_v3/root; TEN=${DATA_ROOT:?}/pipe/tensor_v3_prov1119
BASE="--root $R --tensor-dir $TEN --team-terms team_terms_points_clear --tt-own pp_ --tt-opp pc_ --tt-log --exclude-matches $R/exclude_v3.csv --force-set --deterministic --seeds 5 --aux-unit v --aux-dist poisson --aux-lam 0.1,0.3,1.0"
EX="--zero-family T --team-cols notr"
NEED_A=19968; NEED_B=23552                                            # MiB free needed on a card (19.5 GiB, 23 GiB)
done_ () { [ -e $O/${1}_notrkall/result.json ] || [ -e $O/${1}_notrkall_cpu/result.json ]; }
echo "start $MODE $(date +%F' '%T)"; (cd $DIR && md5sum -c --quiet MD5SUMS.txt) && echo "target md5 unchanged" || { echo "target md5 changed: stop"; exit 1; }
md5sum train_points_def_abl.py train_points_def_notrkall.py capped.py | tee -a $O/logs/code_md5_3.txt

start () {   # start <season> <out folder> <log> ; the rest of the environment is set by the caller
  local te=$1 out=$2 log=$3
  setsid $PY $CAP train_points_def_notrkall.py --test $te $BASE --player-aux $DIR/$te $EX --out $out > $log 2>&1 &
  echo $! > $log.pid; echo "$te start $(date +%F' '%T) -> $(basename $out) (pid $!)"; }

cpu () {
  for te in B A; do
    CUDA_VISIBLE_DEVICES="" NOTRKALL_THREADS=${NOTRKALL_THREADS:-16} OMP_NUM_THREADS=${NOTRKALL_THREADS:-16} MKL_NUM_THREADS=${NOTRKALL_THREADS:-16} \
      start $te $O/${te}_notrkall_cpu $O/logs/${te}_notrkall_cpu.out
  done; }

gpu () {
  local todo="B A" te g free need frac total
  total=$(nvidia-smi -i 0 --query-gpu=memory.total --format=csv,noheader,nounits | tr -d " ")
  while [ -n "$todo" ]; do
    declare -A F=(); while IFS=, read -r g free; do F[$g]=$free; done < <(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | tr -d " ")
    local left=""
    for te in $todo; do
      done_ $te && { echo "$te finished elsewhere: no GPU run"; continue; }
      need=$([ $te = A ] && echo $NEED_A || echo $NEED_B); g=""
      for k in "${!F[@]}"; do if [ ${F[$k]} -ge $need ] && { [ -z "$g" ] || [ ${F[$k]} -gt ${F[$g]} ]; }; then g=$k; fi; done
      if [ -z "$g" ]; then left="$left $te"; continue; fi
      local allot=$(( F[$g] - 1024 < need + 4096 ? F[$g] - 1024 : need + 4096 )); frac=$(awk -v a=$allot -v t=$total 'BEGIN {printf "%.3f", a / t}')
      F[$g]=$(( F[$g] - allot )); echo "$te on GPU $g (free before $(( F[$g] + allot )) MiB, cap $frac = $allot MiB)"
      CUDA_VISIBLE_DEVICES=$g GPU_MEM_FRAC=$frac OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 start $te $O/${te}_notrkall $O/logs/${te}_notrkall.out
    done
    todo=$(echo $left); [ -n "$todo" ] && sleep 60
  done; }

stop () { local f=$1; [ -s $f ] || return 0; local p=$(cat $f); kill -0 $p 2>/dev/null && { kill -TERM -- -$p 2>/dev/null; sleep 5; kill -KILL -- -$p 2>/dev/null; echo "stopped $(basename $f .pid) $(date +%T)"; }; return 0; }

case $MODE in
  cpu) cpu ;;
  gpu) gpu & ;;
  race) cpu; gpu & ;;
  *) echo "mode: race | gpu | cpu"; exit 1 ;;
esac
for te in A B; do                                                     # keep the run that finishes first, stop the other one
  ( until done_ $te; do sleep 30; done
    if [ -e $O/${te}_notrkall/result.json ]; then echo "$te finished on the GPU $(date +%F' '%T)"; stop $O/logs/${te}_notrkall_cpu.out.pid
    else echo "$te finished on the CPU $(date +%F' '%T)"; stop $O/logs/${te}_notrkall.out.pid; fi ) &
done
wait; echo "all done $(date +%F' '%T)"
