#!/bin/bash
# Train the 7 DEFCON component models. Settings are those of scripts/*.sh in the original DEFCON implementation, except that --ball_z_aware is dropped (no ball height).
# pass_intent has no script in the original implementation, so it uses the action_intent settings (needed for the inverse propensity weights of pass_success).
# Usage: train_components.sh <run_dir> <split_file> <split_key|""> <trial> <epochs> [tasks...]
#   environment variables: FAST=1 (vectorized loss), NOLOCK=1 (lock held by the caller), GPU_FIXED=1 (only that GPU), FEAT_ROOT=<parent folder of the features>
#   The GPU is chosen under flock on .gpu.lock in the repository root: the single least busy card according to nvidia-smi.
set -euo pipefail
RUN=$1; SPLIT=$2; KEY=$3; TRIAL=$4; EP=$5; shift 5
TASKS=${@:-"action_intent pass_intent pass_success shot_blocking outcome_scoring outcome_conceding failure_receiver"}
HERE=$(cd "$(dirname "$0")" && pwd)
PY=$HERE/.venv/bin/python
mkdir -p "$RUN/saved" "$RUN/logs"
cd "$RUN"
T=$(printf "%02d" "$TRIAL")
GNN="--model gat --sparsify none --node_emb_dim 128 --graph_emb_dim 128 --mlp_h1_dim 64 --mlp_h2_dim 16 --gnn_layers 2 --gnn_heads 4 --skip_conn --batch_size 512 --print_freq 50 --seed 100"
COMMON="--split_file $SPLIT ${KEY:+--split_key $KEY} --trial $TRIAL --n_epochs $EP --num_workers 4 ${FAST:+--fast_loss} ${FEAT_ROOT:+--feat_root $FEAT_ROOT}"
POSS="--possessor_aware --keeper_aware --poss_vel_aware --extend_features"
for task in $TASKS; do
  case $task in
    action_intent)     A="--task action_intent --min_pass_dur 0.5 $POSS $GNN --lambda_l1 0.0001 --start_lr 0.002 --min_lr 1e-5";;
    pass_intent)       A="--task pass_intent --min_pass_dur 0.5 $POSS $GNN --lambda_l1 0.0001 --start_lr 0.002 --min_lr 1e-5";;
    pass_success)      A="--task pass_success --ipw_model_id pass_intent/$T --min_pass_dur 0.5 $POSS $GNN --lambda_l1 0.0001 --start_lr 0.002 --min_lr 1e-5";;
    shot_blocking)     A="--task shot_blocking --possessor_aware --keeper_aware --poss_vel_aware --filter_blockers ${GNN/--sparsify none/--sparsify delaunay} --lambda_l1 0.0001 --start_lr 0.002 --min_lr 1e-6";;
    outcome_scoring)   A="--task outcome_scoring --keeper_aware --use_xg --return_type disc_0.9 $GNN --lambda_l1 1e-6 --start_lr 0.0002 --min_lr 1e-5";;
    outcome_conceding) A="--task outcome_conceding --keeper_aware --use_xg --return_type disc_0.9 $GNN --lambda_l1 1e-6 --start_lr 0.0002 --min_lr 1e-5";;
    failure_receiver)  A="--task failure_receiver --augment_blocks --shot_success unblocked $POSS $GNN --lambda_l1 0.0001 --start_lr 0.002 --min_lr 1e-5";;
    *) echo "unknown task $task"; exit 1;;
  esac
  start=$(date +%s)
  # take the GPU lock for each model (so that other jobs can use the GPU in between); after taking the lock, pick the least busy card.
  # with NOLOCK=1 the lock is assumed to be held by the caller already and is not taken again.
  LOCKCMD=(flock ${REPO_ROOT:?}/.gpu.lock); [ -n "${NOLOCK:-}" ] && LOCKCMD=()
  "${LOCKCMD[@]}" bash -c '
    GPU=${GPU_FIXED:-$(nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader,nounits | sort -t, -k2,2n -k3,3n | head -1 | cut -d, -f1)}
    echo "[$(date +%T)] '"$task"' trial '"$T"' epochs '"$EP"' gpu $GPU"
    CUDA_VISIBLE_DEVICES=$GPU nice -n 19 '"$PY"' '"$HERE"'/ssac_train.py '"$A $COMMON"' > logs/'"${task}_${T}"'.log 2>&1'

  echo "[$(date +%T)] $task done in $(( $(date +%s) - start )) s; $(grep -E 'Best loss' logs/${task}_${T}.log | tail -1)"
done
