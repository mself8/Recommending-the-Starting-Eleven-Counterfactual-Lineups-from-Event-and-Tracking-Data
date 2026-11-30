#!/bin/bash
# Full exPressV2 run. Stages and locks
#   build   situation tables and inputs: 12 CPUs, flock .heavy.lock, nice 19 (about 15 s per match -> about 25–35 min for 1,177 matches)
#   splits  splits of the 7 fits (2024 folds = the DEFCON fold file = the y24 folds for the aligned matches)
#   train   once DEFCON training has finished ('train s2026 end' or ALL_DONE in the DEFCON pipeline log, or the pipeline has exited), for each fit in turn
#           training and apply predictions under flock .gpu_defcon.lock on GPU 1
#   values  value assembly and checks (flock .heavy.lock) + results summary (values/press/results.md)
#   new26   new 2026 matches imported and detected in the meantime: run_new2026.sh (predictions only, with the s2026 model)
# Usage: run_full.sh [build|splits|train|values|all]   (all = everything in order; finished stages and fits are skipped)
# The body sits inside a main function and the last line exits: editing this file while it runs does not break the running copy.
main() {
  set -uo pipefail
  D=${REPO_ROOT:?}/pipe/press
  O=${DATA_ROOT:?}/pipe/values/press
  LOG=$O/logs; mkdir -p "$LOG"
  DEFLOG=${DATA_ROOT:?}/pipe/defcon/full/logs/pipeline_main.log
  PY=${PYTHON:-python}

  build() {
    [ -f "$LOG/build.done" ] && return 0
    echo "[$(date +%T)] build waiting for heavy lock"
    flock ${REPO_ROOT:?}/.heavy.lock nice -n 19 $PY $D/build.py 2024,2025,2026 --workers 12 --log "$LOG/build.jsonl" > "$LOG/build.out" 2>&1
    touch "$LOG/build.done"   # failed matches stay in build.jsonl; matches without inputs drop out in splits (their number is reported)
    echo "[$(date +%T)] build end: $(tail -1 "$LOG/build.out")"
  }

  splits() {
    $PY $D/splits.py > "$LOG/splits.out" 2>&1 && echo "[$(date +%T)] splits: $(grep -c train "$LOG/splits.out") fits"
  }

  defcon_gpu_done() {
    grep -q -E "train s2026 end|ALL_DONE" "$DEFLOG" 2>/dev/null && return 0
    pgrep -f "defcon/full_pipeline.sh" > /dev/null || return 0
    return 1
  }

  train() {
    [ -f "$O/splits/fits.json" ] || { echo "splits 없음"; return 1; }
    echo "[$(date +%T)] train: waiting for DEFCON GPU work to finish"
    until defcon_gpu_done; do sleep 300; done
    for fit in f2024_1 f2024_2 f2024_3 f2024_4 f2024_5 s2025 s2026; do
      [ -f "$O/models/$fit/pred_apply.parquet" ] && continue
      echo "[$(date +%T)] train $fit waiting for .gpu_defcon.lock"
      flock ${REPO_ROOT:?}/.gpu_defcon.lock bash -c "CUDA_VISIBLE_DEVICES=1 nice -n 19 $PY $D/train.py --fit $fit" > "$LOG/train_$fit.out" 2>&1
      echo "[$(date +%T)] train $fit end: $(tail -1 "$LOG/train_$fit.out" | cut -c1-200)"
    done
  }

  values() {
    echo "[$(date +%T)] values waiting for heavy lock"
    flock ${REPO_ROOT:?}/.heavy.lock nice -n 19 $PY $D/values.py > "$LOG/values.out" 2>&1
    $PY $D/render_checks.py > "$LOG/render.out" 2>&1
    echo "[$(date +%T)] values end: $(tail -3 "$LOG/values.out" | tr '\n' ' ' | cut -c1-300)"
  }

  case ${1:-all} in
    build) build ;;
    splits) splits ;;
    train) train ;;
    values) values ;;
    all) build && [ -f "$LOG/build.done" ] && splits && train && values && echo "[$(date +%T)] ALL_DONE" \
           && bash $D/run_new2026.sh ;;   # if new 2026 matches were imported and detected in the meantime, add predictions for them with the s2026 model
  esac
}
main "$@"; exit $?
