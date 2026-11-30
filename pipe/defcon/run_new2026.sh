#!/bin/bash
# Newly imported 2026 matches (ingest26 new_ids.txt, matches with shifted coordinates excluded): update inventory -> features -> scores with the 2026 models (trial 26, fit on 2024–25) -> two-row tables.
# The models are not retrained. Usage: run_new2026.sh features | score
set -uo pipefail
D=${REPO_ROOT:?}/pipe/defcon; F=${DATA_ROOT:?}/pipe/defcon/full; PY=$D/.venv/bin/python
SP=${DATA_ROOT:?}/pipe/defcon/splits/full_splits_v2.json
I=${DATA_ROOT:?}/pipe/ingest26
STAGE=${1:-features}
$PY $D/inventory.py 2026 > /dev/null
NEW=($($PY - <<'PY'
import json, os
ids = [int(x) for x in open(os.environ["DATA_ROOT"] + "/pipe/ingest26/new_ids.txt").read().split()]
shift = set(json.load(open(os.environ["DATA_ROOT"] + "/pipe/ingest26/excluded_tracking_2026_shift.json"))["match_ids"])
new = sorted(m for m in ids if m not in shift)
json.dump(dict(fit="s2026", note="2026 새 반입 경기. 좌표 밀림 경기 제외. 2024–25 적합 모형(trial 26)을 그대로 적용",
               apply=new, excluded_shift=sorted(m for m in ids if m in shift)),
          open(os.environ["DATA_ROOT"] + "/pipe/defcon/splits/new2026.json", "w"), indent=1)
print(" ".join(map(str, new)))
PY
))
echo "[$(date +%T)] new 2026 matches: ${#NEW[@]} (stage $STAGE)"
case $STAGE in
  features)
    flock ${REPO_ROOT:?}/.heavy.lock nice -n 19 $PY $D/make_features.py --compact --workers 12 --root $F --conv $F/conv \
      --log $F/logs/features_new2026.jsonl --matches "${NEW[@]}" > $F/logs/features_new2026.out 2>&1
    echo "[$(date +%T)] features new2026: ok $(grep -c '"ok"' $F/logs/features_new2026.jsonl), error $(grep -c '"error"' $F/logs/features_new2026.jsonl)"
    ;;
  score)
    [ -f $F/run/saved/failure_receiver/26/best_weights.pt ] || { echo "2026용 모형(trial 26)이 아직 없다"; exit 1; }
    flock ${REPO_ROOT:?}/.heavy.lock bash -c "
      NP=12; MS=(${NEW[*]})
      for k in \$(seq 0 \$((NP-1))); do
        chunk=(); for i in \"\${!MS[@]}\"; do if [ \$((i % NP)) -eq \$k ]; then chunk+=(\"\${MS[\$i]}\"); fi; done
        [ \${#chunk[@]} -gt 0 ] || continue
        CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 nice -n 19 $PY $D/ssac_score.py --run $F/run --trial 26 --root $F --out $F/scores --skip_done --matches \${chunk[@]} > $F/run/logs/score_new2026_\$k.log 2>&1 &
      done
      wait
      nice -n 19 $PY $D/make_units.py --full $F --split_file $SP --fit s2026 --workers 8 --matches ${NEW[*]} > $F/run/logs/units_new2026.log 2>&1
    "
    echo "[$(date +%T)] score new2026: scored $(cat $F/run/logs/score_new2026_*.log 2>/dev/null | grep -c '"n_scored"'), errors $(cat $F/run/logs/score_new2026_*.log 2>/dev/null | grep -c '"status": "error"')"
    ;;
esac
