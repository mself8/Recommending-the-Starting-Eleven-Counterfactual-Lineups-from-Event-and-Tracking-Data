#!/bin/bash
# exPressV2 values for the newly imported 2026 matches. The model is not retrained (s2026 = the model fit on 2024–25, as is).
# Requires: detection files of the new matches (det26_m2425/sc_rep/events_v5/<id>.parquet), the imported SPADL (ingest26/vaep_new/spadl_all.parquet)
#       and the s2026 model (values/press/models/s2026/model.pt).
# Order: situation tables and inputs only for 2026 matches without inputs (heavy lock) -> predictions with the saved s2026 model (GPU lock, short) -> value assembly and checks (heavy lock)
# Usage: run_new2026.sh
set -uo pipefail
D=${REPO_ROOT:?}/pipe/press; O=${DATA_ROOT:?}/pipe/values/press; LOG=$O/logs; PY=${PYTHON:-python}
mkdir -p "$LOG"
[ -f "$O/models/s2026/model.pt" ] || { echo "s2026 모형 없음 — 전체 실행(run_full.sh) 뒤에 돌린다"; exit 1; }
echo "[$(date +%T)] new2026 build waiting for heavy lock"
flock ${REPO_ROOT:?}/.heavy.lock nice -n 19 $PY $D/build.py 2026 --workers 8 --log "$LOG/build_new2026.jsonl" > "$LOG/build_new2026.out" 2>&1
$PY - <<'PY'
import json, os, pandas as pd
from pathlib import Path
O = Path(os.environ["DATA_ROOT"] + "/pipe/values/press")
M = json.load(open(O / "models/s2026/manifest.json"))
done = {m for _, m in M["apply"]}
for f in sorted((O / "models/s2026").glob("pred_apply_*.parquet")):
    done |= set(pd.read_parquet(f, columns=["match_id"]).match_id.unique().tolist())
new = sorted(int(p.stem) for p in (O / "inputs/2026").glob("*.npz") if int(p.stem) not in done)
json.dump([[2026, m] for m in new], open(O / "splits/new2026_keys.json", "w"))
print("new 2026 matches with inputs and no prediction:", len(new))
PY
N=$($PY -c "import json; print(len(json.load(open('$O/splits/new2026_keys.json'))))")
[ "$N" -gt 0 ] || { echo "새 경기 없음"; exit 0; }
TAG=new26_$(date +%m%d%H%M)
flock ${REPO_ROOT:?}/.gpu.lock bash -c "G=\$(nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader,nounits | sort -t, -k2,2n -k3,3n | head -1 | cut -d, -f1); CUDA_VISIBLE_DEVICES=\$G nice -n 19 $PY $D/train.py --fit s2026 --apply_only $O/splits/new2026_keys.json --tag $TAG" > "$LOG/apply_$TAG.out" 2>&1
flock ${REPO_ROOT:?}/.heavy.lock nice -n 19 $PY $D/values.py > "$LOG/values.out" 2>&1
$PY $D/render_checks.py > "$LOG/render.out" 2>&1
echo "[$(date +%T)] new2026 done: $(tail -1 "$LOG/apply_$TAG.out" | cut -c1-200)"
