"""Delivery bundle for the two fix1119 matches: per season the cells (rows 70, 71), action table, coverage and manifest. The existing full/deliver is not touched.
Output: <DATA_ROOT>/pipe/defcon/fix1119/deliver/
"""
import repo_paths as RP
import json
from pathlib import Path

import numpy as np
import pandas as pd

MD = Path(f"{RP.DATA}")
FULL = MD / "pipe" / "defcon" / "full"
OUT = MD / "pipe" / "defcon" / "fix1119"
DLV = OUT / "deliver"
GKEY = ["match_id", "from_action", "player_id", "key", "defense_type"]
SAME = ["season", "src", "api_pid", "team_id", "period", "t", "x", "y", "L", "W", "actor_api_pid", "fit"]
COLS = ["match_id", "season", "src", "key", "player_id", "api_pid", "team_id", "period", "t", "x", "y", "L", "W", "count", "val_direct", "vaep",
        "from_action", "actor_api_pid", "defense_type", "fit", "n_options"]

new_qa = {json.loads(l)["match_id"]: json.loads(l) for l in open(OUT / "units_qa.jsonl")}
old_qa = {}
for l in open(FULL / "units_qa.jsonl"):
    r = json.loads(l)
    old_qa[r.get("match_id")] = r
feat = {r["match_id"]: r for r in json.load(open(OUT / "features_status.json"))}
man = dict(created_by="pipe/defcon/fix1119_rerun.py + fix1119_deliver.py",
           what="공 좌표를 바로잡은 두 경기의 T20·T21(고쳐서 넣기). 모형은 다시 학습하지 않고 원래 적합을 썼다.",
           inputs=dict(tracking=f"{RP.RAW}/new_raw_patches/ball_flip_1119 (redirect.install)", contact="model_data/pipe/detect5_fix1119/events_v5",
                       phase="model_data/pipe/labels26_fix1119/phase_clear", tensor_units="model_data/pipe/tensor26_fix1119/units",
                       lineups="model_data/pipe/labels26/lineups.parquet"),
           format="full/deliver 와 같다. cells_T20_T21.parquet = match_id, player_id, row(70·71), zone, phase, count, value. actions_T20_T21.parquet = 행동 표",
           matches={})
cov = []
for mid, q in sorted(new_qa.items()):
    s = int(q["season"])
    (DLV / str(s)).mkdir(parents=True, exist_ok=True)
    cells = pd.read_parquet(OUT / "cells" / str(s) / f"{mid}.parquet")
    cells.to_parquet(DLV / str(s) / "cells_T20_T21.parquet", index=False)
    u = pd.read_parquet(OUT / "units" / str(s) / f"{mid}.parquet")
    g = u.groupby(GKEY, sort=False)
    a = g.agg(**{c: (c, "first") for c in SAME}, count=("count", "sum"), val_direct=("val_direct", "sum"), n_options=("count", "size")).reset_index()
    assert (g[["period", "t", "x", "y"]].nunique(dropna=False) <= 1).all().all()
    a["vaep"] = np.nan
    a[COLS].to_parquet(DLV / str(s) / "actions_T20_T21.parquet", index=False)
    o = old_qa.get(mid, {})
    cq_new = json.load(open(OUT / "conv" / "qa" / f"{mid}.json")); cq_old = json.load(open(FULL / "conv" / "qa" / f"{mid}.json"))
    share = q["n_actions"] / max(feat[mid]["n_labels_raw"], 1)
    cov.append(dict(match_id=mid, season=s, actions_scored=q["n_actions"], actions_labeled=feat[mid]["n_labels_raw"], share=round(share, 3)))
    man["matches"][str(mid)] = dict(season=s, fit=q["fit"], cells=len(cells), units=q["n_units"], player_id_missing=q["units_no_player"],
                                    T20=dict(old=round(o.get("T20", float("nan")), 3), new=round(q["T20"], 3)),
                                    T21=dict(old=round(o.get("T21", float("nan")), 3), new=round(q["T21"], 3)),
                                    actor_ball_dist_median_m=dict(old=round(cq_old["align_dist_median"], 2), new=round(cq_new["align_dist_median"], 2)),
                                    actor_ball_dist_gt3m_share=dict(old=round(cq_old["align_dist_gt3"], 3), new=round(cq_new["align_dist_gt3"], 3)),
                                    contact_src=q["contact_src"], lw_src=q["lw_src"], defensive_phase_share=round(q["defensive_phase_share"], 4),
                                    cells_vs_units_T20=round(q["cells_T20"] / q["units_T20"], 4), cells_vs_units_T21=round(q["cells_T21"] / q["units_T21"], 4))
pd.DataFrame(cov).to_csv(DLV / "coverage.csv", index=False)
json.dump(man, open(DLV / "manifest.json", "w"), ensure_ascii=False, indent=1)
print(json.dumps(man["matches"], ensure_ascii=False, indent=1))
print(pd.DataFrame(cov).to_string())
