"""Delivery bundle: per season the T20/T21 action table (units format of the tensor step) + cells (cells format) + manifest.
Included = matches that have units and cells for the two rows and are neither on the shifted-coordinates exclusion list (ingest26) nor affected by raw-data defects. The per-match units files stay in full/units/<season>/.
Outputs: full/deliver/<season>/actions_T20_T21.parquet, full/deliver/<season>/cells_T20_T21.parquet, full/deliver/manifest.json, full/deliver/coverage.csv
Action table = the per-match units aggregated by (match, action, defender, key, defense type). The per-option rows of one action and one defender share position and time, so aggregating leaves the cell values unchanged.
"""
import repo_paths as RP
import json
from pathlib import Path

import numpy as np
import pandas as pd

F = Path(f"{RP.DATA}/pipe/defcon/full")
S = Path(f"{RP.DATA}/pipe/defcon/splits")
TR = {"f2024_1": 11, "f2024_2": 12, "f2024_3": 13, "f2024_4": 14, "f2024_5": 15, "s2025": 25, "s2026": 26}
# matches dropped as a whole at the feature step
FEATURE_FAIL = {126485: "트래킹에 출전 선수 한 명이 경기 내내 없음(그래프를 못 만듦)",
                165543: "트래킹에 한 팀 선수가 없음(그래프를 못 만듦)",
                219071: "트래킹 프레임마다 물체가 6–9개뿐(그래프를 못 만듦)",
                165344: "원자료 트래킹 선수 좌표가 경기장 밖(폭 방향 음수, 길이 방향 38–48 m 띠)에 기록됨. 공 좌표는 정상. 슈팅 기회가 하나도 잡히지 않아 점수 단계에서 멈춤"}
# matches where, in one period of the raw data, the ball coordinates are recorded point-mirrored (opposite direction) relative to the player coordinates (found by checking the raw data). Values were computed but are not delivered by default
BALL_MIRRORED = {126358: "원자료 전반 공 좌표가 선수 좌표와 점대칭으로 기록됨(공–가장 가까운 선수 거리 중앙값 13.8 m, 뒤집으면 1.8 m)",
                 165462: "원자료 후반 공 좌표가 선수 좌표와 점대칭으로 기록됨(공–가장 가까운 선수 거리 중앙값 13.2 m, 뒤집으면 2.2 m)"}

GKEY = ["match_id", "from_action", "player_id", "key", "defense_type"]
SAME = ["season", "src", "api_pid", "team_id", "period", "t", "x", "y", "L", "W", "actor_api_pid", "fit"]   # same value within one group
COLS = ["match_id", "season", "src", "key", "player_id", "api_pid", "team_id", "period", "t", "x", "y", "L", "W", "count", "val_direct", "vaep",
        "from_action", "actor_api_pid", "defense_type", "fit", "n_options"]


def actions_of(season, m):
    """Match units -> action table. Stops if position or time differ within a group (aggregating would change the cells)."""
    u = pd.read_parquet(F / "units" / str(season) / f"{m}.parquet")
    g = u.groupby(GKEY, sort=False)
    a = g.agg(**{c: (c, "first") for c in SAME}, count=("count", "sum"), val_direct=("val_direct", "sum"), n_options=("count", "size")).reset_index()
    nun = g[["period", "t", "x", "y"]].nunique(dropna=False)
    assert (nun <= 1).all().all(), f"{m}: 한 행동·한 수비수 안에서 위치·시각이 다름"
    a["vaep"] = np.nan
    return a[COLS]


qa = {}
for line in open(F / "units_qa.jsonl"):
    r = json.loads(line)
    qa[r["match_id"]] = r                      # if a match was rebuilt, the last record wins
inv = pd.concat([pd.read_csv(S / f"inventory_{s}.csv") for s in (2024, 2025, 2026)])
usable = inv[inv.usable]
sp = json.load(open(S / "full_splits_v2.json"))
new26 = json.load(open(S / "new2026.json"))
shift = set(json.load(open(f"{RP.DATA}/pipe/ingest26/excluded_tracking_2026_shift.json"))["match_ids"])
targets = {2024: set(usable[usable.season == 2024].match_id), 2025: set(usable[usable.season == 2025].match_id),
           2026: set(usable[usable.season == 2026].match_id) | set(new26["apply"]) | set(new26["excluded_shift"])}
out = dict(created_by="pipe/defcon/deliver.py", rows={"70": "T20 오프볼 수비 막음(offball_block)", "71": "T21 오프볼 수비 허용(offball_allow)"},
           cells_format="텐서 단계 cells 와 같다: match_id, player_id(정규 ID), row, zone, phase, count, value. 텐서 단계 assemble.assemble_match 로 만들었다(phase_clear, labels26).",
           units_format="full/units/<season>/<match_id>.parquet: 텐서 단계 units 열 + defense_type·from_action·actor_api_pid·fit. src = defcon",
           actions_format="full/deliver/<season>/actions_T20_T21.parquet: units 를 (match_id, from_action, player_id, key, defense_type)으로 합친 행동 표. count·val_direct 는 합, n_options = 합친 선택지 행 수",
           fits={k: dict(trial=v, fit_seasons=sp[k]["fit_seasons"], n_train=len(sp[k]["train"]), n_valid=len(sp[k]["valid"])) for k, v in TR.items()},
           seasons={})
(F / "deliver").mkdir(exist_ok=True)
for season, ids in targets.items():
    inc, exc = [], {}
    for m in sorted(ids):
        r = qa.get(int(m))
        if m in shift:
            exc[int(m)] = "좌표 밀림(트래킹 산출물에서 뺀다)"
        elif int(m) in FEATURE_FAIL:
            exc[int(m)] = FEATURE_FAIL[int(m)]
        elif int(m) in BALL_MIRRORED:
            exc[int(m)] = BALL_MIRRORED[int(m)] + ". 값 파일은 있음(units·cells)"
        elif r is None or r.get("status") == "error":
            exc[int(m)] = "DEFCON 값 없음(트래킹이 한 선수·한 팀에 경기 내내 없거나 특성 실패)" if r is None or "credits" in str(r.get("error", "")) else f"오류: {r.get('error', '')[:80]}"
        elif not (F / "cells" / str(season) / f"{m}.parquet").exists():
            exc[int(m)] = "페이즈 라벨 없음(칸을 못 만듦)"
        else:
            inc.append(int(m))
    if inc:
        cells = pd.concat([pd.read_parquet(F / "cells" / str(season) / f"{m}.parquet") for m in inc], ignore_index=True)
        (F / "deliver" / str(season)).mkdir(exist_ok=True)
        cells.to_parquet(F / "deliver" / str(season) / "cells_T20_T21.parquet", index=False)
        acts = pd.concat([actions_of(season, m) for m in inc], ignore_index=True)
        acts.to_parquet(F / "deliver" / str(season) / "actions_T20_T21.parquet", index=False)
        Q = pd.DataFrame([qa[m] for m in inc])
        out["seasons"][str(season)] = dict(n_included=len(inc), n_excluded=len(exc), excluded=exc,
                                           fits=Q.fit.value_counts().to_dict(), cells=len(cells),
                                           T20_sum=round(float(cells.loc[cells.row == 70, "value"].sum()), 3),
                                           T21_sum=round(float(cells.loc[cells.row == 71, "value"].sum()), 3),
                                           contact_src_share=float(Q.contact_src.mean()))
    else:
        out["seasons"][str(season)] = dict(n_included=0, n_excluded=len(exc), excluded=exc)
# per-match action retention: scored actions / DEFCON labelled actions (before removing actions in tracking gaps). If it is low, less value accumulates for that match
feat = {}
for f in sorted((F / "logs").glob("features_*.jsonl"), key=lambda x: x.stat().st_mtime):
    for line in open(f):
        r = json.loads(line)
        if r.get("status") == "ok":
            feat[r["match_id"]] = r
cov = []
for season, v in out["seasons"].items():
    for m in sorted(set(qa) & targets[int(season)]):
        if m in v.get("excluded", {}) or qa[m].get("status") == "error" or m not in feat:
            continue
        cov.append(dict(match_id=m, season=int(season), actions_scored=qa[m]["n_actions"], actions_labeled=feat[m]["n_labels_raw"],
                        share=round(qa[m]["n_actions"] / max(feat[m]["n_labels_raw"], 1), 3)))
cov = pd.DataFrame(cov)
if len(cov):
    cov.to_csv(F / "deliver" / "coverage.csv", index=False)
    out["coverage"] = dict(file="full/deliver/coverage.csv", median=float(cov.share.median()),
                           below_0_7={int(r.match_id): float(r.share) for r in cov[cov.share < 0.7].itertuples()})
json.dump(out, open(F / "deliver" / "manifest.json", "w"), ensure_ascii=False, indent=1)
print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "excluded"} for k, v in out["seasons"].items()}, ensure_ascii=False, indent=1))
