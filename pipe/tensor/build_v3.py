"""Final tensor tensor_v3. Base = tensor_v2_26 (tensor_v2 settings + the new 2026 matches of both leagues, labels labels26).

Only 11 rows change. The other 61 rows copy the cells of the base tensor unchanged (checked to be bit-identical).
  T11–T19, 9 pressing rows: the engagement-based rows are replaced by the cell table of 'strong-pressure situations' from the pressing step, values/press/press_rows_<season>.parquet.
                    Kind = pressure, press, counter-press; result = regain or interruption, forced backwards, no result. Count = number of situations taken part in, value = sum of exPressV2 shares.
  T20–T21 off-ball defence: placeholder of the earlier pipeline -> DEFCON (blocked +, allowed −). Final cells of the DEFCON step (defcon/full/deliver/<season>/cells_T20_T21.parquet,
                    rows 70 and 71 built with assemble_match of the tensor step). For matches the DEFCON step did not deliver (excluded in deliver/manifest.json), only T20–T21 of that match are left empty.
  --drop-tracking (off by default): for matches with tracking defects, all tracking rows T01–T21 are emptied and has_tracking = 0 (whole match or match:player).
  --drop-games (off by default): drop whole matches (cells, index, scalars). For tracking-defect matches whose phase labels are broken.
Pressing cell table format: the cell format (match_id, player_id, row|row_id, zone, phase, count, value) is taken as it is.
  For the unit format (match_id, player_id, team_id, period, t, x, y, L, W, row_id, count, value), the cells are built with the same phase and zone rules as in assemble_match.
Run (heavy computation): flock <REPO_ROOT>/.heavy.lock nice -n 19 python build_v3.py [--check-only]
"""
from __future__ import annotations
import argparse, hashlib, json, sys, time
from pathlib import Path
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE / "vendor"))
import numpy as np, pandas as pd
import config as CFG

PIPE = CFG.MD / "pipe"
BASE = PIPE / "tensor_v2_26"
OUT = PIPE / "tensor_v3"
PRESS = PIPE / "values" / "press"
DEFCON = PIPE / "defcon" / "full"
LABELS26 = PIPE / "labels26"
SEASONS = (2024, 2025, 2026)
PRESS_ROWS = [f"T{i}" for i in range(11, 20)]
DEF_ROWS = ["T20", "T21"]

# new definitions written to rows.json (T11–T21). Row numbers and order stay the same.
_KIND = {"T11": "압박", "T14": "프레싱", "T17": "역압박"}
_KIND_DEF = {"압박": "역압박이 아니고 참여 수비수가 1명",
             "프레싱": "역압박이 아니고 참여 수비수가 2명 이상",
             "역압박": "우리 마지막 온볼 이벤트(SPADL, 파울·non_action 제외)가 시작 순간 전 5초 안이고 그사이 상대 세트피스 재개가 없음(이벤트 시계)"}
_RES = ["탈환·끊음", "후방 유도", "결과 없음"]
_RES_DEF = {"탈환·끊음": "5초 안 공 획득(exPressV2 라벨)",
            "후방 유도": "탈환이 없고 5초 안 상대 패스·크로스 가운데 공격 방향 이동이 −8 m 이하인 것이 있음",
            "결과 없음": "탈환도 후방 유도도 없음"}
V3_ROWS = {}
for _first, _kind in _KIND.items():
    _n = int(_first[1:])
    for _k, _r in enumerate(_RES):
        V3_ROWS[f"T{_n + _k:02d}"] = dict(
            name=f"강한 압박 상황 참여: {_kind} {_r}",
            keys=[f"press_rows:{_kind}:{_r}"], v1="express", vf="express",
            desc=(f"압박 단계 칸 표(values/press/press_rows_<season>.parquet). 강한 압박 상황 = 공 가진 선수 압박 강도가 0.9를 처음 넘는 순간(k0). "
                  f"참여 = 그 상황에서 상대 한 명에게라도 압박 강도 0.5 초과. 종류 '{_kind}' = {_KIND_DEF[_kind]}. 결과 '{_r}' = {_RES_DEF[_r]}. "
                  "구역 = k0 공 위치(상대 공격 방향). 페이즈 = k0 직전 상대 소유 토막의 짝 수비 페이즈, 라벨이 우리 공으로 보면 전환 수비. "
                  "횟수 = 참여 상황 수, 가치 = exPressV2 몫 합(C_d = xPr × w_d / Σw)."))
V3_ROWS["T20"] = dict(name="오프볼 수비 막음(DEFCON)", keys=["defcon:offball_block"], v1="defcon", vf="defcon",
                      desc="DEFCON 단계 최종 칸(defcon/full/deliver). 상대 공 행동에서 수비수가 막은 몫(+). 횟수 = 남긴 DEFCON 가중치 합.")
V3_ROWS["T21"] = dict(name="오프볼 수비 허용(DEFCON)", keys=["defcon:offball_allow"], v1="defcon", vf="defcon",
                      desc="DEFCON 단계 최종 칸(defcon/full/deliver). 상대 공 행동에서 수비수가 내준 몫(−). 횟수 = 남긴 DEFCON 가중치 합.")

KEY = ["match_id", "player_id", "row", "zone", "phase"]


def row_index(rows_json):
    return {r["id"]: r["i"] for r in rows_json["rows"]}


# ── Pressing cell table ───────────────────────────────────────────────────────
def press_cells(season, ridx, games):
    f = PRESS / f"press_rows_{season}.parquet"
    if not f.exists(): raise FileNotFoundError(f"압박 칸 표 없음: {f}")
    P = pd.read_parquet(f)
    if "row" not in P.columns:
        if "row_id" not in P.columns: raise ValueError(f"압박 표에 row·row_id 가 없다: {list(P.columns)}")
        P["row"] = P.row_id.map(ridx)
    elif "row_id" in P.columns and not (P.row == P.row_id.map(ridx)).all():
        raise ValueError("압박 표의 row 와 row_id 가 rows.json 순서와 다르다")
    if P.row.isna().any(): raise ValueError(f"압박 표 행 id 매핑 실패: {P.loc[P.row.isna()].head(3).to_dict('records')}")
    P["row"] = P.row.astype(int)
    bad = ~P.row.isin([ridx[r] for r in PRESS_ROWS])
    if bad.any(): raise ValueError(f"압박 표에 T11–T19 밖 행 {sorted(P.loc[bad, 'row'].unique())}")
    if not {"zone", "phase"} <= set(P.columns):
        P = _assemble_press_units(P, season)          # unit format: build the cells with the same rules
    out_g = sorted(int(g) for g in set(P.match_id.unique()) - set(games))
    info = dict(games_outside_base=out_g, rows_outside_base=int((~P.match_id.isin(games)).sum()),
                base_games_without_press=sorted(int(g) for g in set(games) - set(P.match_id.unique())))
    P = P[P.match_id.isin(games)]
    C = (P.groupby(KEY, sort=True).agg(count=("count", "sum"), value=("value", "sum")).reset_index())
    return C.astype(dict(match_id=np.int64, player_id=np.int64, row=np.int16, zone=np.int8, phase=np.int8, count=np.float32, value=np.float32)), info


def _assemble_press_units(P, season):
    """Pressing table in unit format -> cells. Uses the phase (labels26 phase_clear) and zone rules of assemble_match unchanged (the pressing rows follow the normal rule)."""
    import assemble as AS, phase as PH
    CFG.PHASE_DIR = LABELS26 / "phase_clear"
    out = []
    rid = np.asarray(CFG.ROW_IDS)
    inv = {i: k for k, i in CFG.KEY2ROW.items()}
    for gid, U in P.groupby("match_id"):
        U = U.copy(); U["key"] = U.row.map(lambda i: CFG.ROWS[int(i)]["keys"][0]); U["vaep"] = np.nan
        U["val_direct"] = U.value; U["src"] = "press_rows"
        S = PH.load_segments(season, int(gid))
        c, *_ = AS.assemble_match(U, S, season, int(gid), stage="v1")
        out.append(c)
    return pd.concat(out, ignore_index=True)


# ── DEFCON cells ───────────────────────────────────────────────────────
DELIVER = DEFCON / "deliver"
TRACK_ROWS = [f"T{i:02d}" for i in range(1, 22)]   # all tracking-based rows (T01–T21)
DROP_GAMES, DROP_PLAYERS = set(), set()              # filled by --drop-tracking. Empty by default
DROP_WHOLE = set()                                   # --drop-games: drop whole matches (cells, index, scalars). Empty by default
NOTE = ""                                            # --note: version status to record in the manifest (e.g. provisional)
DEFCON_ADD = []                                      # --defcon-add: cell files (rows 70 and 71). Matches in these files use these cells instead of the deliver cells (the two corrected matches)


def defcon_cells(season, games):
    """Final cells of the DEFCON step (rows 70 and 71). For matches missing from the final cells, T20–T21 of that match are left empty and the exclusion reason from the manifest is recorded."""
    man = json.load(open(DELIVER / "manifest.json"))
    excl = man.get("seasons", {}).get(str(season), {}).get("excluded", {})
    C = pd.read_parquet(DELIVER / str(season) / "cells_T20_T21.parquet")
    if DEFCON_ADD:
        A = pd.concat([pd.read_parquet(f) for f in DEFCON_ADD], ignore_index=True)[C.columns]
        A = A[A.match_id.isin(games)]
        assert A.row.isin([70, 71]).all(), "DEFCON 추가 칸은 행 70·71 만"
        C = pd.concat([C[~C.match_id.isin(set(A.match_id))], A], ignore_index=True)
    have = set(C.match_id.unique())
    empty = {int(g): excl.get(str(g), "DEFCON 최종 칸에 없음(사유 미기재)") for g in sorted(games) if g not in have}
    C = C[C.match_id.isin(games)]
    return C.astype(dict(match_id=np.int64, player_id=np.int64, row=np.int16, zone=np.int8, phase=np.int8, count=np.float32, value=np.float32)), empty, man


def check_defcon_ready():
    """Every match of the base tensor must have final DEFCON cells or an exclusion reason in the manifest."""
    man = json.load(open(DELIVER / "manifest.json")); out = {}
    for s in SEASONS:
        games = set(pd.read_parquet(BASE / str(s) / "index.parquet").match_id.unique())
        excl = man.get("seasons", {}).get(str(s), {}).get("excluded", {})
        have = set(pd.read_parquet(DELIVER / str(s) / "cells_T20_T21.parquet", columns=["match_id"]).match_id.unique())
        missing = sorted(g for g in games if g not in have and str(g) not in excl)
        out[s] = dict(games=len(games), cells=len(have & games), excluded=sorted(int(g) for g in games if g not in have and str(g) in excl),
                      n_missing=len(missing), missing=missing[:20])
    return out


def drop_tracking(C, Sc, ridx):
    """Tracking defects: empty the tracking rows of whole matches (DROP_GAMES) or of single players only (DROP_PLAYERS, (match, player)) and set has_tracking = 0."""
    tr = C.row.isin([ridx[r] for r in TRACK_ROWS])
    mp = pd.MultiIndex.from_frame(C[["match_id", "player_id"]]).isin(list(DROP_PLAYERS)) if DROP_PLAYERS else np.zeros(len(C), bool)
    drop = tr & (C.match_id.isin(DROP_GAMES) | mp)
    Sc = Sc.copy()
    sp = pd.MultiIndex.from_frame(Sc[["match_id", "player_id"]]).isin(list(DROP_PLAYERS)) if DROP_PLAYERS else np.zeros(len(Sc), bool)
    hit = Sc.match_id.isin(DROP_GAMES) | sp
    Sc.loc[hit, "has_tracking"] = 0
    return C[~drop], Sc, int(drop.sum()), int(hit.sum())


# ── Assembly ─────────────────────────────────────────────────────────────
def build(check_only=False):
    t0 = time.time(); OUT.mkdir(parents=True, exist_ok=True); report = {}
    for s in SEASONS:
        b = BASE / str(s); d = OUT / str(s); d.mkdir(parents=True, exist_ok=True)
        rj = json.load(open(b / "rows.json")); ridx = row_index(rj)
        Cb = pd.read_parquet(b / "cells.parquet"); I = pd.read_parquet(b / "index.parquet"); Sc = pd.read_parquet(b / "scalars.parquet")
        games = set(I.match_id.unique())
        change = [ridx[r] for r in PRESS_ROWS + DEF_ROWS]
        keep = Cb[~Cb.row.isin(change)]
        Cp, pinfo = press_cells(s, ridx, games)
        Cd, empty, dman = defcon_cells(s, games)
        C = pd.concat([keep, Cp, Cd], ignore_index=True).sort_values(KEY, kind="mergesort").reset_index(drop=True)
        C = C.astype(Cb.dtypes.to_dict())
        C, Sc, n_drop_cells, n_drop_players = drop_tracking(C, Sc, ridx)
        keep, *_ = drop_tracking(keep, Sc, ridx)          # the bit comparison also uses the base with the same cells removed
        whole = sorted(int(g) for g in DROP_WHOLE if g in games)
        if whole:                                          # drop whole matches (matches to remove from the history and the targets)
            C = C[~C.match_id.isin(whole)].reset_index(drop=True); keep = keep[~keep.match_id.isin(whole)]
            I = I[~I.match_id.isin(whole)]; Sc = Sc[~Sc.match_id.isin(whole)]; games = games - set(whole)
        dropped = {g: empty.pop(g, "") for g in whole}
        # check: the other 61 rows are bit-identical to the base
        a = keep.sort_values(KEY, kind="mergesort").reset_index(drop=True); bb = C[~C.row.isin(change)].reset_index(drop=True)
        same61 = bool(len(a) == len(bb) and all((a[c].to_numpy() == bb[c].to_numpy()).all() for c in a.columns))
        nan = int(C[["count", "value"]].isna().sum().sum())
        players_missing = int((~C.set_index(["match_id", "player_id"]).index.isin(I.set_index(["match_id", "player_id"]).index)).sum())
        per = (C[C.row.isin(change)].groupby("row")[["count", "value"]].sum() / len(games)).round(4)
        report[s] = dict(games=len(games), cells=len(C), cells_base=len(Cb), same_61_rows=same61, nan=nan, cells_player_not_in_index=players_missing,
                         defcon_empty=empty, press_games=int(Cp.match_id.nunique()), press_info=pinfo, defcon_games=int(Cd.match_id.nunique()),
                         games_dropped=dropped if whole else {},
                         tracking_dropped=dict(games=sorted(int(g) for g in DROP_GAMES if g in games), players=sorted([int(m), int(p)] for m, p in DROP_PLAYERS if m in games),
                                               cells=n_drop_cells, scalars_rows=n_drop_players),
                         per_match={rj["rows"][int(i)]["id"]: dict(count=float(r["count"]), value=float(r["value"])) for i, r in per.iterrows()})
        if check_only: continue
        assert same61 and nan == 0, (s, same61, nan)
        C.to_parquet(d / "cells.parquet", index=False)
        I2 = I.copy(); I2["n_cells"] = I2.set_index(["match_id", "player_id"]).index.map(C.groupby(["match_id", "player_id"]).size()).fillna(0).astype(int)
        I2.to_parquet(d / "index.parquet", index=False); Sc.astype(pd.read_parquet(b / "scalars.parquet").dtypes.to_dict()).to_parquet(d / "scalars.parquet", index=False)
        rj2 = json.loads(json.dumps(rj))
        for r in rj2["rows"]:
            if r["id"] in V3_ROWS: r.update({k: V3_ROWS[r["id"]][k] for k in ("name", "keys", "v1", "vf")}); r["desc"] = V3_ROWS[r["id"]]["desc"]
        rj2["value_sources"] = dict(rj2.get("value_sources", {}), express="exPressV2 몫 합(압박 단계 press_rows)", defcon="DEFCON 막음(+)·허용(−) 몫(DEFCON 단계 cells)")
        rj2["signature"] = hashlib.sha1(json.dumps([[r["id"], r["keys"], r["v1"], r["vf"], r.get("count", True)] for r in rj2["rows"]], ensure_ascii=False).encode()).hexdigest()[:12]
        json.dump(rj2, open(d / "rows.json", "w"), ensure_ascii=False, indent=1)
        bm = json.load(open(b / "manifest.json"))
        pm = json.load(open(PRESS / "press_rows_manifest.json")) if (PRESS / "press_rows_manifest.json").exists() else None
        json.dump(dict(status=NOTE, base=str(BASE), base_manifest=bm, rows_signature=rj2["signature"], built=time.strftime("%F %T"),
                       changed_rows=PRESS_ROWS + DEF_ROWS, press_source=str(PRESS / f"press_rows_{s}.parquet"), press_manifest=pm,
                       defcon_source=str(DELIVER / str(s) / "cells_T20_T21.parquet"), defcon_add=[str(f) for f in DEFCON_ADD],
                       defcon_deliver_manifest=str(DELIVER / "manifest.json"),
                       defcon_empty_games=empty, check=report[s]), open(d / "manifest.json", "w"), ensure_ascii=False, indent=1, default=str)
    json.dump(report, open(OUT / ("check_only.json" if check_only else "build_check.json"), "w"), ensure_ascii=False, indent=1, default=str)
    print(json.dumps({s: {k: v for k, v in r.items() if k not in ("defcon_empty", "per_match")} for s, r in report.items()}, ensure_ascii=False, indent=1))
    print(f"{'점검만' if check_only else '완료'} {time.time() - t0:.0f}s")
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--check-only", action="store_true"); ap.add_argument("--status", action="store_true")
    ap.add_argument("--ready", action="store_true", help="입력이 다 나왔으면 종료 코드 0")
    ap.add_argument("--drop-tracking", default="", help="트래킹 행을 비울 경기·선수. 예: 165344,165543,126485:250124")
    ap.add_argument("--drop-games", default="", help="경기째 뺄 경기. 예: 126358,165462,165344,165543")
    ap.add_argument("--note", default="", help="manifest 에 남길 판 상태")
    ap.add_argument("--base", default="", help="기준 텐서 폴더(기본 tensor_v2_26)")
    ap.add_argument("--press", default="", help="압박 칸 표 폴더(press_rows_<season>.parquet, 기본 values/press)")
    ap.add_argument("--labels", default="", help="라벨 묶음(단위 형식 압박 표의 페이즈용, 기본 labels26)")
    ap.add_argument("--defcon-add", default="", help="deliver 대신 쓸 DEFCON 칸 파일(쉼표로)")
    ap.add_argument("--out", default="", help="출력 폴더(기본 tensor_v3)")
    a = ap.parse_args()
    NOTE = a.note
    if a.base: BASE = Path(a.base)
    if a.press: PRESS = Path(a.press)
    if a.labels: LABELS26 = Path(a.labels)
    if a.out: OUT = Path(a.out)
    DEFCON_ADD.extend(Path(f) for f in filter(None, a.defcon_add.split(",")))
    DROP_WHOLE.update(int(g) for g in filter(None, a.drop_games.split(",")))
    for tok in filter(None, a.drop_tracking.split(",")):
        if ":" in tok: m, p = tok.split(":"); DROP_PLAYERS.add((int(m), int(p)))
        else: DROP_GAMES.add(int(tok))
    if a.ready:
        dc = check_defcon_ready(); pr = all((PRESS / f"press_rows_{s}.parquet").exists() for s in SEASONS)
        ok = pr and all(v["n_missing"] == 0 for v in dc.values())
        print(time.strftime("%T"), "press", pr, "defcon", {s: v["n_missing"] for s, v in dc.items()}, "ready", ok, flush=True)
        sys.exit(0 if ok else 1)
    if a.status:
        print("DEFCON:", check_defcon_ready()); print("압박 칸 표:", {s: (PRESS / f"press_rows_{s}.parquet").exists() for s in SEASONS})
    else:
        build(a.check_only)
