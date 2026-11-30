"""Build the input tensor. This module holds the functions; full runs are started separately.

Step 1 units  : action unit table per match -> OUT/units/<season>/<match_id>.parquet (+ OUT/units/<season>/_qa.jsonl)
                tracking matches only (align_games status ok). SPADL conversion, VAEP join, detection results and tracking coordinates are all done here (the heavy step).
Step 2 tensor : unit tables + phases of the label step + value sources -> OUT/<season>/{cells,scalars,index}.parquet, rows.json, manifest.json
                light. When the outputs of the value step are ready, rerun only step 2 (--stage final).
Full run
  flock <REPO_ROOT>/.heavy.lock nice -n 19 python build.py units --workers 12
  flock <REPO_ROOT>/.heavy.lock nice -n 19 python build.py tensor --stage v1
"""
from __future__ import annotations
import argparse, json, os, sys, time, traceback
from pathlib import Path
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); os.environ.setdefault("MKL_NUM_THREADS", "1")
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE / "vendor"))
import numpy as np, pandas as pd
import config as CFG
import events as EV, tracking as TR, assemble as AS, phase as PH

UCOLS = ["match_id", "season", "src", "key", "player_id", "api_pid", "pid_raw", "team_id", "period", "t", "x", "y", "L", "W", "count", "vaep",
         "val_direct", "action_id", "from_action", "event_id", "det_i", "f_ref", "t_end", "received", "targeted", "lane_margin", "xt_orig",
         "carrier", "shot_out", "raw_types", "rec_id"]


def match_list(season: int) -> pd.DataFrame:
    a = pd.read_parquet(CFG.ALIGN[season]); a = a[(a.status == "ok") & (a.season == season)]
    return a[["game_id", "league", "season"]].astype({"game_id": int, "season": int}).reset_index(drop=True)


def build_units(gid: int, season: int, league: str, V=None):
    """E, G and T unit table of one match and its check totals."""
    g = EV.games().loc[gid]; home = int(g.home_team_id)
    U1, qa1, A, D, ros = EV.event_units(gid, V, return_actions=True)
    _, a2c, _ = EV.id_maps(ros)
    U2, qa2, _ = TR.tracking_units(gid, season, league, A, home, a2c)
    U = pd.concat([U1, U2], ignore_index=True)
    for c in UCOLS:
        if c not in U.columns: U[c] = np.nan
    U = U[UCOLS]
    for c in ("raw_types", "shot_out", "src", "key", "rec_id"): U[c] = U[c].astype(object).where(U[c].notna(), None).astype(str)
    U["event_id"] = U.event_id.astype("Int64")
    for c in ("player_id", "api_pid"): U[c] = U[c].fillna(-1).astype(np.int64)
    return U, {**qa1, **qa2}


def _work_units(task):
    gid, season, league = task; t0 = time.time()
    out = CFG.OUT / "units" / str(season); out.mkdir(parents=True, exist_ok=True)
    try:
        U, qa = build_units(gid, season, league, V=_VAEP.get(season))
        U.to_parquet(out / f"{gid}.parquet", index=False)
        return dict(qa, status="ok", sec=round(time.time() - t0, 1))
    except Exception as e:
        return dict(game_id=gid, status=f"error {type(e).__name__}: {e}", trace=traceback.format_exc()[-600:])


_VAEP = {}


def run_units(workers=12, limit=0, seasons=CFG.SEASONS, only=None):
    """only: set of matches to rebuild (e.g. the aligned 2024 matches switched to the 5-fold detections). In that case _qa.jsonl is written separately as _qa_<date>.jsonl."""
    from multiprocessing import Pool
    V = pd.read_parquet(CFG.VAEP_DIR / "vaep_oof.parquet")
    for s in seasons:
        ml = match_list(s)
        if only is not None: ml = ml[ml.game_id.isin(only)]
        if limit: ml = ml.head(limit)
        if not len(ml): continue
        _VAEP[s] = V[V.game_id.isin(set(ml.game_id))].copy()
        tasks = [(int(r.game_id), s, r.league) for r in ml.itertuples()]
        t0 = time.time()
        with Pool(workers) as p: res = p.map(_work_units, tasks, chunksize=1)
        q = CFG.OUT / "units" / str(s) / ("_qa.jsonl" if only is None else f"_qa_{time.strftime('%m%d_%H%M')}.jsonl")
        with open(q, "w") as f:
            for r in res: f.write(json.dumps(r, ensure_ascii=False, default=float) + "\n")
        st = pd.Series([r["status"].split(" ")[0] for r in res]).value_counts().to_dict()
        print(f"[units {s}] 경기 {len(tasks)} · {st} · {time.time() - t0:.0f}s", flush=True)


def _tensor_one(task):
    """One match -> (cells, scalars, index, checks, value-source status)."""
    s, gid, league, stage, tol = task
    f = CFG.UNITS_DIR / str(s) / f"{gid}.parquet"
    Sg = PH.load_segments(s, gid)
    if not f.exists() or Sg is None:
        return None, None, None, dict(match_id=gid, skipped="units 없음" if not f.exists() else "페이즈 라벨 없음"), {}
    try:
        U = pd.read_parquet(f)
        c, Uu, qa, st, nun = AS.assemble_match(U, Sg, s, gid, stage, tol=tol)
        Lu = AS.lineup_scalars(gid)
        # drop the cells of players not in the line-up (e.g. fouls by bench players)
        c_in = c.player_id.isin(set(Lu.player_id)); qa["cells_dropped_not_in_lineups"] = int((~c_in).sum()); c = c[c_in]
        # players with minutes > 0 or with actions (including stoppage-time substitutes with 0 minutes of regular time)
        Lu = Lu[(Lu.player_id >= 0) & ((Lu.minutes > 0) | Lu.player_id.isin(set(c.player_id)))].copy()
        Lu["has_tracking"] = 1
        date = str(EV.games().loc[gid].game_date)[:10]
        I = Lu[["player_id", "match_id", "team_id"]].assign(date=date, season=s, league=league, api_pid=Lu.get("api_pid", np.nan))
        I["n_cells"] = I.player_id.map(c.groupby("player_id").size()).fillna(0).astype(int)
        I["n_units"] = I.player_id.map(nun).fillna(0).astype(int)
        qa["lineup_src"] = str(Lu.src.iloc[0]) if "src" in Lu and len(Lu) else ""
        return c, Lu[["match_id", "player_id", "minutes", "started", "has_tracking"]], I, qa, st
    except Exception as e:
        return None, None, None, dict(match_id=gid, error=f"{type(e).__name__}: {e}", trace=traceback.format_exc()[-600:]), {}


def run_tensor(stage="v1", seasons=CFG.SEASONS, tol=CFG.PHASE_TOL, workers=12):
    from multiprocessing import Pool
    for s in seasons:
        t0 = time.time()
        d = CFG.TENSOR_OUT / str(s); AS.write_rows_json(d)
        ml = match_list(s)
        with Pool(workers) as p:
            R = p.map(_tensor_one, [(s, int(r.game_id), r.league, stage, tol) for r in ml.itertuples()], chunksize=4)
        cells = [r[0] for r in R if r[0] is not None]; scal = [r[1] for r in R if r[1] is not None]; idx = [r[2] for r in R if r[2] is not None]
        qas = [r[3] for r in R]; status = {}
        for r in R:
            for k, v in r[4].items(): status.setdefault(k, set()).add(v)
        if not cells:
            print(f"[tensor {s}] 만들 경기 없음(units·페이즈 라벨 확인)", flush=True); continue
        C = pd.concat(cells, ignore_index=True)
        C.to_parquet(d / "cells.parquet", index=False)
        pd.concat(scal, ignore_index=True).to_parquet(d / "scalars.parquet", index=False)
        pd.concat(idx, ignore_index=True)[["player_id", "match_id", "date", "team_id", "season", "league", "api_pid", "n_cells", "n_units"]].to_parquet(d / "index.parquet", index=False)
        json.dump(dict(stage=stage, rows_signature=AS.rows_signature(), n_rows=CFG.C, value_status={k: sorted(v) for k, v in status.items()},
                       phase_source=str(CFG.PHASE_DIR / str(s)), phase_prev_opp_rows=list(CFG.PHASE_PREV_OPP_ROWS), phase_duel_rows=list(CFG.PHASE_DUEL_ROWS),
                       phase_tol=tol, phase_prev_max_gap=CFG.PHASE_PREV_MAX_GAP, duel_value_by_situation=CFG.DUEL_VALUE_BY_SITUATION,
                       units_dir=str(CFG.UNITS_DIR),
                       detection=("detect5(cls5f)" if (CFG.USE_DET5 and s in CFG.DET5_SEASONS) else str(CFG.DET[s])),
                       recovery_with_action=CFG.RECOVERY_WITH_ACTION, duel_block_with_action=CFG.DUEL_BLOCK_WITH_ACTION,
                       dispossessed_drop_overlap=CFG.DISPOSSESSED_DROP_OVERLAP, n_matches=len(cells),
                       skipped=[q for q in qas if "skipped" in q or "error" in q], built=time.strftime("%F %T"), sec=round(time.time() - t0)),
                  open(d / "manifest.json", "w"), ensure_ascii=False, indent=1, default=str)
        with open(d / "_qa.jsonl", "w") as f:
            for q in qas: f.write(json.dumps(q, ensure_ascii=False, default=str) + "\n")
        print(f"[tensor {s}] 경기 {len(cells)} · 건너뜀 {sum('skipped' in q for q in qas)} · 오류 {sum('error' in q for q in qas)} · 칸 {len(C):,} · {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("step", choices=["units", "tensor"]); ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--stage", default="v1"); ap.add_argument("--seasons", default="2024,2025,2026")
    ap.add_argument("--only-det5", action="store_true", help="5겹 검출 정렬 경기만 다시(config.USE_DET5 = True 일 때)")
    ap.add_argument("--out", default="", help="tensor 산출 루트(기본 config.TENSOR_OUT). 변형 텐서용")
    ap.add_argument("--prev-max-gap", type=float, default=None, help="직전 상대 토막 규칙의 최대 간격(초, 모든 대상 행). 없으면 config 값")
    ap.add_argument("--recovery-gap", type=float, default=None, help="리커버리(E34)에만 최대 간격(초)")
    ap.add_argument("--duel-value-situation", action="store_true", help="수비 상황 경합 가치를 상대 방향 xT 로")
    a = ap.parse_args(); ss = tuple(int(x) for x in a.seasons.split(","))
    variant = a.prev_max_gap is not None or a.recovery_gap is not None or a.duel_value_situation
    if a.out: CFG.TENSOR_OUT = Path(a.out)
    assert not variant or CFG.TENSOR_OUT.resolve() != CFG.OUT.resolve(), "변형은 기본 폴더 밖에(--out)"
    if a.prev_max_gap is not None: CFG.PHASE_PREV_MAX_GAP = a.prev_max_gap
    if a.recovery_gap is not None: CFG.PHASE_PREV_MAX_GAP = {"E34": a.recovery_gap}
    if a.duel_value_situation: CFG.DUEL_VALUE_BY_SITUATION = True
    if a.only_det5: assert CFG.USE_DET5, "config.USE_DET5 = True 로 바꾼 뒤 실행"
    only = set(pd.read_csv(CFG.DET5_FOLDS).game_id) if a.only_det5 else None
    if a.step == "units": run_units(a.workers, a.limit, ss, only)
    else: run_tensor(a.stage, ss, workers=a.workers)
