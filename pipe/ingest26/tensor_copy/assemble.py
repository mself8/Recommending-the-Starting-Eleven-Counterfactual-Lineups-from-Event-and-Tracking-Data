"""Action unit tables -> sparse player-match tensor (C × 12 × 10 × 2) + 3 scalars + index.

Steps
  1. Row: detail key -> config.KEY2ROW. Keys not in the table are dropped and counted in the check table (penalty kicks etc.).
  2. Phase: phase.assign. Unknown (-1) is left out of the tensor (counted in the check table).
  3. Zone: unit coordinates are in the attacking direction of the owner team. In defending phases (5–9) they are flipped to the opponent's attacking direction (x -> L − x, y -> W − y).
  4. Value: the source given in config per row (stage='v1' first, 'final' final). If a final source is not available yet, the first one is used and recorded in the manifest.
  5. Cell sums: count sum and value sum per (player, row, zone, phase). Rows with count=False (G01) get count 0.

Outputs (season folder OUT/<season>/)
  cells.parquet   match_id, player_id, row(0..C-1), zone(0..11), phase(0..9), count, value      <- non-zero cells only
  scalars.parquet match_id, player_id, minutes, started, has_tracking
  index.parquet   player_id, match_id, date, team_id, season, league, api_pid, n_cells, n_units
                  player_id = canonical ID of the earlier pipeline (ID space of vaep_all/players.csv), api_pid = v2 ID (new_raw, tracking)
  rows.json       row table (id, name, detail keys, value sources) and axis definitions, so that a reader can confirm it uses the same table
  manifest.json   status per value source (ready, pending), phase source, check totals
load_dense(...) returns one player-match as a (C, 12, 10, 2) array.
"""
from __future__ import annotations
import hashlib, json
from pathlib import Path
import numpy as np, pandas as pd
import config as CFG
from zones import zone12
import phase as PH

ROW_TAB = pd.DataFrame(CFG.ROWS)


def rows_signature() -> str:
    s = json.dumps([[r["id"], r["keys"], r["v1"], r["vf"], r["count"]] for r in CFG.ROWS], ensure_ascii=False)
    return hashlib.sha1(s.encode()).hexdigest()[:12]


# ── Value sources ───────────────────────────────────────────────────────────
_XT = {}


def xt_grid(season: int):
    """xt_<season>.npy of the value step ([x 12, y 8], fit by the season rule). If missing, the 2021–23 grid of the earlier pipeline (default chosen for rigour). Returns (grid, source string)."""
    if season not in _XT:
        p = CFG.VALUES / "xt" / f"xt_{season}.npy"
        if p.exists(): _XT[season] = (np.load(p).reshape(12, 8), f"values/xt/xt_{season}.npy")
        else: _XT[season] = (np.load(CFG.XT_ORIG).reshape(12, 8), "ORIG xt_grid_12x8(2021–23)")
    return _XT[season]


def xt_at(grid, x, y, L, W):
    """Same lookup as load_v5.xt_at of the earlier pipeline and xtlib.xt_at of the value step: i = ⌊x/L·12⌋, j = ⌊y/W·8⌋ (coordinates in the owner team's attacking direction)."""
    nx, ny = grid.shape
    x = np.asarray(x, float); y = np.asarray(y, float)
    i = np.clip((x / np.asarray(L, float) * nx).astype(int), 0, nx - 1)
    j = np.clip((y / np.asarray(W, float) * ny).astype(int), 0, ny - 1)
    return np.where(np.isfinite(x) & np.isfinite(y), grid[i, j], np.nan)


_OPT, _GK = {}, {}


def options_table(season: int):
    """values/options/po_<season>.parquet of the value step: xT × pc (value) per passing option. Key = (game_id, api_pid, f = frame of the pass moment)."""
    if season not in _OPT:
        p = CFG.VALUES / "options" / f"po_{season}.parquet"
        _OPT[season] = pd.read_parquet(p, columns=["game_id", "api_pid", "f", "value", "row_id"]) if p.exists() else None
    return _OPT[season]


def gk_table(season: int):
    """values/gk/gk_<season>.parquet of the value step: G01 = xGOT − goals conceded (shot_event_id), G02–G05 = ±xT (event_id)."""
    if season not in _GK:
        p = CFG.VALUES / "gk" / f"gk_{season}.parquet"
        _GK[season] = pd.read_parquet(p) if p.exists() else None
    return _GK[season]


_PC = {}


def pc_consts(season: int):
    """Constants of the pass success probability of passing options from options/pc_fit.json of the value step (season rule: 2024 and 2025 = fit on 2024, 2026 = fit on 2024–25)."""
    if season not in _PC:
        p = CFG.VALUES / "options" / "pc_fit.json"
        if not p.exists(): _PC[season] = (None, None)
        else:
            J = json.load(open(p)); key = J["season_rule"][str(season)].replace("–", "+")
            f = J["fits"][key]; _PC[season] = (float(f["a"]), float(f["b"]))
    return _PC[season]


def unit_values(U: pd.DataFrame, season: int, gid: int, stage: str = "v1", xt_override=None):
    """Value and source status per unit. stage = 'v1' (first) or 'final' (final; a source that is not available yet uses the first value and records this in the status)."""
    row = U.row.to_numpy(int)
    s1 = ROW_TAB["v1"].to_numpy(object)[row]; sf = ROW_TAB["vf"].to_numpy(object)[row]
    src = s1 if stage == "v1" else sf
    val = np.full(len(U), np.nan); status = {}
    grid, gsrc = (xt_override, "시험 격자") if xt_override is not None else xt_grid(season)

    def first(s, m):   # compute the first source
        if s in ("vaep", "vaep_save"): return U.vaep.to_numpy(float)[m], "ready"
        if s == "zero": return np.zeros(m.sum()), "ready"
        if s == "offball_vaep": return U.val_direct.to_numpy(float)[m], "ready"
        if s in ("xt_loc", "neg_xt_loc", "xt_end"):
            v = xt_at(grid, U.x.to_numpy(float)[m], U.y.to_numpy(float)[m], U.L.to_numpy(float)[m], U.W.to_numpy(float)[m])
            return (-v if s == "neg_xt_loc" else v), f"ready ({gsrc})"
        if s == "opp_xt_loc":   # the opponent's xT at that location, seen from the defending side: read with the coordinates flipped to the opponent's attacking direction
            L_, W_ = U.L.to_numpy(float)[m], U.W.to_numpy(float)[m]
            v = xt_at(grid, L_ - U.x.to_numpy(float)[m], W_ - U.y.to_numpy(float)[m], L_, W_)
            return v, f"ready ({gsrc}, 상대 방향)"
        if s == "xt_pc":
            # join the values of values/options of the value step (xT_season(location at the pass moment) × σ(a·lane_margin + b)) on (match, v2 ID, frame of the pass moment).
            # options missing from that table (e.g. the aligned 2024 matches switched to the 5-fold detections) are computed here with the same formula and the pc_fit.json constants of the value step.
            O = options_table(season)
            xt = xt_at(grid, U.x.to_numpy(float)[m], U.y.to_numpy(float)[m], U.L.to_numpy(float)[m], U.W.to_numpy(float)[m])
            a, b = pc_consts(season)
            own = xt / (1 + np.exp(-(a * U.lane_margin.to_numpy(float)[m] + b))) if a is not None else np.full(m.sum(), np.nan)
            if O is None: return own, f"values/options 없음 → 같은 식으로 계산 ({gsrc}, pc {'있음' if a is not None else '없음'})"
            k = U.loc[m, ["match_id", "api_pid", "f_ref"]].astype("int64").rename(columns={"match_id": "game_id", "f_ref": "f"})
            v = k.merge(O.drop_duplicates(["game_id", "api_pid", "f"]), on=["game_id", "api_pid", "f"], how="left")["value"].to_numpy(float)
            miss = ~np.isfinite(v); v = np.where(miss, own, v)
            return v, f"ready (values/options 연결 {1 - miss.mean():.3f}, 나머지 같은 식으로 계산)"
        return None, None

    for s in np.unique(src):
        m = src == s
        v, st = first(s, m)
        if v is None and s in ("xgot", "pm_xt_loc"):
            T = gk_table(season)
            if T is not None:
                T = T[T.game_id == gid]
                ev = U.loc[m, "event_id"].astype("Int64")
                rid = pd.Series(np.asarray(CFG.ROW_IDS, object)[row[m]], index=ev.index)
                if s == "xgot":
                    mp = T[T.row_id == "G01"].dropna(subset=["shot_event_id"]).drop_duplicates("shot_event_id").set_index("shot_event_id")["value"]
                else:
                    mp = T[T.row_id != "G01"].drop_duplicates(["row_id", "event_id"]).set_index(["row_id", "event_id"])["value"]
                    ev = pd.MultiIndex.from_arrays([rid.to_numpy(), ev.to_numpy()])
                v = (pd.Series(mp).reindex(ev).to_numpy(float) if s == "pm_xt_loc" else ev.map(mp).to_numpy(float))
                st = f"ready (values/gk, 연결 {np.isfinite(v).mean():.3f})"
        if v is None:   # final source not available yet -> first source per row
            v = np.zeros(m.sum()); sts = []
            for s0 in np.unique(s1[m]):
                mm = m & (s1 == s0); v0, st0 = first(s0, mm); v[(s1[m] == s0)] = v0; sts.append(f"{s0} {st0}")
            st = f"pending: {s} 없음 → 1차 " + " · ".join(sts)
        val[m] = v; status[s] = st
    if CFG.DUEL_VALUE_BY_SITUATION and "duel_def" in U.columns:
        # duels in defensive situations: xT in the opponent's direction (won: + the threat stopped, lost: − the threat conceded). Duels in attacking situations keep the value above (our direction)
        dm = U.duel_def.to_numpy(bool) & np.isin(np.asarray(CFG.ROW_IDS, object)[row], list(CFG.PHASE_DUEL_ROWS))
        if dm.any():
            L_, W_ = U.L.to_numpy(float)[dm], U.W.to_numpy(float)[dm]
            v = xt_at(grid, L_ - U.x.to_numpy(float)[dm], W_ - U.y.to_numpy(float)[dm], L_, W_)
            win = np.isin(np.asarray(CFG.ROW_IDS, object)[row[dm]], ["E39", "E41", "E43"])
            val[dm] = np.where(win, v, -v); status["duel_situation"] = f"수비 상황 경합 {int(dm.sum())}개 = ±상대 방향 xT"
    return np.nan_to_num(val), status


# ── Assemble one match ─────────────────────────────────────────────────────
def assemble_match(U: pd.DataFrame, S: pd.DataFrame, season: int, gid: int, stage="v1", xt_override=None, tol=CFG.PHASE_TOL):
    U = U.copy()
    U["row"] = U.key.map(CFG.KEY2ROW)
    qa = dict(match_id=gid, units=len(U))
    unk = U.row.isna()
    qa["unmapped_keys"] = U.loc[unk, "key"].value_counts().to_dict()
    U = U[~unk].copy(); U["row"] = U.row.astype(int)
    noplayer = U.player_id.isna() | (U.player_id < 0)
    qa["no_player"] = int(noplayer.sum()); U = U[~noplayer].copy()
    lb = np.array([CFG.PHASE_LOOKBACK.get(r, 0.0) for r in CFG.ROW_IDS])[U.row.to_numpy(int)]
    ph, steam, gap = PH.assign(U.assign(t=U.t - lb), S, tol)
    # defensive actions that win the ball: paired defending phase of the previous opponent possession segment. Without an earlier opponent segment, keep the value of the normal rule above
    rid = np.asarray(CFG.ROW_IDS, object)[U.row.to_numpy(int)]
    prev_rows = np.isin(rid, list(CFG.PHASE_PREV_OPP_ROWS))
    # duels: same rule in a defensive situation, i.e. when the team in possession just before (DELTA s earlier) is the opponent
    duel = np.isin(rid, list(CFG.PHASE_DUEL_ROWS))
    U["duel_def"] = False
    if duel.any():
        tb = PH.team_before(U[duel], S, CFG.PHASE_DUEL_DELTA)
        dfn = (tb >= 0) & (tb != U.team_id.to_numpy(float)[duel])
        prev_rows = prev_rows.copy(); prev_rows[np.flatnonzero(duel)[dfn]] = True
        U.loc[U.index[np.flatnonzero(duel)[dfn]], "duel_def"] = True
        qa["duel_units"] = int(duel.sum()); qa["duel_defensive"] = int(dfn.sum())
    U["prev_gap"] = np.nan
    if prev_rows.any():
        p2, t2, g2 = PH.assign_prev_opp(U[prev_rows], S)
        found = p2 >= 0
        if CFG.PHASE_PREV_MAX_GAP is not None:      # variant: if the gap is long, keep the normal rule (label at that moment)
            mg = CFG.PHASE_PREV_MAX_GAP
            cap = (np.array([mg.get(r, np.inf) for r in rid[prev_rows]], float) if isinstance(mg, dict) else np.full(int(prev_rows.sum()), float(mg)))
            far = found & (np.nan_to_num(g2, nan=np.inf) > cap)
            qa["prev_opp_skipped_far"] = int(far.sum()); found = found & ~far
        ph = ph.copy(); steam = steam.copy(); gap = gap.copy()
        ii = np.flatnonzero(prev_rows)
        ph[ii[found]] = p2[found]; steam[ii[found]] = t2[found]; gap[ii[found]] = 0.0
        U.loc[U.index[ii], "prev_gap"] = np.where(found, g2, np.nan)
        qa["prev_opp_units"] = int(prev_rows.sum()); qa["prev_opp_found"] = int(found.sum())
        qa["prev_opp_gap_gt"] = int((np.nan_to_num(g2, nan=-1) > CFG.PHASE_PREV_GAP_REPORT).sum())
    U["phase"] = ph; U["seg_team"] = steam; U["seg_gap"] = gap
    qa["phase_unknown"] = int((ph < 0).sum()); qa["phase_unknown_by_row"] = U.loc[ph < 0, "row"].map(dict(enumerate(CFG.ROW_IDS))).value_counts().to_dict()
    qa["phase_snapped"] = int(((gap > 0) & (ph >= 0)).sum())
    U = U[U.phase >= 0].copy()
    dfn = U.phase.to_numpy() >= 5
    x = np.where(dfn, U.L - U.x, U.x); y = np.where(dfn, U.W - U.y, U.y)
    U["zone"] = zone12(x, y, U.L.to_numpy(float), U.W.to_numpy(float))
    qa["zone_missing"] = int((U.zone < 0).sum()); U = U[U.zone >= 0].copy()
    U["value"], st = unit_values(U, season, gid, stage, xt_override)
    cnt_on = ROW_TAB["count"].to_numpy(bool)[U.row.to_numpy(int)]
    U["cnt"] = np.where(cnt_on, U["count"].to_numpy(float), 0.0)
    cells = (U.groupby(["player_id", "row", "zone", "phase"], sort=True)
             .agg(count=("cnt", "sum"), value=("value", "sum")).reset_index())
    cells.insert(0, "match_id", gid)
    cells = cells.astype(dict(player_id=np.int64, row=np.int16, zone=np.int8, phase=np.int8, count=np.float32, value=np.float32))
    nun = U.groupby("player_id").size()
    return cells, U, qa, st, nun


# ── Scalars ───────────────────────────────────────────────────────────
def lineup_scalars(gid: int, ros: pd.DataFrame | None = None):
    """Minutes played and starter flag. Taken from lineups.parquet of the label step if it exists and its player IDs link to canonical IDs (or v2 IDs); otherwise from vaep_all/players.csv (minutes in regular time, as in the earlier pipeline)."""
    import events as EV
    ros = EV.roster(gid) if ros is None else ros
    p = CFG.LABELS / "lineups.parquet"
    if p.exists():
        Lu = pd.read_parquet(p, filters=[("match_id", "==", gid)])
        if len(Lu):
            if Lu.player_id.isin(set(ros.player_id)).mean() > 0.95:
                cols = ["match_id", "team_id", "player_id", "minutes", "started"] + (["api_pid"] if "api_pid" in Lu.columns else [])
                return Lu[cols].assign(src="labels/lineups")
            a2c = dict(zip(ros.api_pid.dropna().astype(int), ros.dropna(subset=["api_pid"]).player_id))
            if Lu.player_id.isin(set(a2c)).mean() > 0.95:
                return Lu.assign(player_id=Lu.player_id.map(a2c).fillna(-1).astype(int))[["match_id", "team_id", "player_id", "minutes", "started"]].assign(src="labels/lineups(v2→정규)")
    return ros[["match_id", "team_id", "player_id", "minutes", "started", "api_pid"]].assign(src="vaep_all/players.csv")


def load_dense(season_dir, match_id, player_id, C=None):
    season_dir = Path(season_dir)
    rows = json.load(open(season_dir / "rows.json"))
    C = C or len(rows["rows"])
    X = np.zeros((C, CFG.NZ, CFG.NP, 2), np.float32)
    c = pd.read_parquet(season_dir / "cells.parquet", filters=[("match_id", "==", match_id), ("player_id", "==", player_id)])
    X[c.row.to_numpy(int), c.zone.to_numpy(int), c.phase.to_numpy(int), 0] = c["count"].to_numpy()
    X[c.row.to_numpy(int), c.zone.to_numpy(int), c.phase.to_numpy(int), 1] = c["value"].to_numpy()
    return X


def write_rows_json(d: Path):
    d.mkdir(parents=True, exist_ok=True)
    json.dump(dict(signature=rows_signature(), shape=[CFG.C, CFG.NZ, CFG.NP, 2], value_axis=["count", "value"],
                   phases=CFG.PHASES, zones="12구역(zones.py): 길이 4등분 × 3·1·3·5칸, 5레인 경계 폭 중심 ±9.16·±20.16 m",
                   rows=[dict(i=i, **{k: r[k] for k in ("id", "name", "keys", "v1", "vf", "count")}) for i, r in enumerate(CFG.ROWS)],
                   value_sources=CFG.VALUE_SOURCES), open(d / "rows.json", "w"), ensure_ascii=False, indent=1)
