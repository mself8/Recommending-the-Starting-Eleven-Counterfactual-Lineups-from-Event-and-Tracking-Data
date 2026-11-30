"""Final calculation of the player phase points, step 0. Produces several definitions at once. Names (definition codes) are in final_meta.json.
Definition: kind (seg = segment level, mat = match level, lastk = last K, cellsum = sum of cell values) · window (strict / tol1 / final) · weight (count / value / rank / cellsum) · gk (incl / excl).
Final segment rule (window=final): [t_start − 0.1 s, t_end) within the same team and half. If segments overlap, the one that started later. A shot (E28–E30) that lies in none of the team's segments is attached by the attempts.py rule (segment end within 3 s, start ≤ shot + 0.5 s, the segment that ended last,
  and no opponent segment starts between that segment's end and the shot).
Counted rows (involvement): E01–E14 (passes, crosses), E19–E26 (set-play kicks, receptions, carries, take-ons), E28–E30 (shots). Not counted: throw-ins and goal kicks E15–E18, errors E27, defending E31–E46, goalkeeper rows G, tracking T.
  The lastk family uses E01–E26 and E28–E30 as in the specification (errors E27 excluded). Row numbers in rows.json start at 0 (E27 is row number 26).
Goalkeepers excluded (excl): the actions of that match's goalkeeper (lineups is_gk) are removed from both numerator and denominator.
Value weight: sum of the positive action values (VAEP; for receptions E23 the xT of the location, xt_<season>.npy). At match level, only the positive values of the tensor cells are summed, cell by cell.
Output: final/{season}/{definition}.parquet, final/{season}_stats.json
Run: nice -n 19 python3 final_defs.py 2024 2025 2026
"""
import json
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

import build as B
import variants as VV

PH = B.PH; FIN = B.PIPE / "player_phase_points" / "final"; FIN.mkdir(exist_ok=True)
DEFS = {
    "S1": dict(kind="seg", window="strict", weight="count", gk="incl", note="명세 초안(구간, [t_start, t_end), 횟수, GK 포함)"),
    "S2": dict(kind="seg", window="tol1", weight="count", gk="incl", note="구간, 여유 1.0초, 횟수, GK 포함"),
    "S3": dict(kind="seg", window="tol1", weight="count", gk="excl", note="구간, 여유 1.0초, 횟수, GK 제외"),
    "S4": dict(kind="seg", window="tol1", weight="value", gk="incl", note="구간, 여유 1.0초, 값, GK 포함"),
    "S5": dict(kind="seg", window="tol1", weight="value", gk="excl", note="구간, 여유 1.0초, 값, GK 제외"),
    "S6": dict(kind="seg", window="final", weight="value", gk="excl", note="최종 기본판(구간, 최종 시각 규칙, 값, GK 제외)"),
    "S7": dict(kind="seg", window="final", weight="count", gk="excl", note="최종 시각 규칙, 횟수, GK 제외(비교용)"),
    "M1": dict(kind="mat", weight="count", gk="incl", note="경기 단위, 횟수, GK 포함"),
    "M2": dict(kind="mat", weight="count", gk="excl", note="경기 단위, 횟수, GK 제외"),
    "M3": dict(kind="mat", weight="value", gk="incl", note="경기 단위, 값, GK 포함"),
    "M4": dict(kind="mat", weight="value", gk="excl", note="경기 단위, 값, GK 제외"),
    "D3": dict(kind="lastk", window="final", K=3, gk="excl", note="후보 D: 마지막 3 행동에 1·2·3 가중(최종 시각 규칙, GK 제외)"),
    "D5": dict(kind="lastk", window="final", K=5, gk="excl", note="후보 D: 마지막 5 행동에 1…5 가중(최종 시각 규칙, GK 제외)"),
    "G1": dict(kind="seg", window="final", weight="value", gk="incl", note="골키퍼 몫 보고용(구간, 최종 시각 규칙, 값, GK 포함 — 선택 후보 아님)"),
    "E": dict(kind="cellsum", weight="cellsum", gk="excl", note="후보 E: 텐서 cells E행(E01–E46) value 합(부호 포함, 페이즈 0–4, 나누지 않음)"),
}
G_A, G_GK, G_OPP, KEYS_N, KEYS_D, SHOT_KEYS = {}, {}, {}, set(), set(), set()


def assign_strict(ts, te, t):
    i = np.searchsorted(ts, t, side="right") - 1; return i, (i >= 0) & (t < te[np.clip(i, 0, len(te) - 1)])


def assign_tol(ts, te, t, tol=1.0):
    i = np.searchsorted(ts, t, side="right") - 1; ok = (i >= 0) & (t < te[np.clip(i, 0, len(te) - 1)])
    d_prev = np.where(i >= 0, t - te[np.clip(i, 0, len(te) - 1)], np.inf); j = np.clip(i + 1, 0, len(ts) - 1); d_next = np.where(i + 1 < len(ts), ts[j] - t, np.inf)
    near_prev = d_prev <= d_next; d = np.where(near_prev, d_prev, d_next); cand = np.where(near_prev, i, i + 1); fix = ~ok & (d <= tol) & (d >= 0) & np.isfinite(d)
    return np.where(fix, np.clip(cand, 0, len(ts) - 1), i), ok | fix


def assign_final(ts, te, t, shot, opp_ts):
    """Final time rule. Returns (segment index, assigned, shared (whether the action falls in two or more segments))."""
    lo = ts - 0.1; n = len(ts); out = np.full(len(t), -1); ok = np.zeros(len(t), bool); shared = np.zeros(len(t), bool)
    nin = np.searchsorted(lo, t, side="right") - np.searchsorted(te, t, side="right"); shared = nin >= 2   # te increases in start order, so the count is direct
    i = np.searchsorted(lo, t, side="right") - 1
    for back in (0, 1, 2):
        j = i - back; m = (j >= 0) & ~ok; jj = np.clip(j, 0, n - 1); hit = m & (t >= lo[jj]) & (t < te[jj]); out[hit] = jj[hit]; ok |= hit
    # shots in no segment: a segment that ended within 3 s (start within shot + 0.5 s), the one that ended last, with no opponent segment start in between
    for k in np.flatnonzero(shot & ~ok):
        c = np.flatnonzero((ts <= t[k] + 0.5) & (te >= t[k] - 3.0))
        if not len(c): continue
        b = c[np.argmax(te[c])]
        if len(opp_ts) and np.any((opp_ts >= te[b] - 0.05) & (opp_ts <= t[k])): continue
        out[k] = b; ok[k] = True
    return out, ok, shared


def unit_values(U, season, XT):
    val = np.nan_to_num(U.vaep.to_numpy(float)); rec = (U.key == "receive").to_numpy()
    if rec.any():
        x = U.x.to_numpy(float)[rec]; y = U.y.to_numpy(float)[rec]; L = U.L.to_numpy(float)[rec]; Wd = U.W.to_numpy(float)[rec]
        i = np.clip((x / L * 12).astype(int), 0, 11); j = np.clip((y / Wd * 8).astype(int), 0, 7); v = np.where(np.isfinite(x) & np.isfinite(y), XT[i, j], np.nan); val[rec] = np.nan_to_num(v)
    return np.maximum(val, 0.0)


def one_match(task):
    m, season = task
    A = G_A[m]; gk = G_GK.get(m, set()); U = pd.read_parquet(B.UNITS / str(season) / f"{m}.parquet", columns=["key", "player_id", "team_id", "period", "t", "x", "y", "L", "W", "vaep"])
    U = U[U.key.isin(KEYS_N | KEYS_D)]; U = U[U.player_id >= 0].assign(team_id=lambda d: d.team_id.astype("int64")).reset_index(drop=True); U["ord"] = np.arange(len(U))
    U["is_gk"] = U.player_id.isin(gk).to_numpy(); U["val"] = unit_values(U, season, G_XT[0]); U["normal"] = U.key.isin(KEYS_N).to_numpy(); U["forD"] = U.key.isin(KEYS_D).to_numpy(); U["shot"] = U.key.isin(SHOT_KEYS).to_numpy()
    att = A[["attempt_id", "team_id", "phase_code", "pts"]].copy(); att["attempt"] = att.index
    res, drops, stat = {}, {}, dict(n_units=len(U), n_shot=0, n_shot_in=0, n_shared=0, n_shared_den=0)
    frames = {}
    for win in ("strict", "tol1", "final"):
        pieces = []
        for (per, t_), a in A.groupby(["period", "team_id"]):
            a = a.sort_values("t_start"); ts, te = a.t_start.to_numpy(), a.t_end.to_numpy(); u = U[(U.period == per) & (U.team_id == t_)]
            if not len(u): continue
            tt = u.t.to_numpy(); ii, ok = (assign_strict(ts, te, tt) if win == "strict" else assign_tol(ts, te, tt) if win == "tol1" else None) or (None, None)
            if win == "final":
                ot = G_OPP[m].get((per, t_), np.zeros(0)); ii, ok, sh = assign_final(ts, te, tt, u.shot.to_numpy(), ot); stat["n_shared"] += int((sh & ok).sum()); stat["n_shared_den"] += int(ok.sum())
                sm = u.shot.to_numpy(); stat["n_shot"] += int(sm.sum()); stat["n_shot_in"] += int((sm & ok).sum())
            idx = a.index.to_numpy()
            pieces.append(u[ok].assign(attempt=idx[np.asarray(ii)[ok]]))
        frames[win] = pd.concat(pieces, ignore_index=True) if pieces else U.iloc[:0].assign(attempt=pd.Series(dtype=int))
    stat["shot_no_shooter"] = None
    # share of shots split without the shooter: number of segments with a shot (final window) that contain no shooting unit (see att.n_shot below)
    for did, d in DEFS.items():
        if d["kind"] == "seg":
            X = frames[d["window"]]; X = X[X.normal]
            if d["gk"] == "excl": X = X[~X.is_gk]
            X = X.assign(wt=np.ones(len(X)) if d["weight"] == "count" else X.val.to_numpy(float))
        elif d["kind"] == "lastk":
            X = frames["final"]; X = X[X.forD & ~X.is_gk]; X = X.assign(wt=1.0)
        else: continue
        if d["kind"] == "seg":
            s = X.groupby(["attempt", "player_id"]).wt.sum().rename("wt").reset_index(); s = s[s.wt > 0]; tot = s.groupby("attempt").wt.sum()
        else:
            X = X.merge(att[["attempt", "pts"]], on="attempt")[lambda q: q.pts > 0].sort_values(["attempt", "t", "ord"]); X["rk_end"] = X.groupby("attempt").cumcount(ascending=False); X["n"] = X.groupby("attempt").ord.transform("size"); X = X[X.rk_end < d["K"]]; X["wt"] = np.minimum(X.n, d["K"]) - X.rk_end; s = X.groupby(["attempt", "player_id"]).wt.sum().rename("wt").reset_index(); tot = s.groupby("attempt").wt.sum()
        c = s.merge(att[["attempt", "team_id", "phase_code", "pts"]], on="attempt"); c["share"] = c.wt / c.attempt.map(tot); c["seg"] = np.where(c.pts > 0, c.pts * c.share, 0.0)
        res[did] = c.groupby(["team_id", "player_id", "phase_code"]).seg.sum().reset_index()
        pos = att[att.pts > 0]; tp = pos.groupby(["team_id", "phase_code"]).pts.sum(); has = set(tot.index); dp = pos[~pos.attempt.isin(has)].groupby(["team_id", "phase_code"]).pts.sum()
        drops[did] = [dict(match_id=m, team_id=int(t_), phase=int(p), pts_team=float(tp.get((t_, p), 0.0)), pts_dropped=float(dp.get((t_, p), 0.0))) for (t_, p) in {(int(a_), int(b_)) for a_, b_ in zip(att.team_id, att.phase_code)}]
    # shot-segment check (final window): does a segment with a shot contain a shooting unit?
    F = frames["final"]; F = F[F.shot & F.normal]; stat["shot_attempts"] = 0; stat["shot_attempts_with_shooter"] = 0
    if hasattr(A, "n_shots"):
        sa = A[A.n_shots > 0]; stat["shot_attempts"] = int(len(sa)); has = set(F.attempt); stat["shot_attempts_with_shooter"] = int(sa.index.isin(has).sum())
    return m, res, drops, stat


def main():
    global KEYS_N, KEYS_D, SHOT_KEYS
    seasons = [int(a) for a in sys.argv[1:]] or [2024, 2025, 2026]
    A, L = B.load_common(); Aall = pd.read_parquet(B.LAB / "attempts_clear.parquet", columns=["attempt_id", "n_shots"]); A = A.merge(Aall, on="attempt_id", how="left")
    for season in seasons:
        KEYS_N, rows_i = B.rows_keys(season); R = json.load(open(B.TENSOR / str(season) / "rows.json"))["rows"]
        KEYS_D = set(k for r in R if r["id"] in [f"E{i:02d}" for i in range(1, 31) if i != 27] for k in r["keys"]); SHOT_KEYS = set(k for r in R if r["id"] in ("E28", "E29", "E30") for k in r["keys"])
        As = A[A.season == season]; Ls = L[L.match_id.isin(As.match_id.unique())]
        G_A.clear(); G_OPP.clear(); G_GK.clear(); XT = np.load(B.PIPE / "values" / "xt" / f"xt_{season}.npy").reshape(12, 8); globals()["G_XT"] = [XT]
        for m, d in As.groupby("match_id"):
            d = d.reset_index(drop=True); G_A[int(m)] = d; G_OPP[int(m)] = {(int(p), int(t)): np.sort(d[(d.period == p) & (d.team_id != t)].t_start.to_numpy()) for p in d.period.unique() for t in d.team_id.unique()}
        G_GK.update({int(m): set(d[d.is_gk].player_id.astype(int)) for m, d in Ls[Ls.is_gk].groupby("match_id")})
        ms = [(int(m), season) for m in sorted(G_A) if (B.UNITS / str(season) / f"{m}.parquet").exists()]
        with Pool(16) as pool: res = pool.map(one_match, ms, chunksize=8)
        base = Ls[Ls.minutes > 0][["match_id", "team_id", "player_id", "minutes", "position", "is_gk"]].copy(); base["season"] = season; base["match_excluded"] = base.match_id.isin(B.EXCL)
        od = FIN / str(season); od.mkdir(exist_ok=True); st = dict(units=sum(r[3]["n_units"] for r in res), shared=sum(r[3]["n_shared"] for r in res), shared_den=sum(r[3]["n_shared_den"] for r in res), shot=sum(r[3]["n_shot"] for r in res), shot_in=sum(r[3]["n_shot_in"] for r in res),
                                               shot_attempts=sum(r[3]["shot_attempts"] for r in res), shot_attempts_with_shooter=sum(r[3]["shot_attempts_with_shooter"] for r in res), n_matches=len(res))
        resid = {}
        for did, d in DEFS.items():
            if d["kind"] not in ("seg", "lastk"): continue
            S = pd.concat([r[1][did].assign(match_id=r[0]) for r in res], ignore_index=True); W = S.pivot_table(index=["match_id", "team_id", "player_id"], columns="phase_code", values="seg", aggfunc="sum").reindex(columns=range(5)).fillna(0.0); W.columns = [f"v_{p}" for p in PH]
            out = base.merge(W.reset_index(), on=["match_id", "team_id", "player_id"], how="left"); cols = [f"v_{p}" for p in PH]; out[cols] = out[cols].fillna(0.0)
            if d["gk"] == "excl": out.loc[out.is_gk.astype(bool), cols] = 0.0
            out["has_mat"] = True; out.to_parquet(od / f"{did}.parquet", index=False)
            D = pd.DataFrame([x for r in res for x in r[2][did]]); D.to_parquet(od / f"{did}_drops.parquet", index=False)
            sp = S.groupby(["match_id", "team_id", "phase_code"]).seg.sum().rename("s").reset_index(); D2 = D.merge(sp, left_on=["match_id", "team_id", "phase"], right_on=["match_id", "team_id", "phase_code"], how="left").fillna({"s": 0.0}); resid[did] = float((D2.s + D2.pts_dropped - D2.pts_team).abs().max())
        st["max_resid"] = resid
        # match level (cells) and candidate E
        C = pd.read_parquet(B.TENSOR / str(season) / "cells.parquet", columns=["match_id", "player_id", "row", "phase", "count", "value"]); C = C[(C.phase < 5)]
        rid = {r["i"] for r in R if r["id"].startswith("E")}; Ecol = C[C["row"].isin(rid)].copy(); Cn = C[C["row"].isin(rows_i)].copy()
        lin = Ls.drop_duplicates(["match_id", "player_id"])[["match_id", "player_id", "team_id", "is_gk"]]
        tp = As.groupby(["match_id", "team_id", "phase_code"]).pts.sum().rename("pts_team").reset_index().rename(columns={"phase_code": "phase"})
        for did, d in DEFS.items():
            if d["kind"] == "mat":
                M = Cn.merge(lin, on=["match_id", "player_id"], how="left").dropna(subset=["team_id"]); M["team_id"] = M.team_id.astype(int)
                if d["gk"] == "excl": M = M[~M.is_gk.astype(bool)]
                M["w"] = M["count"] if d["weight"] == "count" else np.maximum(M.value.to_numpy(float), 0.0)
                Mg = M.groupby(["match_id", "team_id", "player_id", "phase"]).w.sum().reset_index(); den = Mg.groupby(["match_id", "team_id", "phase"]).w.sum().rename("den").reset_index(); Mg = Mg.merge(den, on=["match_id", "team_id", "phase"]).merge(tp, on=["match_id", "team_id", "phase"], how="left"); Mg["pts_team"] = Mg.pts_team.fillna(0.0)
                Mg["mat"] = np.where(Mg.den > 0, Mg.pts_team * Mg.w / Mg.den, 0.0); W = Mg.pivot_table(index=["match_id", "team_id", "player_id"], columns="phase", values="mat", aggfunc="sum").reindex(columns=range(5)).fillna(0.0)
            elif d["kind"] == "cellsum":
                E = Ecol.merge(lin, on=["match_id", "player_id"], how="left").dropna(subset=["team_id"]); E["team_id"] = E.team_id.astype(int); W = E.groupby(["match_id", "team_id", "player_id", "phase"]).value.sum().reset_index().pivot_table(index=["match_id", "team_id", "player_id"], columns="phase", values="value", aggfunc="sum").reindex(columns=range(5)).fillna(0.0)
            else: continue
            W.columns = [f"v_{p}" for p in PH]; out = base.merge(W.reset_index(), on=["match_id", "team_id", "player_id"], how="left"); hm = set(C.match_id.unique()); out["has_mat"] = out.match_id.isin(hm); cols = [f"v_{p}" for p in PH]
            for c in cols: out.loc[out.has_mat & out[c].isna(), c] = 0.0
            if d["gk"] == "excl" or d["kind"] == "cellsum": out.loc[out.is_gk.astype(bool), cols] = 0.0
            out.to_parquet(od / f"{did}.parquet", index=False)
        json.dump(st, open(od / "stats.json", "w"), indent=1); print(season, "경기", len(res), "· 배정:", {k: st[k] for k in ("shared", "shared_den", "shot", "shot_in", "shot_attempts", "shot_attempts_with_shooter")}, "· 합 잔차 최대", {k: f"{v:.0e}" for k, v in resid.items()}, flush=True)
    json.dump({k: {kk: vv for kk, vv in v.items()} for k, v in DEFS.items()}, open(FIN / "final_meta.json", "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
