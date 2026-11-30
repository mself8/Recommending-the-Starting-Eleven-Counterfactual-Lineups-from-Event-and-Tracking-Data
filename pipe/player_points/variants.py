"""Comparison of player phase point variants (2025 season). Definitions, data and segment rule are the same as in build.py (tolerance 1.0 s by default).
Variant = involvement (count = number of actions, value = sum of the positive action values: value = VAEP, for receptions (E23) the xT of the location; negative values count as 0) × goalkeeper (incl = included, excl = removed from numerator and denominator).
  Segment level (seg): share from the weighted sum of the actions in the segment. Points of segments with a zero weighted sum are dropped (dropped points are stored in drops).
  Match level (mat): share from the weighted sum per (match, player, phase 0–4) of the tensor cells (the value variant sums only the positive cell values).
Output: player_phase_points/variants/{weight}_{gk}/2025.parquet, _drops.parquet (columns seg_*, mat_*)
Run: nice -n 19 python3 variants.py
"""
import json
from multiprocessing import Pool

import numpy as np
import pandas as pd

import build as B

SEASON, TOL = 2025, 1.0
PH = B.PH; XT = np.load(B.PIPE / "values" / "xt" / f"xt_{SEASON}.npy").reshape(12, 8)
W, GK = ["count", "value"], ["incl", "excl"]
COMB = [(w, g) for w in W for g in GK]


def xt_at(x, y, L, Wd):
    x = np.asarray(x, float); y = np.asarray(y, float)
    i = np.clip((x / L * 12).astype(int), 0, 11); j = np.clip((y / Wd * 8).astype(int), 0, 7); return np.where(np.isfinite(x) & np.isfinite(y), XT[i, j], np.nan)


def assign(a, u):
    """Assignment rule of build.one_match (with tolerance TOL) -> segment index (-1 = none)."""
    a = a.sort_values("t_start"); ts, te = a.t_start.to_numpy(), a.t_end.to_numpy(); t = u.t.to_numpy(); i = np.searchsorted(ts, t, side="right") - 1
    ok = (i >= 0) & (t < te[np.clip(i, 0, len(te) - 1)])
    d_prev = np.where(i >= 0, t - te[np.clip(i, 0, len(te) - 1)], np.inf); j = np.clip(i + 1, 0, len(ts) - 1); d_next = np.where(i + 1 < len(ts), ts[j] - t, np.inf)
    near_prev = d_prev <= d_next; d = np.where(near_prev, d_prev, d_next); cand = np.where(near_prev, i, i + 1); fix = ~ok & (d <= TOL) & (d >= 0) & np.isfinite(d)
    i = np.where(fix, np.clip(cand, 0, len(ts) - 1), i); ok = ok | fix
    return a.index.to_numpy(), i, ok


G_A = {}; G_GK = {}; KEYS = set(); SHOT_KEYS = set()


def one_match(m):
    A = G_A[m]; gk = G_GK.get(m, set())
    U = pd.read_parquet(B.UNITS / str(SEASON) / f"{m}.parquet", columns=["key", "player_id", "team_id", "period", "t", "x", "y", "L", "W", "vaep"])
    U = U[U.key.isin(KEYS)]; U = U[U.player_id >= 0].assign(team_id=lambda d: d.team_id.astype("int64"))
    val = np.nan_to_num(U.vaep.to_numpy(float)); rec = (U.key == "receive").to_numpy()
    if rec.any(): val[rec] = np.nan_to_num(xt_at(U.x.to_numpy(float)[rec], U.y.to_numpy(float)[rec], U.L.to_numpy(float)[rec], U.W.to_numpy(float)[rec]))
    U = U.assign(val=np.maximum(val, 0.0), is_gk=U.player_id.isin(gk).to_numpy())
    asg = []                                                                        # (attempt idx, unit rows)
    for (per, t_), a in A.groupby(["period", "team_id"]):
        u = U[(U.period == per) & (U.team_id == t_)]
        if not len(u): continue
        idx, i, ok = assign(a, u); sub = u[ok]; asg.append(sub.assign(attempt=idx[i[ok]]))
    X = pd.concat(asg, ignore_index=True) if asg else U.iloc[:0].assign(attempt=[])
    att = A[["attempt_id", "team_id", "phase_code", "pts"]].copy(); att["idx"] = att.index; out, drops = {}, []
    for w in W:
        for g in GK:
            x = X if g == "incl" else X[~X.is_gk]; wt = np.ones(len(x)) if w == "count" else x.val.to_numpy(float)
            y = x.assign(wt=wt); s = y.groupby(["attempt", "player_id"]).wt.sum().rename("wt").reset_index(); s = s[s.wt > 0]
            tot = s.groupby("attempt").wt.sum(); C = s.merge(att.rename(columns={"idx": "attempt"})[["attempt", "team_id", "phase_code", "pts"]], on="attempt"); C["share"] = C.wt / C.attempt.map(tot); C["seg"] = np.where(C.pts > 0, C.pts * C.share, 0.0)
            S = C.groupby(["team_id", "player_id", "phase_code"]).seg.sum().reset_index()
            att2 = att.assign(n=att.idx.map(tot).fillna(0.0)); pos = att2[att2.pts > 0]; tp = pos.groupby(["team_id", "phase_code"]).pts.sum(); dp = pos[pos.n <= 0].groupby(["team_id", "phase_code"]).pts.sum()
            out[(w, g)] = S
            drops += [dict(variant=f"{w}_{g}", match_id=m, team_id=int(t_), phase=int(p), pts_team=float(tp.get((t_, p), 0.0)), pts_dropped=float(dp.get((t_, p), 0.0))) for (t_, p) in {(int(a_), int(b_)) for a_, b_ in zip(att.team_id, att.phase_code)}]
    return m, out, drops


def main():
    global G_A, G_GK, KEYS
    A, L = B.load_common(); KEYS, rows_i = B.rows_keys(SEASON); A = A[A.season == SEASON]; Ls = L[L.match_id.isin(A.match_id.unique())]
    for m, d in A.groupby("match_id"): G_A[int(m)] = d.reset_index(drop=True)
    G_GK = {int(m): set(d[d.is_gk].player_id.astype(int)) for m, d in Ls[Ls.is_gk].groupby("match_id")}
    ms = sorted(m for m in G_A if (B.UNITS / str(SEASON) / f"{m}.parquet").exists())
    with Pool(16) as pool: res = pool.map(one_match, ms, chunksize=8)
    base = Ls[Ls.minutes > 0][["match_id", "team_id", "player_id", "minutes", "position", "is_gk"]].copy(); base["season"] = SEASON; base["match_excluded"] = base.match_id.isin(B.EXCL)
    # match level
    C = pd.read_parquet(B.TENSOR / str(SEASON) / "cells.parquet", columns=["match_id", "player_id", "row", "phase", "count", "value"]); C = C[C["row"].isin(rows_i) & (C.phase < 5)]
    lin = Ls.drop_duplicates(["match_id", "player_id"])[["match_id", "player_id", "team_id", "is_gk"]]; C = C.merge(lin, on=["match_id", "player_id"], how="left").dropna(subset=["team_id"]); C["team_id"] = C.team_id.astype(int)
    C["wcount"] = C["count"]; C["wvalue"] = np.maximum(C.value.to_numpy(float), 0.0)
    tp = A.groupby(["match_id", "team_id", "phase_code"]).pts.sum().rename("pts_team").reset_index().rename(columns={"phase_code": "phase"})
    DR = []
    for w, g in COMB:
        name = f"{w}_{g}"; od = B.PIPE / "player_phase_points" / "variants" / name; od.mkdir(parents=True, exist_ok=True)
        S = pd.concat([r[1][(w, g)].assign(match_id=r[0]) for r in res], ignore_index=True)
        W_ = S.pivot_table(index=["match_id", "team_id", "player_id"], columns="phase_code", values="seg", aggfunc="sum").reindex(columns=range(5)).fillna(0.0); W_.columns = [f"seg_{p}" for p in PH]
        M = C.copy(); wc = "wcount" if w == "count" else "wvalue"
        if g == "excl": M = M[~M.is_gk.astype(bool)]
        M = M.groupby(["match_id", "team_id", "player_id", "phase"])[wc].sum().reset_index().rename(columns={wc: "w"}); den = M.groupby(["match_id", "team_id", "phase"]).w.sum().rename("den").reset_index(); M = M.merge(den, on=["match_id", "team_id", "phase"]).merge(tp, on=["match_id", "team_id", "phase"], how="left")
        M["pts_team"] = M.pts_team.fillna(0.0); M["mat"] = np.where(M.den > 0, M.pts_team * M.w / M.den, 0.0)
        mat = M.pivot_table(index=["match_id", "team_id", "player_id"], columns="phase", values="mat", aggfunc="sum").reindex(columns=range(5)); mat.columns = [f"mat_{p}" for p in PH]
        out = base.merge(W_.reset_index(), on=["match_id", "team_id", "player_id"], how="left").merge(mat.reset_index(), on=["match_id", "team_id", "player_id"], how="left")
        for c in [f"seg_{p}" for p in PH]: out[c] = out[c].fillna(0.0)
        hm = set(C.match_id.unique()); out["has_mat"] = out.match_id.isin(hm)
        if g == "excl": out.loc[out.is_gk.astype(bool), [f"mat_{p}" for p in PH] + [f"seg_{p}" for p in PH]] = 0.0
        for c in [f"mat_{p}" for p in PH]: out.loc[out.has_mat & out[c].isna(), c] = 0.0
        out.to_parquet(od / "2025.parquet", index=False)
        D = pd.DataFrame([d for r in res for d in r[2] if d["variant"] == name]); D.to_parquet(od / "2025_drops.parquet", index=False); DR.append((name, D))
        print(name, "행", len(out), "버린 구간 점수 비율", {p: f"{100 * D[D.phase == i].pts_dropped.sum() / D[D.phase == i].pts_team.sum():.1f}%" for i, p in enumerate(PH)}, "전체", f"{100 * D.pts_dropped.sum() / D.pts_team.sum():.1f}%", flush=True)
    # sum check (segment level): player sum + dropped points = team points
    chk = {}
    for name, D in DR:
        w, g = name.split("_"); S = pd.concat([r[1][(w, g)].assign(match_id=r[0]) for r in res], ignore_index=True); sp = S.groupby(["match_id", "team_id", "phase_code"]).seg.sum().rename("s").reset_index(); D2 = D.merge(sp, left_on=["match_id", "team_id", "phase"], right_on=["match_id", "team_id", "phase_code"], how="left").fillna({"s": 0.0}); chk[name] = float((D2.s + D2.pts_dropped - D2.pts_team).abs().max())
    print("합 확인(최대 잔차):", {k: f"{v:.1e}" for k, v in chk.items()})


if __name__ == "__main__":
    main()
