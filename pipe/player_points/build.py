"""Player phase points, step 0. No model.

Events: unit tables of the tensor builder (UNITS/<season>/<match>.parquet; output of pipe/tensor/events.event_units, the source of the E rows of the tensor cells)
  time t = seconds elapsed within the half. Player = canonical ID. Team = team_id.
Segments: labels26/attempts_clear.parquet [t_start, t_end) (same half, same team)
Points: pts of labels26/points_clear_seg.parquet (joined on attempt_id)
Involvement: number of on-ball actions. Counted rows = passes (E01–E12), crosses (E13–E14), set-play kicks (E19–E22), receptions (E23), carries (E24), take-ons (E25–E26), shots (E28–E30).
  Rows not counted = throw-ins and goal kicks (E15–E18), errors (E27), defending (E31–E46), goalkeeper (G), tracking (T). Units with an unknown player (player_id < 0) are dropped.
Share: the player's count in the segment / total count of the own team's players in that segment. Player-match-phase segment points = Σ_{segments with pts>0} pts × share. Points of segments with a zero count are dropped (the dropped points are stored separately).
Match level (mat): count the same rows in the tensor cells (tensor_v3_prov1119/<season>/cells.parquet) per (match, player, phase 0–4); team phase points (sum of segment points) × the player's share.
Output: <DATA_ROOT>/pipe/player_phase_points/<season>.parquet, <season>_drops.parquet (dropped points per team-phase-match)
Run: nice -n 19 python3 build.py 2024 2025 2026
"""
import repo_paths as RP
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

PIPE = Path(f"{RP.DATA}/pipe"); LAB = PIPE / "labels26"; OUT = PIPE / "player_phase_points"
UNITS = PIPE / "tensor26_fix1119" / "units"                           # version with two corrected matches (otherwise the same as tensor26/units)
TENSOR = PIPE / "tensor_v3_prov1119"
PH = ["bu", "cr", "fin", "tr", "sp"]                                   # phase_code 0..4
ROWS_IN = [f"E{i:02d}" for i in list(range(1, 15)) + list(range(19, 27)) + [28, 29, 30]]   # E01–E14, E19–E26, E28–E30
EXCL = set(pd.read_csv(PIPE / "model" / "points_v3" / "root" / "exclude_v3.csv").query("exclude").match_id) | set(pd.read_csv(LAB / "exclude_lineup.csv").query("exclude").match_id)


def rows_keys(season):
    R = json.load(open(TENSOR / str(season) / "rows.json"))["rows"]
    inc = [r for r in R if r["id"] in ROWS_IN]; assert [r["id"] for r in inc] == ROWS_IN
    return set(k for r in inc for k in r["keys"]), [r["i"] for r in inc]


def load_common():
    A = pd.read_parquet(LAB / "attempts_clear.parquet", columns=["attempt_id", "match_id", "season", "team_id", "period", "phase_code", "t_start", "t_end"])
    P = pd.read_parquet(LAB / "points_clear_seg.parquet", columns=["attempt_id", "pts"])
    A = A.merge(P, on="attempt_id", how="left", validate="one_to_one"); assert A.pts.notna().all()
    L = pd.read_parquet(LAB / "lineups.parquet", columns=["match_id", "team_id", "player_id", "minutes", "position", "is_gk", "started"])
    return A, L


def one_match(task):
    m, season, keys = task
    A = G_A[m]
    U = pd.read_parquet(UNITS / str(season) / f"{m}.parquet", columns=["key", "player_id", "team_id", "period", "t"])
    U = U[U.key.isin(keys)]; n_all = len(U); U = U[U.player_id >= 0]; n_unknown = n_all - len(U)
    U = U.assign(team_id=U.team_id.astype("int64"))
    tbl = []                                                             # (attempt idx, player, count)
    n_in = n_over = 0
    for (per, t_), a in A.groupby(["period", "team_id"]):
        a = a.sort_values("t_start"); ts, te = a.t_start.to_numpy(), a.t_end.to_numpy()
        n_over += int((ts[1:] < te[:-1] - 1e-9).sum())
        u = U[(U.period == per) & (U.team_id == t_)]
        if not len(u): continue
        t = u.t.to_numpy(); i = np.searchsorted(ts, t, side="right") - 1; ok = (i >= 0) & (t < te[np.clip(i, 0, len(te) - 1)]); i = i.copy()
        if TOL > 0:                                                          # sensitivity: an action outside every segment goes to the nearer of the previous segment end and the next segment start (same team), only within TOL seconds (same method as PHASE_TOL of the tensor builder)
            d_prev = np.where(i >= 0, t - te[np.clip(i, 0, len(te) - 1)], np.inf); j = np.clip(i + 1, 0, len(ts) - 1); d_next = np.where(i + 1 < len(ts), ts[j] - t, np.inf)
            near_prev = d_prev <= d_next; d = np.where(near_prev, d_prev, d_next); cand = np.where(near_prev, i, i + 1)
            fix = ~ok & (d <= TOL) & (d >= 0) & np.isfinite(d); i = np.where(fix, np.clip(cand, 0, len(ts) - 1), i); ok = ok | fix
        u2 = u[ok]; idx = a.index.to_numpy()[i[ok]]; n_in += int(ok.sum())
        if len(u2):
            c = pd.DataFrame(dict(attempt=idx, player_id=u2.player_id.to_numpy())).groupby(["attempt", "player_id"]).size().rename("n").reset_index()
            tbl.append(c)
    C = pd.concat(tbl, ignore_index=True) if tbl else pd.DataFrame(columns=["attempt", "player_id", "n"])
    # total count and shares per segment
    att = A[["attempt_id", "team_id", "phase_code", "pts"]].copy(); att["idx"] = att.index
    N = C.groupby("attempt").n.sum(); att["n_tot"] = att.idx.map(N).fillna(0.0)
    C = C.merge(att[["idx", "team_id", "phase_code", "pts", "n_tot"]], left_on="attempt", right_on="idx", how="left")
    C["share"] = C.n / C.n_tot; C["seg_pts"] = np.where(C.pts > 0, C.pts * C.share, 0.0); C["act"] = C.n
    pos = att[(att.pts > 0)]
    tot = pos.groupby(["team_id", "phase_code"]).pts.sum(); drp = pos[pos.n_tot == 0].groupby(["team_id", "phase_code"]).pts.sum()
    S = C.groupby(["team_id", "player_id", "phase_code"]).agg(seg_pts=("seg_pts", "sum"), n_act=("act", "sum")).reset_index()
    tp = att.groupby(["team_id", "phase_code"]).pts.sum()
    drops = [dict(match_id=m, season=season, team_id=int(t_), phase=int(p), pts_team=float(tot.get((t_, p), 0.0)), pts_all=float(tp.get((t_, p), 0.0)), pts_dropped=float(drp.get((t_, p), 0.0)))
             for (t_, p) in {(int(a), int(b)) for a, b in zip(att.team_id, att.phase_code)}]
    return m, S, drops, dict(match_id=m, n_units=n_all, n_unknown=n_unknown, n_in_attempt=n_in, n_attempts_overlap=n_over, n_attempts=len(att))


TOL = 0.0
G_A = {}


def main():
    global TOL, OUT
    args = [a for a in sys.argv[1:] if not a.startswith("--tol=")]; tol = [float(a.split("=")[1]) for a in sys.argv[1:] if a.startswith("--tol=")]
    outd = [a.split("=", 1)[1] for a in args if a.startswith("--out=")]; args = [a for a in args if not a.startswith("--out=")]
    if tol: TOL = tol[0]; OUT = OUT / f"tol{tol[0]:g}"; OUT.mkdir(exist_ok=True)
    if outd: OUT = PIPE / "player_phase_points" / outd[0]; OUT.mkdir(parents=True, exist_ok=True)
    seasons = [int(s) for s in args] or [2024, 2025, 2026]
    A, L = load_common()
    for season in seasons:
        keys, rows_i = rows_keys(season)
        As = A[A.season == season]; Ls = L[L.match_id.isin(As.match_id.unique())]
        G_A.clear()
        for m, d in As.groupby("match_id"): G_A[int(m)] = d.reset_index(drop=True)
        tasks = [(int(m), season, keys) for m in sorted(G_A) if (UNITS / str(season) / f"{m}.parquet").exists()]
        miss = [int(m) for m in G_A if not (UNITS / str(season) / f"{m}.parquet").exists()]
        with Pool(16) as pool: res = pool.map(one_match, tasks, chunksize=8)
        S = pd.concat([r[1].assign(match_id=r[0]) for r in res], ignore_index=True)
        # player-match-phase -> wide table
        W = S.pivot_table(index=["match_id", "team_id", "player_id"], columns="phase_code", values="seg_pts", aggfunc="sum").reindex(columns=range(5)).fillna(0.0)
        W.columns = [f"seg_{p}" for p in PH]
        Na = S.pivot_table(index=["match_id", "team_id", "player_id"], columns="phase_code", values="n_act", aggfunc="sum").reindex(columns=range(5)).fillna(0.0); Na.columns = [f"n_act_seg_{p}" for p in PH]
        seg = W.join(Na)
        # match level: tensor cells
        C = pd.read_parquet(TENSOR / str(season) / "cells.parquet", columns=["match_id", "player_id", "row", "phase", "count"])
        C = C[C["row"].isin(rows_i) & (C.phase < 5)]; M = C.groupby(["match_id", "player_id", "phase"])["count"].sum().reset_index()
        lin = Ls.drop_duplicates(["match_id", "player_id"])[["match_id", "player_id", "team_id"]]
        M = M.merge(lin, on=["match_id", "player_id"], how="left"); n_mat_noteam = int(M.team_id.isna().sum()); M = M.dropna(subset=["team_id"]); M["team_id"] = M.team_id.astype(int)
        den = M.groupby(["match_id", "team_id", "phase"])["count"].sum().rename("den").reset_index(); M = M.merge(den, on=["match_id", "team_id", "phase"])
        tp = As.groupby(["match_id", "team_id", "phase_code"]).pts.sum().rename("pts_team").reset_index().rename(columns={"phase_code": "phase"})
        M = M.merge(tp, on=["match_id", "team_id", "phase"], how="left"); M["pts_team"] = M.pts_team.fillna(0.0); M["mat"] = np.where(M.den > 0, M.pts_team * M["count"] / M.den, 0.0)
        mat = M.pivot_table(index=["match_id", "team_id", "player_id"], columns="phase", values="mat", aggfunc="sum").reindex(columns=range(5)); mat.columns = [f"mat_{p}" for p in PH]
        nm = M.pivot_table(index=["match_id", "team_id", "player_id"], columns="phase", values="count", aggfunc="sum").reindex(columns=range(5)); nm.columns = [f"n_act_mat_{p}" for p in PH]
        mat = mat.join(nm)
        base = Ls[(Ls.minutes > 0)][["match_id", "team_id", "player_id", "minutes", "position", "is_gk"]].copy(); base["season"] = season
        out = base.merge(seg.reset_index(), on=["match_id", "team_id", "player_id"], how="left").merge(mat.reset_index(), on=["match_id", "team_id", "player_id"], how="left")
        for c in [c for c in out.columns if c.startswith(("seg_", "n_act_seg_"))]: out[c] = out[c].fillna(0.0)
        has_mat = set(M.match_id.unique()); out["has_mat"] = out.match_id.isin(has_mat)
        for c in [c for c in out.columns if c.startswith(("mat_", "n_act_mat_"))]: out.loc[out.has_mat & out[c].isna(), c] = 0.0
        out["match_excluded"] = out.match_id.isin(EXCL)
        out.to_parquet(OUT / f"{season}.parquet", index=False)
        D = pd.DataFrame([d for r in res for d in r[2]]); D.to_parquet(OUT / f"{season}_drops.parquet", index=False)
        Q = pd.DataFrame([r[3] for r in res]); Q.to_parquet(OUT / f"{season}_qa.parquet", index=False)
        print(f"[{season}] 경기 {len(tasks)} (단위 표 없음 {len(miss)}: {miss[:8]}) · 행 {len(out)} · 출전 {len(base)} · mat 있는 경기 {len(has_mat)} (텐서에 없는 경기 {len(set(out.match_id)) - len(has_mat & set(out.match_id))}) · mat 선수-경기 중 팀 없음 {n_mat_noteam}"
              f" · 행동 {Q.n_units.sum():,} (선수 모름 {Q.n_unknown.sum():,}) 구간 안 {Q.n_in_attempt.sum():,} ({100 * Q.n_in_attempt.sum() / (Q.n_units.sum() - Q.n_unknown.sum()):.1f}%) · 구간 겹침 {Q.n_attempts_overlap.sum()}", flush=True)


if __name__ == "__main__":
    main()
