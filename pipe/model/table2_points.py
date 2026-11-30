"""Table 2 baselines: predict the phase-points difference D with the baselines of the earlier pipeline, on the same test A/B samples as the main model.
A copy of the earlier pipeline's code (the original is left unchanged) with only the target changed to D. No season dummies; the only base term is home (clean pipeline).
- Past VAEP sum (vaepsum in the original baseline script): per player, VAEP/90 up to the day before the match (45-day half-life, shrunk towards the league mean by 450 minutes)
  -> sum over our starting eleven (players without history get the team mean) -> ridge on [home, sum] (α by validation)
- Past minutes sum (mins): decayed minutes per match -> sum over our starters -> the same ridge
  The history rows of both baselines are the same as the player histories of the original: they start from player-matches with an on-ball action,
  and minutes come from the squad lists (0 if missing, capped at 120).
  The VAEP values are the action-VAEP sums of vaep_oof instead of the tv_ sums of the original's on-ball file
  (correlation 1.000 over 51,371 player-matches; the on-ball file covers only 272/466 matches of 2026).
- RAPM (the original frozen-RAPM script): team-match rows with +minutes/90 for our players, −minutes/90 for the opponents, home ±1 (no intercept), target D.
  λ and the decay are chosen on the validation segment (refit for each date on the earlier training rows); the ratings are fit once on the whole training segment
  and kept fixed during the test.
  prediction = home coefficient × (±1) + sum of our starters' ratings − sum of the opponent starters' ratings
- Linear / linear without tracking (definition: sum of the 11 players' inputs, no team record): the 45-day decayed history mean of the raw-unit rows of the input tensor,
  summed over the starting eleven -> own − opponent -> standardized on the first 80% (±5) -> PCA 20 (fit on the first 80%) -> ridge on [home, components]
  (α by validation, refit on the whole training segment). Without tracking drops the 21 rows of the T family.
Sample: the same matches as the main-model run (points_v3/<test>_full/splits.json). Target D = own team total − opponent total, two perspectives per match.
History: matches in the input tensor (the same information range as the main model), up to the day before the target match.
Player IDs from a26_merged vaep_all (2021–26, the same as the label player IDs).
Output: <out>/<test>_pred.parquet (test team-matches × baseline predictions of D), <test>_choice.json
python table2_points.py --test A --root <label root> --tensor-dir <tensor_v3> --exclude-matches <list> --out <dir>
"""
import repo_paths as RP
import argparse, json, os, sys, time
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ.setdefault(_v, "4")   # light-run rule (4 threads)
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mcommon import PIPE, OUT, log, to_day
import inputs, labels
import train_points as TP

A26 = Path(f"{RP.DATA}/pipe/ingest26/a26_merged"); AL = [3, 10, 30, 100, 300, 1000, 3000, 10000]   # same α grid as the earlier pipeline
HL, M0 = 45.0, 450.0


def r2(y, p): return float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def cid_fn():
    """SPADL/VAEP player ID -> canonical ID (same rule as build_graphs of our HIGFormer reimplementation in the earlier pipeline:
    pid_merge up to 2025; for 2026 the bridge, then the 2026 merge)."""
    M = {int(k): int(v) for k, v in json.load(open(A26 / "pid_merge.json")).items()}; M26 = {int(k): int(v) for k, v in json.load(open(A26 / "pid_merge_2026.json")).items()}
    B26 = {int(k): int(v) for k, v in json.load(open(A26 / "pid_bridge_2026.json")).items()}
    def cid(p, season):
        if season >= 2026: q = B26.get(p, p); return M26.get(q, q)
        return M.get(p, p)
    return cid


def main():
    p = argparse.ArgumentParser(); p.add_argument("--test", choices=["A", "B"], required=True); p.add_argument("--root", required=True); p.add_argument("--tensor-dir", required=True)
    p.add_argument("--exclude-matches", default=""); p.add_argument("--out", required=True); p.add_argument("--splits", default="")
    a = p.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True); T0 = time.time(); fh = open(out / f"{a.test}.log", "a")
    sp = json.load(open(a.splits or (OUT / "points_v3" / f"{a.test}_full" / "splits.json"))); fit_m, val_m, te_m = sp["fit"], sp["val"], sp["test"]; tr_m = fit_m + val_m; ms = tr_m + te_m
    log(f"=== {time.strftime('%F %T')} 표 2 기준선 · 시험 {a.test} · 경기 적합 {len(fit_m)} · 검증 {len(val_m)} · 시험 {len(te_m)}", fh)
    Pts = TP.load_points(a.root, "points_clear").set_index(["match_id", "team_id"])
    g = pd.read_csv(A26 / "vaep_all/games.csv"); g["day"] = to_day(g.game_date); G = g.set_index("game_id")
    pl = pd.read_csv(A26 / "vaep_all/players.csv"); pl = pl[pl.game_id.isin(G.index)]
    L = pd.read_parquet(Path(a.root) / "labels" / "lineups.parquet", columns=["match_id", "team_id", "player_id", "started"]); GL = pd.read_parquet(Path(a.root) / "labels" / "games.parquet").set_index("match_id")
    XI = {(int(m), int(t)): [int(x) for x in d.player_id] for (m, t), d in L[L.started.astype(bool)].groupby(["match_id", "team_id"])}     # starters = the same label lineups as the main model
    XIw = {(int(m), int(t)): {int(x) for x in d.player_id} for (m, t), d in pl[pl.is_starter.astype(bool)].groupby(["game_id", "team_id"])}
    assert all(int(GL.loc[m, "home_team_id"]) == int(G.loc[m, "home_team_id"]) and int(GL.loc[m, "away_team_id"]) == int(G.loc[m, "away_team_id"]) for m in ms), "라벨과 vaep_all의 홈·원정이 다르다"
    # team-match rows (home, away for each match): target D = own total − opponent total
    rows = []
    for m in ms:
        h, w = int(G.loc[m, "home_team_id"]), int(G.loc[m, "away_team_id"]); yh = float(Pts.loc[(m, h)][[f"y{k}" for k in range(5)]].sum() - Pts.loc[(m, w)][[f"y{k}" for k in range(5)]].sum())
        rows += [dict(match_id=int(m), me=h, op=w, home=1.0, y=yh, day=int(G.loc[m, "day"])), dict(match_id=int(m), me=w, op=h, home=0.0, y=-yh, day=int(G.loc[m, "day"]))]
    Rw = pd.DataFrame(rows); y = Rw.y.to_numpy(); mi = {m: i for i, m in enumerate(ms)}; pos = lambda L: np.concatenate([[2 * mi[m], 2 * mi[m] + 1] for m in L])
    I_fit, I_val, I_tr, I_te = pos(fit_m), pos(val_m), pos(tr_m), pos(te_m)
    assert all(len(XI.get((r.match_id, r.me), [])) == 11 for r in Rw.itertuples()), "선발 11명이 아닌 팀-경기"
    PI = inputs.load_input("tensor", str(PIPE), a.tensor_dir); hist_games = set(PI.match_day)              # history range = matches of the input tensor (same as the main model)
    nd = sum(set(XI[(r.match_id, r.me)]) != XIw.get((r.match_id, r.me), set()) for r in Rw.itertuples()); nday = sum(int(G.loc[m, "day"]) != int(PI.match_day[m]) for m in ms)
    log(f"점검: 선발이 vaep_all 명단과 다른 팀-경기 {nd} · 날짜가 텐서와 다른 경기 {nday} · 이력 경기 {len(hist_games)}", fh)
    P = {"home": None}; choice = {}
    def ridge_fit(X, name):
        ba = max(AL, key=lambda al: r2(y[I_val], Ridge(alpha=al).fit(X[I_fit], y[I_fit]).predict(X[I_val])))
        choice[name] = dict(alpha=ba, val_r2=r2(y[I_val], Ridge(alpha=ba).fit(X[I_fit], y[I_fit]).predict(X[I_val])))
        return Ridge(alpha=ba).fit(X[I_tr], y[I_tr]).predict(X[I_te])
    P["home"] = Ridge(alpha=1e-8).fit(Rw[["home"]].to_numpy()[I_tr], y[I_tr]).predict(Rw[["home"]].to_numpy()[I_te])
    # ── past VAEP sum and past minutes sum ──
    cid = cid_fn(); V = pd.read_parquet(A26 / "vaep_all/vaep_oof.parquet", columns=["game_id", "player_id", "vaep_value"]).dropna(subset=["player_id"])
    V = V[V.game_id.isin(hist_games)]; V["season"] = G.season.reindex(V.game_id).to_numpy(); V["pid"] = [cid(int(p_), int(s_)) for p_, s_ in zip(V.player_id, V.season)]
    Vs = V.groupby(["game_id", "pid"]).vaep_value.sum().rename("v").reset_index()
    Mn = pl[pl.game_id.isin(hist_games)].groupby(["game_id", "player_id"]).minutes_played.sum().clip(0, 120).rename("m").reset_index().rename(columns={"player_id": "pid"})
    H = Vs.merge(Mn, on=["game_id", "pid"], how="left"); nmiss = int(H.m.isna().sum()); H["m"] = H.m.fillna(0.0).clip(0, 120)   # same history rows as the earlier pipeline (player-matches with an action)
    H["day"] = G.day.reindex(H.game_id).to_numpy(); H = H.sort_values(["pid", "day"])
    MU = float(H.v.sum() / max(H.m.sum(), 1.0)); hist = {int(k): (d.day.to_numpy(float), d.v.to_numpy(float), d.m.to_numpy(float)) for k, d in H.groupby("pid")}
    log(f"VAEP·출전 시간 이력: 행동이 있는 선수-경기 {len(H):,} · 명단에 분이 없는 행 {nmiss:,} · 출전 0분 행 {int((H.m == 0).sum()):,} · 리그 평균 분당 VAEP {MU:.5f}", fh)
    def score_at(pid, day, kind):
        h = hist.get(int(pid))
        if h is None: return np.nan
        d, v, m = h; k = np.searchsorted(d, day, "left")
        if k == 0: return np.nan
        w = 2.0 ** (-(day - d[:k]) / HL)
        if kind == "vaepsum": return float(((w * v[:k]).sum() + M0 * MU) / ((w * m[:k]).sum() + M0) * 90.0)
        return float((w * m[:k]).sum() / w.sum())
    for kind in ("vaepsum", "mins"):
        col = np.zeros(len(Rw))
        for i, r in enumerate(Rw.itertuples()):
            s = np.array([score_at(q, r.day, kind) for q in XI[(r.match_id, r.me)]]); col[i] = 0.0 if np.isnan(s).all() else np.nansum(s) + np.isnan(s).sum() * np.nanmean(s)
        mu_, sd_ = col[I_fit].mean(), col[I_fit].std() + 1e-9; X = np.c_[Rw.home.to_numpy(), np.clip((col - mu_) / sd_, -5, 5)]
        P[kind] = ridge_fit(X, kind)
    # ── RAPM (frozen) ──
    mins_by = {(int(m_), int(t_)): dict(zip(d.player_id.astype(int), d.minutes_played.clip(upper=120) / 90.0)) for (m_, t_), d in pl[pl.minutes_played > 0].groupby(["game_id", "team_id"])}
    pids = sorted({q for (m_, t_), d_ in mins_by.items() if m_ in set(tr_m) for q in d_}); PIX = {q: j for j, q in enumerate(pids)}; NP = len(pids)
    XR = np.zeros((len(Rw), NP + 1))
    for i, r in enumerate(Rw.itertuples()):
        for q, mm in mins_by.get((r.match_id, r.me), {}).items():
            if q in PIX: XR[i, PIX[q]] += mm
        for q, mm in mins_by.get((r.match_id, r.op), {}).items():
            if q in PIX: XR[i, PIX[q]] -= mm
        XR[i, NP] = 1.0 if r.home == 1 else -1.0
    days = Rw.day.to_numpy(float)
    def rfit(ix, d, lam, hl):
        X = XR[ix]; w = np.ones(len(ix)) if hl is None else 2.0 ** (-(d - days[ix]) / hl); used = np.flatnonzero(np.abs(X).sum(0) > 0); Xu = X[:, used]
        A_ = (Xu * w[:, None]).T @ Xu + lam * np.eye(len(used)); coef = np.zeros(NP + 1); coef[used] = np.linalg.solve(A_, (Xu * w[:, None]).T @ y[ix]); return coef
    def rpred(coef, i):
        r = Rw.iloc[i]; s = coef[NP] * (1.0 if r.home == 1 else -1.0)
        return s + sum(coef[PIX[q]] for q in XI[(r.match_id, r.me)] if q in PIX) - sum(coef[PIX[q]] for q in XI[(r.match_id, r.op)] if q in PIX)
    val = {}
    for hl in (None, 45.0):
        for lam in (1, 3, 10, 30, 100, 300):
            pv = np.zeros(len(I_val))
            for dd in np.unique(days[I_val]):
                c = rfit(I_tr[days[I_tr] < dd], dd, lam, hl)
                for j in np.flatnonzero(days[I_val] == dd): pv[j] = rpred(c, I_val[j])
            val[(lam, hl)] = r2(y[I_val], pv)
    lam, hl = max(val, key=val.get); c = rfit(I_tr, days[I_te].min(), lam, hl); P["rapm"] = np.array([rpred(c, i) for i in I_te])
    choice["rapm"] = dict(lam=lam, hl=hl, val_r2=val[(lam, hl)], n_players=NP); log(f"RAPM: λ {lam} · 감쇠 {hl} · 검증 R² {val[(lam, hl)]:+.4f} · 선수 {NP}", fh)
    # ── linear and linear without tracking: sum of the 11 players' inputs (45-day decayed history mean in raw units), no team record ──
    day = PI.meta.day.to_numpy(); import data as _data; prow = _data.player_rows(PI); lamd = np.log(2) / HL
    fi = [j for j, nm in enumerate(PI.fam_names) if str(nm).startswith("T")]; f0, f1 = PI.fam[fi[0]]; tcols = np.unique(PI.tidx[:, f0:f1].ravel())
    keep_nt = np.setdiff1d(np.arange(PI.X.shape[1]), tcols)
    SUM = {}                                                               # per team-match: sum of the starting eleven's snapshots (float32, no cache)
    for m in ms:
        dm = PI.match_day[m]
        for t in (int(G.loc[m, "home_team_id"]), int(G.loc[m, "away_team_id"])):
            acc = np.zeros(PI.X.shape[1], np.float32)
            for q in XI[(m, t)]:
                r = prow.get(PI.pid_map.get(q, q), np.zeros(0, np.int64)); r = r[day[r] < dm]
                if len(r) == 0: continue
                w = np.exp(-lamd * (dm - day[r])).astype(np.float32); acc += (w[:, None] * PI.X[r]).sum(0) / w.sum()
            SUM[(m, t)] = acc
    Dm = np.stack([SUM[(r.match_id, r.me)] - SUM[(r.match_id, r.op)] for r in Rw.itertuples()]).astype(np.float64)
    for name, cols in (("linear", np.arange(PI.X.shape[1])), ("linear_notrk", keep_nt)):
        Z = Dm[:, cols]; mu_, sd_ = Z[I_fit].mean(0), Z[I_fit].std(0); sd_ = np.where(sd_ > 1e-9, sd_, 1.0); Z = np.clip((Z - mu_) / sd_, -5, 5)
        pc = PCA(n_components=20, random_state=0).fit(Z[I_fit]); C = pc.transform(Z); C = (C - C[I_fit].mean(0)) / C[I_fit].std(0).clip(1e-9)
        P[name] = ridge_fit(np.c_[Rw.home.to_numpy(), C], name); choice[name]["n_inputs"] = int(len(cols))
    # save
    te_rows = Rw.iloc[I_te].reset_index(drop=True); Out = te_rows[["match_id", "me", "op", "home", "y"]].rename(columns={"me": "team_id", "op": "opp_id"})
    for k, v in P.items(): Out[k] = v
    Out.to_parquet(out / f"{a.test}_pred.parquet", index=False)
    choice["r2_test"] = {k: r2(Out.y.to_numpy(), Out[k].to_numpy()) for k in P}; choice["n_test_matches"] = len(te_m); choice["n_test_team_matches"] = len(Out)
    json.dump(choice, open(out / f"{a.test}_choice.json", "w"), ensure_ascii=False, indent=1, default=str)
    log("시험 R²(D): " + " · ".join(f"{k} {v:+.4f}" for k, v in choice["r2_test"].items()) + f" · {(time.time() - T0) / 60:.1f}분", fh)


if __name__ == "__main__":
    main()
