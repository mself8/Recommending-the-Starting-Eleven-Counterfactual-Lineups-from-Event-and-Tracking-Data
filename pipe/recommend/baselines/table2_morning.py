"""Baselines of Table 3, fit as for the paper, plus the fitted constants that let the recommender score any eleven with them.

This is a copy of pipe/model/table2_points.py that restores the fit behind Table 3 exactly and saves its constants. It differs from
that file in three places only (the rest of the computation is unchanged):
  1) history rows of the past VAEP sum and past minutes sum: --hist morning (default) = the fit behind Table 3 (every squad
     player-match, bench players with 0 minutes included, rows without VAEP count as 0); --hist orig = the later version of
     table2_points.py (player-matches with on-ball actions). Table 3 and the recommender use --hist morning.
  2) the model code is only imported (sys.path = pipe/model, no .pyc files written). The log is <out>/fit_<test>.log.
  3) it saves the training-period predictions of the final models (refit on the whole training period) and the fitted constants
     (standardization, PCA, ridge, RAPM ratings, histories) and the validation predictions of the original validation computation
     (for sD_val) to <out>/<test>_fit.pkl, the predictions of all periods to <out>/<test>_pred_all.parquet, and the input tensor as
     a sparse matrix to <out>/tensor_csr.npz and tensor_meta.parquet (read by bscore.py).
python table2_morning.py --test A --root <label root> --tensor-dir <tensor_v3_prov1119> --splits <points_v3/A_full/splits.json> --out <DATA_ROOT>/pipe/recommend/baselines
<out>/<test>_pred.parquet holds the test predictions of Table 3 (identical to the saved points_v3/table2/<test>_pred.parquet).
--- description of the original file ---
Baselines of Table 3: forecast the points difference D of the phase points with the baselines of the earlier study, on the same
test samples A and B as our model. The earlier code was copied and only its target was changed to D. No season dummies; the only
base term is home.
- Past VAEP sum (vaepsum): for each player the VAEP per 90 up to the day before the match (45-day half-life, shrunk towards the
  league mean by 450 minutes) -> sum over our eleven starters (players without history get the team mean) -> ridge on [home, sum]
  (alpha chosen on validation).
- Past minutes sum (mins): decayed minutes per match -> sum over our starters -> the same ridge.
  VAEP values are the action VAEP sums of vaep_oof (correlation 1.000 with the on-ball files of the earlier pipeline over 51,371
  player-matches; those files cover only 272 of 466 matches in 2026).
- RAPM: one row per team-match with +minutes/90 for our players, -minutes/90 for the opponent's, home +-1 (no intercept), target D.
  lambda and the decay are chosen on the validation period (refit for each date on the earlier training rows); the ratings are fit
  once on the whole training period and kept fixed through the test season.
  Prediction = home coefficient x (+-1) + sum of our starters' ratings - sum of the opponent starters' ratings.
- Linear and linear without tracking (sum of the eleven inputs, no team records): 45-day decayed history mean of the raw-unit rows
  of the input tensor, summed over the eleven starters -> ours minus the opponent's -> standardized on the first 80% (clipped at
  +-5) -> PCA with 20 components (first 80%) -> ridge on [home, components] (alpha chosen on validation, refit on the whole
  training period). Without tracking drops the 21 rows of the T family.
Samples: the matches of the main model's runs (points_v3/<test>_full/splits.json). Target D = our total points minus the
opponent's, two viewpoints per match. History: the matches in the input tensor (the same information as our model), up to the day
before the match. Player IDs: the a26_merged vaep_all tables (2021-26, the same IDs as the labels).
Output: <out>/<test>_pred.parquet (test team-matches x baseline predictions of D), <test>_choice.json
"""
import repo_paths as RP
import argparse, json, os, sys, time
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ.setdefault(_v, "4")   # light-run rule (4 threads)
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
import pickle
from scipy import sparse
sys.dont_write_bytecode = True                                            # do not create __pycache__ in the model folder
sys.path.insert(0, f"{RP.REPO}/pipe/model")
from mcommon import PIPE, OUT, log, to_day
import inputs, labels
import train_points as TP

A26 = Path(f"{RP.DATA}/pipe/ingest26/a26_merged"); AL = [3, 10, 30, 100, 300, 1000, 3000, 10000]   # ridge alphas of the earlier study's line-up pipeline
HL, M0 = 45.0, 450.0


def r2(y, p): return float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def cid_fn():
    """SPADL / VAEP player ID -> canonical ID (the rule of the earlier HIGFormer graph builder: pid_merge up to 2025; for 2026 the bridge, then the 2026 merge)."""
    M = {int(k): int(v) for k, v in json.load(open(A26 / "pid_merge.json")).items()}; M26 = {int(k): int(v) for k, v in json.load(open(A26 / "pid_merge_2026.json")).items()}
    B26 = {int(k): int(v) for k, v in json.load(open(A26 / "pid_bridge_2026.json")).items()}
    def cid(p, season):
        if season >= 2026: q = B26.get(p, p); return M26.get(q, q)
        return M.get(p, p)
    return cid


def main():
    p = argparse.ArgumentParser(); p.add_argument("--test", choices=["A", "B"], required=True); p.add_argument("--root", required=True); p.add_argument("--tensor-dir", required=True)
    p.add_argument("--exclude-matches", default=""); p.add_argument("--out", required=True); p.add_argument("--splits", default="")
    p.add_argument("--hist", choices=["morning", "orig"], default="morning")
    a = p.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True); T0 = time.time(); fh = open(out / f"fit_{a.test}.log", "a")
    sp = json.load(open(a.splits or (OUT / "points_v3" / f"{a.test}_full" / "splits.json"))); fit_m, val_m, te_m = sp["fit"], sp["val"], sp["test"]; tr_m = fit_m + val_m; ms = tr_m + te_m
    log(f"=== {time.strftime('%F %T')} 표 2 기준선(추천 복사본, 이력 {a.hist}) · 시험 {a.test} · 경기 적합 {len(fit_m)} · 검증 {len(val_m)} · 시험 {len(te_m)}", fh)
    Pts = TP.load_points(a.root, "points_clear").set_index(["match_id", "team_id"])
    g = pd.read_csv(A26 / "vaep_all/games.csv"); g["day"] = to_day(g.game_date); G = g.set_index("game_id")
    pl = pd.read_csv(A26 / "vaep_all/players.csv"); pl = pl[pl.game_id.isin(G.index)]
    L = pd.read_parquet(Path(a.root) / "labels" / "lineups.parquet", columns=["match_id", "team_id", "player_id", "started"]); GL = pd.read_parquet(Path(a.root) / "labels" / "games.parquet").set_index("match_id")
    XI = {(int(m), int(t)): [int(x) for x in d.player_id] for (m, t), d in L[L.started.astype(bool)].groupby(["match_id", "team_id"])}     # starters = the label line-ups, as for the main model
    XIw = {(int(m), int(t)): {int(x) for x in d.player_id} for (m, t), d in pl[pl.is_starter.astype(bool)].groupby(["game_id", "team_id"])}
    assert all(int(GL.loc[m, "home_team_id"]) == int(G.loc[m, "home_team_id"]) and int(GL.loc[m, "away_team_id"]) == int(G.loc[m, "away_team_id"]) for m in ms), "라벨과 vaep_all의 홈·원정이 다르다"
    # team-match rows (home and away for each match): target D = our total points - the opponent's
    rows = []
    for m in ms:
        h, w = int(G.loc[m, "home_team_id"]), int(G.loc[m, "away_team_id"]); yh = float(Pts.loc[(m, h)][[f"y{k}" for k in range(5)]].sum() - Pts.loc[(m, w)][[f"y{k}" for k in range(5)]].sum())
        rows += [dict(match_id=int(m), me=h, op=w, home=1.0, y=yh, day=int(G.loc[m, "day"])), dict(match_id=int(m), me=w, op=h, home=0.0, y=-yh, day=int(G.loc[m, "day"]))]
    Rw = pd.DataFrame(rows); y = Rw.y.to_numpy(); mi = {m: i for i, m in enumerate(ms)}; pos = lambda L: np.concatenate([[2 * mi[m], 2 * mi[m] + 1] for m in L])
    I_fit, I_val, I_tr, I_te = pos(fit_m), pos(val_m), pos(tr_m), pos(te_m)
    assert all(len(XI.get((r.match_id, r.me), [])) == 11 for r in Rw.itertuples()), "선발 11명이 아닌 팀-경기"
    PI = inputs.load_input("tensor", str(PIPE), a.tensor_dir); hist_games = set(PI.match_day)              # history range = the matches of the input tensor (as for the main model)
    nd = sum(set(XI[(r.match_id, r.me)]) != XIw.get((r.match_id, r.me), set()) for r in Rw.itertuples()); nday = sum(int(G.loc[m, "day"]) != int(PI.match_day[m]) for m in ms)
    log(f"점검: 선발이 vaep_all 명단과 다른 팀-경기 {nd} · 날짜가 텐서와 다른 경기 {nday} · 이력 경기 {len(hist_games)}", fh)
    P = {"home": None}; choice = {}; FIT = {}; PTR = {}; PVAL = {}          # FIT = fitted constants per baseline, PTR = training-period predictions of the final model (I_tr order), PVAL = validation predictions of the model fit on the fit period (I_val order)
    def ridge_fit(X, name):
        ba = max(AL, key=lambda al: r2(y[I_val], Ridge(alpha=al).fit(X[I_fit], y[I_fit]).predict(X[I_val])))
        PVAL[name] = Ridge(alpha=ba).fit(X[I_fit], y[I_fit]).predict(X[I_val])   # keep the same predictions as the original val_r2 computation
        choice[name] = dict(alpha=ba, val_r2=r2(y[I_val], PVAL[name]))
        mdl = Ridge(alpha=ba).fit(X[I_tr], y[I_tr]); FIT[name] = dict(alpha=ba, coef=mdl.coef_.copy(), intercept=float(mdl.intercept_), ridge=mdl)
        PTR[name] = mdl.predict(X[I_tr]); return mdl.predict(X[I_te])
    P["home"] = Ridge(alpha=1e-8).fit(Rw[["home"]].to_numpy()[I_tr], y[I_tr]).predict(Rw[["home"]].to_numpy()[I_te])
    # -- past VAEP sum, past minutes sum --
    cid = cid_fn(); V = pd.read_parquet(A26 / "vaep_all/vaep_oof.parquet", columns=["game_id", "player_id", "vaep_value"]).dropna(subset=["player_id"])
    V = V[V.game_id.isin(hist_games)]; V["season"] = G.season.reindex(V.game_id).to_numpy(); V["pid"] = [cid(int(p_), int(s_)) for p_, s_ in zip(V.player_id, V.season)]
    Vs = V.groupby(["game_id", "pid"]).vaep_value.sum().rename("v").reset_index()
    Mn = pl[pl.game_id.isin(hist_games)].groupby(["game_id", "player_id"]).minutes_played.sum().clip(0, 120).rename("m").reset_index().rename(columns={"player_id": "pid"})
    if a.hist == "morning":                                                # Table 3 fit: every squad player-match (bench with 0 minutes included), rows without VAEP = 0
        H = Mn.merge(Vs, on=["game_id", "pid"], how="left"); nmiss = int(H.v.isna().sum()); H = H.fillna({"v": 0.0})
        link = float(Vs.merge(Mn[["game_id", "pid"]], on=["game_id", "pid"], how="inner").shape[0] / len(Vs))
    else:
        H = Vs.merge(Mn, on=["game_id", "pid"], how="left"); nmiss = int(H.m.isna().sum()); H["m"] = H.m.fillna(0.0).clip(0, 120)   # later version: history rows of the earlier study (player-matches with actions)
    H["day"] = G.day.reindex(H.game_id).to_numpy(); H = H.sort_values(["pid", "day"])
    MU = float(H.v.sum() / max(H.m.sum(), 1.0)); hist = {int(k): (d.day.to_numpy(float), d.v.to_numpy(float), d.m.to_numpy(float)) for k, d in H.groupby("pid")}
    if a.hist == "morning":
        log(f"VAEP·출전 시간 이력(아침 판): 명단 선수-경기 {len(H):,} · VAEP 없는 행 {nmiss:,} · 행동 VAEP 선수-경기의 명단 연결 비율 {link:.3f} · 출전 0분 행 {int((H.m == 0).sum()):,} · 리그 평균 분당 VAEP {MU:.5f} ({MU:.6e})", fh)
    else:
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
        P[kind] = ridge_fit(X, kind); FIT[kind].update(mu=float(mu_), sd=float(sd_), col=col.copy())
    # -- RAPM (fixed ratings) --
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
    val = {}; PVR = {}                                                     # PVR = validation predictions pv per (lambda, decay) (kept as in the original computation)
    for hl in (None, 45.0):
        for lam in (1, 3, 10, 30, 100, 300):
            pv = np.zeros(len(I_val))
            for dd in np.unique(days[I_val]):
                c = rfit(I_tr[days[I_tr] < dd], dd, lam, hl)
                for j in np.flatnonzero(days[I_val] == dd): pv[j] = rpred(c, I_val[j])
            val[(lam, hl)] = r2(y[I_val], pv); PVR[(lam, hl)] = pv
    lam, hl = max(val, key=val.get); c = rfit(I_tr, days[I_te].min(), lam, hl); P["rapm"] = np.array([rpred(c, i) for i in I_te])
    PTR["rapm"] = np.array([rpred(c, i) for i in I_tr]); FIT["rapm"] = dict(lam=lam, hl=hl, coef=c.copy(), pids=np.array(pids, np.int64)); PVAL["rapm"] = PVR[(lam, hl)]
    choice["rapm"] = dict(lam=lam, hl=hl, val_r2=val[(lam, hl)], n_players=NP); log(f"RAPM: λ {lam} · 감쇠 {hl} · 검증 R² {val[(lam, hl)]:+.4f} · 선수 {NP}", fh)
    # -- linear and linear without tracking: sum of the eleven inputs (45-day decayed history mean of the raw units), no team records --
    day = PI.meta.day.to_numpy(); import data as _data; prow = _data.player_rows(PI); lamd = np.log(2) / HL
    fi = [j for j, nm in enumerate(PI.fam_names) if str(nm).startswith("T")]; f0, f1 = PI.fam[fi[0]]; tcols = np.unique(PI.tidx[:, f0:f1].ravel())
    keep_nt = np.setdiff1d(np.arange(PI.X.shape[1]), tcols)
    SUM = {}                                                               # per team-match, sum of the eleven starters' snapshots (float32, no cache)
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
        pc = PCA(n_components=20, random_state=0).fit(Z[I_fit]); C = pc.transform(Z); cmu, csd = C[I_fit].mean(0), C[I_fit].std(0).clip(1e-9); C = (C - C[I_fit].mean(0)) / C[I_fit].std(0).clip(1e-9)
        P[name] = ridge_fit(np.c_[Rw.home.to_numpy(), C], name); choice[name]["n_inputs"] = int(len(cols))
        FIT[name].update(cols=np.asarray(cols, np.int64), mu=mu_.copy(), sd=sd_.copy(), pca=pc, pca_mean=pc.mean_.copy(), pca_comp=pc.components_.copy(), cmu=cmu, csd=csd,
                         clip_rows=(np.abs((Dm[:, cols] - mu_) / sd_) > 5).any(1))
    # save
    te_rows = Rw.iloc[I_te].reset_index(drop=True); Out = te_rows[["match_id", "me", "op", "home", "y"]].rename(columns={"me": "team_id", "op": "opp_id"})
    for k, v in P.items(): Out[k] = v
    Out.to_parquet(out / f"{a.test}_pred.parquet", index=False)
    choice["r2_test"] = {k: r2(Out.y.to_numpy(), Out[k].to_numpy()) for k in P}; choice["n_test_matches"] = len(te_m); choice["n_test_team_matches"] = len(Out)
    json.dump(choice, open(out / f"{a.test}_choice.json", "w"), ensure_ascii=False, indent=1, default=str)
    log("시험 R²(D): " + " · ".join(f"{k} {v:+.4f}" for k, v in choice["r2_test"].items()) + f" · {(time.time() - T0) / 60:.1f}분", fh)
    # -- saved for the recommender: predictions of all periods, fitted constants, sparse tensor --
    NAMES = ["vaepsum", "mins", "rapm", "linear", "linear_notrk"]; split = np.empty(len(Rw), object); split[I_fit], split[I_val], split[I_te] = "fit", "val", "test"
    All = Rw[["match_id", "me", "op", "home", "y", "day"]].rename(columns={"me": "team_id", "op": "opp_id"}); All["split"] = split
    for k in NAMES: v = np.full(len(Rw), np.nan); v[I_tr] = PTR[k]; v[I_te] = P[k]; All[k] = v
    All.to_parquet(out / f"{a.test}_pred_all.parquet", index=False)
    sD = {k: float(np.std(PTR[k])) for k in NAMES}; sD_test = {k: float(np.std(P[k])) for k in NAMES}
    log("sD(학습 구간 최종 모형 예측, ddof 0): " + " · ".join(f"{k} {sD[k]:.3f}" for k in NAMES) + " | sD_test: " + " · ".join(f"{k} {sD_test[k]:.3f}" for k in NAMES), fh)
    sD_val = {k: float(np.std(PVAL[k])) for k in NAMES}                    # out-of-sample scale: validation team-match predictions of the fit-period model (rapm refit per date)
    log("sD_val(검증 구간 표본 밖 예측, ddof 0): " + " · ".join(f"{k} {sD_val[k]:.3f}" for k in NAMES), fh)
    gs = G[G.season.isin([2024, 2025, 2026])]
    games = {int(m): (int(r.home_team_id), int(r.away_team_id), int(r.day), int(r.season)) for m, r in gs.iterrows()}
    roster = {(int(m_), int(t_)): list(dict.fromkeys(int(x) for x in d.player_id)) for (m_, t_), d in pl[pl.game_id.isin(gs.index)].groupby(["game_id", "team_id"], sort=False)}
    meta = PI.meta; order = np.lexsort((meta.match_id.to_numpy(), meta.day.to_numpy(), meta.player_id.to_numpy()))   # same order as data.player_rows
    if not (out / "tensor_csr.npz").exists():
        Xs = sparse.csr_matrix(PI.X)[order]; Xs.sort_indices(); sparse.save_npz(out / "tensor_csr.npz", Xs, compressed=False)
        meta.iloc[order][["player_id", "match_id", "day"]].reset_index(drop=True).to_parquet(out / "tensor_meta.parquet", index=False)
        log(f"희소 텐서 저장: {Xs.shape} · 0 아닌 칸 {Xs.nnz:,} · 원 텐서 {a.tensor_dir}", fh)
    tmp = out / f".{a.test}_fit.pkl.tmp"                                   # write to a temporary file and swap it in, as another process may be reading the file
    pickle.dump(dict(test=a.test, hist_kind=a.hist, tensor_dir=str(a.tensor_dir), splits=sp, names=NAMES, HL=HL, M0=M0, MU=MU, hist=hist,
                     FIT=FIT, sD=sD, sD_test=sD_test, choice=choice, games=games, roster=roster, XI=XI, match_day={int(k): int(v) for k, v in PI.match_day.items()},
                     Rw=All, I_fit=I_fit, I_val=I_val, I_tr=I_tr, I_te=I_te, n_cols=int(PI.X.shape[1]), tcols=np.asarray(tcols, np.int64),
                     sD_val=sD_val, pred_val={k: np.asarray(PVAL[k], float) for k in NAMES},
                     created=time.strftime('%F %T')), open(tmp, "wb"), protocol=4)
    os.replace(tmp, out / f"{a.test}_fit.pkl")
    log(f"저장: {out}/{a.test}_fit.pkl · {a.test}_pred_all.parquet · {(time.time() - T0) / 60:.1f}분", fh)


if __name__ == "__main__":
    main()
