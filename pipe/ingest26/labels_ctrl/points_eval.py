"""Team terms (unified form), linear baselines, validity and statistics of the phase points (points_clear, per-segment definition).

Team terms (pre-match values; only dates before the target match date)
  our past phase points pp_φ = (Σ w·P_φ(ours) + κ_φ·μ_φ) / (Σ w + κ_φ)
  points the opponent conceded in the paired defending phase pc_φ = (Σ w·P_φ(the opponent's opponents) + κ_φ·μ_φ) / (Σ w + κ_φ)
  w = 0.5^(days elapsed/45), μ_φ = mean P_φ over the earlier team-matches of the target match's league (unweighted; if none, both leagues; if none at all, NaN).
  κ_φ = 20 / (attempts of φ per team-match in 2024, _clear version): the previous '20 attempts' converted to units of matches.
Baselines (Poisson regression per phase, log link, no penalty): B0 constant (mean of the training seasons), B0h home, B1 Elo difference + home, B2 log(pp_φ) + log(pc_φ) + Elo difference + home.
  Continuous features are standardised with the mean and standard deviation of the training seasons. Team terms that are NaN (2024 opening day) are filled with the training mean. Matches in exclude_lineup.csv are dropped from training and test.
  Test A: train 2024 → test 2025. Test B: train 2024–25 → test 2026.
  R² = 1 − Σ(y − ŷ)² / Σ(y − ȳ_test)². T = sum of the five phase predictions. D = our predicted T − the opponent's predicted T, two views per match (as in the earlier pipeline).
Validity: over all tracking matches, the correlation of D with the npxG difference and the goal difference, and of the points per phase with the team's npxG.
python points_eval.py → team_terms_points_clear.parquet, check/points_*.csv
"""
import repo_paths as RP
import sys; sys.path.insert(0, f"{RP.REPO}/pipe/ingest26/labels_ctrl")
import numpy as np, pandas as pd
from sklearn.linear_model import PoissonRegressor

OUT = f"{RP.DATA}/pipe/labels26/control_add_new"; CK = f"{OUT}/check"
EN = ["bu", "cr", "fin", "tr", "sp"]; KO = ["빌드업", "창출", "마무리", "전환", "세트피스"]; HALF = 45.0


def kappa():
    A = pd.read_parquet(f"{OUT}/attempts_clear.parquet", columns=["match_id", "season", "team_id", "phase_code"])
    a = A[A.season == 2024]; c = a.groupby(["match_id", "team_id", "phase_code"]).size().unstack(fill_value=0)
    m = c.mean(); return {EN[k]: 20.0 / float(m[k]) for k in range(5)}, {EN[k]: float(m[k]) for k in range(5)}


def team_terms(TM, games, K, rows=None):
    TM = TM.copy(); TM["day"] = pd.to_datetime(TM.date)
    P = TM[[f"P_{e}" for e in EN]].to_numpy(float); day = TM.day.to_numpy(); team = TM.team_id.to_numpy(); opp = TM.opp_id.to_numpy(); lg = TM.league.to_numpy()
    kap = np.array([K[e] for e in EN]); want = None if rows is None else set(map(tuple, rows)); out = []
    for g in games.itertuples():
        D0 = np.datetime64(pd.Timestamp(g.date))
        for T, O, hm in ((g.home_team_id, g.away_team_id, True), (g.away_team_id, g.home_team_id, False)):
            if want is not None and (g.match_id, T) not in want: continue
            pr = (day < D0) & (lg == g.league)
            if not pr.any(): pr = day < D0
            mu = P[pr].mean(0) if pr.any() else np.full(5, np.nan)
            h = (day < D0) & (team == T); w = 0.5 ** ((D0 - day[h]).astype("timedelta64[D]").astype(float) / HALF)
            pp = (w @ P[h] + kap * mu) / (w.sum() + kap)
            v = (day < D0) & (opp == O); wv = 0.5 ** ((D0 - day[v]).astype("timedelta64[D]").astype(float) / HALF)
            pc = (wv @ P[v] + kap * mu) / (wv.sum() + kap)
            out.append(dict(match_id=g.match_id, team_id=int(T), opp_id=int(O), league=g.league, season=g.season, date=g.date, home=hm, has_tracking=bool(g.has_tracking),
                            **{f"pp_{e}": pp[k] for k, e in enumerate(EN)}, **{f"pc_{e}": pc[k] for k, e in enumerate(EN)}, **{f"mu_{e}": mu[k] for k, e in enumerate(EN)},
                            n_hist=int(h.sum()), opp_n_hist=int(v.sum())))
    return pd.DataFrame(out)


def r2(y, p): return float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def baselines(X):
    rows = []; preds = {}
    for test, tr_s, te_s in (("A", [2024], 2025), ("B", [2024, 2025], 2026)):
        tr = X[X.season.isin(tr_s)]; te = X[X.season == te_s]
        for b in ("B0", "B0h", "B1", "B2"):
            pt = {}
            for e in EN:
                cols = {"B0": [], "B0h": ["home"], "B1": ["elo100", "home"], "B2": [f"lpp_{e}", f"lpc_{e}", "elo100", "home"]}[b]
                if cols:
                    Ftr = tr[cols].astype(float).copy(); Fte = te[cols].astype(float).copy()
                    mu, sd = Ftr.mean(), Ftr.std().replace(0, 1.0)
                    Ftr = (Ftr.fillna(mu) - mu) / sd; Fte = (Fte.fillna(mu) - mu) / sd
                    m = PoissonRegressor(alpha=0.0, max_iter=1000).fit(Ftr.to_numpy(), tr[f"P_{e}"].to_numpy(float)); p = m.predict(Fte.to_numpy())
                else: p = np.full(len(te), tr[f"P_{e}"].mean())
                pt[e] = p; rows.append(dict(test=test, baseline=b, target=f"P_{e}", r2=r2(te[f"P_{e}"].to_numpy(float), p), n=len(te)))
            Tp = sum(pt.values()); te2 = te.assign(Tp=Tp)
            o = te2[["match_id", "team_id", "Tp"]].rename(columns={"team_id": "opp_id", "Tp": "Tp_opp"}); te2 = te2.merge(o, on=["match_id", "opp_id"])
            rows.append(dict(test=test, baseline=b, target="T", r2=r2(te2["T"].to_numpy(float), te2.Tp.to_numpy()), n=len(te2)))
            rows.append(dict(test=test, baseline=b, target="D", r2=r2(te2["D"].to_numpy(float), (te2.Tp - te2.Tp_opp).to_numpy()), n=len(te2)))
            preds[(test, b)] = te2
    return pd.DataFrame(rows), preds


if __name__ == "__main__":
    TM = pd.read_parquet(f"{OUT}/points_clear.parquet"); games = pd.read_parquet(f"{OUT}/games.parquet")
    K, Na = kappa(); print("κ(경기 단위 가짜 관측) =", {e: round(v, 3) for e, v in K.items()}, "· 2024 팀-경기당 시도 수", {e: round(v, 1) for e, v in Na.items()})
    TT = team_terms(TM, games, K)
    tt0 = pd.read_parquet(f"{OUT}/team_terms_clear.parquet", columns=["match_id", "team_id", "elo_team", "elo_opp", "elo_diff"])
    TT = TT.merge(tt0, on=["match_id", "team_id"], how="left"); TT.to_parquet(f"{OUT}/team_terms_points_clear.parquet", index=False)
    print(f"team_terms_points_clear 팀-경기 {len(TT)} · NaN(개막일) {int(TT.pp_bu.isna().sum())} · Elo 없음 {int(TT.elo_diff.isna().sum())}")
    # leakage test
    rng = np.random.default_rng(0); pick = TT[TT.has_tracking & TT.pp_bu.notna()].sample(20, random_state=0); same = 0
    for r in pick.itertuples():
        T2 = TM.copy(); m = T2.match_id == r.match_id; T2.loc[m, [f"P_{e}" for e in EN]] = 99
        a = team_terms(TM, games, K, [(r.match_id, r.team_id)]); b = team_terms(T2, games, K, [(r.match_id, r.team_id)])
        cols = [c for c in a.columns if c.startswith(("pp_", "pc_", "mu_"))]; same += int(np.allclose(a[cols].to_numpy(float), b[cols].to_numpy(float), equal_nan=True))
    print(f"누수 검사: 대상 경기 점수를 모두 99로 바꿔도 팀 항이 그대로인 팀-경기 {same}/20")
    # baselines
    ex = set(pd.read_csv(f"{OUT}/exclude_lineup.csv").match_id)
    X = TM[~TM.match_id.isin(ex)].merge(TT[["match_id", "team_id", "elo_diff"] + [f"pp_{e}" for e in EN] + [f"pc_{e}" for e in EN]], on=["match_id", "team_id"], how="left")
    X["elo100"] = X.elo_diff / 100.0; X["home"] = X.home.astype(float)
    for e in EN: X[f"lpp_{e}"] = np.log(X[f"pp_{e}"].clip(lower=1e-3)); X[f"lpc_{e}"] = np.log(X[f"pc_{e}"].clip(lower=1e-3))
    B, preds = baselines(X); B.to_csv(f"{CK}/points_baselines.csv", index=False)
    W = B.pivot_table(index=["test", "baseline"], columns="target", values="r2").reindex(columns=[f"P_{e}" for e in EN] + ["T", "D"]).round(3)
    pd.set_option("display.width", 250); print("기준선 R² (시험 A = 2024→2025, 시험 B = 2024–25→2026, 명단 이상 7경기 뺌)\n" + W.to_string())
    # validity
    nx = pd.read_parquet(f"{RP.DATA}/pipe/ingest26/a26_merged/ssac27_xg/team_npxg.parquet").rename(columns={"game_id": "match_id"})
    V = TM.merge(nx, on=["match_id", "team_id"], how="left")
    V = V.merge(nx.rename(columns={"team_id": "opp_id", "npxg": "npxg_opp", "npxg_orig": "npxg_orig_opp"}), on=["match_id", "opp_id"], how="left")
    G = games.set_index("match_id"); hs = V.match_id.map(G.home_score); as_ = V.match_id.map(G.away_score)
    V["gd"] = np.where(V.home, hs - as_, as_ - hs); V["npxg_d"] = V.npxg - V.npxg_opp; V["npxg_orig_d"] = V.npxg_orig - V.npxg_orig_opp
    c = lambda a, b: float(np.corrcoef(V[a].astype(float), V[b].astype(float))[0, 1])
    val = dict(n_team_match=len(V), r_D_npxgdiff=c("D", "npxg_d"), r_D_npxgdiff_orig=c("D", "npxg_orig_d"), r_D_goaldiff=c("D", "gd"), r_npxgdiff_goaldiff=c("npxg_d", "gd"),
               r_T_npxg=c("T", "npxg"), **{f"r_P_{e}_npxg": c(f"P_{e}", "npxg") for e in EN})
    pd.Series(val).to_csv(f"{CK}/points_validity.csv"); print("타당성", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in val.items()})
    by = V.groupby("season").apply(lambda d: pd.Series(dict(r_D_npxg=np.corrcoef(d.D, d.npxg_d)[0, 1], r_D_gd=np.corrcoef(d.D, d.gd)[0, 1]))).round(3); print(by.to_string())
    # statistics
    S = pd.read_parquet(f"{OUT}/points_clear_seg.parquet"); Pp = pd.read_parquet(f"{OUT}/points_clear_poss.parquet")
    st = dict(n_poss=len(Pp), poss_pts_dist=Pp.pts.clip(upper=12).value_counts(normalize=True).sort_index().round(4).to_dict(),
              reentry_points=int(Pp.pts_reentry.sum()), reentry_points_share=round(float(Pp.pts_reentry.sum() / Pp.pts.sum()), 4),
              poss_over6_share=round(float((Pp.pts > 6).mean()), 4), pen_excluded=int(S.n_pen.sum()), shots_np=int(S.n_shot_np.sum()), poss_with_shot=int(Pp.shot.sum()),
              pts_from_shots=int(S.pts_shot.sum()), pts_from_next=int(S.pts_next.sum()))
    print("통계", st)
    M = TM.groupby("season")[[f"P_{e}" for e in EN] + ["T"]].mean().round(2); print("팀-경기당 평균 점수\n" + M.to_string())
    M.to_csv(f"{CK}/points_means.csv"); pd.Series({k: str(v) for k, v in st.items()}).to_csv(f"{CK}/points_stats.csv")
