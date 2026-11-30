"""Expected pre-match phase shares for each team-match. Default = setting '1113' (same formula as the earlier phase-share test).

Shares are based on attempt counts (attempts of all outcome categories). Y = the per-phase share of attempts in that team-match (tracking matches only).
  League mean M      = mean share over the team-matches of the same league before the target date (unweighted). If that league has no earlier match, both leagues; if there is none at all, NaN (2024 opening day).
  Usual share U      = (Σ w·Y_own + κs·M) / (Σ w + κs) over the team's own earlier team-matches. κs = 1 (one match's worth).
  Opponent factor R  = (Σ w·Y_h + κ·M) / (Σ w·U_h + κ·M), h = earlier team-matches of the teams that played this opponent, U_h = that team's usual share before that match. κ = 3 (three matches' worth).
  Expected share es  = U × R, normalised so that the five sum to 1. w = 0.5^(days elapsed/45). Only dates before the target match date (the same day is excluded).
Previous version (--setting v45d, the first definition): pseudo-observations of 20 attempts on the summed attempt counts, factor relative to the league mean. Its files are kept as exp_share_<variant>_v45d.parquet.
Variants: clear (attempts_clear), smooth (attempts_smooth). Output exp_share_<variant>.parquet
  Columns: match_id, team_id, es_bu, es_cr, es_fin, es_tr, es_sp (+ check columns: opp_id, league, season, date, has_tracking, us_*, rho_*, prior_*, n_hist, opp_n_hist)
Check (--check): comparison with the actual shares on the 2025 (main) and 2026 (secondary) tracking matches (same metrics as the earlier phase-share test), and a leakage test that the values stay the same when the attempts of the target match are changed.
python exp_share.py --variant clear|smooth [--setting 1113|v45d] [--check]
"""
import repo_paths as RP
import sys; sys.path.insert(0, f"{RP.REPO}/pipe/ingest26/labels_ctrl")
import argparse, json
import numpy as np, pandas as pd

OUT = f"{RP.DATA}/pipe/labels26/control_add_new"; CK = f"{OUT}/check"
EN = ["bu", "cr", "fin", "tr", "sp"]; HALF, N0 = 45.0, 20.0
FILES = {"clear": "attempts_clear", "smooth": "attempts_smooth"}


def match_counts(att):
    """Number of attempts per phase for each match, (attacking) team and opponent."""
    C = att.groupby(["match_id", "team_id", "opp_id", "phase_code"]).size().unstack(fill_value=0).reindex(columns=range(5), fill_value=0)
    C.columns = [f"n_{e}" for e in EN]; C = C.reset_index(); C["N"] = C[[f"n_{e}" for e in EN]].sum(1)
    return C


def expected(att, games, rows=None):
    """Expected shares for the team-matches of games (or only for rows=[(match_id, team_id)]). Returns a DataFrame."""
    C = match_counts(att); G = games.set_index("match_id")
    C["date"] = pd.to_datetime(C.match_id.map(G.date)); C["league"] = C.match_id.map(G.league)
    NC = [f"n_{e}" for e in EN]
    lg = C.groupby(["league", "date"])[NC + ["N"]].sum().sort_index()
    al = C.groupby("date")[NC + ["N"]].sum().sort_index()
    want = None if rows is None else set(map(tuple, rows))
    out = []
    for g in games.itertuples():
        D0 = pd.Timestamp(g.date)
        for T, O in ((g.home_team_id, g.away_team_id), (g.away_team_id, g.home_team_id)):
            if want is not None and (g.match_id, T) not in want: continue
            q = lg.loc[g.league] if g.league in lg.index.get_level_values(0) else lg.iloc[:0]
            q = q[q.index < D0]
            if q.N.sum() == 0: q = al[al.index < D0]
            m = q[NC].sum().to_numpy(float) / q.N.sum() if q.N.sum() > 0 else np.full(5, np.nan)
            own = C[(C.team_id == T) & (C.date < D0)]; vs = C[(C.opp_id == O) & (C.date < D0)]
            wo = 0.5 ** ((D0 - own.date).dt.days.to_numpy() / HALF); wv = 0.5 ** ((D0 - vs.date).dt.days.to_numpy() / HALF)
            us = (wo @ own[NC].to_numpy(float) + N0 * m) / (wo @ own.N.to_numpy(float) + N0)
            sv = (wv @ vs[NC].to_numpy(float) + N0 * m) / (wv @ vs.N.to_numpy(float) + N0)
            rho = sv / m; es = us * rho; es = es / es.sum()
            r = dict(match_id=g.match_id, team_id=int(T), **{f"es_{e}": es[k] for k, e in enumerate(EN)}, opp_id=int(O), league=g.league, season=g.season,
                     date=g.date, has_tracking=bool(g.has_tracking), **{f"us_{e}": us[k] for k, e in enumerate(EN)}, **{f"rho_{e}": rho[k] for k, e in enumerate(EN)},
                     **{f"prior_{e}": m[k] for k, e in enumerate(EN)}, n_hist=int(own.match_id.nunique()), opp_n_hist=int(vs.match_id.nunique()))
            out.append(r)
    return pd.DataFrame(out)


KS, KAPPA = 1.0, 3.0      # setting '1113': shrinkage of the usual share = 1 match's worth, of the opponent factor = 3 matches' worth
SETTING = "1113"


def expected_1113(att, games, rows=None):
    """Setting '1113'. Expected shares for the team-matches of games (or only for rows)."""
    C = match_counts(att); G = games.set_index("match_id")
    C["day"] = pd.to_datetime(C.match_id.map(G.date)).to_numpy().astype("datetime64[D]").astype(np.int64); C["league"] = C.match_id.map(G.league)
    Yh = C[[f"n_{e}" for e in EN]].to_numpy(float) / C.N.to_numpy(float)[:, None]
    hday, hteam, hopp, hlg = C.day.to_numpy(), C.team_id.to_numpy(), C.opp_id.to_numpy(), C.league.to_numpy()
    def mean_prior(d, lg):
        pr = (hday < d) & (hlg == lg)
        if not pr.any(): pr = hday < d
        return Yh[pr].mean(0) if pr.any() else np.full(5, np.nan)
    def usual(d, lg, team):
        M = mean_prior(d, lg); h = (hday < d) & (hteam == team); w = 0.5 ** ((d - hday[h]) / HALF)
        return (w @ Yh[h] + KS * M) / (w.sum() + KS), M, int(h.sum())
    Uh = np.array([usual(hday[j], hlg[j], hteam[j])[0] for j in range(len(C))]) if len(C) else np.zeros((0, 5))   # usual share before that match, for each history row
    hasu = ~np.isnan(Uh[:, 0]) if len(C) else np.zeros(0, bool)
    want = None if rows is None else set(map(tuple, rows)); out = []
    for g in games.itertuples():
        d = np.datetime64(pd.Timestamp(g.date).date(), "D").astype(np.int64)
        for T, O in ((g.home_team_id, g.away_team_id), (g.away_team_id, g.home_team_id)):
            if want is not None and (g.match_id, T) not in want: continue
            U, M, nA = usual(d, g.league, T)
            h = (hday < d) & (hopp == O) & hasu; w = 0.5 ** ((d - hday[h]) / HALF)
            R = (w @ Yh[h] + KAPPA * M) / (w @ Uh[h] + KAPPA * M)
            es = U * R; es = es / es.sum()
            out.append(dict(match_id=g.match_id, team_id=int(T), **{f"es_{e}": es[k] for k, e in enumerate(EN)}, opp_id=int(O), league=g.league, season=g.season,
                            date=g.date, has_tracking=bool(g.has_tracking), **{f"us_{e}": U[k] for k, e in enumerate(EN)}, **{f"rho_{e}": R[k] for k, e in enumerate(EN)},
                            **{f"prior_{e}": M[k] for k, e in enumerate(EN)}, n_hist=nA, opp_n_hist=int(h.sum())))
    return pd.DataFrame(out)


def compute(att, games, rows=None):
    return expected_1113(att, games, rows) if SETTING == "1113" else expected(att, games, rows)


def check(v, E, att, games, seed=0):
    """Same metrics as the earlier phase-share test (in %p): per-phase MAE, MSE and correlation, improvement rate (formula vs usual, formula vs league mean), paired bootstrap over matches with 1000 resamples."""
    C = match_counts(att); NC = [f"n_{e}" for e in EN]
    Y = C.assign(**{f"y_{e}": C[f"n_{e}"] / C.N for e in EN})[["match_id", "team_id"] + [f"y_{e}" for e in EN]]
    D = E.merge(Y, on=["match_id", "team_id"], how="inner"); res = []
    for s in (2025, 2026):
        d = D[(D.season == s) & D[f"es_{EN[0]}"].notna()]
        Yv = d[[f"y_{e}" for e in EN]].to_numpy() * 100; P = {"league": d[[f"prior_{e}" for e in EN]].to_numpy() * 100,
                                                              "usual": d[[f"us_{e}" for e in EN]].to_numpy() * 100, "formula": d[[f"es_{e}" for e in EN]].to_numpy() * 100}
        for k, e in enumerate(EN + ["mean5"]):
            if e == "mean5":
                r = {c: np.mean([x[c] for x in res[-5:]]) for c in res[-1] if c not in ("phase", "season")}
            else:
                y = Yv[:, k]; r = dict(actual_mean=y.mean(), actual_sd=y.std(ddof=1))
                for nm, A in P.items(): r[f"mae_{nm}"] = np.abs(A[:, k] - y).mean(); r[f"mse_{nm}"] = ((A[:, k] - y) ** 2).mean()
                r["r_usual"] = np.corrcoef(y, P["usual"][:, k])[0, 1]; r["r_formula"] = np.corrcoef(y, P["formula"][:, k])[0, 1]
            r["imp_vs_usual"] = 1 - r["mse_formula"] / r["mse_usual"]; r["imp_vs_league"] = 1 - r["mse_formula"] / r["mse_league"]
            r.update(phase=e, season=s, n=len(d)); res.append(r)
        se_f = ((P["formula"] - Yv) ** 2).sum(1); se_u = ((P["usual"] - Yv) ** 2).sum(1)
        b = pd.DataFrame(dict(m=d.match_id.to_numpy(), f=se_f, u=se_u, n=1)).groupby("m").sum(); f_, u_, n_ = b.f.to_numpy(), b.u.to_numpy(), b.n.to_numpy()
        rng = np.random.default_rng(seed); imp = []
        for _ in range(1000):
            ix = rng.integers(0, len(b), len(b)); imp.append(1 - f_[ix].sum() / u_[ix].sum())
        res[-1].update(boot_imp_lo=float(np.percentile(imp, 2.5)), boot_imp_hi=float(np.percentile(imp, 97.5)), n_match=len(b))
    R = pd.DataFrame(res); R.to_csv(f"{CK}/exp_share_check_{v}{'' if SETTING == '1113' else '_v45d'}.csv", index=False)
    pd.set_option("display.width", 250)
    print(R[["season", "phase", "n", "actual_mean", "mae_league", "mae_usual", "mae_formula", "r_usual", "r_formula", "imp_vs_usual", "imp_vs_league"]].round(3).to_string(index=False))
    for s in (2025, 2026):
        x = R[(R.season == s) & (R.phase == "mean5")].iloc[0]; print(f"{s} 부트스트랩(5개 MSE 합) 개선률 식 vs 평소 [{x.boot_imp_lo:.1%}, {x.boot_imp_hi:.1%}] · 경기 {int(x.n_match)}")
    # leakage test: do the values of the target match stay the same when all phases of its attempts are changed (to build-up)?
    rng = np.random.default_rng(seed); pick = E[E.has_tracking & E.es_bu.notna()].sample(20, random_state=seed)
    same = 0
    for r in pick.itertuples():
        a2 = att.copy(); a2.loc[a2.match_id == r.match_id, "phase_code"] = 0
        e1 = compute(att, games, [(r.match_id, r.team_id)]); e2 = compute(a2, games, [(r.match_id, r.team_id)])
        cols = [c for c in e1.columns if c.startswith(("es_", "us_", "rho_", "prior_"))]
        same += int(np.allclose(e1[cols].to_numpy(float), e2[cols].to_numpy(float), equal_nan=True))
    print(f"누수 검사: 대상 경기 시도를 모두 빌드업으로 바꿔도 값이 그대로인 팀-경기 {same}/20")
    return R


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--variant", required=True, choices=list(FILES)); ap.add_argument("--setting", default="1113", choices=["1113", "v45d"])
    ap.add_argument("--check", action="store_true"); a = ap.parse_args(); SETTING = a.setting
    games = pd.read_parquet(f"{OUT}/games.parquet")
    att = pd.read_parquet(f"{OUT}/{FILES[a.variant]}.parquet", columns=["match_id", "team_id", "opp_id", "phase_code", "outcome"])
    E = compute(att, games); name = f"exp_share_{a.variant}{'' if SETTING == '1113' else '_v45d'}"; E.to_parquet(f"{OUT}/{name}.parquet", index=False)
    print(f"{name} (설정 {SETTING}): 팀-경기 {len(E)} · NaN(개막일) {int(E.es_bu.isna().sum())} · 합 = 1 확인 {np.allclose(E[[f'es_{e}' for e in EN]].dropna().sum(1), 1)}")
    print(E[[f"es_{e}" for e in EN] + [f"rho_{e}" for e in EN]].describe().round(3).to_string())
    if a.check: check(a.variant, E, att, games)
