"""Step 4: team terms (pre-match values for each team-match).

Elo: World Football Elo on win/draw/loss (carries over the definition elo(K=30, reset=False, margin=True, H=100) of the earlier Elo script).
  Expected score = 1 / (1 + 10^(−(R_home + 100 − R_away)/400)), update = K × goal-difference weight × (result − expected), goal-difference weight = 1 (1 goal or less), 1.5 (2 goals), (11 + goal difference)/8 (3 goals or more).
  Accumulated from the first match of 2021. A new team starts at the mean of the existing teams of its league (1500 if none). No reset at promotion or relegation.
  Match tables: 2021–25 = <LEGACY_ROOT>/vaep/output/games.csv, 2026 = new_raw (games.parquet). All matches on the same day use the ratings before that day's update (same-day matches are never used as history).
  elo_diff = the team's pre-match rating − the opponent's pre-match rating (the home advantage of 100 is not included; home status is in the home column).
Team terms (only attempts of tracking matches on dates before the target match date):
  past success rate sr_<phase> = (Σ w·success + n0·μ) / (Σ w·(success + failure) + n0)
  the opponent's past stop rate opp_stop_<phase> = share of failures among the attempts of that phase that the opponent defended = (Σ w·failure + n0·(1 − μ)) / (Σ w·(success + failure) + n0)
  Only successes and failures are counted (interrupted, settled, recycled and unknown excluded = same definition as the training target).
  w = 0.5^(days elapsed/45) (half-life of 45 days), n0 = 20 (20 pseudo-observations), μ = success rate of that phase in the target match's league (all attempts before the target date, unweighted).
  Only this form is used; a form that accumulates from 2024 is not computed.
  If the league has no earlier attempts to compute μ from, both leagues together; if there are none at all, NaN (matches on the 2024 opening day).
Outputs: <DATA_ROOT>/pipe/labels/team_terms.parquet (smooth variant: team_terms_smooth.parquet), elo.parquet (pre-match ratings for each match)
python team_terms.py [--variant raw|smooth]
"""
import repo_paths as RP
import sys; sys.path.insert(0, f"{RP.REPO}/pipe/ingest26/labels_ctrl")
import argparse, os
import numpy as np, pandas as pd

OUT = f"{RP.DATA}/pipe/labels26/control_add_new"
PH = ["빌드업", "창출", "마무리", "전환", "세트피스"]; EN = ["bu", "cr", "fin", "tr", "sp"]
HALF, N0, K_ELO, H_ELO = 45.0, 20.0, 30.0, 100.0


def elo_games():
    """Results table of the K League 1 and 2 matches of 2021–26 (match_id, date (Korea), league_id, home, away, hs, as)."""
    G = pd.read_csv(f"{RP.LEGACY_ROOT}/vaep/output/games.csv")
    G["date"] = pd.to_datetime(G.game_date, utc=True).dt.tz_convert("Asia/Seoul").dt.strftime("%Y-%m-%d")
    A = G.rename(columns={"game_id": "match_id", "competition_id": "comp", "home_score": "hs", "away_score": "as_"})[["match_id", "date", "comp", "home_team_id", "away_team_id", "hs", "as_"]]
    N = pd.read_parquet(f"{OUT}/games.parquet")
    N = N.assign(comp=np.where(N.league == "K-LEAGUE1", 587, 588), hs=N.home_score, as_=N.away_score)[["match_id", "date", "comp", "home_team_id", "away_team_id", "hs", "as_", "season"]]
    # 2024–25 is in both tables → check that scores and teams agree, and use games.csv. 2026 only from new_raw.
    chk = A.merge(N, on="match_id", suffixes=("", "_n"))
    bad = chk[(chk.home_team_id != chk.home_team_id_n) | (chk.away_team_id != chk.away_team_id_n) | (chk.hs != chk.hs_n) | (chk.as_ != chk.as__n)]
    E = pd.concat([A, N[N.season == 2026].drop(columns="season")], ignore_index=True).sort_values(["date", "match_id"]).reset_index(drop=True)
    return E, len(chk), bad


def elo(E, K=K_ELO, H=H_ELO, margin=True):
    """Matches on the same day are computed from the ratings before that day's update, and all updates are applied together at the end of the day. Returns: match_id → (home pre-match, away pre-match)."""
    r, lg, pre = {}, {}, {}
    for d, day in E.groupby("date", sort=True):
        for row in day.itertuples(index=False):
            for t in (row.home_team_id, row.away_team_id):
                if t not in r: r[t] = 1500.0 if not lg else float(np.mean([r[u] for u in r if lg.get(u) == row.comp] or [1500.0]))
        for row in day.itertuples(index=False): lg[row.home_team_id] = row.comp; lg[row.away_team_id] = row.comp
        upd = []
        for row in day.itertuples(index=False):
            h, a = row.home_team_id, row.away_team_id; pre[row.match_id] = (r[h], r[a])
            if pd.isna(row.hs) or pd.isna(row.as_): continue
            e = 1 / (1 + 10 ** (-(r[h] - r[a] + H) / 400)); gd = row.hs - row.as_; s = 1.0 if gd > 0 else (0.0 if gd < 0 else 0.5)
            q = abs(gd); m = (1.0 if q <= 1 else (1.5 if q == 2 else (11 + q) / 8)) if margin else 1.0
            upd.append((h, a, K * m * (s - e)))
        for h, a, dl in upd: r[h] += dl; r[a] -= dl
    return pre


def per_match_counts(att):
    """Number of successes and of (successes + failures) per match, attacking team and phase."""
    a = att[att.outcome.isin(["success", "failure"])]
    c = a.assign(s=(a.outcome == "success").astype(int), n=1).groupby(["match_id", "team_id", "opp_id", "phase_code"])[["s", "n"]].sum().reset_index()
    return c


def team_terms(att, games, pre):
    C = per_match_counts(att); D = games.set_index("match_id").date
    C["date"] = pd.to_datetime(C.match_id.map(D)); C["league"] = C.match_id.map(games.set_index("match_id").league)
    rows = []
    # prior μ per league and phase (accumulated before the date): sums per date
    lgp = C.groupby(["league", "phase_code", "date"])[["s", "n"]].sum().reset_index()
    allp = C.groupby(["phase_code", "date"])[["s", "n"]].sum().reset_index()
    for g in games.itertuples():
        D0 = pd.Timestamp(g.date)
        for T, O, hm in ((g.home_team_id, g.away_team_id, True), (g.away_team_id, g.home_team_id, False)):
            r = dict(match_id=g.match_id, team_id=int(T), opp_id=int(O), league=g.league, season=g.season, date=g.date, home=hm, has_tracking=bool(g.has_tracking))
            ph, pa = pre.get(g.match_id, (np.nan, np.nan))
            r["elo_team"], r["elo_opp"] = (ph, pa) if hm else (pa, ph); r["elo_diff"] = r["elo_team"] - r["elo_opp"]
            own = C[(C.team_id == T) & (C.date < D0)]; agn = C[(C.opp_id == O) & (C.date < D0)]
            for k, en in enumerate(EN):
                q = lgp[(lgp.league == g.league) & (lgp.phase_code == k) & (lgp.date < D0)]
                if q.n.sum() == 0: q = allp[(allp.phase_code == k) & (allp.date < D0)]
                mu = q.s.sum() / q.n.sum() if q.n.sum() > 0 else np.nan
                r[f"prior_{en}"] = mu; r[f"n_prior_{en}"] = int(q.n.sum())
                o = own[own.phase_code == k]; a_ = agn[agn.phase_code == k]
                wo = 0.5 ** ((D0 - o.date).dt.days.to_numpy() / HALF); wa = 0.5 ** ((D0 - a_.date).dt.days.to_numpy() / HALF)
                S, N = float((wo * o.s).sum()), float((wo * o.n).sum()); F, M = float((wa * (a_.n - a_.s)).sum()), float((wa * a_.n).sum())
                r[f"sr_{en}"] = (S + N0 * mu) / (N + N0); r[f"opp_stop_{en}"] = (F + N0 * (1 - mu)) / (M + N0)
                r[f"n_hist_{en}"] = round(N, 3); r[f"opp_n_hist_{en}"] = round(M, 3)
            r["n_games_hist"] = int(own.match_id.nunique()); r["opp_n_games_hist"] = int(agn.match_id.nunique())
            rows.append(r)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--variant", default="raw", choices=["raw", "smooth", "merge", "clear"]); a = ap.parse_args()
    E, n_both, bad = elo_games(); pre = elo(E)
    print(f"Elo 경기표 {len(E)}경기({E.date.min()}~{E.date.max()}) · 2024–25 두 표 대조 {n_both}경기 중 불일치 {len(bad)}")
    pd.DataFrame([(g, h, w) for g, (h, w) in pre.items()], columns=["match_id", "elo_home_pre", "elo_away_pre"]).merge(E, on="match_id").to_parquet(f"{OUT}/elo.parquet", index=False)
    games = pd.read_parquet(f"{OUT}/games.parquet")
    att = pd.read_parquet(f"{OUT}/{ {'raw': 'attempts', 'smooth': 'attempts_smooth', 'merge': 'attempts_merge', 'clear': 'attempts_clear'}[a.variant] }.parquet", columns=["match_id", "team_id", "opp_id", "phase_code", "outcome"])
    TT = team_terms(att, games, pre)
    name = {"raw": "team_terms", "smooth": "team_terms_smooth", "merge": "team_terms_merge", "clear": "team_terms_clear"}[a.variant]; TT.to_parquet(f"{OUT}/{name}.parquet", index=False)
    print(f"{name} 팀-경기 {len(TT)} · Elo 없음 {int(TT.elo_diff.isna().sum())} · 사전값 없음(개막일) {int(TT.prior_bu.isna().sum())}")
    print(TT[[f"sr_{e}" for e in EN] + [f"opp_stop_{e}" for e in EN] + ["elo_diff"]].describe().round(3).to_string())
