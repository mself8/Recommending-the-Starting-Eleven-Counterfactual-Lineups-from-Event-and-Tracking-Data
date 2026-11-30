"""Manuscript v6.11, Section 5.4: reproduces the numbers, i.e. the ranks among the 586 players and the 15 and 0, 12 and 1 of the strong-team / weak-team sentence.

Ranks: descending rank in every column of figures/data_auxd/fig6_players_all.csv (586 players, per-90 predictions weighted by minutes played over the two seasons).
Strong and weak teams: from labels26/games.parquet, the league points per match of every 2025 and 2026 team-season (team-seasons per league); the 55 team-seasons are split into thirds (top, middle and bottom third).
For every player, the points per match of his team-seasons are averaged over his 2025–26 matches, weighted by minutes played, and the value decides the third he falls in (boundaries = the tertiles of the team-seasons' points per match).
Counts the 25 defenders (group DF, 250 players) with the most points prevented in the high block and in the low block (m_hb, m_lb) per third (the 15 and 0, 12 and 1 of manuscript v6.11). For reference, the top 25 of all 586 players are reported as well.
Run: python paper/fig6_strong_weak_thirds.py
"""
import repo_paths as RP
import sys
import numpy as np
import pandas as pd
sys.path.insert(0, f"{RP.REPO}/figures")
from names_v7 import get as _name

def name(i):
    try: return _name(int(i))
    except Exception: return str(i)

LAB = f"{RP.DATA}/pipe/labels26"
F = pd.read_csv(f"{RP.REPO}/figures/data_auxd/fig6_players_all.csv"); F["nm"] = F.player_id.map(name)
G = pd.read_parquet(f"{LAB}/games.parquet"); G = G[G.season.isin([2025, 2026])]
rows = []
for r in G.itertuples():
    h, a = r.home_score, r.away_score
    rows += [(r.season, r.league, r.home_team_id, 3 if h > a else 1 if h == a else 0), (r.season, r.league, r.away_team_id, 3 if a > h else 1 if h == a else 0)]
TS = pd.DataFrame(rows, columns=["season", "league", "team_id", "pts"]).groupby(["season", "league", "team_id"]).pts.mean().rename("ppg").reset_index()
q1, q2 = TS.ppg.quantile([1 / 3, 2 / 3]).values
L = pd.read_parquet(f"{LAB}/lineups.parquet").merge(G[["match_id", "season", "league"]], on="match_id").merge(TS, on=["season", "league", "team_id"])
L = L[L.minutes > 0]
w = (L.assign(x=L.ppg * L.minutes).groupby("player_id")[["x", "minutes"]].sum()); F = F.merge((w.x / w.minutes).rename("tppg"), left_on="player_id", right_index=True, how="left")
F["third"] = np.where(F.tppg >= q2, "top", np.where(F.tppg < q1, "bottom", "middle"))
print(f"team-seasons {len(TS)} (2025 {int((TS.season == 2025).sum())}, 2026 {int((TS.season == 2026).sum())}); cut points {q1:.3f} · {q2:.3f}; players without team points {int(F.tppg.isna().sum())}")
R = F[[c for c in F.columns if c.startswith("m_")]].rank(ascending=False, method="min").astype(int)
for who in ("Yazan Al-Arab", "Kim Young-gwon", "Jesse Lingard", "Anderson Oliveira", "Lee Dong-gyeong", "Cesinha"):
    k = F.index[F.nm == who][0]; print(f"{who:18s}", {c: int(R.loc[k, c]) for c in ("m_bu", "m_cr", "m_fin", "m_tr", "m_sp", "m_hb", "m_mb", "m_lb")})
for c, lab in (("m_hb", "high block"), ("m_lb", "low block")):
    t = F[F.grp == "DF"].nlargest(25, c); a = F.nlargest(25, c)
    print(f"top 25 defenders, {lab}: thirds {t.third.value_counts().to_dict()}  (manuscript) | all 586 players: {a.third.value_counts().to_dict()}, DF {int((a.grp == 'DF').sum())}/25")
