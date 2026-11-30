"""Manuscript v6.15, Section 5.4: reproduces the basis of the strong-team / weak-team sentence, split into halves. fig6_strong_weak_thirds.py (v6.11, thirds) changed to halves.

Strong and weak teams: from labels26/games.parquet, the league points per match of every 2025 and 2026 team-season (team-seasons per league); the median of the 55 team-seasons splits them into a top half and a bottom half.
For every player, the points per match of his team-seasons are averaged over his 2025–26 matches, weighted by minutes played (as in the thirds version); at or above the median = top half, below = bottom half.
Counts in which half the 25 defenders (group DF, 250 players) with the most points prevented in the high block and in the low block (m_hb, m_lb) fall (the counts to reproduce: 22/25 and 20/25).
Also reports whether the result stays the same when the boundary is changed to 'strictly above'.
Run: python paper/fig6_strong_weak_halves.py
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
med = TS.ppg.median()
L = pd.read_parquet(f"{LAB}/lineups.parquet").merge(G[["match_id", "season", "league"]], on="match_id").merge(TS, on=["season", "league", "team_id"])
L = L[L.minutes > 0]
w = (L.assign(x=L.ppg * L.minutes).groupby("player_id")[["x", "minutes"]].sum()); F = F.merge((w.x / w.minutes).rename("tppg"), left_on="player_id", right_index=True, how="left")
F["half"] = np.where(F.tppg >= med, "top", "bottom"); F["half_gt"] = np.where(F.tppg > med, "top", "bottom")
print(f"team-seasons {len(TS)} (2025 {int((TS.season == 2025).sum())}, 2026 {int((TS.season == 2026).sum())}); median {med:.3f}; players without team points {int(F.tppg.isna().sum())}; defenders (DF) {int((F.grp == 'DF').sum())}; players exactly at the median {int((F.tppg == med).sum())}")
for c, lab in (("m_hb", "high block"), ("m_lb", "low block")):
    t = F[F.grp == "DF"].nlargest(25, c); a = F.nlargest(25, c)
    print(f"top 25 defenders, {lab}: halves {t.half.value_counts().to_dict()} | with '>' at the median {t.half_gt.value_counts().to_dict()} | all 586 players: {a.half.value_counts().to_dict()}")
