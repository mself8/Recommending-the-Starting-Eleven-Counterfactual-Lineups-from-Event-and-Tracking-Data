"""Opponent pressing tendency (pre-match information): from the lists of strong-pressure situations of the pressure detector (<PRESS_ROOT>/out/press; definition: the first moment the pressure intensity on the ball carrier exceeds 0.9; read only),
counts for every team-match the strong-pressure situations the team created while defending. Pre-match tendency = mean over the team's previous 5 matches before that match date (matches with data, 2024–26).
High-pressing match = the team-match's number of situations is at or above the top third (67th percentile) of that season's team-match distribution.
Output: figures/data/press_team_match_morning.csv (situations per team-match, high-pressing flag), function tendency()
"""
import repo_paths as RP
import glob
from functools import lru_cache

import numpy as np
import pandas as pd

import fc


@lru_cache(None)
def table():
    rows = []
    for f in sorted(glob.glob(f"{RP.PRESS_ROOT}/out/press/*.parquet")):
        d = pd.read_parquet(f)
        if not len(d) or "def_team" not in d.columns: continue                 # a file without situations (no tracking etc.) means no data, not 0
        for (m, s, t), n in d.groupby(["match", "season", "def_team"]).size().items(): rows.append(dict(match_id=int(m), season=int(s), team_id=int(t), n_press=int(n)))
    T = pd.DataFrame(rows); g = fc.games(); T["date"] = T.match_id.map(g.date).astype(str).str[:10]
    thr = T.groupby("season").n_press.quantile(2 / 3).to_dict(); T["high"] = T.n_press >= T.season.map(thr)
    T.to_csv(fc.FIGD / "press_team_match_morning.csv", index=False)
    return T, thr


@lru_cache(None)
def _hist():
    T, _ = table(); return {int(t): d.sort_values("date")[["date", "match_id", "n_press", "high"]].to_numpy() for t, d in T.groupby("team_id")}


def prev5(team, date):
    """Previous 5 matches before that date (matches with data): (mean number of situations, number of high-pressing matches, number of matches)."""
    h = _hist().get(int(team))
    if h is None: return np.nan, 0, 0
    d = h[h[:, 0] < date][-5:]
    if not len(d): return np.nan, 0, 0
    return float(np.mean(d[:, 2].astype(float))), int(d[:, 3].astype(bool).sum()), len(d)


if __name__ == "__main__":
    T, thr = table()
    print(f"팀-경기 {len(T)} · 시즌별 경기 수 {T.groupby('season').match_id.nunique().to_dict()} · 높은 압박 기준(67번째 백분위수) {thr} · 평균 {T.n_press.mean():.0f}")
