"""Table E1, column 'Per team-season': R² of our forecasts after averaging the forecasts and the observed points over each team's
matches in a season, by attacking phase and for the points difference D, mean of the 2025 and 2026 seasons.
Same method as table3_teamseason.py (team-season means of the test team-matches, R² across the team means, then the mean of the
two seasons). Input: the saved test predictions of the final model, <DATA_ROOT>/pipe/model/points_v3_auxd/{A,B}_aux/pred_test.parquet
(columns match_id, team_id, ph, y, model_pre). Output: printed table and <REPO_ROOT>/plan/results_tableD1_teamseason.json.
python pipe/model/tableD1_teamseason.py"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import repo_paths as RP
from table3_teamseason import MAIN, SE, r2

PHASES = ["build-up", "create", "finish", "transition", "set play"]


def season(te):
    P = pd.read_parquet(MAIN / f"{te}_aux" / "pred_test.parquet")
    y = P.pivot_table(index=["match_id", "team_id"], columns="ph", values="y"); p = P.pivot_table(index=["match_id", "team_id"], columns="ph", values="model_pre")
    team = y.index.get_level_values(1)
    out = []
    for c in y.columns:                                                       # one attacking phase: the team's own points in that phase
        g = pd.DataFrame(dict(team=team, y=y[c].to_numpy(), p=p[c].to_numpy())).groupby("team")[["y", "p"]].mean(); out.append(r2(g.y, g.p))
    dif = lambda s: s - (s.groupby(level=0).transform("sum") - s)            # noqa: E731  points difference D of each team-match row
    D, Dm = dif(y.sum(1)), dif(p.sum(1))
    g = pd.DataFrame(dict(team=team, y=D.to_numpy(), p=Dm.to_numpy())).groupby("team")[["y", "p"]].mean(); out.append(r2(g.y, g.p))
    return out, int(team.nunique())


def main():
    res = {SE[te]: season(te) for te in ("A", "B")}
    mean = list(np.mean([res[s][0] for s in res], 0))
    cols = PHASES + ["D"]
    for s in res: print(s, f"({res[s][1]} team-seasons)", " · ".join(f"{x:.3f}" for x in res[s][0]))
    print("mean", " · ".join(f"{x:.3f}" for x in mean))
    out = Path(f"{RP.REPO}/plan"); out.mkdir(parents=True, exist_ok=True)
    json.dump(dict(columns=cols, seasons={s: dict(r2=v[0], n_team_seasons=v[1]) for s, v in res.items()}, mean=mean), open(out / "results_tableD1_teamseason.json", "w"), indent=1)


if __name__ == "__main__":
    main()
