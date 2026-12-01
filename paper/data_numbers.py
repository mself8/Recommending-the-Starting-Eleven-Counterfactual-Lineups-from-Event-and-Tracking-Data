"""Data numbers of the paper that come straight from the label tables (Table A1, Table 1, Appendix A and Section 3).
Added for the code release; each number is computed as the label steps and the manuscript define it:
  Table A1   per season and league: matches (games.parquet), tracked matches (matches with phase points), team-matches (rows of
             points_clear), possessions (sum of n_poss), players (players with minutes in a tracked match); 2024-25 total.
  Table 1    mean phase points per team-match in 2024-25 (P_bu ... P_sp of points_clear) and their sum.
  The paper prints Table A1, Table 1 and the counts of Section 3.1 after the matches the model leaves out (the exclusion list
  exclude_v3.csv of the model root: line-up records and defective tracking): keys table_e1_model and table1_*_model. The keys
  without _model count every tracked match.
  Section 3  the correlation of the points difference D with the npxG difference over the tracked team-matches of 2024-2026
             (as the validity check of pipe/labels/points_eval.py, which writes check/points_validity.csv).
  Section 3  matches with provider phase labels that pass the alignment rule of model/cls2425/ssac_env.good_games_new.
  Appendix A matches left out: line-up records (labels26/exclude_lineup.csv), defective tracking (the model's exclusion list minus
             those), test matches per season (splits.json of the final model), 2026 matches without usable tracking,
             and the date of the last 2026 match, also as printed ("November 8").
  Appendix C 2026 squad players missing from the nationality table (counted as Korean).
  Appendix E team-seasons of each test season.
python paper/data_numbers.py   (output: printed and <REPO_ROOT>/plan/data_numbers.json)"""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

import repo_paths as RP

PIPE = Path(f"{RP.DATA}/pipe"); LAB = PIPE / "labels26"; A26 = PIPE / "ingest26" / "a26_merged"
ROOT = PIPE / "model" / "points_v3" / "root"; RUN = PIPE / "model" / "points_v3_auxd"
ALIGN = Path(f"{RP.DATA}/cls2425/out/tracking/sc_rep/val/align.parquet")
BIO = PIPE / "recommend" / "nationality" / "player_bio_aug_20261119_v2.parquet"
PH = ["bu", "cr", "fin", "tr", "sp"]


def table_e1(P, G, L):
    rows = {}
    def one(g, p):
        return dict(matches=int(g.match_id.nunique()), tracked=int(p.match_id.nunique()), team_matches=int(len(p)), possessions=int(p.n_poss.sum()),
                    players=int(L[L.match_id.isin(p.match_id) & (L.minutes > 0)].player_id.nunique()))
    for s in (2024, 2025, 2026):
        for lg in ("K-LEAGUE1", "K-LEAGUE2"):
            rows[f"{s} {lg}"] = one(G[(G.season == s) & (G.league == lg)], P[(P.season == s) & (P.league == lg)])
    rows["2024-25 total"] = one(G[G.season.isin([2024, 2025])], P[P.season.isin([2024, 2025])])
    return rows


def main():
    P = pd.read_parquet(LAB / "points_clear.parquet"); G = pd.read_parquet(LAB / "games.parquet"); L = pd.read_parquet(LAB / "lineups.parquet")
    PM = P[~P.match_id.isin(set(pd.read_csv(ROOT / "exclude_v3.csv").match_id.astype(int)))]   # the matches the model uses
    out = {"table_e1": table_e1(P, G, L), "table_e1_model": table_e1(PM, G, L)}
    for tag, Q in (("", P), ("_model", PM)):
        Q25 = Q[Q.season.isin([2024, 2025])]
        means = {e: float(Q25[f"P_{e}"].mean()) for e in PH}
        out[f"table1_mean_points_2024_25{tag}"] = means; out[f"table1_mean_total_2024_25{tag}"] = float(sum(means.values()))
    # D against the npxG difference (tracked team-matches of 2024-2026)
    nx = pd.read_parquet(A26 / "ssac27_xg" / "team_npxg.parquet", columns=["game_id", "team_id", "npxg"]).rename(columns={"game_id": "match_id"})
    V = P.merge(nx, on=["match_id", "team_id"], how="left").merge(nx.rename(columns={"team_id": "opp_id", "npxg": "npxg_opp"}), on=["match_id", "opp_id"], how="left")
    out["r_D_npxg_diff"] = dict(n_team_matches=int(len(V)), r=float(np.corrcoef(V.D.astype(float), (V.npxg - V.npxg_opp).astype(float))[0, 1]))
    # matches with provider phase labels passing the alignment rule
    A = pd.read_parquet(ALIGN); A["good"] = (A.ball_err < 2.5) & (A.player_err < 1.5) & (A.n_map >= 30)
    g = A.groupby("gid").agg(n=("period", "size"), good=("good", "all"), season=("season", "first")); g = g[(g.n == 2) & g.good & g.season.isin([2024, 2025, 2026])]
    out["phase_labelled_matches"] = dict(total=int(len(g)), by_season={int(k): int(v) for k, v in g.season.value_counts().sort_index().items()})
    # matches left out (Appendix A)
    E = pd.read_csv(LAB / "exclude_lineup.csv"); X = pd.read_csv(ROOT / "exclude_v3.csv"); tracked = set(P.match_id); season = G.set_index("match_id").season
    out["excluded_lineup_by_season"] = {int(k): int(v) for k, v in E.season.value_counts().sort_index().items()}
    dt = [m for m in X.match_id if m not in set(E.match_id) and m in tracked]
    out["excluded_tracking_by_season"] = {int(k): int(v) for k, v in season.reindex(dt).value_counts().sort_index().items()}
    out["test_matches"] = {s: len(json.load(open(RUN / f"{te}_aux" / "splits.json"))["test"]) for te, s in (("A", 2025), ("B", 2026))}
    for lg in ("K-LEAGUE1", "K-LEAGUE2"):
        out[f"left_out_2026_{lg}"] = int(G[(G.season == 2026) & (G.league == lg)].match_id.nunique() - P[(P.season == 2026) & (P.league == lg)].match_id.nunique())
    out["last_2026_match_date"] = str(pd.to_datetime(G[G.season == 2026].date).max().date())
    last = pd.to_datetime(G[G.season == 2026].date).max(); out["last_2026_match_date_us"] = f"{last:%B} {last.day}"
    # team-seasons of the test seasons (Appendix E)
    out["test_team_seasons"] = {}
    for te, s in (("A", 2025), ("B", 2026)):
        T = pd.read_parquet(RUN / f"{te}_aux" / "pred_test.parquet", columns=["match_id", "team_id"]); out["test_team_seasons"][s] = int(T.team_id.nunique())
    # 2026 squad players without a nationality entry (Appendix C.4)
    ga = pd.read_csv(A26 / "vaep_all" / "games.csv"); ga = ga[ga.season == 2026]; pl = pd.read_csv(A26 / "vaep_all" / "players.csv"); pl = pl[pl.game_id.isin(ga.game_id)]
    known = set(pd.read_parquet(BIO).pid.astype(int)); out["players_2026_without_nationality"] = int(pl.loc[~pl.player_id.isin(known), "player_id"].nunique())
    print(json.dumps(out, indent=1))
    d = Path(f"{RP.REPO}/plan"); d.mkdir(parents=True, exist_ok=True); json.dump(out, open(d / "data_numbers.json", "w"), indent=1)


if __name__ == "__main__":
    main()
