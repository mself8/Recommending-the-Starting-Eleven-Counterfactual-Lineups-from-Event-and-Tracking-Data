"""Season files of the final definition (counts, goalkeepers excluded). Match-player rows: seg_* (segment level S7, final time rule), mat_* (match level M2), minutes, position, is_gk, season, match_excluded, has_mat.
Goalkeeper rows are 0. Rows of excluded matches are included and flagged by match_excluded. The data and metrics of Figure 6 come from final_count.py.
Output: player_phase_points/final/{season}.parquet, final/final_summary.csv
"""
import pandas as pd
import build as B
import final_defs as FD
PH = B.PH; FIN = FD.FIN; rows = []
for season in (2024, 2025, 2026):
    s7 = pd.read_parquet(FIN / str(season) / "S7.parquet"); m2 = pd.read_parquet(FIN / str(season) / "M2.parquet"); k = ["match_id", "team_id", "player_id"]
    s7 = s7.rename(columns={f"v_{p}": f"seg_{p}" for p in PH}); m2 = m2.rename(columns={f"v_{p}": f"mat_{p}" for p in PH})[k + [f"mat_{p}" for p in PH] + ["has_mat"]]
    out = s7[k + ["minutes", "position", "is_gk", "season", "match_excluded"] + [f"seg_{p}" for p in PH]].merge(m2, on=k, how="left")
    for p in PH: out.loc[out.is_gk.astype(bool), [f"seg_{p}", f"mat_{p}"]] = 0.0
    out.to_parquet(FIN / f"{season}.parquet", index=False)
    drop = pd.read_parquet(FIN / str(season) / "S7_drops.parquet"); rows.append(dict(season=season, n_rows=len(out), n_matches=out.match_id.nunique(), drop_share_seg=float(drop.pts_dropped.sum() / drop.pts_team.sum())))
pd.DataFrame(rows).to_csv(FIN / "final_summary.csv", index=False); print(pd.DataFrame(rows).to_string(index=False))
