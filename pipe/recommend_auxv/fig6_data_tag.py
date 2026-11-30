"""Data of Figure 6 (the figure itself is not drawn): the method of fig6_v8.py (for each match a prediction from the record before it, with the
team conditions, per 90; for each player the two seasons averaged with minutes as weights; 586 players with at least 900 minutes in a season),
applied to every cell of this version (VAEP version: 5 attacking; defence version: 5 attacking + 5 defending). The statistics use the definitions
of fig6_v8_stats.json (median, median per position group, groups and positions of the top 50, and for each pair of cells the Spearman correlation,
the count above the median in both and the count in the top 25% in both), for every cell and every pair.
Run: AUXTAG=auxd python3 fig6_data_tag.py [output folder]   (output: figures/data_<TAG>/fig6_players_all.csv, fig6_stats_all.json)
"""
import repo_paths as RP
import itertools
import json
import os
import sys
from pathlib import Path

import pandas as pd

TAG = os.environ.get("AUXTAG", "auxd"); PRED = {"auxv": "pred_vaep", "auxd": "pred_auxd"}[TAG]
FIN = f"{RP.DATA}/pipe/player_phase_points/final/fig6_players_{{}}.csv"; PR = f"{RP.DATA}/pipe/player_phase_points/{PRED}/season_{{}}.csv"
OUTD = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(f"{RP.REPO}/figures/data_{TAG}")
NM = {"bu": "build-up", "cr": "create", "fin": "finish", "tr": "transition", "sp": "set play", "hb": "high block", "mb": "medium block", "lb": "low block", "dt": "defending transition", "ds": "defending set play"}
parts = []
for season in (2025, 2026):
    d = pd.read_csv(FIN.format(season)).drop(columns=["minutes"]).merge(pd.read_csv(PR.format(season)), on="player_id", how="inner"); d["season"] = season; parts.append(d)
A = pd.concat(parts, ignore_index=True); C = [p for p in NM if f"m_{p}" in A.columns]; rows = []
for pid, g in A.groupby("player_id"):
    w = g.minutes / g.minutes.sum(); top = g.sort_values("minutes", ascending=False).iloc[0]
    rows.append(dict(player_id=int(pid), name_ko=top.name_ko, grp=top.grp, pos=top.pos, minutes=float(g.minutes.sum()), n_seasons=len(g), **{f"m_{c}": float((g[f"m_{c}"] * w).sum()) for c in C}))
F = pd.DataFrame(rows).set_index("player_id"); assert len(F) == 586 and F.grp.isin(["FW", "MF", "DF"]).all()
top = {NM[p]: {k: int(v) for k, v in F.nlargest(50, "m_" + p).grp.value_counts().reindex(["DF", "MF", "FW"], fill_value=0).items()} for p in C}
top_pos = {NM[p]: F.nlargest(50, "m_" + p).pos.value_counts().to_dict() for p in C}
pair = {}
for a, b in itertools.combinations(C, 2):
    x, y = F["m_" + a], F["m_" + b]; hx, hy = x > x.median(), y > y.median(); qx, qy = x > x.quantile(0.75), y > y.quantile(0.75)
    pair[f"{NM[a]}-{NM[b]}"] = dict(spearman=round(float(x.corr(y, method="spearman")), 2), high_high=int((hx & hy).sum()), both_top_quarter=int((qx & qy).sum()))
S = dict(model=TAG, cells=[NM[p] for p in C], n=int(len(F)), groups=F.grp.value_counts().to_dict(), median={NM[p]: round(float(F["m_" + p].median()), 2) for p in C}, group_median={NM[p]: F.groupby("grp")["m_" + p].median().round(2).to_dict() for p in C},
         top50_group=top, top50_position=top_pos, pairs=pair, note="fig6_v8과 같은 정의, 모든 칸")
OUTD.mkdir(parents=True, exist_ok=True); json.dump(S, open(OUTD / "fig6_stats_all.json", "w"), ensure_ascii=False, indent=1)
F[["name_ko", "grp", "pos", "minutes", "n_seasons"] + [f"m_{c}" for c in C]].round(4).to_csv(OUTD / "fig6_players_all.csv"); print("저장", OUTD, "칸", C)
