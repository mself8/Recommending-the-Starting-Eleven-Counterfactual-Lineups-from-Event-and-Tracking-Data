"""R² of D (per team-match and per team-season) of the input ablations of train_points_def_abl5.py, beside our model and the three
earlier ablations (match conditions, team records, tracking data): Table 4 of the paper (Ours, w/o match conditions, w/o team
records, w/o tracking data, w/o event data) and the optional rows. Same computation as notrkall_report.py (season()).
Input: pred_test.parquet of points_v3_auxd/{A,B}_aux, points_v3_auxd_abl/{A,B}_{nomc,notr,notrkall[_cpu]} and
points_v3_auxd_abl5/{A,B}_{decay,zones,phases,values,events}. Output: printed table and plan/abl5_result.{md,json}; a run without both
seasons is reported as missing. No training. python abl5_report.py"""
import json, os, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from notrkall_report import season, ABL, PLAN          # noqa: E402
from table3_teamseason import M, MAIN, SE             # noqa: E402

ABL5 = M / "points_v3_auxd_abl5"
RUNS = [("Ours", lambda te: MAIN / f"{te}_aux"),
        ("w/o match conditions", lambda te: ABL / f"{te}_nomc"), ("w/o team records", lambda te: ABL / f"{te}_notr"),
        ("w/o tracking data", lambda te: next((d for d in (ABL / f"{te}_notrkall", ABL / f"{te}_notrkall_cpu") if (d / "result.json").exists()), ABL / f"{te}_notrkall")),
        ("w/o recency weights", lambda te: ABL5 / f"{te}_decay"), ("w/o 12 zones", lambda te: ABL5 / f"{te}_zones"), ("w/o phase split", lambda te: ABL5 / f"{te}_phases"),
        ("w/o value face", lambda te: ABL5 / f"{te}_values"), ("w/o event data", lambda te: ABL5 / f"{te}_events")]
out, md = {}, ["| Model | 2025 TM | 2026 TM | mean TM | 2025 TS | 2026 TS | mean TS |", "|---|---|---|---|---|---|---|"]
for name, d in RUNS:
    dirs = {te: d(te) for te in ("A", "B")}
    S = {SE[te]: season(p) for te, p in dirs.items() if (p / "result.json").exists() and (p / "pred_test.parquet").exists()}
    tm = {s: v["team_match"][5] for s, v in S.items()}; ts = {s: v["team_season_D"] for s, v in S.items()}
    out[name] = dict(seasons=sorted(S), team_match_D=tm, team_season_D=ts,
                     mean_team_match_D=float(np.mean(list(tm.values()))) if len(S) == 2 else None,
                     mean_team_season_D=float(np.mean(list(ts.values()))) if len(S) == 2 else None)
    f = lambda x: "–" if x is None else f"{x:.3f}"          # noqa: E731
    md.append(f"| {name} | {f(tm.get('2025'))} | {f(tm.get('2026'))} | {f(out[name]['mean_team_match_D'])} | {f(ts.get('2025'))} | {f(ts.get('2026'))} | {f(out[name]['mean_team_season_D'])} |")
print("\n".join(md))
json.dump(out, open(PLAN / "abl5_result.json", "w"), indent=1)
open(PLAN / "abl5_result.md", "w").write("# R² of D: our model and its ablations (TM = per team-match, TS = per team-season)\n\n" + "\n".join(md) + "\n")
