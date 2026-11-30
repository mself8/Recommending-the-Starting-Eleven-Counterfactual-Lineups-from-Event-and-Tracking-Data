"""From the evalc results (table3_aux), compute the new values of Table 3, the reduced D3/D6 tables and D8, next to the current manuscript values
and the change in ranks. The manuscript values are read from the T3, D8R and REC_SEASON strings of the draft builder (v4.19); that file is not changed.
Output: recommend_aux/evalc/post_eval.json and tables on screen. Reads: table3_aux.{csv,json,_boot.npz}; for comparison, the existing tables
(recommend/evalc/table3_sb.*, table3_grid_m2_b0.5_t0.3_nat2.*)
"""
import repo_paths as RP
import ast
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import aux_tag

EV = aux_tag.EVALC; OLDE = Path(f"{RP.DATA}/pipe/recommend/evalc"); BUILDER = Path(f"{RP.REPO}/paper/build_draft_v4_19.py")
T = pd.read_csv(EV / f"{aux_tag.T3}.csv"); T["season"] = T.season.astype(str); boot = np.load(EV / f"{aux_tag.T3}_boot.npz"); SB = pd.read_csv(OLDE / "table3_sb.csv"); SB["season"] = SB.season.astype(str); OLD = pd.read_csv(OLDE / "table3_grid_m2_b0.5_t0.3_nat2.csv"); OLD["season"] = OLD.season.astype(str)
src = BUILDER.read_text(encoding="utf8"); const = {n: ast.literal_eval(re.search(rf"^{n} = (\{{.*\}})(?:\s+#.*)?$", src, re.M).group(1)) for n in ("T3", "D8R", "REC_SEASON")}
FAM = ["vaepsum", "mins", "teambuilder", "rapm", "linear_notrk", "linear", "higformer", "prop_notrk", "prop"]; LAB = dict(vaepsum="과거 VAEP 합", mins="과거 출전 시간 합", teambuilder="TeamBuilder", rapm="RAPM", linear_notrk="선형(트래킹 제외)", linear="선형", higformer="HIGFormer", prop_notrk="제안(트래킹 제외)", prop="제안 모형")
MCOL = [("ppo", "겹친 선발당 승점"), ("bring_on", "투입"), ("take_off", "아웃"), ("net_move", "순이동"), ("flow", "흐름"), ("overlap", "겹침")]
E = lambda X, f, s, m: X[(X.family == f) & (X.season == s) & (X.metric == m)].est.iloc[0] if len(X[(X.family == f) & (X.season == s) & (X.metric == m)]) else np.nan
CI = lambda X, f, s, m: X[(X.family == f) & (X.season == s) & (X.metric == m)][["lo", "hi"]].iloc[0].tolist() if len(X[(X.family == f) & (X.season == s) & (X.metric == m)]) else (np.nan, np.nan)
fmt = lambda v, m: f"{v:.2f}" if m == "overlap" else f"{v:+.3f}"
num = lambda s: float(s.replace("−", "-").replace("+", ""))
res = {}
# 1) are the baseline rows the same as in the existing table (same dumps, same procedure)?
chk = {}
for f in FAM[:7]:
    d = []
    for s in ("2025", "2026", "avg"):
        for m, _ in MCOL + [("gap_eff", ""), ("gap_minus_plc", ""), ("ppo_plc", "")]:
            a, b = E(T, f, s, m), E(SB, f, s, m); d.append(0.0 if (np.isnan(a) and np.isnan(b)) else abs(a - b))
    chk[f] = float(np.nanmax(d))
res["baseline_max_abs_diff_vs_table3_sb"] = chk
# 2) Table 3: manuscript values (builder T3), set-block version (table3_sb) and new values, mean of the two seasons
rows = []
for f in FAM:
    ms = const["T3"][f]; new = [E(T, f, "avg", m) for m, _ in MCOL]; old_sb = [E(SB, f, "avg", m) for m, _ in MCOL]
    rows.append(dict(family=f, label=LAB[f], manuscript=[num(x) for x in ms], sb=old_sb, new=new, ci={m: CI(T, f, "avg", m) for m, _ in MCOL}))
res["table3"] = rows
def ranks(vals): return (pd.Series(vals).rank(ascending=False, method="min")).fillna(99).astype(int).tolist()     # missing rows (version without tracking not yet run) get 99
mk = {}
for j, (m, nm) in enumerate(MCOL[:5]):
    for tag, key in (("manuscript", "manuscript"), ("new", "new")):
        v = [r[key][j] for r in rows]; r_ = ranks(v); mk[(m, tag)] = {FAM[i]: r_[i] for i in range(9)}
res["table3_ranks"] = {m: {t: mk[(m, t)] for t in ("manuscript", "new")} for m, _ in MCOL[:5]}
# 3) reduced D3/D6 tables (mean of the two seasons; prop, prop_notrk) + per season for reference
dd = {}
for f in ("prop", "prop_notrk"):
    dd[f] = {s: {m: dict(est=E(T, f, s, m), ci=CI(T, f, s, m)) for m in ("gap_eff", "gap_minus_plc", "shuffle_z", "gap_eff_both")} for s in ("2025", "2026", "avg")}
res["d3d6"] = dd
# 4) D8: proposed model minus each row (gap_eff, ppo, flow; avg; paired resamples)
d8 = {}
for f in FAM[:8]:
    d8[f] = {}
    for m in ("gap_eff", "ppo", "flow"):
        kp, ko = f"prop|avg|{m}", f"{f}|avg|{m}"
        if kp in boot and ko in boot:
            b = boot[kp] - boot[ko]; d8[f][m] = dict(est=E(T, "prop", "avg", m) - E(T, f, "avg", m), lo=float(np.nanpercentile(b, 2.5)), hi=float(np.nanpercentile(b, 97.5)))
res["d8"] = d8
json.dump(res, open(EV / aux_tag.POST, "w"), ensure_ascii=False, indent=1, default=float)
print("기준선 행의 기존 표 대비 최대 |차|:", {k: f"{v:.1e}" for k, v in chk.items()})
print("\n[표 3 두 시즌 평균] 원고 → 새 (집합 블록 판은 참고)")
for r in rows: print(f"  {r['label']:>14} " + " | ".join(f"{fmt(a, m)} → {fmt(b, m)}" for (m, _), a, b in zip(MCOL, r["manuscript"], r["new"])))
print("\n순위(클수록 1위; 원고 → 새):")
for m, nm in MCOL[:5]:
    o, n = mk[(m, "manuscript")], mk[(m, "new")]; print(f"  {nm}: " + " · ".join(f"{LAB[f]} {o[f]}→{n[f]}" for f in FAM if (o[f] <= 3 or n[f] <= 3)))
print("\n[D3/D6 축소: 두 시즌 평균과 95% 구간]")
for f in ("prop", "prop_notrk"):
    x = dd[f]["avg"]; print(f"  {LAB[f]}: 격차 효과 {x['gap_eff']['est']:+.3f} [{x['gap_eff']['ci'][0]:+.3f}, {x['gap_eff']['ci'][1]:+.3f}] · 격차 − 플라시보 {x['gap_minus_plc']['est']:+.3f} [{x['gap_minus_plc']['ci'][0]:+.3f}, {x['gap_minus_plc']['ci'][1]:+.3f}] · 셔플 z {x['shuffle_z']['est']:+.2f}")
print("\n[D8 제안 − 각 행 (두 시즌 평균)]")
for f in FAM[:8]: print(f"  {LAB[f]:>14}: " + " | ".join(f"{m} {d8[f][m]['est']:+.3f} [{d8[f][m]['lo']:+.3f}, {d8[f][m]['hi']:+.3f}]" for m in ("gap_eff", "ppo", "flow") if m in d8[f]))
