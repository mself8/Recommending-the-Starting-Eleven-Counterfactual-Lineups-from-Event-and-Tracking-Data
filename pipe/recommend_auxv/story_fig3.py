"""Figure 3 (Gangwon v Anyang, 2026-03-15, with Jeju and Incheon as hypothetical opponents) with the player auxiliary model. Same rule as
fig3a_v5_data.py: the eleven recommended against the actual opponent Anyang is fixed and only the opponent changes, giving the expected points.
The recommendation is redone with the new model's scorer; constants, nationalities and habits are unchanged.
Output: figures/data_aux/story_fig3.json (+ fig3a_mu.csv)"""
import auxfc                                                                   # noqa: F401
import json

import numpy as np
import pandas as pd
import torch

import fc
import opp_swap as OS
import opp_analyze as OA
from recsys import recommend

M, T = 219079, 4643
OPPS = [4654, 4641, 4646]
torch.set_num_threads(8)
OLDMU = pd.read_csv(auxfc.FIGD_OLD / "fig3a_v5_mu.csv").set_index("opp_id"); OLDX = pd.read_csv(auxfc.FIGD_OLD / "fig3a_v5_xi_positions.csv")
cr = fc.crow("B")[(M, T)]; r = dict(match_id=M, team_id=T, opp_id=int(cr.opp_id), date=str(cr.date)[:10], pool=list(cr.pool)); B = OS.build("B"); sD = fc.sD("B"); const = {**fc.const(), **{k: int(fc.const()[k]) for k in ("topk", "fcap", "max_iter")}}
print("Fz 점검", B["chk"], "| s_D", round(sD, 3))
recs, css = {}, {}
for o in OPPS:
    cs = OA.scorer_for(B, r, o, sD); css[o] = cs; res = recommend(cr, cs, fc.ctx("B"), const, fc.ctx("B")["LIB"]); recs[o] = res
    print(f"상대 {fc.tname(o)}: 추천 {fc.lab(res['G'])} " + " · ".join(fc.roman(int(p), M) for p in res["rec"]))
xi = [int(p) for p in recs[4654]["rec"]]; oldxi = [int(p) for p in OLDX.player_id]; same_old = set(xi) == set(oldxi)
rows = []
for nm, XI in (("새 추천", xi), ("옛 추천(원고 11명)", oldxi)):
    for o in OPPS:
        cs = css[o]; mA, mB = cs.mu(np.asarray([[cs.idx[p] for p in XI]])); A = mA.mean(0)[0].numpy(); Bm = mB.mean(0)[0].numpy()
        rows.append(dict(xi=nm, opp_id=o, opp=fc.tname(o), actual=o == 4654, **{f"us_{c}": round(float(v), 3) for c, v in zip(fc.PC, A)}, **{f"opp_{c}": round(float(v), 3) for c, v in zip(fc.PC, Bm)}, us_total=round(float(A.sum()), 3), opp_total=round(float(Bm.sum()), 3), D=round(float(A.sum() - Bm.sum()), 3)))
Z = pd.DataFrame(rows); pd.set_option("display.width", 250); print(Z.to_string(index=False)); Z.to_csv(fc.FIGD / "fig3a_mu.csv", index=False)
print("원고(아침 판):", OLDMU[["us_cr", "opp_cr", "us_total", "opp_total", "D"]].round(2).to_string())
print("11명이 원고와 같은가:", same_old, "| 안양 추천 = 제주 추천:", set(recs[4654]["rec"]) == set(recs[4641]["rec"]), "· 안양 = 인천:", set(recs[4654]["rec"]) == set(recs[4646]["rec"]), "| 원고 추천에서 빠진 선수:", [fc.roman(p, M) for p in oldxi if p not in xi], "새로 든 선수:", [fc.roman(p, M) for p in xi if p not in oldxi])
# slots (formation and places)
P = [];  slot = dict(recs[4654]["slot"])
for p in xi: k, l = slot.get(p, (-1, 1)); P.append(dict(player=fc.roman(p, M), pos=fc.pos_of(M, p, 2026), line=int(k), lane=int(l), shape=fc.lab(recs[4654]["G"])))
print(pd.DataFrame(P).sort_values(["line", "lane"]).to_string(index=False)); pd.DataFrame(P).to_csv(fc.FIGD / "fig3a_xi.csv", index=False)
# shared conditions: does the create score differ by opponent, what Anyang's medium block concedes (opponent cr), etc.
json.dump(dict(same_xi_as_manuscript=same_old, rec_shape=fc.lab(recs[4654]["G"]), rec_shape_jeju=fc.lab(recs[4641]["G"]), rec_shape_incheon=fc.lab(recs[4646]["G"]), anyang_eq_jeju=set(recs[4654]["rec"]) == set(recs[4641]["rec"]), anyang_eq_incheon=set(recs[4654]["rec"]) == set(recs[4646]["rec"]),
               rows=rows, old=OLDMU.reset_index().to_dict("records")), open(fc.FIGD / "story_fig3.json", "w"), ensure_ascii=False, indent=1, default=float)
