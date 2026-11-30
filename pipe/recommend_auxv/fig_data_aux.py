"""Data of Figures 1, 3, 4 and 7 from the player auxiliary model (the data of Figures 5 and 8 come from run_absence.py and story_fig8.py, the
example table of Figure 5 from fig5_data_aux.py). Everything is written anew to figures/data_aux, with the column names of the existing files:
  fig1_cards_morning.csv, fig4_rec_swaps_morning.csv (with three candidates), fig3a_v5_mu.csv, fig3a_v5_xi_positions.csv, fig7_anyang2026_shapes.csv
Run: CUDA_VISIBLE_DEVICES="" nice -n 19 python fig_data_aux.py
"""
import repo_paths as RP
import auxfc                                                                   # noqa: F401
import json
import sys

import numpy as np
import pandas as pd
import torch

import fc
import opp_analyze as OA
import opp_swap as OS
from recsys import recommend

torch.set_num_threads(4); OD = auxfc.FIGD_OLD; A = fc.FIGD
# ── Figure 1 (two cards)
f1 = pd.read_csv(OD / "fig1_cards_morning.csv"); out = []
for row in f1.to_dict("records"):
    att, dfn, dD = fc.swap("A", int(row["match_id"]), 2354, int(row["out_id"]), int(row["in_id"])); new = fc.card_row("", att, dfn, dD); row.update({k: round(float(v), 4) for k, v in new.items()}); row["dD_sD"] = round(dD / fc.sD("A"), 3); out.append(row)
pd.DataFrame(out)[f1.columns].to_csv(A / "fig1_cards_morning.csv", index=False); print("그림 1 카드:", [(r["card"], r["total"]) for r in out])
# ── Figure 4 (three examples: the manuscript's, Gwangju–Anyang, Daegu–Seoul)
S = pd.read_csv(OD / "fig4_rec_swaps_morning.csv"); AL = pd.read_csv(A / "story_alt4.csv")                     # new model values (4,705 pairs)
TOP = pd.read_csv(f"{RP.REPO}/figures/data_aux/fig4_rec_swaps_morning.csv")          # the example pairs are fixed to those of the count version (only the values are new)
pick = lambda nm: next(x for x in TOP.to_dict("records") if nm in x["example"]); c1, c2 = pick("박태준"), pick("라마스")
want = [(165320, 181862, 78025, "원고: 이진현 → 고승범"), (c1["match_id"], c1["out_id"], c1["in_id"], "후보 1: 신창무 → 박태준"), (c2["match_id"], c2["out_id"], c2["in_id"], "후보 2: 정치인 → 라마스")]
rows = []
for m, o, i, nm in want:
    r = AL[(AL.match_id == m) & (AL.out_id == o) & (AL.in_id == i)]
    if not len(r):
        assert m is not None; t = 2354; att, dfn, dD = fc.swap("A", m, t, o, i); L = fc.lineups(); mins = L[L.match_id.map(fc.games().season) == 2025].groupby("player_id").minutes.sum(); x = dict(season=2025, match_id=m, date="2025-03-09", league="K-LEAGUE1", team_id=t, team=fc.tname(t), opp=fc.tname(fc.crow("A")[(m, t)].opp_id), n_changed=-1, out_id=o, in_id=i, group=fc.GROUP.get(fc.pos_of(m, i, 2025), ""), out_min=float(mins.get(o, 0)), in_min=float(mins.get(i, 0)), **fc.card_row("", att, dfn, dD))
        r = pd.DataFrame([x]); print("  (예시가 추천 교체 목록에 없어 직접 계산)", nm)
    rows.append(r.iloc[0].to_dict() | dict(example=nm))
X = pd.DataFrame(rows); cols = list(S.columns); X[[c for c in cols if c in X.columns] + ["example"]].to_csv(A / "fig4_rec_swaps_morning.csv", index=False)
print("그림 4 예시:", [(r["example"], round(r["total"], 2)) for r in rows])
# ── Figure 3 (Gangwon 2026-03-15: the same eleven, only the opponent changes); the columns of fig3a_v5_data.py
M, T = 219079, 4643; OPPS = [4654, 4641, 4646]; cr = fc.crow("B")[(M, T)]; r = dict(match_id=M, team_id=T, opp_id=int(cr.opp_id), date=str(cr.date)[:10], pool=list(cr.pool)); B = OS.build("B"); sD = fc.sD("B"); const = {**fc.const(), **{k: int(fc.const()[k]) for k in ("topk", "fcap", "max_iter")}}
recs, css = {}, {}
for o in OPPS:
    cs = OA.scorer_for(B, r, o, sD); css[o] = cs; recs[o] = recommend(cr, cs, fc.ctx("B"), const, fc.ctx("B")["LIB"])
xi = tuple(sorted(int(p) for p in recs[4654]["rec"])); rows = []
for o in OPPS:
    cs = css[o]; mA, mB = cs.mu(np.asarray([[cs.idx[p] for p in xi]])); a = mA.mean(0)[0].numpy(); b = mB.mean(0)[0].numpy()
    rows.append(dict(opp_id=o, opp_en=fc.tname(o, en=True), actual=o == 4654, rec_vs_this_opp_same_xi=tuple(sorted(int(p) for p in recs[o]["rec"])) == xi, **{f"us_{c}": round(float(v), 3) for c, v in zip(fc.PC, a)}, **{f"opp_{c}": round(float(v), 3) for c, v in zip(fc.PC, b)}, us_total=round(float(a.sum()), 3), opp_total=round(float(b.sum()), 3), D=round(float(a.sum() - b.sum()), 3)))
pd.DataFrame(rows).to_csv(A / "fig3a_v5_mu.csv", index=False); slot = dict(recs[4654]["slot"]); P = []
for p in recs[4654]["rec"]:
    k, l = slot.get(p, (-1, 1)); P.append(dict(player_id=int(p), name_rule=fc.roman(int(p), M), listed_pos=fc.pos_of(M, int(p), 2026), line=int(k), lane=int(l), shape=fc.lab(recs[4654]["G"])))
pd.DataFrame(P).to_csv(A / "fig3a_v5_xi_positions.csv", index=False); print("그림 3:", [(x["opp_en"], x["D"]) for x in rows], "|", fc.lab(recs[4654]["G"]))
# ── Figure 7 (Anyang, 35 matches): the new recommendations in the format of the manuscript data
F7 = pd.read_csv(OD / "fig7_anyang2026_shapes.csv"); N = pd.read_csv(A / "story_anyang35.csv").set_index("match_id"); F7 = F7.set_index("match_id"); F7["rec_shape"] = N.rec_shape; F7["rec_back"] = N.rec_back; F7["gap"] = N.gap; F7["overlap"] = N.overlap_coach; F7.reset_index().to_csv(A / "fig7_anyang2026_shapes.csv", index=False)
print("그림 7: 추천 포백", int((F7.rec_back == 4).sum()), "/", len(F7))
