"""Check of the Figure 4 example: the card Shin Chang-moo -> Park Tae-jun in Gwangju–Anyang (2025-03-01, 165313), and whether the
recommendation of this version contains that swap; shown next to the values of the count version.
Output: story_fig4.json (figure data folder)"""
import auxfc                                                                   # noqa: F401
import json

import pandas as pd
import torch

import aux_tag
import fc

torch.set_num_threads(4); M, OUT_, IN_ = 165313, 187256, 213565
old = pd.read_csv(aux_tag.COUNT_FIGD / "fig4_rec_swaps_morning.csv"); old = old[(old.match_id == M) & (old.out_id == OUT_) & (old.in_id == IN_)].iloc[0]; T = int(old.team_id)
att, dfn, dD = fc.swap("A", M, T, OUT_, IN_); new = fc.card_row("", att, dfn, dD)
r = fc.crow("A")[(M, T)]; res, cs = fc.rerec("A", M, T, list(r.opp_xi)); rec, coach = {int(p) for p in res["rec"]}, {int(p) for p in r.coach}
kn = dict(zip(fc.squads().player_id.astype(int), fc.squads().nickname)); nm = lambda p: str(kn.get(int(p), p))
d = dict(match_id=M, team_id=T, count={k: float(old[k]) for k in fc.PC + fc.DC + ["total"]}, vaep={k: round(float(v), 4) for k, v in new.items()}, dD_sD=round(dD / fc.sD("A"), 3),
         rec_shape=fc.lab(res["G"]), coach_shape=fc.lab(r.coach_G), swap_in_rec=bool(IN_ in rec and OUT_ not in rec), ins=[nm(p) for p in rec - coach], outs=[nm(p) for p in coach - rec], n_changed=len(rec - coach))
print("카드 횟수판", {k: round(v, 2) for k, v in d["count"].items()}); print("카드 이 판  ", {k: round(v, 2) for k, v in d["vaep"].items()})
print("추천", d["rec_shape"], "(감독", d["coach_shape"] + ")", "| 이 교체가 추천에 있음:", d["swap_in_rec"], "| in", d["ins"], "out", d["outs"])
json.dump(d, open(fc.FIGD / "story_fig4.json", "w"), ensure_ascii=False, indent=1)
