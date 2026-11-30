"""Recompute Figure 8 and Section 6 (FC Anyang v Daejeon, 2025-08-24, 165460) with the player auxiliary model (A_aux).
Output: figures/data_aux/fig8_anyang_daejeon_*.csv and .json, story_fig8.json"""
import repo_paths as RP
import auxfc                                                                   # noqa: F401
import json
import runpy

import numpy as np
import pandas as pd
import torch

import fc
from rcommon import OUT

torch.set_num_threads(8); M, T = 165460, 4654; r = fc.crow("A")[(M, T)]; res, cs = fc.rerec("A", M, T, list(r.opp_xi)); rec = [int(p) for p in res["rec"]]; coach = [int(p) for p in r.coach]; ins = [p for p in rec if p not in set(coach)]; outs = [p for p in coach if p not in set(rec)]
gap = float(cs.dhat([[cs.idx[p] for p in rec]])[0] - cs.dhat([[cs.idx[p] for p in coach]])[0])
old = json.load(open(auxfc.FIGD_OLD / "fig8_anyang_daejeon_numbers.json")); kname = lambda p: fc.roman(int(p), M)
print("새 추천", fc.lab(res["G"]), "이득", round(gap, 2), "| 유지", len(set(rec) & set(coach)), "변경", len(ins)); print("in:", [kname(p) for p in ins]); print("out:", [kname(p) for p in outs]); print("원고: 형태", old["rec_shape"], "이득", old["rec_gain"], "in", old["ins"], "out", old["outs"])
# partial dump (this case only) -> run fig8_anyang.py unchanged
pd.to_pickle([dict(match_id=M, team_id=T, opp_id=int(r.opp_id), season=2025, coach=coach, rec=rec, coach_G=r.coach_G, G=res["G"], slot=res["slot"], J=float(res["J"]), gap=gap, pool=list(r.pool))], OUT / "rec_part" / "prop_2025.pkl")
assert [kname(p) for p in ins].count("Matheus Oliveira") == 1, "Matheus Oliveira가 추천에 없음: " + str([kname(p) for p in ins])
runpy.run_path(f"{RP.REPO}/pipe/recommend/figcand/fig8_anyang.py", run_name="__main__")
