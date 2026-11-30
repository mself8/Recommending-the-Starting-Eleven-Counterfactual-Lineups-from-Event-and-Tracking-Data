"""s_D of the new model (A_aux, B_aux), i.e. the standard deviation of D̂ over the team-matches of the training part (fit + validation), and a
check of the card sums. Same definitions as units_sb.py. Output: recommend_aux/units/sD_aux.json, units_<test>_prop_aux.parquet"""
import aux_env                                                                 # noqa: F401
import json
import sys
import time

import numpy as np
import pandas as pd
import torch

from rcommon import OUT
from scorer import PointsModel

torch.set_num_threads(8); T0 = time.time(); od = OUT / "units"; summ = {}
old = json.load(open(aux_env.OLDOUT / "units" / "sD.json")); sb = json.load(open(aux_env.OLDOUT / "units" / "sD_sb.json"))
MODEL = sys.argv[1] if len(sys.argv) > 1 else "prop"
for te in (sys.argv[2:] or ["A", "B"]):
    C = pd.read_pickle(OUT / "cases" / f"cases_{te}.pkl"); PM = PointsModel(te, MODEL); rows = []
    for r in C.itertuples(index=False):
        cs = PM.case(r.match_id, r.team_id, r.opp_id, r.pool, r.opp_xi); rows.append(dict(match_id=r.match_id, team_id=r.team_id, split=r.split, season=r.season, dhat=float(cs.dhat([[cs.idx[p] for p in r.coach]])[0])))
    U = pd.DataFrame(rows); tr, te_ = U[U.split != "test"], U[U.split == "test"]; U.to_parquet(od / f"units_{te}_{MODEL}_aux.parquet", index=False)
    rng = np.random.default_rng(0); err = []; Ct = C[C.split == "test"].reset_index(drop=True)
    for i in rng.choice(len(Ct), 200, replace=False):
        r = Ct.iloc[i]; cs = PM.case(r.match_id, r.team_id, r.opp_id, r.pool, r.opp_xi); ix = [cs.idx[p] for p in r.coach]; outs = [j for j, p in enumerate(r.coach) if p not in set(r.gks)]; bench = [cs.idx[p] for p in r.pool if p not in set(r.coach) and p not in set(r.gks)]
        if not bench: continue
        new = list(ix); k = int(rng.choice(outs)); new[k] = int(rng.choice(bench)); dA, dB, dD = cs.card(ix, new); err.append(abs(dD - float(cs.dhat([new])[0] - cs.dhat([ix])[0])))
    summ[f"{te}_{MODEL}"] = dict(sD=float(tr.dhat.std(ddof=0)), sD_test=float(te_.dhat.std(ddof=0)), n_train=len(tr), n_test=len(te_), mean_dhat_train=float(tr.dhat.mean()), card_err_max=float(max(err)), old_sD=old[f"{te}_{MODEL}"]["sD"] if f"{te}_{MODEL}" in old else None, sb_sD=sb.get(f"{te}_prop", {}).get("sD"), set_block=bool(PM.use_set))
    print(te, MODEL, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in summ[f"{te}_{MODEL}"].items()}, f"{(time.time() - T0) / 60:.1f}분", flush=True)
pj = aux_env.aux_tag.SDJ; full = json.load(open(pj)) if pj.exists() else {}; full.update(summ); json.dump(full, open(pj, "w"), indent=1)
