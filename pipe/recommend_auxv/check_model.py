"""Check that the test-match predictions recomputed with the scorer (tokens, set block, team terms) match the saved pred_test.parquet
(model_pre, seed mean and per seed). The largest difference must be within 1e-4.
Pre-match predictions with the coaches' actual starting elevens on both sides; the expected phase points mu (ours and the opponent's)
are compared per phase over all test matches. Output: units/check_{A,B}.json
"""
import aux_env; aux_env.check()
import json
import sys
import time

import numpy as np
import pandas as pd
import torch

from rcommon import OUT, PV3
from scorer import PointsModel

torch.set_num_threads(8); T0 = time.time()
MODEL = sys.argv[1] if len(sys.argv) > 1 else "prop"; DIRN = rcommon_models = {"prop": "{t}_aux", "prop_notrk": "{t}_auxnotrk"}[MODEL]
for te in (sys.argv[2:] or ["A", "B"]):
    PM = PointsModel(te, MODEL); C = pd.read_pickle(OUT / "cases" / f"cases_{te}.pkl"); P = pd.read_parquet(PV3 / DIRN.format(t=te) / "pred_test.parquet").set_index(["match_id", "team_id", "ph"])
    Ct = C[C.split == "test"]; keyed = {(int(r.match_id), int(r.team_id)): r for r in Ct.itertuples(index=False)}; mA_, rows = {}, []
    for (m, t), r in keyed.items():
        o = int(r.opp_id)
        if (m, o) not in keyed: continue
        cs = PM.case(m, t, o, r.pool, r.opp_xi); ix = [cs.idx[p] for p in r.coach]; a, b = cs.mu([ix]); rows.append((m, t, a[:, 0].numpy(), b[:, 0].numpy()))          # [5 seeds, 5]
    d_mean, d_seed, n = [], [], 0
    for m, t, A, Bm in rows:
        for ph in range(5):
            p = P.loc[(m, t, ph)]; n += 1; d_mean.append(abs(A[:, ph].mean() - p.model_pre)); d_seed += [abs(A[s, ph] - p[f"model_pre_s{s}"]) for s in range(5)]
    out = dict(test=te, n_cells=n, max_abs_mean=float(np.max(d_mean)), mean_abs_mean=float(np.mean(d_mean)), max_abs_seed=float(np.max(d_seed)), tol=1e-4, n_rows_pred=int(len(P)), use_set=bool(PM.use_set))
    # D̂ difference (Σ ours − Σ opponent)
    S = P.groupby(level=[0, 1]).model_pre.sum(); dd = [abs((A.mean(0).sum() - Bm.mean(0).sum()) - (S[(m, t)] - S[(m, o)])) for m, t, A, Bm in rows for o in [int(keyed[(m, t)].opp_id)]]
    out["max_abs_dhat"] = float(np.max(dd)); json.dump(out, open(OUT / "units" / (f"check_{te}.json" if MODEL == "prop" else f"check_{te}_{MODEL}.json"), "w"), indent=1)
    print(te, f"칸 {n} · 시드 평균 최대 |차| {out['max_abs_mean']:.2e} (평균 {out['mean_abs_mean']:.2e}) · 시드별 최대 {out['max_abs_seed']:.2e} · D̂ 최대 {out['max_abs_dhat']:.2e} · 집합 블록 {out['use_set']} · {'통과' if out['max_abs_mean'] <= 1e-4 else '불일치'} · {time.time() - T0:.0f}초", flush=True)
