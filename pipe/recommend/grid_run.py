"""Recommender constant grid: the same constants are used for all 7 rows of our recommender, and 45 settings are run.
Reference = the carried-over constants (orig/orig_gain.json const_conv). Settings = overall penalty multiplier m ∈ {0.25, 0.5, 1, 2, 4} (multiplies β = β_f, λ_dev and β_s together)
  × extra formation-habit multiplier b ∈ {0.5, 1, 2} (β_s only) × no-penalty threshold θ ∈ {0.1, 0.3, 0.5}. κ, θ₀, Λ, K and the number of local-search rounds stay unchanged.
s_D = option (a), the training period; foreign players = augmented nationality table (nationality/player_bio_aug_20261119.parquet); TeamBuilder and HIGFormer reuse the final option-(a) dumps as they are (symlinks).
The scorer is built once per case and the 45 settings are run in turn. The D̂ cache does not depend on the constants, so the settings share it (results are the same as running each setting separately).
Output: <OUT>/grid/rec/<setting>/<family>_<season>.pkl (evalc format), log logs/grid_run.log
python grid_run.py [--families ...] [--tests A,B] [--limit N] [--bio nationality table] [--root output folder name, default grid]
Rerun with nationality table v2 (two more players filled in as foreign): --bio nationality/player_bio_aug_20261119_v2.parquet --root grid_nat2 --tests B
"""
import repo_paths as RP
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from rcommon import OUT, log
from scorer import PointsModel
from recsys import recommend
sys.path.insert(0, f"{RP.REPO}/pipe/recommend/baselines")
import bscore
from rec_run import BaseCase

FAMS = ["prop", "prop_notrk", "vaepsum", "mins", "rapm", "linear", "linear_notrk"]
MULT, BS, TH = [0.25, 0.5, 1, 2, 4], [0.5, 1, 2], [0.1, 0.3, 0.5]
BIO = OUT / "nationality" / "player_bio_aug_20261119.parquet"
G_ = {}


def settings():
    base = json.load(open(OUT / "orig" / "orig_gain.json"))["const_conv"]; out = {}
    for m in MULT:
        for b in BS:
            for th in TH:
                c = dict(base); c["beta"] *= m; c["beta_f"] *= m; c["lam_dev"] *= m; c["beta_s"] *= m * b; c["theta"] = th
                for k in ("topk", "fcap", "max_iter"): c[k] = int(c[k])
                out[f"m{m:g}_b{b:g}_t{th:g}"] = c
    return out


def scorer(fam, r, extra=()):
    pool = list(r.pool) + [p for p in extra if p not in set(r.pool)]
    if fam in ("prop", "prop_notrk"): return G_["PM"].case(r.match_id, r.team_id, r.opp_id, pool, r.opp_xi, G_["sD"])
    return BaseCase(G_["B"], fam, r.match_id, r.team_id, pool, r.opp_xi, G_["sD"])


def one_case(i):
    r = G_["C"].iloc[i]; fam, ctx, LIB, S = G_["fam"], G_["ctx"], G_["LIB"], G_["S"]
    prev = list(r.prev) if r.prev is not None and len(r.prev) == 11 else None
    cs = scorer(fam, r); cache = {}
    dco = float(cs.dhat(np.array([[cs.idx[p] for p in r.coach]]))[0])
    plc = np.nan
    if prev:
        cs2 = scorer(fam, r, extra=prev); v = cs2.dhat(np.array([[cs2.idx[p] for p in prev], [cs2.idx[p] for p in r.coach]])); plc = float(v[0] - v[1])
    base = dict(match_id=int(r.match_id), team_id=int(r.team_id), opp_id=int(r.opp_id), season=int(r.season), coach=list(r.coach), prev=prev, coach_G=r.coach_G, pool=list(r.pool), plc=plc)
    out = {}
    for k, c in S.items():
        res = recommend(r, cs, ctx, c, LIB, cache=cache); rec = [int(p) for p in res["rec"]]
        g = cache.get(frozenset(rec))
        if g is None: g = float(cs.dhat(np.array([[cs.idx[p] for p in rec]]))[0]) / cs.sD
        out[k] = dict(rec=rec, G=np.asarray(res["G"]), gap=g * cs.sD - dco, J=res["J"], n_iter=res["n_iter"])
    return base, out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--families", default=",".join(FAMS)); ap.add_argument("--tests", default="A,B"); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--bio", default=str(BIO)); ap.add_argument("--root", default="grid")
    a = ap.parse_args(); T0 = time.time(); torch.set_num_threads(1); S = settings()
    od = OUT / ("grid_check" if a.limit else a.root) / "rec"; od.mkdir(parents=True, exist_ok=True); fh = open(OUT / "logs" / f"grid_run{'_check' if a.limit else ''}{'' if a.root == 'grid' else '_' + a.root}.log", "a")
    sDj = json.load(open(OUT / "units" / "sD.json")); bio = pd.read_parquet(a.bio); FRN = set(bio[bio.foreign == 1].pid.astype(int))
    log(f"=== {time.strftime('%F %T')} 상수 격자 {len(S)}개 · 가족 {a.families} · 시험 {a.tests} · 작업자 {os.environ.get('NW', 12)} · 국적 {a.bio}(외국인 {len(FRN)}명) · 출력 {od}", fh)
    for te in a.tests.split(","):
        C = pd.read_pickle(OUT / "cases" / f"cases_{te}.pkl"); C = C[C.split == "test"].reset_index(drop=True)
        if a.limit: C = C.iloc[:a.limit].reset_index(drop=True)
        ctx = pd.read_pickle(OUT / "cases" / f"ctx_{te}.pkl"); ctx["FRN"] = FRN; B = bscore.load(te); season = int(C.season.iloc[0])
        for fam in a.families.split(","):
            t1 = time.time()
            if fam in ("prop", "prop_notrk"): PM = PointsModel(te, fam); sD = sDj[f"{te}_{fam}"]["sD"]
            else: PM = None; sD = B.sD[fam]
            G_.update(C=C, fam=fam, ctx=ctx, LIB=ctx["LIB"], S=S, PM=PM, B=B, sD=sD)
            with Pool(int(os.environ.get("NW", 12))) as pool: res = pool.map(one_case, range(len(C)), chunksize=2)
            for k in S:
                d = od / k; d.mkdir(exist_ok=True)
                pd.to_pickle([dict(b, **o[k]) for b, o in res], d / f"{fam}_{season}.pkl")
            ov = {k: np.mean([len(set(o[k]["rec"]) & set(b["coach"])) for b, o in res]) for k in S}
            log(f"[{te} {fam} {season}] 사례 {len(C)} · s_D {sD:.3f} · {(time.time() - t1) / 60:.1f}분 · 겹침 범위 {min(ov.values()):.2f}–{max(ov.values()):.2f} (기준 m1_b1_t0.3 {ov['m1_b1_t0.3']:.3f})", fh)
    if not a.limit:                                                          # TeamBuilder and HIGFormer: link the final option-(a) dumps
        for k in S:
            for f in ("teambuilder", "higformer"):
                for s in (2025, 2026):
                    src = OUT / "rec_final_sdtrain" / f"{f}_{s}.pkl"; dst = od / k / f"{f}_{s}.pkl"
                    if not dst.exists(): os.symlink(src, dst)
    log(f"끝 {(time.time() - T0) / 60:.1f}분", fh)


if __name__ == "__main__":
    main()
