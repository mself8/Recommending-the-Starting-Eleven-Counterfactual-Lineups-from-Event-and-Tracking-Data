"""Measure the option 'merge segments shorter than a set length into the previous segment' on the same aligned matches (same scoring as select_lambda.py).
Within the same team possession, a segment shorter than d seconds takes the label of the previous segment (of the next one if it is the first segment of the possession). One pass from left to right.
python select_merge.py → <DATA_ROOT>/pipe/labels/check/merge.csv
"""
import repo_paths as RP
import sys; sys.path.insert(0, f"{RP.REPO}/pipe/ingest26/labels_main")
import os
import numpy as np, pandas as pd
from multiprocessing import Pool
import lablib as LB
import select_lambda as SL
L = LB.L
DS = (0.0, 0.5, 1.0, 2.0, 3.0)


def merge_short(lab, tpid, t, d):
    out = lab.copy(); n = len(lab)
    if d <= 0: return out
    ch = np.r_[True, tpid[1:] != tpid[:-1]]; bs = np.flatnonzero(ch); be = np.r_[bs[1:], n]
    for a, b in zip(bs, be):
        if tpid[a] < 0: continue
        x = out[a:b]; cs = np.r_[0, np.flatnonzero(x[1:] != x[:-1]) + 1]; ce = np.r_[cs[1:], len(x)]
        for i, (s, e) in enumerate(zip(cs, ce)):
            if t[a + e - 1] + 0.1 - t[a + s] >= d: continue
            if i > 0: x[s:e] = x[s - 1]
            elif len(cs) > 1: x[s:e] = x[ce[0]] if ce[0] < len(x) else x[s]
        out[a:b] = x
    return out


def one(args):
    g, dd, tag = args
    F, P, S = L.pe.load_game(g); X = pd.read_parquet(f"{L.l4.CACHE}/{g}_feat.parquet", columns=["team", "tpid"])
    team = X.team.to_numpy(); tp = X.tpid.to_numpy().astype(np.int64); tp[team <= 0] = -1
    lp = L.lp_game(np.load(f"{dd}/{g}.npy"), LB.bias_of(tag), P, team); per = F.per.to_numpy(); tm = F.tm.to_numpy()
    base = np.argmax(lp, 1).astype(np.int8); base[team <= 0] = -1
    fr_sc = L.sc_frames(F, S); out = []
    for d in DS:
        lab = merge_short(base, tp, tm, d); lab[team <= 0] = -1
        ch = np.r_[True, (lab[1:] != lab[:-1]) | (team[1:] != team[:-1]) | (per[1:] != per[:-1])]
        st = np.flatnonzero(ch); st = st[(lab[st] >= 0) & (team[st] > 0)]
        cnt = pd.crosstab(team[st], lab[st]).reindex(columns=range(5), fill_value=0)
        y = np.concatenate([np.full(len(fr), L.MAP5.get(ph, -1), np.int8) for fr, ph, tm_ in fr_sc])
        o = np.concatenate([np.where(team[fr] == tm_, lab[fr], -1).astype(np.int8) for fr, ph, tm_ in fr_sc])
        for tt in cnt.index: out.append(dict(match_id=g, team_id=int(tt), lam=d, **{f"n{k}": int(cnt.loc[tt, k]) for k in range(5)}))
        out.append(dict(match_id=g, team_id=-1, lam=d, **{f"tp{k}": int(np.sum((y == k) & (o == k))) for k in range(5)}, **{f"fp{k}": int(np.sum((y != k) & (o == k))) for k in range(5)},
                        **{f"fn{k}": int(np.sum((y == k) & (o != k))) for k in range(5)}))
    return out


if __name__ == "__main__":
    SC = pd.read_csv(f"{LB.OUT}/check/sc_counts_2024.csv")
    sets = [("2024 정렬(5폴드)", L.G24, f"{L.ROOT}/y24/cv", "y24"), ("2025 정렬(y24)", L.G25, f"{L.ROOT}/y24/test", "y24"), ("2026 정렬(y2425)", L.G26, f"{L.ROOT}/y2425/test", "y2425")]
    res = []
    for nm, gids, dd, tag in sets:
        with Pool(4) as p: R = p.map(one, [(g, dd, tag) for g in gids], chunksize=2)
        D = pd.DataFrame([r for rr in R for r in rr]).fillna(0); S_ = SL.summarize(D, SC).rename(columns={"lam": "d"}); S_.insert(0, "경기", nm); res.append(S_)
    A = pd.concat(res, ignore_index=True); A.to_csv(f"{LB.OUT}/check/merge.csv", index=False)
    pd.set_option("display.width", 250); print(A.to_string(index=False))
