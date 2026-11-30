"""Phase comparison with SC: same frame definition as sc_check.py (10 Hz frames within the SC player_possession interval [t0, max(t1, t0+0.1)), label = attacking-team phase of that PP).

4 classes: build_up, create, finish, transition (= transition + quick_break). SC chaotic, direct, set_play and disruption frames are dropped.
  Variant A all: all SC 4-class frames. Wrong ('x') if our label is not one of the 4 classes (excluded, chaotic, direct, set_play) or the possessing team differs.
  Variant B in-play, team match: only frames where ours is in play (not excluded) and the possessing team matches SC.
Lag: lag = per-period alignment from sc_align (t0/t1), l0 = lag 0 (earlier sc_check convention, t0_l0/t1_l0).
label_fn(frames, pp, sc) -> (label array[str], team array[int], inplay array[bool])
"""
from __future__ import annotations
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "..")))
import trk_paths as MP  # noqa: E402
import os
from multiprocessing import Pool
import numpy as np, pandas as pd

CACHE = (MP.OUT_TRK + "/phase_v3/cache")
CLS = ["build_up", "create", "finish", "transition"]
SC8 = ["build_up", "create", "finish", "transition", "quick_break", "chaotic", "direct", "set_play"]
V2MAP = {0: "x", 1: "transition", 2: "build_up", 3: "finish", 4: "create"}


def halves():
    h = pd.read_csv(f"{CACHE}/halves.csv"); return dict(zip(h.gid, h.half))


def load_game(gid):
    return (pd.read_parquet(f"{CACHE}/{gid}_frames.parquet"), pd.read_parquet(f"{CACHE}/{gid}_pp.parquet"), pd.read_parquet(f"{CACHE}/{gid}_sc.parquet"))


def v2_labels(F, P, S):
    lab = F.pair.map(V2MAP).to_numpy(); return lab, F.poss.to_numpy(), (F.pair.to_numpy() > 0)


def _game(args):
    gid, label_fn, lag = args
    F, P, S = load_game(gid)
    lab, team, inplay = label_fn(F, P, S)
    out_sc, out_ours, out_in, out_same = [], [], [], []
    for po in (0, 1):
        idx = np.flatnonzero(F.per.to_numpy() == po)
        if not len(idx): continue
        tt = F.tm.to_numpy()[idx]
        s = S[S.po == po]
        a0 = (s.t0 if lag else s.t0_l0).to_numpy(); a1 = (s.t1 if lag else s.t1_l0).to_numpy()
        k0 = np.searchsorted(tt, a0); k1 = np.searchsorted(tt, np.maximum(a1, a0 + 0.1))
        for j in range(len(s)):
            if k1[j] <= k0[j]: continue
            fr = idx[k0[j]:k1[j]]
            out_sc.append(np.full(len(fr), s.ph.iloc[j], dtype=object)); out_ours.append(lab[fr]); out_in.append(inplay[fr]); out_same.append(team[fr] == s.team.iloc[j])
    if not out_sc: return None
    return gid, np.concatenate(out_sc), np.concatenate(out_ours), np.concatenate(out_in), np.concatenate(out_same)


def f1s(y, p, classes):
    f = {}
    for c in classes:
        tp = ((y == c) & (p == c)).sum(); fp = ((y != c) & (p == c)).sum(); fn = ((y == c) & (p != c)).sum()
        f[c] = 2 * tp / max(2 * tp + fp + fn, 1)
    return f


def evaluate(label_fn, half="A", lag=True, workers=40, verbose=False, return_raw=False):
    H = halves(); gids = [g for g, h in H.items() if h == half]
    with Pool(workers) as p: R = [r for r in p.map(_game, [(g, label_fn, lag) for g in gids], chunksize=2) if r is not None]
    y = np.concatenate([r[1] for r in R]); o = np.concatenate([r[2] for r in R]); inp = np.concatenate([r[3] for r in R]); same = np.concatenate([r[4] for r in R])
    y4 = np.where(y == "quick_break", "transition", y); o4 = np.where(o == "quick_break", "transition", o)
    m4 = np.isin(y4, CLS)
    pa = np.where(same, o4, "x")
    res = {}
    fa = f1s(y4[m4], pa[m4], CLS); res["A"] = dict(macro=float(np.mean(list(fa.values()))), **fa, frames=int(m4.sum()))
    mb = m4 & inp & same
    fb = f1s(y4[mb], o4[mb], CLS); res["B"] = dict(macro=float(np.mean(list(fb.values()))), **fb, frames=int(mb.sum()))
    f8 = f1s(y, np.where(same, o, "x"), SC8); res["8"] = f8
    res["same_team"] = float(same[m4].mean()); res["inplay"] = float(inp[m4].mean())
    if verbose:
        ct = pd.crosstab(pd.Series(y4[m4], name="SC"), pd.Series(pa[m4], name="ours"), normalize="index").round(3); res["ct"] = ct
    if return_raw: res["raw"] = (y, o, inp, same)
    return res


def fmt(res, tag=""):
    a, b = res["A"], res["B"]
    return (f"{tag:28s} A macro {a['macro']:.3f} (bu {a['build_up']:.3f} cr {a['create']:.3f} fin {a['finish']:.3f} tr {a['transition']:.3f}) · "
            f"B macro {b['macro']:.3f} (bu {b['build_up']:.3f} cr {b['create']:.3f} fin {b['finish']:.3f} tr {b['transition']:.3f}) · 팀일치 {res['same_team']:.3f}")


if __name__ == "__main__":
    for lag in (False, True):
        r = evaluate(v2_labels, "A", lag, verbose=True)
        print(fmt(r, f"v2 A {'시차보정' if lag else '시차0'}")); print(r["ct"]); print({k: round(v, 3) for k, v in r["8"].items()})


class V3:
    """v3 label function (a class so it can be passed to Pool). mode='out' = map chaotic, direct, set_play to the structural label (same as the output file); 'abstain' = keep as is (treated as 'x')."""
    def __init__(self, prm=None, mode="out"): self.prm = prm or {}; self.mode = mode
    def __call__(self, F, P, S):
        import phase_rules_v3 as r3
        lab, team, inplay, struct = r3.labels(F, P, self.prm)
        if self.mode == "out":
            ex = np.isin(lab, ["chaotic", "direct", "set_play"]); lab = np.where(ex, struct, lab)
        return lab, team, inplay
