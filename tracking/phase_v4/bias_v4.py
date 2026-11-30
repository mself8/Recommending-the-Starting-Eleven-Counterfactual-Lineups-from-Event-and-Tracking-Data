"""Search for per-class biases (log-probability offsets) for the trained model, using only out-of-fold predictions on A. Collects the same frame set as eval_v4 in memory and computes macro-F1 ('all' variant) directly.
python src/phase_v4/bias_v4.py TAG [mode]
"""
from __future__ import annotations
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "..")))
import trk_paths as MP  # noqa: E402
import json, sys, warnings
from multiprocessing import Pool
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
sys.path.insert(0, (MP.ROOT + "/tracking/phase_v4")); sys.path.insert(0, (MP.ROOT + "/tracking/phase_v3"))
import phase_eval as pe, learn_v4 as lv, phase_rules_v3 as r3

PRM = json.load(open((MP.OUT_TRK + "/phase_v3/params_v3.json")))
CL = {"build_up": 0, "create": 1, "finish": 2, "transition": 3, "quick_break": 3}


def _game(args):
    gid, tag, mode, lag, d = args
    F, P, S = pe.load_game(gid)
    lab, team, inplay, struct = r3.labels(F, P, PRM)
    lp = lv.Pred(tag, mode, prm=PRM, d=d).probs(gid, F, P, team)
    ys, ls, ok = [], [], []
    for po in (0, 1):
        idx = np.flatnonzero(F.per.to_numpy() == po)
        if not len(idx): continue
        tt = F.tm.to_numpy()[idx]; s = S[S.po == po]
        a0 = (s.t0 if lag else s.t0_l0).to_numpy(); a1 = (s.t1 if lag else s.t1_l0).to_numpy()
        k0 = np.searchsorted(tt, a0); k1 = np.searchsorted(tt, np.maximum(a1, a0 + 0.1))
        for j in range(len(s)):
            if k1[j] <= k0[j]: continue
            c = CL.get(s.ph.iloc[j], -1)
            if c < 0: continue
            fr = idx[k0[j]:k1[j]]
            ys.append(np.full(len(fr), c, np.int8)); ls.append(lp[fr]); ok.append((team[fr] == s.team.iloc[j]) & (team[fr] > 0))
    return np.concatenate(ys), np.concatenate(ls).astype(np.float32), np.concatenate(ok)


def collect(tag, mode="raw", lag=True, half="A", d=None):
    H = pe.halves(); gids = [g for g, h in H.items() if h == half]
    assert half == "A"
    with Pool(40) as p: R = p.map(_game, [(g, tag, mode, lag, d) for g in gids], chunksize=2)
    return np.concatenate([r[0] for r in R]), np.concatenate([r[1] for r in R]), np.concatenate([r[2] for r in R])


def macro(y, lp, ok, bias):
    p = np.argmax(lp + bias, 1); p = np.where(ok, p, 4)
    f = []
    for c in range(4):
        tp = np.sum((y == c) & (p == c)); fp = np.sum((y != c) & (p == c)); fn = np.sum((y == c) & (p != c))
        f.append(2 * tp / max(2 * tp + fp + fn, 1))
    return float(np.mean(f)), f


def search(y, lp, ok, rounds=3, grid=np.arange(-1.0, 1.01, 0.1)):
    b = np.zeros(4); best = macro(y, lp, ok, b)[0]
    for _ in range(rounds):
        for c in (0, 2, 3):                       # progression (1) is fixed as the reference
            for v in grid:
                bb = b.copy(); bb[c] = v; s = macro(y, lp, ok, bb)[0]
                if s > best + 1e-6: best, b = s, bb
    return b, best


if __name__ == "__main__":
    tag = sys.argv[1]; mode = sys.argv[2] if len(sys.argv) > 2 else "raw"
    y, lp, ok = collect(tag, mode)
    m0, f0 = macro(y, lp, ok, np.zeros(4)); print(f"{tag} {mode} bias0 macro {m0:.4f} {np.round(f0, 3)}")
    b, s = search(y, lp, ok); m1, f1 = macro(y, lp, ok, b); print(f"  best bias {np.round(b, 2)} macro {m1:.4f} {np.round(f1, 3)}")
