"""Phase v4 evaluation: same definitions as phase_v3/phase_eval.py (same frames, same 4 classes, same 'all' / 'in-play, team-agreeing' variants). The only difference is that the label function takes the match id.

label_fn(gid, F, P, S) -> (label array[str], team array[int], inplay array[bool])
B (2025-02-15 to 06-29) is evaluated only when allow_b=True, and each evaluation appends one line to phase_v4/b_looks.log.
"""
from __future__ import annotations
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "..")))
import trk_paths as MP  # noqa: E402
import datetime, os, sys
from multiprocessing import Pool
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE) + "/phase_v3")
import phase_eval as pe

OUT = (MP.OUT_TRK + "/phase_v4")
CLS = pe.CLS; SC8 = pe.SC8


def _game(args):
    gid, label_fn, lag = args
    F, P, S = pe.load_game(gid)
    lab, team, inplay = label_fn(gid, F, P, S)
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


def evaluate(label_fn, half="A", lag=True, workers=40, verbose=False, allow_b=False, note="", gids=None):
    H = pe.halves()
    if half == "B":
        assert allow_b, "B 는 마지막 확인에만 — allow_b=True 필요"
        with open(f"{OUT}/b_looks.log", "a") as f: f.write(f"{datetime.datetime.now().isoformat(timespec='seconds')} lag={lag} {note}\n")
    gl = [g for g, h in H.items() if h == half] if gids is None else gids
    with Pool(workers) as p: R = [r for r in p.map(_game, [(g, label_fn, lag) for g in gl], chunksize=2) if r is not None]
    y = np.concatenate([r[1] for r in R]); o = np.concatenate([r[2] for r in R]); inp = np.concatenate([r[3] for r in R]); same = np.concatenate([r[4] for r in R])
    y4 = np.where(y == "quick_break", "transition", y); o4 = np.where(o == "quick_break", "transition", o)
    m4 = np.isin(y4, CLS)
    pa = np.where(same, o4, "x")
    res = {}
    fa = pe.f1s(y4[m4], pa[m4], CLS); res["A"] = dict(macro=float(np.mean(list(fa.values()))), **fa, frames=int(m4.sum()))
    mb = m4 & inp & same
    fb = pe.f1s(y4[mb], o4[mb], CLS); res["B"] = dict(macro=float(np.mean(list(fb.values()))), **fb, frames=int(mb.sum()))
    res["8"] = pe.f1s(y, np.where(same, o, "x"), SC8)
    res["same_team"] = float(same[m4].mean()); res["inplay"] = float(inp[m4].mean())
    # transition precision and recall ('all' variant)
    tp = ((y4[m4] == "transition") & (pa[m4] == "transition")).sum()
    res["tr_prec"] = float(tp / max((pa[m4] == "transition").sum(), 1)); res["tr_rec"] = float(tp / max((y4[m4] == "transition").sum(), 1))
    if verbose:
        res["ct"] = pd.crosstab(pd.Series(y4[m4], name="SC"), pd.Series(pa[m4], name="ours"), normalize="index").round(3)
    return res


def fmt(res, tag=""):
    a, b = res["A"], res["B"]
    return (f"{tag:30s} full macro {a['macro']:.4f} (bu {a['build_up']:.3f} cr {a['create']:.3f} fin {a['finish']:.3f} tr {a['transition']:.3f} P{res['tr_prec']:.2f}/R{res['tr_rec']:.2f}) · "
            f"inplay macro {b['macro']:.4f} · team {res['same_team']:.3f}")


class V3:
    """v3 labels (same 'out' mode as the output files), for validation."""
    def __init__(self, prm): self.prm = prm
    def __call__(self, gid, F, P, S): return pe.V3(self.prm)(F, P, S)
