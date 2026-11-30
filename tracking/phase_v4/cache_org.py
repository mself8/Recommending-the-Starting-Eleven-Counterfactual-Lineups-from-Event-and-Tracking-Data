"""Phase v4: per-frame defensive organization and speed features (attacking-team view, two sets for home attacking / away attacking).

org_features(G) -> DataFrame (len = F), columns {feat}_h (home is the attacking team) . {feat}_a (away is the attacking team)
    ndb   number of defending outfield players goal-side of the ball (attacking-direction x larger than the ball)
    naa   number of attacking outfield players ahead of the ball
    dlast x of the deepest defender (attacking team's attacking-direction coordinate, m) . dl2 = second deepest
    dcx   defending outfield centroid x . dlen defending team length (deepest-to-most-advanced x) . dwid defending team width
    dvx   mean x speed of the defending outfield (attacking direction, + = retreating toward own goal) . avx mean x speed of the attacking outfield (+ = advancing)
    n10   number of defending players within 10 m of the ball
SC comparison match cache: python src/phase_v4/cache_org.py [--workers 40] -> outputs/t2425_phase/phase_v4/cache/{gid}_org.parquet
"""
from __future__ import annotations
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "..")))
import trk_paths as MP  # noqa: E402
import argparse, os, sys
from multiprocessing import Pool
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT + "/phase_v2"); sys.path.insert(0, ROOT + "/phase_v2/sc_rep"); sys.path.insert(0, ROOT + "/phase_v3")

OUT = (MP.OUT_TRK + "/phase_v4/cache")
FEATS = ["ndb", "naa", "dlast", "dl2", "dcx", "dlen", "dwid", "dvx", "avx", "n10"]


def org_features(G):
    F = G["F"]; L, W = G["L"], G["W"]; POS = G["POS"]; VEL = G["VEL"]; team = G["team"]; gk = G["gk"]; pres = G["pres"]
    per = G["per"]; home, away = G["m"]["home"], G["m"]["away"]
    BX, BY = G["BX"], G["BY"]
    out = {}
    for tag, att, dfn in (("h", home, away), ("a", away, home)):
        # attacking direction sign of the attacking team (per period)
        sg = np.zeros(F, np.int8)
        for (po, t_), sv in G["sign"].items():
            if t_ == att: sg[per == po] = sv
        s = np.where(sg == 0, 1, sg).astype(np.float32)[:, None]
        ka = (team == att) & ~gk; kd = (team == dfn) & ~gk
        xa = np.where(s > 0, POS[:, ka, 0], L - POS[:, ka, 0]); xd = np.where(s > 0, POS[:, kd, 0], L - POS[:, kd, 0])
        yd = POS[:, kd, 1]
        bx = np.where(s[:, 0] > 0, BX, L - BX); by = BY
        with np.errstate(invalid="ignore"):
            ndb = np.sum(xd > bx[:, None], 1).astype(np.float32); naa = np.sum(xa > bx[:, None], 1).astype(np.float32)
            xs = np.sort(np.where(np.isnan(xd), -np.inf, xd), 1)          # ascending; the last one is the deepest defender (furthest in the attacking direction)
            dlast = xs[:, -1]; dl2 = xs[:, -2]
            dlast = np.where(np.isfinite(dlast), dlast, np.nan); dl2 = np.where(np.isfinite(dl2), dl2, np.nan)
            dcx = np.nanmean(xd, 1); dlen = np.nanmax(xd, 1) - np.nanmin(xd, 1); dwid = np.nanmax(yd, 1) - np.nanmin(yd, 1)
            vd = VEL[:, kd, 0] * s; va = VEL[:, ka, 0] * s
            pd_ = pres[:, kd]; pa_ = pres[:, ka]
            dvx = np.where(pd_.sum(1) > 0, (vd * pd_).sum(1) / np.maximum(pd_.sum(1), 1), np.nan)
            avx = np.where(pa_.sum(1) > 0, (va * pa_).sum(1) / np.maximum(pa_.sum(1), 1), np.nan)
            dd = np.hypot(POS[:, kd, 0] - BX[:, None], POS[:, kd, 1] - BY[:, None]); n10 = np.sum(dd < 10, 1).astype(np.float32)
        nob = ~np.isfinite(bx)
        for nm, v in (("ndb", ndb), ("naa", naa), ("n10", n10)): v = v.copy(); v[nob] = np.nan; out[f"{nm}_{tag}"] = v.astype(np.float32)
        for nm, v in (("dlast", dlast), ("dl2", dl2), ("dcx", dcx), ("dlen", dlen), ("dwid", dwid), ("dvx", dvx), ("avx", avx)): out[f"{nm}_{tag}"] = np.asarray(v, np.float32)
    D = pd.DataFrame(out); D["home"] = home; D["away"] = away
    return D


def work(task):
    gid, season = task
    try:
        import load
        G = load.load("K-LEAGUE1", season, gid)
        D = org_features(G); D.to_parquet(f"{OUT}/{gid}_org.parquet", index=False)
        return gid, "ok"
    except Exception as e:
        import traceback
        return gid, f"error {type(e).__name__}: {e} {traceback.format_exc()[-400:]}"


if __name__ == "__main__":
    import warnings; warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=40); a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    import sc_truth as st
    A_, H = st.good_games(); seas = A_.groupby("gid").season.first().to_dict()
    with Pool(a.workers) as p: R = p.map(work, [(g, int(seas[g])) for g in sorted(H)], chunksize=1)
    bad = [r for r in R if r[1] != "ok"]
    print(f"경기 {len(R)} · 오류 {len(bad)}"); [print(b) for b in bad[:5]]
