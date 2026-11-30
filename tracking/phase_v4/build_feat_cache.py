"""Phase v4 — frame feature cache for the 254 SC-matched matches (A, B). SC labels (lag-corrected and lag 0) are attached to the same table (training uses A only; B only for the final check).
python src/phase_v4/build_feat_cache.py [--workers 40] → outputs/t2425_phase/phase_v4/cache/{gid}_feat.parquet
"""
from __future__ import annotations
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "..")))
import trk_paths as MP  # noqa: E402
import argparse, json, os, sys, warnings
from multiprocessing import Pool
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE) + "/phase_v3")
import feat_v4 as fv4, phase_eval as pe

OUT = (MP.OUT_TRK + "/phase_v4/cache")
PRM = json.load(open((MP.OUT_TRK + "/phase_v3/params_v3.json")))


def work(gid):
    warnings.filterwarnings("ignore")
    try:
        F, P, S = pe.load_game(gid); O = pd.read_parquet(f"{OUT}/{gid}_org.parquet")
        X, team, aux = fv4.frame_features(F, P, O, PRM)
        y, yt = fv4.sc_frame_labels(F, S, True); y0, yt0 = fv4.sc_frame_labels(F, S, False)
        X["team"] = team; X["sc"] = y; X["sc_team"] = yt; X["sc_l0"] = y0; X["sc_team_l0"] = yt0
        X.to_parquet(f"{OUT}/{gid}_feat.parquet", index=False)
        return gid, "ok"
    except Exception as e:
        import traceback
        return gid, f"error {type(e).__name__}: {e} {traceback.format_exc()[-500:]}"


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=40); a = ap.parse_args()
    H = pe.halves()
    with Pool(a.workers) as p: R = p.map(work, sorted(H), chunksize=1)
    bad = [r for r in R if r[1] != "ok"]; print(f"경기 {len(R)} · 오류 {len(bad)}"); [print(b) for b in bad[:3]]
