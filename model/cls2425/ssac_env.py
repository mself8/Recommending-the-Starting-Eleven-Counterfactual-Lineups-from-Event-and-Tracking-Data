"""Common settings for retraining the classifiers.

The tracking modules of the earlier pipeline (tracking/) are not modified. Only the output location (TRK_OUT) and the split of the training matches (sc_truth.good_games) change; the same procedure then runs unchanged.
  SSAC_SPLIT=new (default)  A = labelled matches of 2024 and 2025 that pass the alignment-quality check (training, cross-fitting), B = labelled matches of 2026 (check only, not used for training)
  SSAC_SPLIT=<other value>  original split of the earlier pipeline (A = 2024, B = 2025-02-15 to 2025-06-29). Used only for the reproduction check.
  SSAC_OUT                  output root (default <DATA_ROOT>/cls2425/out)
  SSAC_WORKERS              process cap (default 20, shared machine)
"""
import repo_paths as RP
import os, sys
SPLIT = os.environ.get("SSAC_SPLIT", "new")
ROOT = f"{RP.REPO}"; OUT = os.environ.get("SSAC_OUT", f"{RP.DATA}/cls2425/out")
A26 = f"{RP.UPSTREAM}/t2425_2026"
assert not os.path.realpath(OUT).startswith((f"{RP.UPSTREAM}", f"{RP.TRK_OUT}", f"{RP.SCRATCH}/codeverify")), f"출력 루트가 ORIG 산출물 폴더를 가리킨다: {os.path.realpath(OUT)}"
os.environ.update(TRK_ROOT=ROOT, TRK_OUT=OUT, TRK_RAW=f"{RP.RAW}/new_raw", PH_LEGACY=f"{A26}/raw-data-2026", PH_EX=f"{A26}/vaep_all")
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(k, "1")
T = ROOT + "/tracking"
for p in (ROOT, T + "/phase_v2", T + "/phase_v3", T + "/phase_v4", T + "/phase_v2/sc_rep"):
    if p not in sys.path: sys.path.insert(0, p)
import multiprocessing as mp
CAP = int(os.environ.get("SSAC_WORKERS", 20)); _Pool = mp.Pool
def _capped(processes=None, *a, **k): return _Pool(min(processes or CAP, CAP), *a, **k)
mp.Pool = _capped
import pandas as pd
import sc_truth as st
assert st.VAL.startswith(OUT), st.VAL


def good_games_new():
    A = pd.read_parquet(f"{st.VAL}/align.parquet")
    A["good"] = (A.ball_err < 2.5) & (A.player_err < 1.5) & (A.n_map >= 30)          # same alignment-quality criteria as the earlier pipeline
    g = A.groupby("gid").agg(n=("period", "size"), good=("good", "all"), season=("season", "first"))
    g = g[(g.n == 2) & g.good & g.season.isin([2024, 2025, 2026])]
    half = {int(gid): ("A" if int(r.season) in (2024, 2025) else "B") for gid, r in g.iterrows()}
    return A[A.gid.isin(list(half))], half


if SPLIT == "new": st.good_games = good_games_new
