"""Apply the final detectors (v5) of the earlier pipeline unchanged to the 2026 matches. The classifiers are the original versions trained on the 2024 labels; they are not retrained."""
import repo_paths as RP
import os, sys, time
A26 = f"{RP.UPSTREAM}/t2425_2026"
os.environ.update(TRK_RAW=f"{RP.RAW}/new_raw", PH_LEGACY=f"{A26}/raw-data-2026", PH_EX=f"{A26}/vaep_all", PH_DIR=f"{RP.DATA}/det26", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
sys.path.insert(0, f"{RP.REPO}/tracking/phase_v2/sc_rep")
from multiprocessing import Pool
import pandas as pd
import pipeline_v5 as P, v5lib
_st = pd.read_parquet(f"{A26}/phase/align_games.parquet")
if not v5lib._SEAS: v5lib.pitch_LW([])   # load the 2024-25 table first, then add the 2026 matches
v5lib._SEAS.update({int(r.game_id): (r.league, 2026) for r in _st[_st.status == "ok"].itertuples()})
def main(limit=0, workers=20):
    st = pd.read_parquet(f"{A26}/phase/align_games.parquet"); ok = st[st.status == "ok"]
    tasks = [(r.league, 2026, int(r.game_id)) for r in ok.itertuples()]
    if limit: tasks = tasks[:limit]
    t0 = time.time(); print("경기", len(tasks), "출력", P.OUT, flush=True)
    with Pool(workers) as p: res = p.map(P.work, tasks, chunksize=1)
    s = pd.DataFrame([r[1] for r in res]); print(s.status.str.split(" ").str[0].value_counts().to_dict(), flush=True)
    print(s[~s.status.eq("ok")].status.head(3).tolist(), flush=True); s.to_csv(f"{os.environ['PH_DIR']}/match_status_v5{'_test' if limit else ''}.csv", index=False); print("끝", round(time.time() - t0), "s", flush=True)
if __name__ == "__main__": main(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
