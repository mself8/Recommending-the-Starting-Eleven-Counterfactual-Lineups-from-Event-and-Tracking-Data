"""Apply the final phase classifier (v4) of the earlier pipeline unchanged to the 2026 matches. The classifier is the original version trained on the 2024 labels; it is not retrained."""
import repo_paths as RP
import os, sys, time
os.environ.update(TRK_RAW=f"{RP.RAW}/new_raw", PH_LEGACY=f"{RP.UPSTREAM}/t2425_2026/raw-data-2026", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
sys.path.insert(0, f"{RP.REPO}/tracking/phase_v4")
from multiprocessing import Pool
import numpy as np, pandas as pd
import phase_v4_build as B
A26 = f"{RP.UPSTREAM}/t2425_2026"; OUT = f"{RP.DATA}/phase26"; B.OUT = OUT
def main(limit=0, workers=20):
    st = pd.read_parquet(f"{A26}/phase/align_games.parquet"); ok = st[st.status == "ok"]
    sp = pd.read_parquet(f"{A26}/vaep_all/spadl_all.parquet", columns=["game_id", "action_id", "period_id", "time_seconds", "team_id"])
    sp = sp[sp.game_id.isin(set(ok.game_id))].sort_values(["game_id", "period_id", "time_seconds", "action_id"]); tasks = []
    for gid, A in sp.groupby("game_id"):
        arr = {c: A[c].to_numpy() for c in A.columns if c != "game_id"}; arr["team_id"] = np.nan_to_num(arr["team_id"], nan=-1).astype(np.int64)
        r = ok[ok.game_id == gid].iloc[0]; tasks.append((r.league, 2026, int(gid), arr))
    if limit: tasks = tasks[:limit]
    t0 = time.time(); print("경기", len(tasks), flush=True)
    with Pool(workers) as p: res = p.map(B.work, tasks, chunksize=1)
    okr = [r for r in res if r[0] is not None]; print("성공", len(okr), "실패", [r[2] for r in res if r[0] is None][:3], flush=True)
    pd.concat([r[0] for r in okr], ignore_index=True).to_parquet(f"{OUT}/phase_segments_v4{'_test' if limit else ''}.parquet", index=False)
    pd.concat([r[1] for r in okr], ignore_index=True).to_parquet(f"{OUT}/action_phase_v4{'_test' if limit else ''}.parquet", index=False)
    pd.DataFrame([r[2] for r in res]).to_csv(f"{OUT}/build_status_v4{'_test' if limit else ''}.csv", index=False); print("끝", round(time.time() - t0), "s", flush=True)
if __name__ == "__main__": main(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
