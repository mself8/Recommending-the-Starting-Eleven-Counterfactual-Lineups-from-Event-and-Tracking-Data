"""Apply the retrained classifiers (2024+2025 labels) to the 2026 tracking matches. Calls the production path of the earlier pipeline (phase_v4_build.work, pipeline_v5.work) unchanged.
python prod26.py phase|det [match limit]   Output: <DATA_ROOT>/{phase26_m2425, det26_m2425}"""
import repo_paths as RP
import os, sys, time
kind = sys.argv[1]; limit = int(sys.argv[2]) if len(sys.argv) > 2 else 0
D = f"{RP.DATA}"
if kind == "det": os.environ["PH_DIR"] = f"{D}/det26_m2425"          # read by pipeline_v2 at import (only the output moves; the models are the new ones under TRK_OUT)
import ssac_env  # noqa: E402
import numpy as np, pandas as pd  # noqa: E402
from multiprocessing import Pool  # noqa: E402

A26 = ssac_env.A26; st = pd.read_parquet(f"{A26}/phase/align_games.parquet"); ok = st[st.status == "ok"]; t0 = time.time(); sfx = "_test" if limit else ""
if kind == "phase":
    import phase_v4_build as B
    B.OUT = f"{D}/phase26_m2425"; os.makedirs(B.OUT, exist_ok=True)
    sp = pd.read_parquet(f"{A26}/vaep_all/spadl_all.parquet", columns=["game_id", "action_id", "period_id", "time_seconds", "team_id"])
    sp = sp[sp.game_id.isin(set(ok.game_id))].sort_values(["game_id", "period_id", "time_seconds", "action_id"]); tasks = []
    for gid, A in sp.groupby("game_id"):
        arr = {c: A[c].to_numpy() for c in A.columns if c != "game_id"}; arr["team_id"] = np.nan_to_num(arr["team_id"], nan=-1).astype(np.int64)
        tasks.append((ok[ok.game_id == gid].iloc[0].league, 2026, int(gid), arr))
    if limit: tasks = tasks[:limit]
    with Pool(20) as p: res = p.map(B.work, tasks, chunksize=1)
    okr = [r for r in res if r[0] is not None]
    pd.concat([r[0] for r in okr], ignore_index=True).to_parquet(f"{B.OUT}/phase_segments_v4{sfx}.parquet", index=False)
    pd.concat([r[1] for r in okr], ignore_index=True).to_parquet(f"{B.OUT}/action_phase_v4{sfx}.parquet", index=False)
    S = pd.DataFrame([r[2] for r in res]); S.to_csv(f"{B.OUT}/build_status_v4{sfx}.csv", index=False)
else:
    import pipeline_v5 as P
    assert P.OUT.startswith(f"{D}/det26_m2425") and P.VAL.startswith(ssac_env.OUT), (P.OUT, P.VAL)
    tasks = [(r.league, 2026, int(r.game_id)) for r in ok.itertuples()]
    if limit: tasks = tasks[:limit]
    with Pool(20) as p: res = p.map(P.work, tasks, chunksize=1)
    S = pd.DataFrame([r[1] for r in res]); S.to_csv(f"{os.environ['PH_DIR']}/match_status_v5{sfx}.csv", index=False)
print(kind, "경기", len(tasks), S.status.str.split(" ").str[0].value_counts().to_dict(), f"{time.time() - t0:.0f}s", flush=True)
bad = S[~S.status.eq("ok")].status.head(2).tolist()
if bad: print(bad)
