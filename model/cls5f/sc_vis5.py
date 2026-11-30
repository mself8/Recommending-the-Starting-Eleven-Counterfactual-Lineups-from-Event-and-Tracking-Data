"""Preparation for s12: build sc_vis.parquet and sc_vis_intervals.parquet in the 5-fold output root (val).

Why s12_tableA stopped: final_eval_v5.table reads {VAL}/sc_vis*.parquet (share of each SkillCorner event that is 'on screen'),
but setup_root.py copies only align and players, not these two files.
Fix: take the rows of the aligned matches from the same files in the val folder of the earlier pipeline (same code sc_vis.py, same SkillCorner raw data),
and compute only the matches missing from those files (part of 2025 and 2026, the B check matches) with the same calculation as work() in sc_vis.py. The files of the earlier pipeline are only read.
Run: SSAC5_SPLIT=y24 SSAC_OUT=<DATA_ROOT>/cls5f/y24/out python sc_vis5.py [--workers 12]
"""
import repo_paths as RP
import argparse, json, os, sys
sys.dont_write_bytecode = True
import env5  # noqa: F401  (paths, st.VAL and good_games set to the 5-fold split)
from multiprocessing import Pool
import numpy as np, pandas as pd
import sc_truth as st

ORIG_VAL = f"{RP.UPSTREAM}/t2425_phase/sc_rep/val"


def work(gid):
    """Copy of work() in phase_v2/sc_rep/sc_vis.py of the earlier pipeline (only the align table is read from st.VAL)."""
    A = pd.read_parquet(f"{st.VAL}/align.parquet"); dr = A[A.gid == gid].dir.iloc[0]
    d = pd.read_csv(dr + "/dynamic_events.csv", low_memory=False, usecols=["event_id", "frame_start", "frame_end", "player_id"])
    d = d[d.player_id.notna()]
    det = {}
    with open(dr + "/tracking.jsonl") as fh:
        for ln in fh:
            k = ln.find(",", 10)
            try: f = int(ln[9:k])
            except ValueError: continue
            if '"is_detected": true' not in ln: det[f] = frozenset(); continue
            r = json.loads(ln)
            det[f] = frozenset(p["player_id"] for p in r["player_data"] if p.get("is_detected"))
    frames = np.array(sorted(det)); iv = []
    pids = set().union(*det.values()) if det else set()
    for pid in pids:
        on = np.array([pid in det[f] for f in frames])
        if not on.any(): continue
        st_ = np.flatnonzero(on & ~np.r_[False, on[:-1]]); en = np.flatnonzero(on & ~np.r_[on[1:], False])
        for a, b in zip(st_, en): iv.append((gid, int(pid), int(frames[a]), int(frames[b])))
    out = []
    for r in d.itertuples():
        pid = int(r.player_id); fs = int(r.frame_start); fe = int(r.frame_end)
        v = [pid in det.get(f, ()) for f in range(fs, fe + 1)]
        out.append((gid, r.event_id, bool(v[0]) if v else False, float(np.mean(v)) if v else np.nan, bool(v[-1]) if v else False))
    return pd.DataFrame(out, columns=["gid", "event_id", "vis_start", "vis_frac", "vis_end"]), pd.DataFrame(iv, columns=["gid", "sc_pid", "f0", "f1"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=12); a = ap.parse_args()
    assert st.VAL.startswith(f"{RP.DATA}/cls5f/"), st.VAL
    for f in ("sc_vis.parquet", "sc_vis_intervals.parquet"): assert not os.path.exists(f"{st.VAL}/{f}"), f"이미 있음: {f}"
    _, H = st.good_games(); need = sorted(H)
    V0 = pd.read_parquet(f"{ORIG_VAL}/sc_vis.parquet"); I0 = pd.read_parquet(f"{ORIG_VAL}/sc_vis_intervals.parquet")
    have = set(V0.gid.unique()) & set(I0.gid.unique())
    todo = [g for g in need if g not in have]
    print(f"정렬 경기 {len(need)} · ORIG 파일에서 {len(need) - len(todo)} · 새로 계산 {len(todo)}", flush=True)
    with Pool(a.workers) as p: RR = p.map(work, todo, chunksize=1)
    V = pd.concat([V0[V0.gid.isin(need)]] + [r[0] for r in RR], ignore_index=True)
    I = pd.concat([I0[I0.gid.isin(need)]] + [r[1] for r in RR], ignore_index=True)
    V.to_parquet(f"{st.VAL}/sc_vis.parquet", index=False); I.to_parquet(f"{st.VAL}/sc_vis_intervals.parquet", index=False)
    print(f"sc_vis {len(V):,} 행 · 경기 {V.gid.nunique()} · 구간 {len(I):,} · vis_frac 평균 {V.vis_frac.mean():.3f}", flush=True)
