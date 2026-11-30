"""Step 1: apply the 5-class phase classifier to every match with tracking (K League 1 and 2, 2024–26).

Scope: matches of new_raw whose tracking.parquet is not empty and that are not in excluded_tracking_matches.json (57 matches with incomplete tracking).
Outputs (<DATA_ROOT>/pipe/labels/):
  phase/<season>/<match_id>.parquet  segment table of the default labels (classifier output as it is): match_id, period (1, 2), t_start, t_end (s within the period), team_id (team in possession),
                                     phase (Korean phase name: build-up, create, finish, transition, set play), phase_code (0–4), f0, f1 (10 Hz frame numbers), n_frames, label_model, label_fold
  frames/<season>/<match_id>.parquet frame table (10 Hz): period, frame_index, t, bs (ball_state), team (team in possession, −1 if none), tpid (team possession number), ppi (player possession number), car (ball carrier), lab (default label)
  prob/<season>/<match_id>.npy       classifier probabilities before the bias [frames, 5] float16 (used to recompute options such as smoothing)
  pp/<season>/<match_id>.parquet     player possession table (built from the Bepro events, frames_v3 definition). po is the raw period_order (0, 1)
  phase_status.csv                   per match: status, number of frames, label model and fold, seconds taken
python phase_all.py [--workers 16] [--games g1,g2,...] [--out DIR]
"""
import repo_paths as RP
import sys; sys.path.insert(0, f"{RP.REPO}/pipe/labels")
import argparse, os, time, warnings
import numpy as np, pandas as pd
from multiprocessing import Pool
import lablib as LB

OUT = LB.OUT


def work(task):
    lg, season, gid, out = task
    warnings.filterwarnings("ignore"); t0 = time.time()
    try:
        G, F, P, X, team = LB.game_tables(lg, season, gid)
        pr, tag, fold = LB.probs(season, gid, X, team)
        lab, lp = LB.labels_from_probs(pr, tag, P, team)
        fr = G["fr"]; per0 = fr.period_order.to_numpy(); assert (per0 == F.per.to_numpy()).all()
        assert set(np.unique(per0)) <= {0, 1}, f"기간 {np.unique(per0)}"
        period = (per0 + 1).astype(np.int8); t = LB.rel_time(per0, fr.match_time.to_numpy())
        tp = X.tpid.to_numpy().astype(np.int64); tp[team <= 0] = -1
        FR = pd.DataFrame(dict(period=period, frame_index=fr.frame_index.to_numpy().astype(np.int32), t=np.round(t, 3), bs=F.bs.astype(str).to_numpy(),
                               team=team.astype(np.int64), tpid=tp.astype(np.int32), ppi=F.ppi.to_numpy().astype(np.int32), car=F.car.to_numpy().astype(np.int64), lab=lab))
        S = LB.segments(gid, period, t, team, lab); S["label_model"] = tag; S["label_fold"] = fold
        for d in ("phase", "frames", "prob", "pp"): os.makedirs(f"{out}/{d}/{season}", exist_ok=True)
        S.to_parquet(f"{out}/phase/{season}/{gid}.parquet", index=False)
        FR.to_parquet(f"{out}/frames/{season}/{gid}.parquet", index=False)
        np.save(f"{out}/prob/{season}/{gid}.npy", pr)
        P.assign(match_id=gid).to_parquet(f"{out}/pp/{season}/{gid}.parquet", index=False)
        sec = S.assign(d=S.t_end - S.t_start).groupby("phase").d.sum()
        return dict(league=lg, season=season, match_id=gid, status="ok", frames=len(F), frames_team=int((team > 0).sum()), pp=len(P), segments=len(S),
                    label_model=tag, label_fold=fold, sec=round(time.time() - t0, 1), **{f"min_{k}": round(float(sec.get(k, 0)) / 60, 2) for k in LB.PH_KO})
    except Exception as e:
        import traceback
        return dict(league=lg, season=season, match_id=gid, status=f"error {type(e).__name__}: {e} | {traceback.format_exc()[-400:]}"[:700], sec=round(time.time() - t0, 1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=16); ap.add_argument("--games", default=""); ap.add_argument("--out", default=OUT); a = ap.parse_args()
    GL = LB.game_list()
    T = GL[GL.has_trk_file & (GL.trk_bytes > 0) & ~GL.excluded]
    if a.games: T = T[T.match_id.isin([int(x) for x in a.games.split(",")])]
    tasks = [(r.league, int(r.season), int(r.match_id), a.out) for r in T.itertuples()]
    tasks.sort(key=lambda x: -GL.set_index("match_id").trk_bytes.get(x[2], 0))            # largest matches first (so that the workers finish evenly)
    print(f"경기 폴더 {len(GL)} · 트래킹 파일 있음 {int(GL.has_trk_file.sum())} · 빈 파일 {int((GL.has_trk_file & (GL.trk_bytes == 0)).sum())} · 불완전 목록 {int(GL.excluded.sum())} · 대상 {len(tasks)}", flush=True)
    t0 = time.time()
    with Pool(min(a.workers, 16)) as p:
        R = []
        for i, r in enumerate(p.imap_unordered(work, tasks, chunksize=1)):
            R.append(r)
            if (i + 1) % 50 == 0: print(f"  {i + 1}/{len(tasks)} · {time.time() - t0:.0f}s · 오류 {sum(1 for x in R if x['status'] != 'ok')}", flush=True)
    D = pd.DataFrame(R).sort_values(["league", "season", "match_id"])
    os.makedirs(a.out, exist_ok=True); D.to_csv(f"{a.out}/phase_status{'_test' if a.games else ''}.csv", index=False)
    print(f"끝 {time.time() - t0:.0f}s · 상태 {D.status.str.split(' ').str[0].value_counts().to_dict()}", flush=True)
    for r in D[D.status != "ok"].head(5).itertuples(): print(r.match_id, r.status)
