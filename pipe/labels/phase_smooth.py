"""Segment tables of the optional phase labels. Same format as the default labels (phase/).
--variant smooth → phase_smooth/<season>/<match_id>.parquet: lablib.smooth (penalty λ for each label change within the same team possession), λ from check/lambda.json (chosen on the 2024 aligned matches).
--variant merge  → phase_merge/<season>/<match_id>.parquet: within the same team possession, segments shorter than 1 s are merged into the previous segment (select_merge.merge_short, same as merge in attempts.py).
--variant clear  → phase_clear/<season>/<match_id>.parquet: the team in possession is replaced by the clear possessions (attempts.clear_possessions) + smoothing. team_id can differ from the default labels.
python phase_smooth.py [--variant smooth|merge] [--workers 16]
"""
import repo_paths as RP
import sys; sys.path.insert(0, f"{RP.REPO}/pipe/labels")
import argparse, json, os
import numpy as np, pandas as pd
from multiprocessing import Pool
import lablib as LB

OUT = LB.OUT; LAM = float(json.load(open(f"{OUT}/check/lambda.json"))["lam"])


VARIANT = "smooth"


def one(task):
    season, gid = task
    FR = pd.read_parquet(f"{OUT}/frames/{season}/{gid}.parquet"); P = pd.read_parquet(f"{OUT}/pp/{season}/{gid}.parquet")
    tag, fold = LB.model_of(season, gid); team = FR.team.to_numpy(); tp = FR.tpid.to_numpy().astype(np.int64)
    if VARIANT == "smooth":
        lp = LB.L.lp_game(np.load(f"{OUT}/prob/{season}/{gid}.npy"), LB.bias_of(tag), P, team)
        lab = LB.smooth(lp, tp, LAM)
    elif VARIANT == "merge":
        import select_merge as SM
        lab = SM.merge_short(FR.lab.to_numpy().copy(), np.where(team > 0, tp, -1), FR.t.to_numpy(), 1.0)
    else:                                                                       # clear: team and possession replaced by the clear possessions + smoothing (same as clear in attempts.py)
        import attempts as AT
        lg = "K-LEAGUE1" if os.path.exists(f"{LB.RAW}/K-LEAGUE1/{season}/match/{gid}") else "K-LEAGUE2"
        E = AT.events(lg, season, gid); spmap = dict(zip(P.i.to_numpy(), np.where(P.setpiece.to_numpy(), P.sp_type.to_numpy(), 0)))
        team, tp, reas = AT.clear_possessions(FR, P, E, spmap)
        lp = LB.L.lp_game(np.load(f"{OUT}/prob/{season}/{gid}.npy"), LB.bias_of(tag), P, team); lp[reas] = 0.0
        lab = LB.smooth(lp, np.where(team > 0, tp, -1), LAM)
    lab[team <= 0] = -1
    S = LB.segments(gid, FR.period.to_numpy(), FR.t.to_numpy(), team, lab); S["label_model"] = tag; S["label_fold"] = fold
    if VARIANT in ("smooth", "clear"): S["smooth_lambda"] = LAM
    if VARIANT == "merge": S["merge_sec"] = 1.0
    d = f"{OUT}/phase_{VARIANT}/{season}"; os.makedirs(d, exist_ok=True); S.to_parquet(f"{d}/{gid}.parquet", index=False)
    return gid, float((lab[team > 0] != FR.lab.to_numpy()[team > 0]).mean()) if (team > 0).any() else 0.0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=16); ap.add_argument("--variant", default="smooth", choices=["smooth", "merge", "clear"]); a = ap.parse_args()
    VARIANT = a.variant
    st = pd.read_csv(f"{OUT}/phase_status.csv"); st = st[st.status == "ok"]
    with Pool(min(a.workers, 16)) as p: R = p.map(one, [(int(r.season), int(r.match_id)) for r in st.itertuples()], chunksize=4)
    ch = np.array([r[1] for r in R]); print(f"{VARIANT} 구간 {len(R)}경기 · 기본 라벨과 다른 프레임 비율 평균 {ch.mean():.3f} (최대 {ch.max():.3f})")
