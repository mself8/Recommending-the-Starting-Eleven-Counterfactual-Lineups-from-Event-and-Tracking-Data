"""Phase-points target, defined per segment. The possession definition and the phases are those of the _clear version (attempts.py --variant clear), unchanged.

Stage height h: build-up, transition, set play 0, create 1, finish 3, shot 6.
A segment (one attempt) starts at the height h(φ) of its own phase. Moves back to a lower stage are not treated specially (the _clear labels are smoothed, so a remaining move back that is followed by a move up is a real new advance).
  When a segment ends and the next segment of the same possession is at a higher stage, the phase of the segment gets h(next) − h(φ) points. If it is the same or lower, 0.
  Each shot within the segment gives 6 − h(φ) points to the phase of that segment. Penalty kicks are excluded and own goals are ignored.
  Losing the ball or the end of the possession gives 0. The sum over one possession has no cap.
Possession = the attempts with the same (match, attacking team, poss_id) (in attempt_id order). Segment = one attempt.

Outputs (<DATA_ROOT>/pipe/labels/; existing files are not overwritten)
  points_clear.parquet      team-match: match_id, team_id, opp_id, season, league, date, home, P_bu, P_cr, P_fin, P_tr, P_sp, T, T_opp, D (= T − T_opp), n_poss
  points_clear_seg.parquet  segment (attempt): attempt_id, match_id, team_id, poss_id, k (order within the possession), phase_code, h, pts, pts_next (points for moving up to the next segment),
                            pts_shot (points from shots), n_shot_np, n_pen, m_before (highest stage the possession reached before this segment, for statistics), reentry (the next segment's height is at or below a height already reached)
  points_clear_poss.parquet possession: match_id, team_id, poss_id, n_seg, start_phase, pts, shot, pts_reentry
Check: for each match, the rebuilt attempts are compared with attempts_clear.parquet (attempt_id, phase, possession, outcome, number of shots).
python points.py [--workers 4] [--games ...]
"""
import repo_paths as RP
import sys; sys.path.insert(0, f"{RP.REPO}/pipe/ingest26/labels_ctrl")
import argparse, json, os, time
import numpy as np, pandas as pd
from multiprocessing import Pool
import attempts as AT
import lablib as LB

OUT = LB.OUT
H = np.array([0, 1, 3, 0, 0])      # build-up, create, finish, transition, set play
SHOT = 6
EN = ["bu", "cr", "fin", "tr", "sp"]
REF = None


def poss_points(ph, nsh):
    """One possession: segment phase codes ph (in order), number of non-penalty shots per segment nsh
    → (segment points, points for moving up to the next segment, shot points, highest stage reached before the segment, re-entry flag)."""
    n = len(ph); h = H[np.asarray(ph)].astype(int)
    up = np.zeros(n, np.int16); sh = np.zeros(n, np.int16); mb = np.zeros(n, np.int16); re = np.zeros(n, bool)
    M = int(h[0])
    for k in range(n):
        mb[k] = M
        sh[k] = int(nsh[k]) * (SHOT - h[k])
        if nsh[k] > 0: M = SHOT
        if k + 1 < n and h[k + 1] > h[k]:
            up[k] = h[k + 1] - h[k]; re[k] = h[k + 1] <= M                  # next stage at or below a height already reached in this possession = re-entry after a move back
        if k + 1 < n: M = max(M, int(h[k + 1]))
    return up + sh, up, sh, mb, re


def game_points(task):
    lg, season, gid = task
    D, st = AT.build((lg, season, gid))
    if D is None: return None, None, dict(match_id=gid, status=st["status"])
    D = D.sort_values("attempt_id").reset_index(drop=True)
    ref = REF.get(gid)
    same = ref is not None and len(ref) == len(D) and all((ref[c].to_numpy() == D[c].to_numpy()).all() for c in ("attempt_id", "phase_code", "poss_id", "outcome", "n_shots"))
    rows = []; prow = []
    for (tm, pid), g in D.groupby(["team_id", "poss_id"], sort=False):
        g = g.sort_values("attempt_id"); ph = g.phase_code.to_numpy(); nsh = (g.n_shots - g.n_pen).to_numpy(); npn = g.n_pen.to_numpy()
        pts, up, shp, mb, re = poss_points(ph, nsh)
        for k, r in enumerate(g.itertuples()):
            rows.append((r.attempt_id, gid, int(tm), int(pid), k, int(ph[k]), int(H[ph[k]]), int(pts[k]), int(up[k]), int(shp[k]), int(nsh[k]), int(npn[k]), int(mb[k]), bool(re[k])))
        prow.append((gid, int(tm), int(pid), len(g), int(ph[0]), int(pts.sum()), bool((nsh > 0).any()), int(up[re].sum())))
    S = pd.DataFrame(rows, columns=["attempt_id", "match_id", "team_id", "poss_id", "k", "phase_code", "h", "pts", "pts_next", "pts_shot", "n_shot_np", "n_pen", "m_before", "reentry"])
    Pp = pd.DataFrame(prow, columns=["match_id", "team_id", "poss_id", "n_seg", "start_phase", "pts", "shot", "pts_reentry"])
    return S, Pp, dict(match_id=gid, status="ok", same_as_attempts_clear=bool(same), n_att=len(D))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=4); ap.add_argument("--games", default=""); a = ap.parse_args()
    AT.VARIANT = "clear"; AT.LAM = float(json.load(open(f"{OUT}/check/lambda.json"))["lam"]); AT.LINEUPS = {}          # players on the pitch are not needed
    AT.GAMES = pd.read_parquet(f"{OUT}/games.parquet").set_index("match_id")
    R0 = pd.read_parquet(f"{OUT}/attempts_clear.parquet", columns=["attempt_id", "match_id", "phase_code", "poss_id", "outcome", "n_shots"])
    REF = {g: d.sort_values("attempt_id").reset_index(drop=True) for g, d in R0.groupby("match_id")}
    st = pd.read_csv(f"{OUT}/phase_status.csv"); st = st[st.status == "ok"]
    tasks = [(r.league, int(r.season), int(r.match_id)) for r in st.itertuples()]
    if a.games: tasks = [x for x in tasks if x[2] in {int(v) for v in a.games.split(",")}]
    t0 = time.time()
    with Pool(min(a.workers, 4)) as p: R = p.map(game_points, tasks, chunksize=4)
    S = pd.concat([r[0] for r in R if r[0] is not None], ignore_index=True); Pp = pd.concat([r[1] for r in R if r[1] is not None], ignore_index=True)
    Q = pd.DataFrame([r[2] for r in R])
    G = AT.GAMES
    # team-match table (both teams of each tracking match, also teams with 0 points)
    seg = S.assign(ph=S.phase_code.map(dict(enumerate(EN)))).pivot_table(index=["match_id", "team_id"], columns="ph", values="pts", aggfunc="sum", fill_value=0)
    seg = seg.reindex(columns=EN, fill_value=0); seg.columns = [f"P_{e}" for e in EN]
    rows = []
    for g in sorted(set(S.match_id)):
        r = G.loc[g]
        for T, O, hm in ((int(r.home_team_id), int(r.away_team_id), True), (int(r.away_team_id), int(r.home_team_id), False)):
            x = seg.loc[(g, T)] if (g, T) in seg.index else pd.Series(0, index=seg.columns)
            rows.append(dict(match_id=g, team_id=T, opp_id=O, season=int(r.season), league=r.league, date=r.date, home=hm, **{c: int(x[c]) for c in seg.columns},
                             n_poss=int(((Pp.match_id == g) & (Pp.team_id == T)).sum())))
    TM = pd.DataFrame(rows); TM["T"] = TM[[f"P_{e}" for e in EN]].sum(1)
    TM = TM.merge(TM[["match_id", "team_id", "T"]].rename(columns={"team_id": "opp_id", "T": "T_opp"}), on=["match_id", "opp_id"]); TM["D"] = TM["T"] - TM["T_opp"]
    sfx = "_test" if a.games else ""
    TM.to_parquet(f"{OUT}/points_clear{sfx}.parquet", index=False); S.to_parquet(f"{OUT}/points_clear_seg{sfx}.parquet", index=False); Pp.to_parquet(f"{OUT}/points_clear_poss{sfx}.parquet", index=False)
    Q.to_csv(f"{OUT}/check/points_status{sfx}.csv", index=False)
    print(f"경기 {len(Q)} · 오류 {int((Q.status != 'ok').sum())} · attempts_clear 와 같은 경기 {int(Q.get('same_as_attempts_clear', pd.Series(dtype=bool)).fillna(False).sum())} · 팀-경기 {len(TM)} · 소유 {len(Pp):,} · {time.time() - t0:.0f}s")
