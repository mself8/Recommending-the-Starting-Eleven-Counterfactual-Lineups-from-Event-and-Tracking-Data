"""All 2024–25 matches: phase v2 segment table + phase of each SPADL action + event↔tracking time alignment error.

Action time  t_ms = time_seconds·1000 + (P2_OFFSET_MS in the second half) + LAG_MS  → nearest 10 Hz frame of the same period.
Action phase (from the acting team's view)
  route 0 direct   that frame is in play (pair>0)
  route 1 snap     if that frame is excluded (ballout, neutral), the nearest in-play frame within ±SNAP_MS
  route 2 dead     no in-play frame within that window (set-play restart, right after the ball went out, etc.) → none
  route 3 gap      no tracking frame at all within ±0.5 s → none
  route 4 notrk    match without tracking (no file, or one of the 57 matches in excluded_tracking_matches) → none
Alignment error (SPADL home +x convention ↔ tracking coordinates in the home attack direction)
  ball_err   start point of passes, crosses and shots vs tracking ball position at the same time (m, with each pitch's L and W)
  lag scan   median error of the match for each lag in −3~+3 s (0.1 s steps) → best lag per match
  turnover   SPADL in-play change of possession (team differs from the previous action and not a restart type) vs nearest tracking turnover (tracking − SPADL, s)
  poss_agree tracking possession team at the time of a pass == team that made the pass
Outputs (<UPSTREAM_ROOT>/t2425_phase/)  phase_segments.parquet · action_phase.parquet · align_games.parquet · align_samples.parquet
Usage  python src/phase_v2/tag_events.py [--limit N] [--workers 40]
"""
from __future__ import annotations
import repo_paths as RP
import argparse, os, sys, time
from multiprocessing import Pool
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__)); import phase_rules as pr

EX = os.environ.get("PH_EX", f"{RP.UPSTREAM_VAEP}/output")
OUT = os.environ.get("PH_DIR", f"{RP.UPSTREAM}/t2425_phase")
SEASONS = [int(x) for x in os.environ.get("PH_SEASONS", "2024,2025").split(",")]   # 2026: PH_SEASONS=2026 PH_EX=<2026 view> PH_DIR=<2026 output> (default behaviour unchanged)
LAG_MS = 0          # the measured lag is close to 0, so no correction is applied
SNAP_MS = 1000
GAP_MS = 500
RESTART = {2, 3, 4, 5, 6, 22, 12, 13}     # throw_in·freekick×2·corner×2·goalkick·penalty·freekick shot
LAGS = np.round(np.arange(-3.0, 3.01, 0.1), 1)


def nearest(tm, q):
    k = np.clip(np.searchsorted(tm, q), 1, len(tm) - 1)
    return np.where(np.abs(tm[k - 1] - q) <= np.abs(tm[k] - q), k - 1, k)


def work(task):
    lg, season, gid, A = task
    t0 = time.time()
    try:
        fr, m = pr.frames(lg, season, gid)
    except Exception as e:
        return None, None, dict(game_id=gid, status=f"error {type(e).__name__}: {e}"[:200]), None
    seg = pr.segments(fr, m)
    n = len(A["action_id"]); ph = np.full(n, 8, np.int8); route = np.full(n, 3, np.int8)
    berr = np.full(n, np.nan); berr_flip = np.full(n, np.nan); poss_ok = np.full(n, np.nan)
    lagmed = {}
    to_off = []
    per = A["period_id"]; tsec = A["time_seconds"]; team = A["team_id"]; typ = A["type_id"]
    for po in (0, 1):
        g = fr[fr.period_order == po]
        if not len(g): continue
        sel = np.flatnonzero(per == po + 1)
        if not len(sel): continue
        tm = g.match_time.to_numpy().astype(float); pair = g.pair.to_numpy(); poss = g.poss.to_numpy()
        bx = g.bx.to_numpy(); by = g.by.to_numpy(); sh = m["sign_home"].get(po, 0)
        q = tsec[sel] * 1000 + (pr.P2_OFFSET_MS if po == 1 else 0)
        k = nearest(tm, q + LAG_MS); dt = np.abs(tm[k] - q - LAG_MS); cov = dt <= GAP_MS
        # phase
        kin = np.flatnonzero(pair > 0)
        pk = pair[k]; direct = cov & (pk > 0)
        kk = k.copy()
        if len(kin):
            j = kin[nearest(tm[kin], tm[k]) if len(kin) > 1 else np.zeros(len(k), int)]
            snap = cov & (pk == 0) & (np.abs(tm[j] - tm[k]) <= SNAP_MS)
            kk = np.where(snap, j, k)
        else: snap = np.zeros(len(k), bool)
        ok = direct | snap
        pp = pair[kk]; own = poss[kk] == team[sel]
        code = np.where(ok, 2 * (pp.astype(int) - 1) + np.where(own, 0, 1), 8)
        ph[sel] = code; route[sel] = np.where(direct, 0, np.where(snap, 1, np.where(cov, 2, 3)))
        # alignment error (coordinates in the home attack direction)
        if sh != 0:
            hx = bx if sh > 0 else 1 - bx; hy = by if sh > 0 else 1 - by
            sx = A["start_x"][sel] / 105; sy = A["start_y"][sel] / 68
            berr[sel] = np.where(cov, np.hypot((hx[k] - sx) * m["L"], (hy[k] - sy) * m["W"]), np.nan)
            berr_flip[sel] = np.where(cov, np.hypot((hx[k] - sx) * m["L"], (hy[k] - (1 - sy)) * m["W"]), np.nan)
            bt = np.isin(typ[sel], [0, 1, 11])
            for lag in LAGS:
                kl = nearest(tm, q + lag * 1000); okl = bt & (np.abs(tm[kl] - q - lag * 1000) <= GAP_MS)
                e = np.hypot((hx[kl] - sx) * m["L"], (hy[kl] - sy) * m["W"])[okl]
                lagmed.setdefault(lag, []).append(e[np.isfinite(e)])
        ps = typ[sel] == 0
        pv = poss[k] > 0
        poss_ok[sel] = np.where(cov & pv & ps, (poss[k] == team[sel]).astype(float), np.nan)
        # turnovers: times of in-play changes of possession in tracking vs SPADL changes
        lt = g.last_to.to_numpy(); tro = np.unique(lt[lt > -1e17])
        # confirmed SPADL change: the team changes and the next action is also by the new team, not a restart type, the previous action is not a shot or foul, the next action is not a restart
        tsel = team[sel]; ty_ = typ[sel]; nxt_same = np.r_[tsel[1:] == tsel[:-1], False]; nxt_rs = np.r_[np.isin(ty_[1:], list(RESTART)), True]
        chg = np.r_[False, tsel[1:] != tsel[:-1]] & nxt_same & ~nxt_rs & ~np.isin(ty_, list(RESTART)) & np.r_[False, ~np.isin(ty_[:-1], [11, 12, 13, 8])]
        if len(tro) and chg.any():
            qq = q[chg]; j = nearest(tro, qq) if len(tro) > 1 else np.zeros(len(qq), int)
            to_off.append((tro[j] - qq) / 1000)
    lagm = {lag: float(np.median(np.concatenate(v))) if sum(len(x) for x in v) else np.nan for lag, v in lagmed.items()}
    best = min(lagm, key=lambda z: lagm[z] if np.isfinite(lagm[z]) else 1e9) if lagm else np.nan
    to_off = np.concatenate(to_off) if to_off else np.array([])
    st = dict(game_id=gid, league=lg, season=season, status="ok", L=m["L"], W=m["W"], venue_ok=m["venue_ok"], n_actions=n,
              ball_err_med=float(np.nanmedian(berr)) if np.isfinite(berr).any() else np.nan,
              ball_err_flip_med=float(np.nanmedian(berr_flip)) if np.isfinite(berr_flip).any() else np.nan,
              best_lag=best, err_lag0=lagm.get(0.0, np.nan), err_best=lagm.get(best, np.nan),
              poss_agree=float(np.nanmean(poss_ok)) if np.isfinite(poss_ok).any() else np.nan,
              to_n=len(to_off), to_med=float(np.median(to_off)) if len(to_off) else np.nan,
              to_within1=float((np.abs(to_off) <= 1).mean()) if len(to_off) else np.nan, sec=round(time.time() - t0, 1))
    act = pd.DataFrame(dict(game_id=gid, action_id=A["action_id"], ph=ph, route=route))
    samp = pd.DataFrame(dict(game_id=gid, type_id=typ, berr=berr, berr_flip=berr_flip))
    samp = pd.concat([samp, pd.DataFrame(dict(game_id=gid, type_id=-1, berr=to_off, berr_flip=np.nan))])   # rows with type_id −1 = turnover offsets (s)
    return seg, act, st, samp


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--workers", type=int, default=40); a = ap.parse_args()
    g = pd.read_csv(f"{EX}/games.csv"); g = g[g.season.isin(SEASONS)]
    sp = pd.read_parquet(f"{EX}/spadl_all.parquet", columns=["game_id", "action_id", "period_id", "time_seconds", "team_id", "type_id", "start_x", "start_y"])
    sp = sp[sp.game_id.isin(set(g.game_id))].sort_values(["game_id", "period_id", "time_seconds", "action_id"])
    tasks, notrk = [], []
    for gid, A in sp.groupby("game_id"):
        lg = next((l for l in pr.LG if (pr.RAW / l / str(int(g.loc[g.game_id == gid, "season"].iloc[0])) / "match" / str(gid) / "tracking.parquet").exists()), None)
        season = int(g.loc[g.game_id == gid, "season"].iloc[0])
        f = pr.RAW / lg / str(season) / "match" / str(gid) / "tracking.parquet" if lg else None
        arr = {c: A[c].to_numpy() for c in A.columns if c != "game_id"}
        arr["team_id"] = np.nan_to_num(arr["team_id"], nan=-1).astype(np.int64)
        if f is None or f.stat().st_size == 0 or gid in pr.EXCLUDED: notrk.append((gid, arr)); continue
        tasks.append((lg, season, int(gid), arr))
    if a.limit: tasks = tasks[:a.limit]
    print(f"경기 {len(tasks)} (트래킹 없음 {len(notrk)}) · 작업자 {a.workers}", flush=True); t0 = time.time()
    with Pool(a.workers) as pool: res = pool.map(work, tasks, chunksize=1)
    ok = [r for r in res if r[0] is not None]
    seg = pd.concat([r[0] for r in ok], ignore_index=True)
    act = pd.concat([r[1] for r in ok] + [pd.DataFrame(dict(game_id=gid, action_id=arr["action_id"], ph=np.int8(8), route=np.int8(4))) for gid, arr in notrk], ignore_index=True)
    st = pd.DataFrame([r[2] for r in res] + [dict(game_id=gid, status="notrk") for gid, _ in notrk])
    smp = pd.concat([r[3] for r in ok], ignore_index=True)
    os.makedirs(OUT, exist_ok=True)
    seg.to_parquet(f"{OUT}/phase_segments.parquet", index=False); act.to_parquet(f"{OUT}/action_phase.parquet", index=False)
    st.to_parquet(f"{OUT}/align_games.parquet", index=False); smp.to_parquet(f"{OUT}/align_samples.parquet", index=False)
    print(f"완료 {time.time() - t0:.0f}s · 상태 {st.status.str.split(' ').str[0].value_counts().to_dict()} · 행동 {len(act):,}", flush=True)


if __name__ == "__main__":
    main()
