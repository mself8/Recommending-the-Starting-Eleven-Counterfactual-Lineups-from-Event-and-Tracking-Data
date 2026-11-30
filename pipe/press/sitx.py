"""Preparation of the situation-based pressing rows (rows_da.py): for each strong-pressure situation, extract from tracking and SPADL the values used to decide its kind, result and zone (one match at a time, CPU).

The situation table (sit) and the defender share table (sitw) are used as build.py wrote them; this script only makes the added values.
  since_loss_ms  time (ms) from the start of the attacking team's (opponent's) current possession to k0. Possession is read from the Bepro ball_state (home/away).
                 Measured only if that possession came from the defending team's possession while the ball stayed live (in-play turnover). A possession that
                 started after the ball went out (throw-in, goal kick, ...) or the first possession of a period gives NaN. Neutral frames do not change possession.
  since_ourev_ms event clock for comparison: ms from our (the defending team's) last on-ball SPADL event (fouls and non_action excluded) to k0.
                 NaN if an opponent set-play restart (throw-in, free kick, corner kick, goal kick, penalty) happened in between.
  back_min_dx    minimum displacement in the attacking direction (end x − start x, m) of the attacking team's passes and crosses (SPADL 0, 1) in [k0, k0+5 s]. NaN if none.
  ball_x, ball_y ball position at k0, in the attacking direction of the attacking team (opponent), actual pitch size L x W (the tensor's rule for reading defensive actions)
  zone           12-zone index of ball_x, ball_y (tensor zones.zone12)
sitd: situation x defender (w > 0): w (recomputed, for comparison with sitw), pmax = largest pressure intensity this defender puts on any single opponent.
Outputs: values/press/sitx/<season>/<mid>.parquet, values/press/sitd/<season>/<mid>.parquet
Usage: python sitx.py <season[,season]> [--only mid,...] [--workers K] [--log FILE]
"""
from __future__ import annotations
import repo_paths as RP
import argparse, json, os, sys, time, traceback
from functools import lru_cache
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import prs_lib as PL  # noqa: E402
import build as B  # noqa: E402

SPADL_ALL = Path(f"{RP.DATA}/pipe/ingest26/a26_merged/vaep_all/spadl_all.parquet")   # 2021–26 + new 2026 matches (existing rows unchanged)
PASS_TYPES = (0, 1)   # SPADL pass, cross
XOUT = Path(os.environ.get("PRESS_SITX_OUT", B.OUT))   # tests write elsewhere (the situation table sit is always read from B.OUT)


@lru_cache(maxsize=1)
def zone_fn():
    sys.path.insert(0, str(B.TENSOR))
    import zones as Z   # the tensor's 12 zones (read only)
    return Z.zone12


NOT_ONBALL = (8, 20)                           # SPADL foul, non_action: not on-ball events
RESTART = (2, 3, 4, 5, 6, 12, 13, 22)          # SPADL set-play restarts: throw_in, 2 freekick types, 2 corner types, shot_penalty, shot_freekick, goalkick


@lru_cache(maxsize=1)
def spadl_all_types():
    cols = ["game_id", "period_id", "time_seconds", "team_id", "type_id", "start_x", "end_x"]
    S = pd.read_parquet(SPADL_ALL, columns=cols)
    S["ms"] = np.rint(S.time_seconds.to_numpy(float) * 1000 + np.where(S.period_id.to_numpy() == 2, 2_700_000, 0)).astype(np.int64)
    return {g: d for g, d in S.groupby("game_id")}


def spadl_xy():
    return {g: d[d.type_id.isin(PASS_TYPES)] for g, d in spadl_all_types().items()}


def poss_runs(G):
    """Per 25 Hz frame: (team in possession, start time of that possession in ms, whether that possession started with an in-play turnover)."""
    F = G["F"]; st = G["state"]; ts = G["ts"]; po = G["po"]
    team = np.full(F, -1, np.int64); start = np.full(F, -1, np.int64); inplay = np.zeros(F, bool)
    code = {"home": G["home"], "away": G["away"]}
    for p_, (s0, n, _) in G["off"].items():
        cur, cst, cin, dead = -1, -1, False, False
        for i in range(s0, s0 + n):
            s = st[i]
            if s == "ballout":
                dead = True
            elif s in code:
                t = code[s]
                if cur < 0:
                    cur, cst, cin = t, int(ts[i]), False
                elif t != cur:
                    cur, cst, cin = t, int(ts[i]), (not dead)
                dead = False
            team[i] = cur; start[i] = cst; inplay[i] = cin
    return team, start, inplay


def match_extras(season, league, mid):
    S = pd.read_parquet(B.OUT / "sit" / str(season) / f"{mid}.parquet")
    if not len(S):
        return pd.DataFrame(), pd.DataFrame(), dict(match_id=mid, sit=0)
    G = PL.load_match(league, season, mid)
    jidx = {tm: {pid: j for j, pid in enumerate(T["ids"])} for tm, T in G["teams"].items()}
    rteam, rstart, rin = poss_runs(G)
    spa = spadl_all_types().get(mid)
    sp = spa[spa.type_id.isin(PASS_TYPES)] if spa is not None else None
    zone12 = zone_fn()
    bp, bv = G["ball_p"], G["ball_v"]
    X, D = [], []
    for r in S.itertuples():
        k0 = int(r.k0); At, Dt = int(r.att_team), int(r.def_team); per = int(r.period); ts0 = int(r.ts_star)
        assert int(G["ts"][k0]) == ts0, f"{mid}: k0 시각 불일치"
        # counter-press clock
        sl = float(ts0 - rstart[k0]) if (rteam[k0] == At and rin[k0]) else np.nan
        # counter-press event clock (for comparison): ms from our (the defending team's) last on-ball event before k0 to k0.
        # NaN if an opponent set-play restart happened in between
        sev = np.nan
        if spa is not None:
            e = spa[(spa.period_id == per) & (spa.ms <= ts0)]
            our = e[(e.team_id == Dt) & ~e.type_id.isin(NOT_ONBALL)]
            if len(our):
                tl = int(our.ms.max())
                rs = e[(e.team_id == At) & e.type_id.isin(RESTART) & (e.ms > tl)]
                sev = float(ts0 - tl) if not len(rs) else np.nan
        # forced backward: dx of the attacking team's passes and crosses in its attacking direction
        bmin, nb = np.nan, 0
        if sp is not None:
            e = sp[(sp.period_id == per) & (sp.team_id == At)]
            ms = e.time_seconds.to_numpy(float) * 1000 + (2_700_000 if per == 2 else 0)
            e = e[(ms >= ts0) & (ms <= ts0 + PL.WIN_MS)]
            if len(e):
                dx = (e.end_x - e.start_x).to_numpy(float) * (1.0 if At == G["home"] else -1.0)
                bmin = float(np.nanmin(dx)) if np.isfinite(dx).any() else np.nan; nb = int(len(e))
        # zone: ball position at k0 in the attacking team's direction, actual pitch size
        xn = (bp[k0, 0] + 52.5) / 105.0; yn = (bp[k0, 1] + 34.0) / 68.0
        Xr, Yr = xn * G["L"], yn * G["W"]
        sg = G["sign"].get((int(G["po"][k0]), At), 0)
        bx, by = (Xr, Yr) if sg > 0 else (G["L"] - Xr, G["W"] - Yr)
        z = int(zone12(np.array([bx]), np.array([by]), G["L"], G["W"])[0]) if sg != 0 else -1
        X.append(dict(match_id=mid, input_i=int(r.input_i), since_loss_ms=sl, since_ourev_ms=sev, back_min_dx=bmin, n_att_pass=nb,
                      ball_x=float(bx), ball_y=float(by), zone=z, L=G["L"], W=G["W"], sign_att=int(sg)))
        # largest pressure intensity per defender
        TA, TD = G["teams"][At], G["teams"][Dt]; cj = jidx[At][int(r.target)]
        pm = PL.pi_matrix(TD["P"][k0], TD["V"][k0], TA["P"][k0], TA["V"][k0], cj, bp[k0], bv[k0]).astype(np.float64)
        w = PL.credit_weights(pm); pmax = pm.max(0) if pm.shape[0] else np.zeros(pm.shape[1])
        for j in np.flatnonzero(w > 0):
            D.append(dict(match_id=mid, input_i=int(r.input_i), api_pid=int(TD["ids"][j]), w=float(w[j]), pmax=float(pmax[j])))
    X = pd.DataFrame(X); D = pd.DataFrame(D)
    return X, D, dict(match_id=mid, sit=len(X), cp=int((X.since_loss_ms <= PL.WIN_MS).sum()), back8=int((X.back_min_dx <= -8).sum()),
                      zone_missing=int((X.zone < 0).sum()), sitd=len(D))


def one(args):
    season, league, mid = args
    dst = XOUT / "sitx" / str(season) / f"{mid}.parquet"
    if dst.exists():
        return mid, "skip"
    if not (B.OUT / "sit" / str(season) / f"{mid}.parquet").exists():
        return mid, "no sit"
    t0 = time.time()
    try:
        X, D, qa = match_extras(season, league, mid)
        for sub, df in (("sitd", D), ("sitx", X)):          # write sitx last so that only finished matches are skipped
            p = XOUT / sub / str(season); p.mkdir(parents=True, exist_ok=True); df.to_parquet(p / f"{mid}.parquet", index=False)
        qa["sec"] = round(time.time() - t0, 1)
        return mid, qa
    except Exception as ex:
        return mid, "ERR " + repr(ex)[:300] + " " + traceback.format_exc()[-600:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("seasons"); ap.add_argument("--only", default=""); ap.add_argument("--workers", type=int, default=4); ap.add_argument("--log", default="")
    a = ap.parse_args()
    ms = [(s, lg, m) for s, lg, m, _ in B.match_list([int(x) for x in a.seasons.split(",")])]
    if a.only:
        keep = {int(x) for x in a.only.split(",")}; ms = [m for m in ms if m[2] in keep]
    log = open(a.log, "a") if a.log else None
    print("matches", len(ms), flush=True)
    t0 = time.time(); n = 0; err = 0
    with Pool(a.workers) as pool:
        for mid, res in pool.imap_unordered(one, ms):
            n += 1
            if isinstance(res, str) and res.startswith("ERR"):
                err += 1; print(mid, res, flush=True)
            if log is not None:
                log.write(json.dumps(dict(mid=mid, res=res), default=str, ensure_ascii=False) + "\n"); log.flush()
            if n % 50 == 0 or n == len(ms):
                print(f"{n}/{len(ms)} err {err} {time.time() - t0:.0f}s", flush=True)
    print("done", round(time.time() - t0), "s, errors", err, flush=True)


if __name__ == "__main__":
    main()
