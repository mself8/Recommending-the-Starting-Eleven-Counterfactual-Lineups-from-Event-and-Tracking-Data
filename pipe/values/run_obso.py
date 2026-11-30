"""Runner OBSO for run rows T01-T08 (value step).

OBSO_j = sum_r T(r | ball) * PPCF_j(r) * S(r)       (Spearman 2018, player share of pitch control)
  T      next on-ball location: data/static/Transition_gauss.csv of the public OBSO code (public default, sigma ~ 14 m), cropped at the
         ball cell as in obso.calc_obso of the public OBSO code and renormalised to sum 1 over the 50 x 32 pitch grid
  PPCF_j Spearman pitch control share of runner j. Integration = pitch_control.calculate_pitch_control_at_target of the public OBSO code
         (FoT defaults: vmax 5 m/s, reaction 0.7 s, sigma 0.45, lambda 4.3, defending GK lambda x 3, ball 15 m/s,
         dt 0.04 s, 10 s, tol 0.02), split per attacker; under the attacking-control veto the share goes to the first arriver.
         Offside attackers (beyond max(second-last defender incl. GK, ball, halfway) + 0.2 m) are removed, as in check_offsides of the public OBSO code.
  S      season xT grid (xtlib), bilinear on the 50 x 32 cell centres
  cells  top 99.5% of T mass and within 25 m of the runner (median error 0.03%)
Value frame: targeted run -> frame of the pass to the runner (pass frame may lie up to 3 s after the run, as the detector);
             other runs -> 5 Hz scan of [f0, f1] (plus f1), maximum OBSO_j. Frames used: runner's team in possession
             (ball_state), runner present; ball from tracking, else the carrier (passer at a pass frame).
Speeds capped at 12 m/s. Pitch from the match (L x W), coordinates flipped so the runner's team attacks +x.
Runs: v5 detector output of the earlier pipeline (kind == 'obr'), env.EV per season. Row: group dep/wid/sho/box x received -> T01..T08.

Detector source: --events DIR (or env VALUES_EV_<season>); default env.EV. Stored per row as events_dir.
Run:  python run_obso.py --season 2025 --workers 16          (per-match parts in values/runs/parts/<season>/)
      python run_obso.py --season 2025 --collect              (concatenate parts -> values/runs/runs_<season>.parquet)
      python run_obso.py --season 2025 --games 165299 165300  (selected matches only)
"""
from __future__ import annotations

import repo_paths as RP
import argparse
import os
import sys
import time
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import env  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from numba import njit  # noqa: E402

OUTD = f"{env.OUT}/runs"
TRANS = np.loadtxt(f"{RP.OBSO_ROOT}/data/static/Transition_gauss.csv", delimiter=",")   # 64 x 100 (y, x)
NX, NY = 50, 32
VMAX, REACT, SIG, LAM, BALLV, DT, TMAX, TOL = 5.0, 0.7, 0.45, 4.3, 15.0, 0.04, 10.0, 0.02
LAM_GK = 3.0 * LAM
TTC = 3.0 * np.log(10.0) * (np.sqrt(3.0) * SIG / np.pi + 1.0 / LAM)     # time_to_control_att == _def (kappa_def = 1)
NMAX = int(round((TMAX + DT) / DT))
MASS, RADIUS, VCAP, OFF_TOL = 0.995, 25.0, 12.0, 0.2
PASS_WIN = (-10, 30)        # pass frame search around the run, 10 Hz frames: 1 s before f0 .. 3 s after f1
ROW = {("dep", True): "T01", ("dep", False): "T02", ("wid", True): "T03", ("wid", False): "T04",
       ("sho", True): "T05", ("sho", False): "T06", ("box", True): "T07", ("box", False): "T08"}


@njit(cache=True)
def ppcf_runner(tx, ty, bx, by, has_ball, ap, av, dp, dv, lam_d, jr):
    """PPCF of attacker jr at (tx, ty). Same integration as calculate_pitch_control_at_target of the public OBSO code, kept per attacker."""
    btt = np.sqrt((tx - bx) ** 2 + (ty - by) ** 2) / BALLV if has_ball else 0.0
    na = ap.shape[0]; nd = dp.shape[0]
    ta = np.empty(na); td = np.empty(nd)
    for i in range(na):
        rx = ap[i, 0] + av[i, 0] * REACT; ry = ap[i, 1] + av[i, 1] * REACT
        ta[i] = REACT + np.sqrt((tx - rx) ** 2 + (ty - ry) ** 2) / VMAX
    for i in range(nd):
        rx = dp[i, 0] + dv[i, 0] * REACT; ry = dp[i, 1] + dv[i, 1] * REACT
        td[i] = REACT + np.sqrt((tx - rx) ** 2 + (ty - ry) ** 2) / VMAX
    tma = ta.min(); tmd = td.min()
    if tma - max(btt, tmd) >= TTC:
        return 0.0
    if tmd - max(btt, tma) >= TTC:
        return 1.0 if np.argmin(ta) == jr else 0.0
    acc_a = np.zeros(na); acc_d = np.zeros(nd)
    pa = 0.0; pd_ = 0.0; k = 1
    while 1.0 - (pa + pd_) > TOL and k < NMAX:
        T = btt - DT + k * DT
        rem = 1.0 - pa - pd_
        npa = 0.0; npd = 0.0
        for i in range(na):
            if ta[i] - tma < TTC:
                acc_a[i] += rem * LAM * DT / (1.0 + np.exp(-np.pi / np.sqrt(3.0) / SIG * (T - ta[i])))
            npa += acc_a[i]
        for i in range(nd):
            if td[i] - tmd < TTC:
                acc_d[i] += rem * lam_d[i] * DT / (1.0 + np.exp(-np.pi / np.sqrt(3.0) / SIG * (T - td[i])))
            npd += acc_d[i]
        pa = npa; pd_ = npd; k += 1
    return acc_a[jr]


@njit(cache=True)
def obso_runner(cx, cy, w, bx, by, has_ball, ap, av, dp, dv, lam_d, jr):
    tot = 0.0
    for c in range(cx.shape[0]):
        if w[c] > 0.0:
            tot += w[c] * ppcf_runner(cx[c], cy[c], bx, by, has_ball, ap, av, dp, dv, lam_d, jr)
    return tot


_TCACHE = {}


def t_window(gx, gy):
    """Transition crop for ball cell (gx, gy), as in calc_obso of the public OBSO code, normalised to 1; plus the 99.5% mass mask (flattened y*NX + x)."""
    key = (gx, gy)
    if key not in _TCACHE:
        T = TRANS[31 - gy:63 - gy, 49 - gx:99 - gx].ravel()
        T = T / T.sum()
        order = np.argsort(-T); cs = np.cumsum(T[order])
        keep = np.zeros(T.size, bool); keep[order[:np.searchsorted(cs, MASS) + 1]] = True
        _TCACHE[key] = (T, keep)
    return _TCACHE[key]


def s_grid(season, L, W):
    """Season xT bilinear on the 50 x 32 cell centres (flattened y*NX + x)."""
    import xtlib
    X = xtlib.grid(season).reshape(12, 8)
    xs = (np.arange(NX) + 0.5) * L / NX; ys = (np.arange(NY) + 0.5) * W / NY
    u = np.clip(xs / (L / 12) - 0.5, 0, 11); v = np.clip(ys / (W / 8) - 0.5, 0, 7)
    i0 = np.minimum(np.floor(u).astype(int), 10); k0 = np.minimum(np.floor(v).astype(int), 6)
    fu = u - i0; fv = v - k0
    S = np.empty((NY, NX))
    for a in range(NY):
        S[a] = ((1 - fu) * (1 - fv[a]) * X[i0, k0[a]] + fu * (1 - fv[a]) * X[i0 + 1, k0[a]]
                + (1 - fu) * fv[a] * X[i0, k0[a] + 1] + fu * fv[a] * X[i0 + 1, k0[a] + 1])
    return S.ravel(), xs, ys


def frame_value(G, f, j, ball_xy, S, CX, CY):
    """OBSO_j at frame f for player index j. Returns (value, offside, ok)."""
    L, W = G["L"], G["W"]; team = G["team"]; tj = team[j]
    sg = int(G["sgn"][f, j]) or 1
    P = G["POS"][f].astype(float); V = G["VEL"][f].astype(float)
    if sg < 0:
        P = np.column_stack([L - P[:, 0], W - P[:, 1]]); V = -V
    sp = np.hypot(V[:, 0], V[:, 1]); cap = sp > VCAP
    V[cap] *= (VCAP / sp[cap])[:, None]
    ok = ~np.isnan(P[:, 0])
    att = np.flatnonzero(ok & (team == tj)); dfn = np.flatnonzero(ok & (team != tj) & (team > 0))
    if j not in att or len(dfn) < 2:
        return np.nan, False, False
    bx, by = ball_xy
    if sg < 0:
        bx, by = L - bx, W - by
    second = np.sort(P[dfn, 0])[-2]
    line = max(second, bx, L / 2) + OFF_TOL
    off = P[att, 0] > line
    if off[np.flatnonzero(att == j)[0]]:
        return 0.0, True, True
    att = att[~off]; jr = int(np.flatnonzero(att == j)[0])
    gx = int(np.clip(bx // (L / NX), 0, NX - 1)); gy = int(np.clip(by // (W / NY), 0, NY - 1))
    T, keep = t_window(gx, gy)
    near = keep & (np.hypot(CX - P[j, 0], CY - P[j, 1]) <= RADIUS)
    idx = np.flatnonzero(near)
    if not len(idx):
        return 0.0, False, True
    lam_d = np.where(G["gk"][dfn], LAM_GK, LAM).astype(np.float64)
    v = obso_runner(CX[idx], CY[idx], (T * S)[idx], float(bx), float(by), True,
                    np.ascontiguousarray(P[att]), np.ascontiguousarray(V[att]),
                    np.ascontiguousarray(P[dfn]), np.ascontiguousarray(V[dfn]), lam_d, jr)
    return float(v), False, True


def work(task):
    lg, season, gid, outdir, evd = task
    import load_v5
    import xtlib
    t0 = time.time()
    try:
        ev = pd.read_parquet(f"{evd}/{gid}.parquet")
        rn = ev[ev.kind == "obr"].reset_index(drop=True)
        if not len(rn):
            return dict(game_id=gid, status="no_runs")
        G = load_v5.load(lg, season, gid)
        L, W, F = G["L"], G["W"], G["F"]
        S, xs, ys = s_grid(season, L, W)
        CX = np.tile(xs, NY); CY = np.repeat(ys, NX)
        car = np.full(F, -1)
        for p in G["pp"]:
            car[p["f0"]:p["f1"] + 1] = p["k"]
        passes = [(p["f1"], p["k"], p["team"], p["target"]) for p in G["pp"] if p["end"] == "pass" and p["target"] is not None]
        pf_arr = np.array([q[0] for q in passes]); pk_arr = np.array([q[1] for q in passes])
        pt_arr = np.array([q[2] for q in passes]); ptg_arr = np.array([q[3] for q in passes])
        BX, BY, poss, bs, pres = G["BX"], G["BY"], G["poss"], G["bs"], G["pres"]

        def ball_at(f, passer=None):
            if np.isfinite(BX[f]) and np.isfinite(BY[f]):
                return (float(BX[f]), float(BY[f]))
            k = passer if passer is not None else car[f]
            if k is not None and k >= 0 and pres[f, k]:
                return (float(G["POS"][f, k, 0]), float(G["POS"][f, k, 1]))
            return None

        rows = []
        for r in rn.itertuples():
            pid = int(r.pid); j = G["pidx"][pid]; tj = G["team"][j]; f0, f1 = int(r.f0), int(r.f1)
            cand, kind, passer = [], "max", None
            if bool(r.targeted) and len(passes):
                m = (ptg_arr == pid) & (pt_arr == tj) & (pf_arr >= f0 + PASS_WIN[0]) & (pf_arr <= f1 + PASS_WIN[1])
                if m.any():
                    ii = np.flatnonzero(m); d = np.where(pf_arr[ii] < f0, f0 - pf_arr[ii], np.where(pf_arr[ii] > f1, pf_arr[ii] - f1, 0))
                    q = ii[np.lexsort((pf_arr[ii], d))[0]]
                    pf = int(pf_arr[q])
                    if bs[pf] != "ballout" and pres[pf, j]:
                        cand, kind, passer = [pf], "pass", int(pk_arr[q])
            def scan():
                fs = list(range(f0, f1 + 1, 2))
                if fs[-1] != f1:
                    fs.append(f1)
                return [f for f in fs if poss[f] == tj and bs[f] != "ballout" and pres[f, j]]

            def evaluate(frames, psr):
                best, n = (-1.0, None, False), 0
                for f in frames:
                    b = ball_at(f, psr)
                    if b is None:
                        continue
                    v_, off_, ok_ = frame_value(G, f, j, b, S, CX, CY)
                    if not ok_:
                        continue
                    n += 1
                    if v_ > best[0]:
                        best = (v_, f, off_)
                return best, n

            if cand:
                best, n_ok = evaluate(cand, passer)
                if best[1] is None:
                    kind = "max_no_pass"; best, n_ok = evaluate(scan(), None)
            else:
                kind = "max" if not bool(r.targeted) else "max_no_pass"
                best, n_ok = evaluate(scan(), None)
            v, vf, off = best
            if vf is None:
                v, vf, kind = 0.0, f1, "none"
            per = int(G["per"][vf])
            ax_v, ay_v = float(G["AX"][vf, j]), float(G["AY"][vf, j])
            ax_e, ay_e = float(G["AX"][f1, j]), float(G["AY"][f1, j])
            clip = lambda a, b: (np.clip(np.nan_to_num(a), 0, L - 1e-3), np.clip(np.nan_to_num(b), 0, W - 1e-3))
            rows.append(dict(game_id=gid, season=season, league=lg, api_pid=pid, team_id=int(tj), shirt=G["shirt"].get(pid, -1),
                             row_id=ROW[(r.group, bool(r.received))], group=r.group, received=bool(r.received), targeted=bool(r.targeted),
                             got=bool(r.got), linked_po=bool(r.linked_po), dangerous_v5=bool(r.dangerous),
                             f0=f0, f1=f1, t0=float(G["tm"][f0]), t1=float(G["tm"][f1]),
                             vf=int(vf), vf_kind=kind, n_eval=n_ok, period=per + 1, t=float(G["tm"][vf]), t_period=float(G["tm"][vf]) - 2700.0 * per,
                             frame_index=int(G["fr"].frame_index.iloc[vf]), ax=ax_v, ay=ay_v, ax_end=ax_e, ay_end=ay_e, L=L, W=W,
                             value=v, offside=bool(off), xt_v=float(xtlib.xt_at(*clip(ax_v, ay_v), season, L, W)),
                             xt_end=float(xtlib.xt_at(*clip(ax_e, ay_e), season, L, W))))
        D = pd.DataFrame(rows)
        D["events_dir"] = evd
        os.makedirs(outdir, exist_ok=True)
        D.to_parquet(f"{outdir}/{gid}.parquet", index=False)
        return dict(game_id=gid, status="ok", sec=round(time.time() - t0, 1), n=len(D), n_none=int((D.vf_kind == "none").sum()),
                    n_pass=int((D.vf_kind == "pass").sum()), n_max_no_pass=int((D.vf_kind == "max_no_pass").sum()))
    except Exception as e:
        import traceback
        return dict(game_id=gid, status=f"error {type(e).__name__}: {e} {traceback.format_exc()[-400:]}"[:600])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--season", type=int, required=True); ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--games", type=int, nargs="*"); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=OUTD); ap.add_argument("--collect", action="store_true")
    ap.add_argument("--events", default=None, help="detector events folder (<game_id>.parquet); default env.ev_dir(season)")
    a = ap.parse_args()
    parts = f"{a.out}/parts/{a.season}"
    evd = env.ev_dir(a.season, a.events)
    tasks = env.games(a.season, evd)
    print(f"{a.season}: events {evd}", flush=True)
    if a.games:
        tasks = [t for t in tasks if t[2] in set(a.games)]
    if a.limit:
        tasks = tasks[:a.limit]
    if a.collect:
        kinds = {t[2]: set(pd.read_parquet(f"{evd}/{t[2]}.parquet", columns=["kind"]).kind.unique()) for t in tasks}
        no_runs = sorted(g for g, k in kinds.items() if "obr" not in k)
        if no_runs:
            print(f"matches without runs in the detector output (skipped): {len(no_runs)} {no_runs}", flush=True)
        fs = [f"{parts}/{t[2]}.parquet" for t in tasks if t[2] not in set(no_runs)]
        miss = [f for f in fs if not os.path.exists(f)]
        assert not miss, f"missing parts: {len(miss)} e.g. {miss[:3]}"
        D = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
        src = sorted(D.events_dir.unique().tolist())
        assert src == [evd], f"parts come from {src}, expected {evd}: re-run those matches first"
        pl = pd.read_csv(env.PLAYERS_CSV, usecols=["game_id", "team_id", "player_id", "jersey_number"]).rename(columns={"jersey_number": "shirt"})
        D = D.merge(pl.drop_duplicates(["game_id", "team_id", "shirt"]), on=["game_id", "team_id", "shirt"], how="left")
        D["player_id"] = D.player_id.astype("Int64")
        D.to_parquet(f"{a.out}/runs_{a.season}.parquet", index=False)
        print(f"runs_{a.season}: matches {D.game_id.nunique()}, runs {len(D):,}, player_id bridged {D.player_id.notna().mean():.4f}, "
              f"value frame {D.vf_kind.value_counts().to_dict()}, offside at value frame {D.offside.mean():.4f}, zero {(D.value == 0).mean():.4f}", flush=True)
        print(D.groupby("row_id").agg(n=("value", "size"), mean=("value", "mean"), median=("value", "median"), xt_end=("xt_end", "mean")).round(5).to_string())
        return
    # warm up numba once per process (cache=True keeps the compiled code)
    ppcf_runner(0.0, 0.0, 1.0, 1.0, True, np.zeros((2, 2)), np.zeros((2, 2)), np.ones((2, 2)), np.zeros((2, 2)), np.ones(2) * LAM, 0)
    t0 = time.time()
    with Pool(a.workers) as p:
        st = pd.DataFrame(p.map(work, [t + (parts, evd) for t in tasks], chunksize=1))
    os.makedirs(a.out, exist_ok=True)
    tag = "" if not (a.games or a.limit) else "_partial"
    st.to_csv(f"{a.out}/status_{a.season}{tag}.csv", index=False)
    print(f"{a.season}: matches {len(tasks)}, status {st.status.str.split(' ').str[0].value_counts().to_dict()}, runs {int(st.get('n', pd.Series([0])).sum()):,}, "
          f"{time.time() - t0:.0f}s, per match median {st.sec.median() if 'sec' in st else float('nan')}s", flush=True)
    bad = st[~st.status.isin(["ok", "no_runs"])]
    if len(bad):
        print(bad.status.head(3).tolist(), flush=True)


if __name__ == "__main__":
    main()
