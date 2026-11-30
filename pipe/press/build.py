"""Build the exPressV2 situation table, inputs and contact links (one match at a time, CPU). Situation = the exPress paper definition.

One situation = one strong-pressure situation under the paper definition (lists of the pressure detector, <PRESS_ROOT>/out/press/, definition = paper, read only).
  For each attacking team and period, take the frames where the largest pressure intensity of a defender on the ball carrier
  (paper direction: defender -> ball carrier, using the sooner of reaching the carrier or the ball, 0 below 2 m/s) exceeds 0.9;
  a gap of more than 5 s starts a new situation, whose first frame is k0. The situation is dropped if the presser is below 2 m/s at that moment.
  Share weight w = at k0, for each defending player, the sum of his pressure intensities on the individual opponents that exceed 0.5 (paper Sec. 2.5).
  Label y5 = a ball-gaining action of the defending team within 5 s after k0 (detect.is_gain, raw events). Stored next to the success flag of the pressure detector's list for comparison.
  Input = 9 evenly spaced frames among the live frames in the 5 s before k0, plus k0 (same sampling as _load_data in the public code); 23 nodes x 18 channels + event type per frame.
Contact links (rule for attaching values to rows): situation s is linked to possession segment p <=> the press target of s is the ball carrier of p and
  k0 lies in the contact window of p [first contact entry, segment end]. Each contact defender d of a linked segment receives C_d = xPr x w_d / Σw (0 if w_d = 0).
  Contacts without a link get value 0. For reporting, links under the defender-window rule and under a ±1 s relaxed rule are also recorded.
Outputs (per match)
  values/press/sit/<season>/<mid>.parquet      strong-pressure situation table (one row per situation, input_i = input index)
  values/press/sitw/<season>/<mid>.parquet     situation x defender w (only defenders with w > 0)
  values/press/contact/<season>/<mid>.parquet  contact table (one row per detected contact; tensor row id, time, position)
  values/press/link/<season>/<mid>.parquet     contact x situation links (default rule) + w_d
  values/press/inputs/<season>/<mid>.npz       X[N,10,23,18] float16 (normalized), TY[N,10] uint8 (SPADL type+1), PRES[N,23], SL[N], Y[N]
Usage: python build.py <season[,season]> [--n N] [--only mid,...] [--workers K]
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

SSAC = Path(f"{RP.REPO}")
OUT = Path(os.environ.get("PRESS_OUT", Path(f"{RP.DATA}") / "pipe" / "values" / "press"))   # tests write elsewhere via PRESS_OUT
DET5 = Path(f"{RP.DATA}") / "pipe" / "detect5"
# 2026 detections = the ingest26 location (existing 267 + new 193 = 460 matches; the 4 existing matches with shifted coordinates, 219267, 219268, 219376 and 219380, are left out)
DET26 = Path(f"{RP.DATA}") / "pipe" / "ingest26" / "det26_m2425" / "sc_rep" / "events_v5"
PRESS_LIST = Path(f"{RP.PRESS_ROOT}/out/press")
VAEP_OOF = Path(f"{RP.UPSTREAM}/t2425_2026/vaep_all/vaep_oof.parquet")
SPADL_NEW26 = Path(f"{RP.DATA}") / "pipe" / "ingest26" / "vaep_new" / "spadl_all.parquet"   # newly imported 2026 matches (same converter, same columns)
TENSOR = SSAC / "pipe" / "tensor"
NON_ACTION = 20
RELAX_K = PL.FPS            # relaxed link for reporting: ±1 s
PRESS_RES = lambda rg, fb: "regain" if rg else ("back" if fb else "none")   # same as tracking.py


@lru_cache(maxsize=1)
def row_map():
    sys.path.insert(0, str(TENSOR))
    import config as TC   # master table of tensor rows (read only)
    return {k: TC.ROW_IDS[i] for k, i in TC.KEY2ROW.items()}


def match_list(seasons):
    """(season, league, mid, det_file). 2024–25 = detect5 (cls5f chain), 2026 = det26_m2425."""
    out = []
    m = pd.read_csv(DET5 / "models.csv")
    for r in m.itertuples():
        if r.season in seasons:
            out.append((int(r.season), r.league, int(r.game_id), str(DET5 / "events_v5" / f"{r.game_id}.parquet")))
    if 2026 in seasons:
        for f in sorted(DET26.glob("*.parquet")):
            mid = int(f.stem)
            lg = next((lg for lg in ("K-LEAGUE1", "K-LEAGUE2") if PL.match_dir(lg, 2026, mid).exists()), None)
            out.append((2026, lg, mid, str(f)))
    return out


@lru_cache(maxsize=1)
def spadl_all():
    cols = ["game_id", "period_id", "time_seconds", "type_id"]
    V = [pd.read_parquet(VAEP_OOF, columns=cols)]
    if SPADL_NEW26.exists():
        V.append(pd.read_parquet(SPADL_NEW26, columns=cols))
    V = pd.concat(V, ignore_index=True)
    return {g: d for g, d in V.groupby("game_id")}


def spadl_events(mid):
    """Output of the earlier pipeline's Bepro-to-SPADL converter (vaep_all, same ids in all seasons) -> (period_id, match clock ms, type_id+1). non_action removed."""
    d = spadl_all().get(mid)
    if d is None:
        return None
    d = d[d.type_id != NON_ACTION]
    ms = np.rint(d.time_seconds.to_numpy(float) * 1000 + np.where(d.period_id.to_numpy() == 2, 2_700_000, 0)).astype(np.int64)
    return pd.DataFrame(dict(period_id=d.period_id.to_numpy(int), ms=ms, ty=d.type_id.to_numpy(int) + 1)).sort_values("ms")


def frame_types(ev, per, ts_star, tfs):
    """As in the public code: events in the window [k0−5 s, k0] are merged onto the frame times with merge_asof (forward), then ffill; 0 if none."""
    if ev is None:
        return np.zeros(len(tfs), np.uint8)
    e = ev[(ev.period_id == per) & (ev.ms >= ts_star - PL.WIN_MS) & (ev.ms <= ts_star)]
    if not len(e):
        return np.zeros(len(tfs), np.uint8)
    em = e.ms.to_numpy(); ety = e.ty.to_numpy()
    out = np.zeros(len(tfs), np.int64)
    for i, tf in enumerate(tfs):
        j = np.searchsorted(em, tf, side="left")          # first event at or after that frame time
        out[i] = ety[j] if j < len(em) else (out[i - 1] if i > 0 else 0)   # if none: previous frame's value (ffill), 0 for the first frame
    return out.astype(np.uint8)


def press_list(league, season, mid):
    f = PRESS_LIST / f"{league}_{season}_{mid}.parquet"
    if not f.exists():
        return None
    P = pd.read_parquet(f)
    if not len(P):
        return P
    return P[P.definition == "paper"].sort_values(["period_id", "k0"]).reset_index(drop=True)


def find_presses(pmax, frame_ids, speed):
    """Same as find_presses in the pressure detector's press_lib: frames above 0.9; a gap of more than 5 s (125 frames) starts a new situation; first frame only; presser at least 2 m/s."""
    hit = np.where(pmax > PL.PRESS_P)[0]
    out, prev = [], None
    for k in hit:
        if prev is None or frame_ids[k] - frame_ids[prev] > 125:
            if speed[k] >= PL.SPEED_MIN:
                out.append(k)
        prev = k
    return out


def presses_paper(G, ev):
    """For matches without a pressure-detector list (newly imported 2026 matches): the paper-direction part of the pressure detector's src/detect.py, ported to our arrays.
    The returned columns have the same names as in the list (period_id, k0, ts, att_team, def_team, presser, target, pi, presser_speed, success)."""
    F = G["F"]; ts = G["ts"]; po = G["po"]; bp, bv = G["ball_p"], G["ball_v"]
    fid = np.zeros(F, np.int64)
    for p_, (s, n, _) in G["off"].items():
        fid[s:s + n] = np.arange(1, n + 1)
    recs = []
    for att, dfn in ((G["home"], G["away"]), (G["away"], G["home"])):
        A, D = G["teams"][att], G["teams"][dfn]
        idx = np.flatnonzero((G["car_team"] == att) & (G["car_j"] >= 0))
        if not len(idx):
            continue
        cj = G["car_j"][idx]
        cp = A["P"][idx, cj]; cv = np.nan_to_num(A["V"][idx, cj])
        ok = ~np.isnan(cp[:, 0]) & ~np.isnan(bp[idx, 0])
        idx, cj, cp, cv = idx[ok], cj[ok], cp[ok], cv[ok]
        dp = np.nan_to_num(D["P"][idx]); dv = np.nan_to_num(D["V"][idx])
        t_car = PL.tti(dp, dv, cp[:, None, :], cv[:, None, :])[:, 0, :]
        t_ball = PL.tti(dp, dv, bp[idx][:, None, :], np.nan_to_num(bv[idx])[:, None, :])[:, 0, :]
        p = PL.prob(np.minimum(t_car, t_ball))
        p[np.linalg.norm(dv, axis=-1) < PL.SPEED_MIN] = 0.0
        p[np.isnan(D["P"][idx][..., 0])] = 0.0
        j = p.argmax(1); pm = p.max(1)
        sp = np.linalg.norm(dv[np.arange(len(idx)), j], axis=-1)
        pmax = np.zeros(F); pidx = np.full(F, -1); spd = np.zeros(F); cjf = np.full(F, -1)
        pmax[idx] = pm; pidx[idx] = j; spd[idx] = sp; cjf[idx] = cj
        for p_ in np.unique(po):
            sel = np.flatnonzero(po == p_)
            for kk in find_presses(pmax[sel], fid[sel], spd[sel]):
                k0 = int(sel[kk]); t0 = int(ts[k0]); per = int(p_) + 1
                succ = bool(((ev.period_id == per) & (ev.team == str(dfn)) & (ev.t >= t0) & (ev.t <= t0 + PL.WIN_MS)).any())
                recs.append(dict(period_id=per, k0=k0, ts=t0, att_team=str(att), def_team=str(dfn), presser=str(D["ids"][pidx[k0]]),
                                 target=str(A["ids"][cjf[k0]]), pi=float(pmax[k0]), presser_speed=float(spd[k0]), success=succ))
    P = pd.DataFrame(recs)
    return P.sort_values(["period_id", "k0"]).reset_index(drop=True) if len(P) else P


def contacts(G, D, mid):
    """Detected contacts (obe) -> 25 Hz contact windows, with the same time, position and row id as the tensor (tracking.py rule)."""
    O = D[D.kind == "obe"].copy(); O["det_i"] = O.index.astype(int); O["match_id"] = mid
    fr10 = G["fr10"]; n10 = len(fr10)
    for c in ("f0", "f_con", "f1"):
        f = O[c].astype(int).to_numpy()
        assert (f >= 0).all() and (f < n10).all(), f"{mid}: 검출 프레임 {c} 가 10 Hz 표 밖"
        O[c + "_po"] = fr10.period_order.to_numpy()[f]; O[c + "_mt"] = fr10.match_time.to_numpy()[f]
        O[c + "_fi"] = fr10.frame_index.to_numpy()[f]
        k = np.zeros(len(O), np.int64)
        for po in np.unique(O[c + "_po"]):
            m = O[c + "_po"].to_numpy() == po
            k[m] = PL.k25(G, po, O.loc[m, c + "_mt"].to_numpy())
        O["k_" + c] = k
    assert (O.f0_po == O.f1_po).all(), f"{mid}: 접촉이 전·후반에 걸침"
    team_of = {pid: tm for tm, T in G["teams"].items() for pid in T["ids"]}
    O["period"] = O.f_con_po.astype(int) + 1
    O["t"] = O.f_con_mt.to_numpy(float) / 1000 - O.period.map(PL.PERIOD_OFFSET_S).to_numpy(float)
    R = G["raw10"].drop_duplicates(["period_order", "frame_index", "player_id"])
    k = O[["f_con_po", "f_con_fi", "pid"]].rename(columns={"f_con_po": "period_order", "f_con_fi": "frame_index", "pid": "player_id"})
    k = k.astype("int64").merge(R.astype({"period_order": "int64", "frame_index": "int64", "player_id": "int64"}),
                                on=["period_order", "frame_index", "player_id"], how="left")
    X = k.x.to_numpy(float) / 1e4 * G["L"]; Y = k.y.to_numpy(float) / 1e4 * G["W"]
    sg = np.array([G["sign"].get((int(po), team_of.get(int(p), -1)), 0) for po, p in zip(O.f_con_po, O.pid)])
    O["x"] = np.where(sg > 0, X, G["L"] - X); O["y"] = np.where(sg > 0, Y, G["W"] - Y)
    O["L"] = G["L"]; O["W"] = G["W"]
    O["key"] = [f"press_{s}_{PRESS_RES(bool(r), bool(b))}" for s, r, b in zip(O.subtype, O.regain, O.force_backward)]
    O["row_id"] = O.key.map(row_map())
    O = O.sort_values(["f1", "carrier", "det_i"])
    O["pp_id"] = O.groupby(["f1", "carrier"], sort=False).ngroup()
    O["pp_k0"] = O.groupby("pp_id").k_f0.transform("min")          # start of the possession segment's contact window = first contact entry
    O["def_team"] = [team_of.get(int(p), -1) for p in O.pid]
    return O


def make_input(G, k0, At, Dt, spe):
    """10 frames over the 5 s before k0 x 23 nodes x 18 channels (normalized) + event type per frame. Nodes = players of the pressing team and of the team in possession that have a position at k0 (if more than 11, the 11 closest to the ball)."""
    TA, TD = G["teams"][At], G["teams"][Dt]
    ts, po_arr, alive, bp, bv, ba = G["ts"], G["po"], G["alive"], G["ball_p"], G["ball_v"], G["ball_a"]

    def pick(T):
        j = np.flatnonzero(~np.isnan(T["P"][k0, :, 0]))
        if len(j) > 11:
            d = np.linalg.norm(T["P"][k0, j] - bp[k0], axis=1); j = j[np.argsort(d)[:11]]
        return j
    jd, ja = pick(TD), pick(TA)
    per = int(po_arr[k0]) + 1; tstar = int(ts[k0])
    s0 = G["off"][int(po_arr[k0])][0]
    win = np.arange(max(s0, k0 - 5 * PL.FPS - 2), k0)
    win = win[ts[win] >= tstar - PL.WIN_MS]
    okw = alive[win] & ~np.isnan(bp[win, 0])
    if len(jd): okw &= ~np.isnan(TD["P"][win][:, jd, 0]).any(1)
    if len(ja): okw &= ~np.isnan(TA["P"][win][:, ja, 0]).any(1)
    av = win[okw]
    if len(av) >= PL.NF - 1:
        stride = len(av) / (PL.NF - 1); smp = [av[int(i * stride)] for i in range(PL.NF - 1)]
    else:
        smp = list(av)
    frames = np.array(sorted(smp) + [k0], np.int64); S = len(frames)
    sgn = G["sign"].get((int(po_arr[k0]), Dt), 1)          # +1 if the pressing team attacks toward +x in the raw data
    ids_nodes = [TD["ids"][j] for j in jd] + [None] * (11 - len(jd)) + [TA["ids"][j] for j in ja] + [None] * (11 - len(ja))
    node_of = {pid: n for n, pid in enumerate(ids_nodes) if pid is not None}
    present = np.array([pid is not None for pid in ids_nodes] + [True])
    team_is_att = np.array([0] * 11 + [1] * 11 + [-1])
    is_gk = np.zeros(PL.NA, bool)
    is_gk[:len(jd)] = TD["gk"][jd]; is_gk[11:11 + len(ja)] = TA["gk"][ja]
    Xf = np.zeros((PL.NF, PL.NA, PL.NCH), np.float32)
    for q, kf in enumerate(frames):
        pos = np.zeros((PL.NA, 2)); vel = np.zeros((PL.NA, 2)); acc = np.zeros((PL.NA, 2))
        pos[:len(jd)] = TD["P"][kf, jd]; vel[:len(jd)] = TD["V"][kf, jd]; acc[:len(jd)] = TD["A"][kf, jd]
        pos[11:11 + len(ja)] = TA["P"][kf, ja]; vel[11:11 + len(ja)] = TA["V"][kf, ja]; acc[11:11 + len(ja)] = TA["A"][kf, ja]
        pos[22] = bp[kf]; vel[22] = bv[kf]; acc[22] = ba[kf]
        pos, vel, acc = (np.nan_to_num(a) * sgn for a in (pos, vel, acc))
        ct, cjj = int(G["car_team"][kf]), int(G["car_j"][kf])
        car_idx = node_of.get(G["teams"][ct]["ids"][cjj], -1) if ct > 0 and cjj >= 0 else -1
        Xf[q] = PL.normalize(PL.raw_features(pos, vel, acc, team_is_att, is_gk, present, 22, car_idx), 22)
    ty = np.zeros(PL.NF, np.uint8); ty[:S] = frame_types(spe, per, tstar, ts[frames])
    return Xf.astype(np.float16), ty, present, S, dict(n_avail=int(len(av)), n_def=int(len(jd)), n_att=int(len(ja)), sgn=sgn)


def build_match(season, league, mid, det_file):
    G = PL.load_match(league, season, mid)
    O = contacts(G, pd.read_parquet(det_file), mid)
    qa = dict(match_id=mid, season=season, league=league, contacts=len(O), pp=int(O.pp_id.nunique()), venue_ok=bool(G["venue_ok"]))
    qa["row_unmapped"] = int(O.row_id.isna().sum())
    ev = PL.events_raw(PL.match_dir(league, season, mid)); ev = ev[PL.gain_mask(ev)]
    spe = spadl_events(mid); qa["spadl_types"] = spe is not None
    if spe is None:   # an all-zero type channel would silently change the distribution -> do not build, record an error (new matches are rerun once their imported SPADL exists)
        raise RuntimeError(f"SPADL 없음: {mid}")
    Pr = press_list(league, season, mid); qa["press_src"] = "press-detector"
    if Pr is None:   # matches without a list (newly imported matches): find the situations ourselves with the same rule
        Pr = presses_paper(G, ev); qa["press_src"] = "own(detect.py 규칙)"
    jidx = {tm: {pid: j for j, pid in enumerate(T["ids"])} for tm, T in G["teams"].items()}
    ts, bp, bv = G["ts"], G["ball_p"], G["ball_v"]
    # possession segment table (for finding links)
    PP = O.groupby("pp_id").agg(carrier=("carrier", "first"), k_lo=("pp_k0", "first"), k_hi=("k_f1", "first"),
                                def_team=("def_team", "first")).reset_index()
    pp_car = PP.carrier.astype(np.int64).to_numpy(); pp_lo = PP.k_lo.to_numpy(); pp_hi = PP.k_hi.to_numpy()
    sits, sitw, links, Xs, TYs, PRs, SLs, Ys = [], [], [], [], [], [], [], []
    ts_mis = 0
    for i, r in enumerate(Pr.itertuples()):
        k0 = int(r.k0); At, Dt, c = int(r.att_team), int(r.def_team), int(r.target)
        if int(ts[k0]) != int(r.ts) or int(G["po"][k0]) + 1 != int(r.period_id):
            ts_mis += 1; continue                            # skip the situation if the frame grid differs from the pressure detector's loader (should be 0)
        TA, TD = G["teams"][At], G["teams"][Dt]; cj = jidx[At].get(c)
        if cj is None:
            continue
        pm = PL.pi_matrix(TD["P"][k0], TD["V"][k0], TA["P"][k0], TA["V"][k0], cj, bp[k0], bv[k0])
        w = PL.credit_weights(pm.astype(np.float64)); sumw = float(w.sum())
        per = int(r.period_id); tstar = int(ts[k0])
        y5 = bool(((ev.period_id == per) & (ev.team == str(Dt)) & (ev.t >= tstar) & (ev.t <= tstar + PL.WIN_MS)).any())
        X, ty, present, S, info = make_input(G, k0, At, Dt, spe)
        n = len(Xs); Xs.append(X); TYs.append(ty); PRs.append(present); SLs.append(S); Ys.append(int(y5))
        for j in np.flatnonzero(w > 0):
            sitw.append((mid, n, int(TD["ids"][j]), float(w[j])))
        # contact link: k0 inside the contact window of a possession segment of the same ball carrier
        hit = np.flatnonzero((pp_car == c) & (pp_lo <= k0) & (k0 <= pp_hi))
        rel = np.flatnonzero((pp_car == c) & (pp_lo - RELAX_K <= k0) & (k0 <= pp_hi + RELAX_K))
        for p in hit:
            E = O[O.pp_id == PP.pp_id.iloc[p]]
            for e in E.itertuples():
                dj = jidx[Dt].get(int(e.pid))
                links.append((mid, int(e.det_i), n, float(w[dj]) if dj is not None else 0.0,
                              bool(int(e.k_f0) <= k0 <= int(e.k_f1)), int(e.pid) == int(r.presser)))
        cx, cy = TA["P"][k0, cj] * info["sgn"]
        sits.append(dict(match_id=mid, season=season, league=league, input_i=n, period=per, k0=k0, ts_star=tstar,
                         t_star=tstar / 1000 - PL.PERIOD_OFFSET_S[per], att_team=At, def_team=Dt, presser=int(r.presser), target=c,
                         pi=float(r.pi), presser_speed=float(r.presser_speed), y5=int(y5), success_pt=int(bool(r.success)),
                         sumw=sumw, n_wpos=int((w > 0).sum()), seq_len=S, n_avail=info["n_avail"], n_def=info["n_def"], n_att=info["n_att"],
                         car_x=float(cx), car_y=float(cy), n_pp_hit=int(len(hit)), n_pp_relax=int(len(rel)),
                         presser_w=float(w[jidx[Dt][int(r.presser)]]) if int(r.presser) in jidx[Dt] else 0.0))
    S_ = pd.DataFrame(sits)
    W_ = pd.DataFrame(sitw, columns=["match_id", "input_i", "api_pid", "w"])
    L_ = pd.DataFrame(links, columns=["match_id", "det_i", "input_i", "w_d", "in_def_window", "is_presser"])
    keep = ["match_id", "det_i", "pp_id", "pid", "carrier", "def_team", "subtype", "regain", "force_backward", "key", "row_id",
            "f0", "f_con", "f1", "k_f0", "k_f_con", "k_f1", "pp_k0", "period", "t", "x", "y", "L", "W"]
    Cn = O[keep].copy(); Cn["season"] = season; Cn["league"] = league
    arr = dict(X=np.stack(Xs) if Xs else np.zeros((0, PL.NF, PL.NA, PL.NCH), np.float16),
               TY=np.stack(TYs) if TYs else np.zeros((0, PL.NF), np.uint8),
               PRES=np.stack(PRs) if PRs else np.zeros((0, PL.NA), bool),
               SL=np.array(SLs, np.uint8), Y=np.array(Ys, np.uint8))
    qa.update(press_list=len(Pr), sit=len(S_), ts_mismatch=ts_mis,
              y5_eq_pt=float((S_.y5 == S_.success_pt).mean()) if len(S_) else float("nan"),
              sit_matched=int((S_.n_pp_hit > 0).sum()) if len(S_) else 0,
              contacts_linked=int(L_.det_i.nunique()) if len(L_) else 0)
    return S_, W_, Cn, L_, arr, qa


def one(args):
    season, league, mid, det_file = args
    dst = OUT / "inputs" / str(season) / f"{mid}.npz"
    if dst.exists():
        return mid, "skip"
    t0 = time.time()
    try:
        S, W, C, L, arr, qa = build_match(season, league, mid, det_file)
        for sub, df in (("sit", S), ("sitw", W), ("contact", C), ("link", L)):
            p = OUT / sub / str(season); p.mkdir(parents=True, exist_ok=True); df.to_parquet(p / f"{mid}.parquet", index=False)
        dst.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(str(dst)[:-4] + ".tmp.npz", **arr); os.replace(str(dst)[:-4] + ".tmp.npz", dst)
        qa["sec"] = round(time.time() - t0, 1)
        return mid, qa
    except Exception as ex:
        return mid, "ERR " + repr(ex)[:300] + " " + traceback.format_exc()[-600:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("seasons"); ap.add_argument("--n", type=int, default=0); ap.add_argument("--only", default="")
    ap.add_argument("--workers", type=int, default=4); ap.add_argument("--log", default="")
    a = ap.parse_args()
    seasons = [int(s) for s in a.seasons.split(",")]
    ms = match_list(seasons)
    if a.only:
        keep = {int(x) for x in a.only.split(",")}; ms = [m for m in ms if m[2] in keep]
    if a.n:
        ms = ms[:a.n]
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
            if n % 25 == 0 or n == len(ms):
                print(f"{n}/{len(ms)} err {err} {time.time() - t0:.0f}s", flush=True)
    print("done", round(time.time() - t0), "s, errors", err, flush=True)


if __name__ == "__main__":
    main()
