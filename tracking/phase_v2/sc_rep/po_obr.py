"""Passing options (PO) · off-ball runs (OBR), Bepro 10 Hz.

PO score (learned; follows the EPV finding (po_model.py) that the SC Receiver Model cannot be mimicked with rules)
  In every frame of a PP (set pieces excluded), build geometric features FEATS for each teammate j of the carrier,
  and train HistGradientBoosting on A (2024) matches with the label 'an SC PO interval covers this frame' (po_train.py).
PO events
  intervals where score > THR for at least 3 frames (0.3 s); gaps under 0.5 s within the same PP are merged. One-touch PPs use a ±2 frame window.
  If a pass target has no PO, create a 0.3 s event ending at the pass frame (per spec). THR maximises event F1 on A.
PO attributes (at the pass moment = the pass frame if targeted, otherwise the frame maximising score × xT × completion probability)
  dangerous  xT (at the player's location) ≥ DANGER_XT            (SC: xthreat > 0.02)
  difficult  approximate completion probability pc < 0.65         (SC: xpass_completion < 0.65)
             pc = σ(a·margin + b): margin = minimum opponent arrival slack (s) on the passing lane, a and b fitted by logistic regression on A
  ahead      the player is ahead of the ball (attacking direction x)
  line_last / line_second / line_first   whether the pass crosses a defensive line (below) from in front of the carrier to behind it
  targeted / received  target / successful receiver of the pass that ends the PP
Defensive lines: sort the defending team's outfield players (≥ 8) by depth in the carrier's attacking direction, split at adjacent gaps > LINE_GAP m; only groups of 2+ are lines.
           last = line closest to the defending goal, second_last = the next one, first = the farthest line (when there are 3+ lines).
           breaking = carrier x < line x − 1 m and candidate x > line x + 1 m (line x = member mean).
OBR (spec + 3-stage gate)
  (1) speed > 4.2 m/s for at least 0.7 s (7 frames) (2) player of the possessing team and not the carrier at that time (3) overlaps a PP (set pieces excluded)
  (4) the player has a PO event or receives a pass during the run or within 8 frames after it. Gaps under 0.5 s within the same PP are merged.
  The 4 type groups use a classifier trained on A (po_train.py, run geometry features RUN_FEATS).
  Attributes: dangerous/targeted/received = values of the linked PO event.
"""
from __future__ import annotations
import numpy as np, pandas as pd
from load import xt_at

TAU, VMAX = 0.7, 5.0
BALL_V = 15.0
LINE_GAP = 6.0
FEATS = ["d_ct", "c_ax", "c_ay", "dx", "dy", "lane_n", "lane_min", "sep", "press", "spd", "v_att", "v_rad", "tti_m", "lane_margin",
         "n_ahead", "beyond2", "rank_d", "xt", "is_gk", "car_gk", "car_ax", "car_spd", "tin"]


def _lines(dax_sorted):
    """Array sorted by depth (carrier attacking-direction x, larger = closer to the defending goal), descending → list of per-line mean x (starting with last)."""
    if len(dax_sorted) < 8: return []
    gaps = np.flatnonzero(np.abs(np.diff(dax_sorted)) > LINE_GAP)
    parts = np.split(dax_sorted, gaps + 1)
    return [float(p.mean()) for p in parts if len(p) >= 2]


def po_frames(G):
    """Feature table of PP frames × teammates (set-piece PPs excluded)."""
    POS, VEL, AX, AY, team, gk, pres, tm = G["POS"], G["VEL"], G["AX"], G["AY"], G["team"], G["gk"], G["pres"], G["tm"]
    L, W = G["L"], G["W"]; F = G["F"]
    rows = []
    for pi, p in enumerate(G["pp"]):
        if p["setpiece"]: continue
        k = p["k"]; f0, f1 = p["f0"], p["f1"]
        if f1 - f0 < 1: f0, f1 = max(f0 - 2, 0), min(f1 + 2, F - 1)
        fs = np.arange(f0, f1 + 1); fs = fs[G["per"][fs] == p["po"]]
        mates = np.flatnonzero((team == team[k]) & (np.arange(len(team)) != k))
        opp = np.flatnonzero((team != team[k]) & (team > 0))
        sg = G["sgn"][fs, k].astype(float); sg[sg == 0] = 1
        # convert everything to the carrier's attacking-direction coordinates
        def tr(X, Y): return np.where(sg[:, None] > 0, X, L - X), np.where(sg[:, None] > 0, Y, W - Y)
        cx, cy = tr(POS[fs][:, [k], 0], POS[fs][:, [k], 1]); cx, cy = cx[:, 0], cy[:, 0]
        mx, my = tr(POS[fs][:, mates, 0], POS[fs][:, mates, 1]); ox, oy = tr(POS[fs][:, opp, 0], POS[fs][:, opp, 1])
        mvx = VEL[fs][:, mates, 0] * sg[:, None]; mvy = VEL[fs][:, mates, 1] * sg[:, None]
        ovx = VEL[fs][:, opp, 0] * sg[:, None]; ovy = VEL[fs][:, opp, 1] * sg[:, None]
        cvx = VEL[fs, k, 0]; cvy = VEL[fs, k, 1]
        op_ok = pres[fs][:, opp] & ~gk[opp][None, :]
        op_all = pres[fs][:, opp]
        m_ok = pres[fs][:, mates]
        T, M = mx.shape; NO = ox.shape[1]
        dx = mx - cx[:, None]; dy = my - cy[:, None]; d_ct = np.hypot(dx, dy)
        # lane: opponent projection
        rx = ox[:, None, :] - cx[:, None, None]; ry = oy[:, None, :] - cy[:, None, None]       # [T,1,NO]
        ux = dx / np.maximum(d_ct, 1e-3); uy = dy / np.maximum(d_ct, 1e-3)
        proj = rx * ux[..., None] + ry * uy[..., None]                                        # [T,M,NO]
        perp = np.abs(rx * uy[..., None] - ry * ux[..., None])
        inl = (proj > 0) & (proj < d_ct[..., None]) & op_all[:, None, :]
        lane_n = (inl & (perp < 2.0)).sum(-1)
        lane_min = np.where(inl, perp, 40).min(-1)
        # passing-lane arrival slack: opponent TTI − ball arrival time at lane points s∈{.25,.5,.75,1}
        fx = ox + ovx * TAU; fy = oy + ovy * TAU
        marg = np.full((T, M), 10.0)
        for s in (0.25, 0.5, 0.75, 1.0):
            px = cx[:, None] + dx * s; py = cy[:, None] + dy * s
            tti = TAU + np.hypot(px[..., None] - fx[:, None, :], py[..., None] - fy[:, None, :]) / VMAX
            tti = np.where(op_all[:, None, :], tti, 99).min(-1)
            marg = np.minimum(marg, tti - d_ct * s / BALL_V)
        dmo = np.hypot(mx[..., None] - ox[:, None, :], my[..., None] - oy[:, None, :]); dmo = np.where(op_all[:, None, :], dmo, 99)
        sep = dmo.min(-1)
        press = np.where(op_all, np.hypot(ox - cx[:, None], oy - cy[:, None]), 99).min(-1)
        spd = np.hypot(mvx, mvy)
        v_rad = -(mvx * dx + mvy * dy) / np.maximum(d_ct, 1e-3)
        # opponent TTI slack (candidate location)
        tti_d = np.where(op_all[:, None, :], TAU + np.hypot(mx[..., None] - fx[:, None, :], my[..., None] - fy[:, None, :]) / VMAX, 99).min(-1)
        tti_m = tti_d - (TAU + spd * TAU / VMAX)
        oxs = np.where(op_ok, ox, -1e3)
        n_ahead = (oxs[:, None, :] > mx[..., None]).sum(-1)
        srt = -np.sort(-oxs, 1); sec = srt[:, 1] if NO > 1 else np.zeros(T)
        beyond2 = mx - sec[:, None]
        rank_d = np.argsort(np.argsort(np.where(m_ok, d_ct, 999), 1), 1)
        xt = xt_at(np.clip(np.nan_to_num(mx), 0, L - 1e-3), np.clip(np.nan_to_num(my), 0, W - 1e-3), L, W)
        car_spd = np.hypot(cvx, cvy)
        tin = (tm[fs] - tm[p["f0"]])
        # lines (per frame)
        lx = np.full((T, 3), np.nan)      # last, second_last, first
        for t in range(T):
            v = np.sort(oxs[t][oxs[t] > -1e2])[::-1]
            ls = _lines(v)
            if len(ls) >= 1: lx[t, 0] = ls[0]
            if len(ls) >= 2: lx[t, 1] = ls[1]
            if len(ls) >= 3: lx[t, 2] = ls[-1]
        ok = m_ok & np.isfinite(d_ct)
        ti, mi = np.nonzero(ok)
        D = dict(pi=np.full(len(ti), pi, np.int32), f=fs[ti].astype(np.int32), t=tm[fs][ti], pid=G["pl"][mates[mi]].astype(np.int64), j=mates[mi].astype(np.int16),
                 d_ct=d_ct[ti, mi], c_ax=mx[ti, mi], c_ay=np.abs(my[ti, mi] - W / 2), dx=dx[ti, mi], dy=np.abs(dy[ti, mi]), lane_n=lane_n[ti, mi], lane_min=lane_min[ti, mi],
                 sep=sep[ti, mi], press=press[ti], spd=spd[ti, mi], v_att=mvx[ti, mi], v_rad=v_rad[ti, mi], tti_m=tti_m[ti, mi], lane_margin=marg[ti, mi],
                 n_ahead=n_ahead[ti, mi], beyond2=beyond2[ti, mi], rank_d=rank_d[ti, mi], xt=xt[ti, mi], is_gk=gk[mates[mi]], car_gk=np.full(len(ti), gk[k]),
                 car_ax=cx[ti], car_spd=car_spd[ti], tin=tin[ti], ball_ax=np.where(sg > 0, G["BX"][fs], L - G["BX"][fs])[ti],
                 l_last=lx[ti, 0], l_sec=lx[ti, 1], l_first=lx[ti, 2],
                 targeted=(G["pl"][mates[mi]] == (p["target"] if p["target"] is not None else -1)), pass_ok=np.full(len(ti), bool(p["pass_ok"])),
                 pass_frame=np.full(len(ti), p["f1"] if p["end"] == "pass" else -1, np.int32))
        rows.append(pd.DataFrame(D))
    fr = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    for c in fr.columns:
        if fr[c].dtype == np.float64 and c != "t": fr[c] = fr[c].astype(np.float32)
    return None, fr


def po_events(G, fr, score, thr, pc_ab=(1.0, 1.0), danger_xt=0.05, pp=None):
    """Frame scores → PO event table.  v2: adds teammate competition (score share, rank), score trajectory and PP context features; ahead = at least 3 m ahead of the carrier on the x axis (SC definition)."""
    fr = fr.assign(score=score)
    g_ = fr.groupby(["pi", "pid"], sort=False)
    keep = (g_.score.transform("max") > thr) | g_.targeted.transform("max").astype(bool)
    fr = fr[keep.to_numpy()]
    if not len(fr): return pd.DataFrame()
    # within-frame competition: score share, rank and count among candidates (score > thr or targeted) in the same PP and frame
    gf = fr.groupby(["pi", "f"], sort=False)
    fr = fr.assign(share=fr.score / gf.score.transform("sum").clip(lower=1e-6), rank_s=gf.score.rank(ascending=False, method="min"),
                   n_hi5=gf.score.transform(lambda v: (v > 0.5).sum()), n_cand_f=gf.score.transform("size"))
    n_cand_pp = fr.groupby("pi").pid.nunique()
    if pp is None and G is not None: pp = G["pp"]
    out = []
    for (pi, pid), g in fr.groupby(["pi", "pid"], sort=False):
        g = g.sort_values("f"); sc_ = g.score.to_numpy(); hi = sc_ > thr; f = g.f.to_numpy()
        segs = []
        if hi.any():
            st_ = np.flatnonzero(hi & ~np.r_[False, hi[:-1]]); en = np.flatnonzero(hi & ~np.r_[hi[1:], False])
            for a, b in zip(st_, en):
                if b - a + 1 >= 3: segs.append([a, b])
            mg = []
            for s in segs:
                if mg and f[s[0]] - f[mg[-1][1]] < 5: mg[-1][1] = s[1]
                else: mg.append(s)
            segs = mg
        tg = bool(g.targeted.iloc[0])
        if tg and not segs:
            b = len(g) - 1; a = max(0, b - 2); segs = [[a, b]]
        P = pp[pi] if pp is not None else None
        for a, b in segs:
            h = g.iloc[a:b + 1]; hs = sc_[a:b + 1]
            pc = 1 / (1 + np.exp(-(pc_ab[0] * h.lane_margin.to_numpy() + pc_ab[1])))
            if tg and int(h.pass_frame.iloc[0]) >= 0 and (h.f == h.pass_frame).any(): sel = (h.f == h.pass_frame).to_numpy(); ix = int(np.flatnonzero(sel)[0])
            else: ix = int(np.argmax(hs * h.xt.to_numpy() * pc))
            r = h.iloc[ix]; pcm = pc[ix]
            h6 = hs > 0.6
            run6 = int(max(np.diff(np.r_[0, np.flatnonzero(np.diff(np.r_[0, h6.astype(int), 0]) != 0)])[1::2], default=0)) if h6.any() else 0
            d = dict(pi=pi, pid=pid, f0=int(h.f.iloc[0]), f1=int(h.f.iloc[-1]), t0=float(h.t.iloc[0]), t1=float(h.t.iloc[-1]), fpk=int(r.f),
                     score_max=float(hs.max()), score_mean=float(hs.mean()), score_std=float(hs.std()), s_start=float(hs[0]), s_end=float(hs[-1]),
                     frac06=float(h6.mean()), run06=run6, n_fr=len(h), dur=float(h.t.iloc[-1] - h.t.iloc[0]),
                     share_pk=float(r.share), rank_pk=float(r.rank_s), n_hi5_pk=float(r.n_hi5), n_cand_f_pk=float(r.n_cand_f), share_max=float(h.share.max()),
                     n_cand_pp=float(n_cand_pp.get(pi, 1)),
                     xt=float(r.xt), pc=float(pcm), lane_margin=float(r.lane_margin),
                     dangerous=bool(r.xt >= danger_xt), difficult=bool(pcm < 0.65), ahead=bool(r.c_ax - r.car_ax >= 3.0), ahead_ball=bool(r.c_ax > r.ball_ax),
                     line_last=bool(np.isfinite(r.l_last) and r.car_ax < r.l_last - 1 and r.c_ax > r.l_last + 1),
                     line_second=bool(np.isfinite(r.l_sec) and r.car_ax < r.l_sec - 1 and r.c_ax > r.l_sec + 1),
                     line_first=bool(np.isfinite(r.l_first) and r.car_ax < r.l_first - 1 and r.c_ax > r.l_first + 1),
                     n_lines=int(np.isfinite([r.l_last, r.l_sec, r.l_first]).sum()),
                     targeted=tg, received=bool(tg and r.pass_ok), c_ax=float(r.c_ax), c_ay=float(r.c_ay),
                     l_last=float(r.l_last), l_sec=float(r.l_sec), l_first=float(r.l_first), ball_ax=float(r.ball_ax),
                     **{"pk_" + c: float(getattr(r, c)) for c in FEATS})
            if P is not None:
                d.update(pp_dur=float(P["t1"] - P["t0"]), pp_one=float(P["f1"] - P["f0"] < 1), pp_sk={"recv": 0, "touch": 1, "setpiece": 2}.get(P["start_kind"], 3),
                         pp_endc={"pass": 0, "shot": 1, "clearance": 2, "keep": 3, "other": 4}.get(P["end"], 5), pp_pass_ok=float(bool(P["pass_ok"])) if P["pass_ok"] is not None else -1.0,
                         rel_start=float(h.t.iloc[0] - P["t0"]), rel_end=float(P["t1"] - h.t.iloc[-1]), pp_lost=float(bool(P["lost"])))
            out.append(d)
    return pd.DataFrame(out)


RUN_FEATS = ["dur", "spd_mean", "sx", "sy", "ex", "ey", "ddx", "ddy", "dist", "s_rel_ball_x", "e_rel_ball_x", "s_rel_car_x", "e_rel_car_x",
             "s_rel_car_y", "e_rel_car_y", "s_side", "e_side", "in_box_end", "s_beyond2", "e_beyond2", "car_ax", "toward_car", "ball_side_y", "cross_car"]
RUN_FEATS2 = RUN_FEATS + ["own_share", "n_pp_ov", "frac_in_pp", "gap_pp", "d_ball_s", "d_ball_e", "d_car_s", "d_car_e", "sep_e", "sep_s", "spd_s", "spd_e", "spd_max",
                          "n_opp_ahead_e", "n_mate_ahead_e", "pp_dur", "pp_one", "car_spd", "ball_spd", "ball_toward", "e_rel_ball_y", "cur_s"]


def obr(G, poev, spd_min=3.6, min_fr=5, keep_all=False, own_min=None, assoc_s=1.0, split_pp=False, gap_merge=0.5):
    """Off-ball run candidates + features (v2).

    candidates = outfield players in tracking, not the carrier at that moment, with speed > spd_min for at least min_fr frames. Gaps under gap_merge s within the same period are merged.
    PP link = a non-set-piece PP of the same team must lie within ±assoc_s s of the run interval (runs while the ball is in flight are accepted). Attached to the PP with the largest overlap (or the nearest if none).
    split_pp = if a run spans two or more PPs of the same team, split it at the PP boundaries (SC: a run belongs to only one PP).
    own_min = lower bound on the possessing-team share (ignored if None). keep_all = return everything without the PO-link and reception gates (for training).
    """
    POS, VEL, AX, AY, team, gk, pres, tm, L, W = G["POS"], G["VEL"], G["AX"], G["AY"], G["team"], G["gk"], G["pres"], G["tm"], G["L"], G["W"]
    F = G["F"]; NPL = len(team); PP = G["pp"]
    car = np.full(F, -1); ppi = np.full(F, -1)
    for pi, p in enumerate(PP):
        car[p["f0"]:p["f1"] + 1] = p["k"]
        if not p["setpiece"]: ppi[p["f0"]:p["f1"] + 1] = pi
    pf0 = np.array([p["f0"] for p in PP]); pf1 = np.array([p["f1"] for p in PP]); pteam = np.array([p["team"] for p in PP]); psp = np.array([p["setpiece"] for p in PP])
    ppo = np.array([p["po"] for p in PP])
    spd = np.hypot(VEL[..., 0], VEL[..., 1]); poss = G["poss"]; bs = G["bs"]
    BX, BY = G["BX"], G["BY"]
    bvel = np.zeros((F, 2)); bvel[1:] = np.diff(np.c_[BX, BY], axis=0) / np.maximum(np.diff(tm), 1e-3)[:, None]; bvel[np.r_[True, G["per"][1:] != G["per"][:-1]]] = 0
    bspd = np.hypot(bvel[:, 0], bvel[:, 1])
    po_by = {}
    if len(poev):
        for r in poev.itertuples(): po_by.setdefault(int(r.pid), []).append(r)
    recv_by = {}
    for p in PP:
        if p["start_kind"] == "recv": recv_by.setdefault(p["pid"], []).append(p["f0"])
    out = []
    same_per = np.r_[G["per"][1:] == G["per"][:-1], False]
    AS = int(round(assoc_s * 10))
    for j in range(NPL):
        if gk[j]: continue
        fast = (spd[:, j] > spd_min) & pres[:, j] & (car != j)
        if not fast.any(): continue
        st_ = np.flatnonzero(fast & ~np.r_[False, fast[:-1] & same_per[:-1]]); en = np.flatnonzero(fast & ~np.r_[fast[1:] & same_per[:-1], False])
        pid = int(G["pl"][j]); pos_ = po_by.get(pid, []); rec = np.array(recv_by.get(pid, []))
        mg = []
        for a, b in zip(st_, en):
            if mg and G["per"][a] == G["per"][mg[-1][1]] and tm[a] - tm[mg[-1][1]] < gap_merge: mg[-1][1] = b
            else: mg.append([a, b])
        own_pp = np.flatnonzero((pteam == team[j]) & ~psp)
        segs = []
        for a, b in mg:
            if b - a + 1 < min_fr: continue
            own_share = float((poss[a:b + 1] == team[j]).mean())
            if own_min is not None and own_share < own_min: continue
            ov = own_pp[(pf1[own_pp] >= a - AS) & (pf0[own_pp] <= b + AS) & (ppo[own_pp] == G["per"][a])]
            if not len(ov): continue
            inside = ov[(pf1[ov] >= a) & (pf0[ov] <= b)]
            if split_pp and len(inside) >= 2:
                ins = inside[np.argsort(pf0[inside])]
                cuts = [a]
                for q0, q1 in zip(ins[:-1], ins[1:]):
                    cut = int(max(pf1[q0] + 1, pf0[q1])) if pf0[q1] > pf1[q0] else int(pf0[q1])
                    cuts.append(int(np.clip(cut, a + 1, b)))
                cuts.append(b + 1)
                for q, (c0, c1) in zip(ins, zip(cuts[:-1], cuts[1:])):
                    if c1 - c0 >= min_fr: segs.append((c0, c1 - 1, int(q), ov, own_share))
            else:
                if len(inside):
                    olap = np.minimum(pf1[inside], b) - np.maximum(pf0[inside], a); pi = int(inside[np.argmax(olap)])
                else:
                    gap = np.where(pf0[ov] > b, pf0[ov] - b, a - pf1[ov]); pi = int(ov[np.argmin(gap)])
                segs.append((a, b, pi, ov, own_share))
        for a, b, pi, ov, own_share in segs:
            pis = set(int(x) for x in ov)
            link = [r for r in pos_ if r.pi in pis and r.f1 >= a and r.f0 <= b + 8]
            got = bool(len(rec) and ((rec >= a) & (rec <= b + 30)).any())
            if not link and not got and not keep_all: continue
            p = PP[pi]; k = p["k"]
            sg = G["sgn"][a, j] or 1
            sx, sy, ex, ey = AX[a, j], AY[a, j], AX[b, j], AY[b, j]
            bax = lambda f: (BX[f] if sg > 0 else L - BX[f]); bay = lambda f: (BY[f] if sg > 0 else W - BY[f])
            cxa, cya, cxb, cyb = AX[a, k], AY[a, k], AX[b, k], AY[b, k]
            opp = np.flatnonzero((team != team[j]) & (team > 0) & ~gk); mates = np.flatnonzero((team == team[j]) & ~gk & (np.arange(NPL) != j))
            def sec_line(f):
                v = np.sort((L - AX[f, opp])[pres[f, opp]])[::-1]; return v[1] if len(v) > 1 else np.nan
            def sep(f):
                d_ = np.hypot(POS[f, opp, 0] - POS[f, j, 0], POS[f, opp, 1] - POS[f, j, 1]); d_ = d_[pres[f, opp]]; return float(d_.min()) if len(d_) else 99.0
            r0 = max(link, key=lambda r: r.score_max) if link else None
            inpp = ppi[a:b + 1]
            gap_pp = 0.0 if (pf1[pi] >= a and pf0[pi] <= b) else float((pf0[pi] - b) if pf0[pi] > b else (a - pf1[pi])) / 10
            bvx = bvel[b] * sg; rel = np.array([ex - bax(b), ey - bay(b)]); nrm = np.linalg.norm(rel)
            ball_toward = float((bvx[0] * rel[0] + bvx[1] * rel[1]) / max(nrm, 1e-3)) if np.isfinite(nrm) else 0.0
            path = POS[a:b + 1, j]; dpath = np.hypot(*np.diff(path, axis=0).T).sum() if b > a else 0.0
            out.append(dict(pi=pi, pid=pid, team=int(team[j]), f0=a, f1=b, t0=tm[a], t1=tm[b], dur=tm[b] - tm[a], spd_mean=float(spd[a:b + 1, j].mean()),
                            sx=sx, sy=sy, ex=ex, ey=ey, ddx=ex - sx, ddy=abs(ey - W / 2) - abs(sy - W / 2), dist=float(np.hypot(ex - sx, ey - sy)),
                            s_rel_ball_x=sx - bax(a), e_rel_ball_x=ex - bax(b), s_rel_car_x=sx - cxa, e_rel_car_x=ex - cxb,
                            s_rel_car_y=abs(sy - cya), e_rel_car_y=abs(ey - cyb), s_side=abs(sy - W / 2), e_side=abs(ey - W / 2),
                            in_box_end=float(ex > L - 16.5 and abs(ey - W / 2) < 20.16), s_beyond2=sx - sec_line(a), e_beyond2=ex - sec_line(b),
                            car_ax=cxa, toward_car=float(np.hypot(sx - cxa, sy - cya) - np.hypot(ex - cxb, ey - cyb)),
                            ball_side_y=float(np.sign(ey - W / 2) == np.sign(cya - W / 2)),
                            cross_car=float((sx - cxa) < 0 and (ex - cxb) > 0),
                            own_share=own_share, n_pp_ov=float(len(ov)), frac_in_pp=float((inpp >= 0).mean()), gap_pp=gap_pp,
                            d_ball_s=float(np.hypot(sx - bax(a), sy - bay(a))), d_ball_e=float(np.hypot(ex - bax(b), ey - bay(b))),
                            d_car_s=float(np.hypot(sx - cxa, sy - cya)), d_car_e=float(np.hypot(ex - cxb, ey - cyb)), sep_e=sep(b), sep_s=sep(a),
                            spd_s=float(spd[a, j]), spd_e=float(spd[b, j]), spd_max=float(spd[a:b + 1, j].max()),
                            n_opp_ahead_e=float(((L - AX[b, opp]) > ex)[pres[b, opp]].sum()), n_mate_ahead_e=float((AX[b, mates] > ex)[pres[b, mates]].sum()),
                            pp_dur=float(p["t1"] - p["t0"]), pp_one=float(p["f1"] - p["f0"] < 1), car_spd=float(spd[a:b + 1, k].mean()),
                            ball_spd=float(np.nanmean(bspd[a:b + 1])) if np.isfinite(bspd[a:b + 1]).any() else 0.0, ball_toward=ball_toward,
                            e_rel_ball_y=float(abs(ey - bay(b))), cur_s=float(dpath / max(np.hypot(ex - sx, ey - sy), 1e-3)),
                            linked_po=bool(link), po_smax=max([r.score_max for r in link], default=0.0), po_xt=max([r.xt for r in link], default=0.0),
                            n_link=len(link), got=got, received=got or (r0 is not None and bool(r0.received)),
                            targeted=bool(r0 is not None and r0.targeted) or got, dangerous=bool(r0 is not None and r0.dangerous),
                            po_pk_share=float(getattr(r0, "share_pk", 0.0)) if r0 is not None else 0.0, po_xt_r0=float(r0.xt) if r0 is not None else 0.0))
    return pd.DataFrame(out)
