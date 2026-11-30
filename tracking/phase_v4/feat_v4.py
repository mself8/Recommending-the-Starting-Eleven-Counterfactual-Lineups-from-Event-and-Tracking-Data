"""Phase v4: frame feature table (rule v3 output + possession context + ball progression + defensive organisation).

frame_features(F, P, O, prm) → (X DataFrame[len F], team array, aux dict)
  F, P = frame and PP tables in the phase_v3 cache format (same definition as frames_v3.frame_tables), O = output of cache_org.org_features, prm = v3 parameters
  The possessing team and possession groups come straight from the v3 rules (phase_rules_v3.labels). Coordinates from the attacking team's view (bxt: attacking-direction x, m).
sc_frame_labels(F, S, lag) → (SC phase string array, SC team array)  (same frame definition as phase_eval: 10 Hz frames inside SC PP [t0, max(t1, t0+0.1)))
"""
from __future__ import annotations
import os, sys
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT + "/phase_v3")
import phase_rules_v3 as r3

LAB = ["x", "transition", "quick_break", "build_up", "create", "finish", "chaotic", "direct", "set_play"]
LCODE = {k: i for i, k in enumerate(LAB)}
END = {"pass": 1, "shot": 2, "lost": 3}
ORGF = ["ndb", "naa", "dlast", "dl2", "dcx", "dlen", "dwid", "dvx", "avx", "n10"]


def _shift(a, k, fill=np.nan):
    out = np.full_like(a, fill, dtype=np.float32)
    if k > 0: out[:-k] = a[k:]
    elif k < 0: out[-k:] = a[:k]
    else: out[:] = a
    return out


def frame_features(F, P, O, prm, L=105.0, W=68.0):
    cx = {}
    lab, team, inplay, struct = r3.labels(F, P, prm, ctx=cx)
    p0 = dict(prm); p0["PP_END"] = False
    lab0, _, _, _ = r3.labels(F, P, p0)
    n = len(F); tm = F.tm.to_numpy(); per = F.per.to_numpy()
    home = int(O.home.iloc[0]); away = int(O.away.iloc[0])
    sgh = F.sgn_home.to_numpy().astype(int)
    sg_t = np.where(team == home, sgh, -sgh)
    bx = F.bx.to_numpy().astype(np.float64); by = F.by.to_numpy().astype(np.float64)
    bxt = np.where(sg_t > 0, bx, L - bx); byc = np.abs(by - W / 2)
    since = cx["since"]; kind = cx["kind"].astype(np.float32); npp = cx["npp"].astype(np.float32); tpid = cx["tpid"]
    X = {}
    X["lab"] = np.array([LCODE.get(v, 0) for v in lab], np.float32)
    X["lab0"] = np.array([LCODE.get(v, 0) for v in lab0], np.float32)
    X["struct"] = np.array([LCODE.get(v, 0) for v in struct], np.float32)
    X["since"] = since.astype(np.float32); X["kind"] = kind; X["npp"] = npp
    X["bxt"] = bxt.astype(np.float32); X["byc"] = byc.astype(np.float32); X["bspd"] = F.bspd.to_numpy().astype(np.float32)
    same_bs = team == F.poss.to_numpy()
    X["back3"] = np.where(same_bs, F.back3.to_numpy(), np.nan).astype(np.float32)
    X["n_high"] = np.where(same_bs, F.n_high.to_numpy(), np.nan).astype(np.float32)
    X["press"] = F.press.to_numpy().astype(np.float32)
    # defensive organisation (attacking team = team)
    for f_ in ORGF:
        X[f_] = np.where(team == home, O[f_ + "_h"].to_numpy(), np.where(team == away, O[f_ + "_a"].to_numpy(), np.nan)).astype(np.float32)
    X["dlast_gap"] = (X["dlast"] - bxt).astype(np.float32)          # distance remaining to the last defender
    # ball progression over the past/next k seconds (within the same possession only)
    for k in (10, 20, 30, 50):
        for sgn_, nm in ((1, "fw"), (-1, "bw")):
            sh = _shift(bxt, sgn_ * k); tp_sh = _shift(tpid.astype(np.float64), sgn_ * k, fill=-9)
            d = np.where(tp_sh == tpid, sh - bxt if sgn_ > 0 else bxt - sh, np.nan)
            X[f"{nm}{k}"] = d.astype(np.float32)
    # per possession
    pos = {k: np.full(n, np.nan, np.float32) for k in ("x_s", "prog", "cmprog", "stall", "pdur", "tleft", "pg3", "pg6", "pg10", "pgall", "x_e", "npass", "nppt", "ndb_s", "dvx_s", "n10_s", "tmax", "prog_rate")}
    Pp = P.sort_values(["po", "f0"]).reset_index(drop=True)
    pf0 = Pp.f0.to_numpy(); pass_ok = ((Pp.end == "pass") & (Pp.pass_ok == True)).to_numpy()
    for t_ in np.unique(tpid[tpid > 0]):
        fr = np.flatnonzero(tpid == t_)
        if not len(fr): continue
        xx = bxt[fr]; ok = np.flatnonzero(np.isfinite(xx))
        if not len(ok): continue
        x_s = xx[ok[0]]; trel = tm[fr] - tm[fr[0]]
        cm = np.fmax.accumulate(np.nan_to_num(xx, nan=-1e9)) - x_s
        inc = np.r_[True, np.diff(cm) > 0.3]; last_inc = np.maximum.accumulate(np.where(inc, trel, -1e9))
        pos["x_s"][fr] = x_s; pos["prog"][fr] = xx - x_s; pos["cmprog"][fr] = cm; pos["stall"][fr] = trel - last_inc
        pos["pdur"][fr] = trel[-1]; pos["tleft"][fr] = trel[-1] - trel
        for T, nm in ((3, "pg3"), (6, "pg6"), (10, "pg10")):
            k = np.flatnonzero(trel <= T); pos[nm][fr] = cm[k[-1]] if len(k) else np.nan
        pos["pgall"][fr] = cm[-1]; pos["x_e"][fr] = xx[ok[-1]]
        kmax = int(np.argmax(cm)); pos["tmax"][fr] = trel[kmax]
        pos["prog_rate"][fr] = cm[-1] / max(trel[kmax], 1.0)
        inpp = (pf0 >= fr[0]) & (pf0 <= fr[-1])
        pos["npass"][fr] = float(pass_ok[inpp].sum()); pos["nppt"][fr] = float(inpp.sum())
        k1 = fr[: min(len(fr), 10)]
        pos["ndb_s"][fr] = np.nanmean(X["ndb"][k1]) if np.isfinite(X["ndb"][k1]).any() else np.nan
        pos["dvx_s"][fr] = np.nanmean(X["dvx"][k1]) if np.isfinite(X["dvx"][k1]).any() else np.nan
        pos["n10_s"][fr] = np.nanmean(X["n10"][k1]) if np.isfinite(X["n10"][k1]).any() else np.nan
    X.update(pos)
    # previous possession (the opponent's possession if a regain): duration, passes, PP count, progression, end location (current team coordinates), type; an SC transition is winning a possession in which the opponent was settled
    tps = np.unique(tpid[tpid > 0]); summ = {}
    for t_ in tps:
        k = np.flatnonzero(tpid == t_)[0]
        summ[t_] = (pos["pdur"][k], pos["npass"][k], pos["nppt"][k], pos["pgall"][k], pos["x_e"][k], kind[k], team[k])
    prev = {k: np.full(n, np.nan, np.float32) for k in ("prev_pdur", "prev_npass", "prev_nppt", "prev_pgall", "prev_xe", "prev_kind", "prev_same")}
    for t_ in tps:
        if t_ - 1 not in summ: continue
        fr = np.flatnonzero(tpid == t_); a = summ[t_ - 1]; same = float(a[6] == team[fr[0]])
        prev["prev_pdur"][fr] = a[0]; prev["prev_npass"][fr] = a[1]; prev["prev_nppt"][fr] = a[2]; prev["prev_pgall"][fr] = a[3]
        prev["prev_xe"][fr] = a[4] if same else L - a[4]; prev["prev_kind"][fr] = a[5]; prev["prev_same"][fr] = same
    X.update(prev)
    # per own PP (the PP containing the current frame, otherwise the most recent PP)
    ppi = F.ppi.to_numpy()
    last = np.full(n, -1, np.int64)
    for i, r in enumerate(Pp.itertuples()):
        if r.f0 < n: last[r.f0] = i
    last = np.maximum.accumulate(last)
    pe_ = np.where(last >= 0, last, 0)
    f1 = Pp.f1.to_numpy()[pe_]; f0 = Pp.f0.to_numpy()[pe_]
    X["pp_dur"] = np.where(last >= 0, tm[np.minimum(f1, n - 1)] - tm[np.minimum(f0, n - 1)], np.nan).astype(np.float32)
    X["pp_end"] = np.where(last >= 0, Pp.end.map(END).fillna(0).to_numpy()[pe_], np.nan).astype(np.float32)
    X["pp_pdx"] = np.where(last >= 0, Pp.pass_dx.to_numpy()[pe_], np.nan).astype(np.float32)
    X["pp_cross"] = np.where(last >= 0, Pp.cross.to_numpy()[pe_].astype(float), np.nan).astype(np.float32)
    X["pp_bxt_end"] = np.where(last >= 0, bxt[np.minimum(f1, n - 1)], np.nan).astype(np.float32)
    X["pp_since_end"] = np.where(last >= 0, since[np.minimum(f1, n - 1)], np.nan).astype(np.float32)
    X["pp_lab_end"] = np.where(last >= 0, X["lab0"][np.minimum(f1, n - 1)], np.nan).astype(np.float32)
    # organisation and pressing features at the PP end frame (SC: phase of a PP = phase at the PP end)
    fe = np.minimum(f1, n - 1)
    for c in ("dl2", "dlast", "back3", "dcx", "ndb", "naa", "press", "n_high", "byc", "avx", "dvx", "n10", "dlen"):
        X[f"ppe_{c}"] = np.where(last >= 0, X[c][fe], np.nan).astype(np.float32)
    X["in_pp"] = (ppi >= 0).astype(np.float32)
    X["tpid"] = tpid.astype(np.float32)
    D = pd.DataFrame(X)
    return D, team, dict(lab=lab, struct=struct, inplay=inplay, tpid=tpid, last_pp=last)


def sc_frame_labels(F, S, lag=True):
    n = len(F); tm = F.tm.to_numpy(); per = F.per.to_numpy()
    y = np.full(n, "", dtype=object); yt = np.full(n, -1, np.int64)
    for po in (0, 1):
        idx = np.flatnonzero(per == po)
        if not len(idx): continue
        tt = tm[idx]; s = S[S.po == po]
        a0 = (s.t0 if lag else s.t0_l0).to_numpy(); a1 = (s.t1 if lag else s.t1_l0).to_numpy()
        k0 = np.searchsorted(tt, a0); k1 = np.searchsorted(tt, np.maximum(a1, a0 + 0.1))
        ph = s.ph.to_numpy(); te = s.team.to_numpy()
        for j in range(len(s)):
            if k1[j] <= k0[j]: continue
            fr = idx[k0[j]:k1[j]]; y[fr] = ph[j]; yt[fr] = te[j]
    return y, yt
