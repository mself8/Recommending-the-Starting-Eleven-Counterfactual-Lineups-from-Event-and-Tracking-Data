"""v5 shared helpers: reading event tables (A/B, v2 detections as is) · fast TRUE-event F1 · attribute classifier features.

Fast F1: the matching of final_eval_v2 (ve.matched: same player, reproduced time +0.25 s, interval overlap ±0.5 s, greedy 1:1 in descending order of score = overlap − 0.01·start difference)
computes the candidate pairs once and reruns the greedy 1:1 in the same order for each subset (reproduced events with attribute TRUE × SC events with attribute TRUE).
Pair scores depend only on the two events, so the subset matching equals running ve.matched on the subset (ties ordered by the same stable sort).
Reported numbers (A cross, B) are re-measured by final_eval_v5 with ve.matched; the F1 here is for model selection.
"""
from __future__ import annotations
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "..", "..")))
import trk_paths as MP  # noqa: E402
import os, sys, json
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import sc_truth as st, val_eval as ve, obr_train
import phase_rules as pr

VAL = st.VAL; FIN = f"{VAL}/final"; SHIFT = 0.25; SRC_TAG = os.environ.get("V5_SRC", "v2f")   # v2f = existing events (base features) · v5 = events rerun with load_v5+augment (extended features)
RG_V1 = ["direct_regain", "indirect_regain", "direct_disruption", "indirect_disruption"]   # obe_model_v2 regain_label = v1 (the regain definition used in the table)
PO_SC = {"dangerous": "dangerous", "difficult": "difficult_pass_target", "line_last": "last_line_break", "line_second": "second_last_line_break",
         "line_first": "first_line_break"}


def T(x): return x.astype(str).str.lower() == "true"


def read_ev(kind, half, tag=SRC_TAG):
    d = pd.read_parquet(f"{FIN}/ev_{kind}_{half}_{tag}.parquet")
    for c in d.columns:
        if d[c].dtype == object and set(d[c].unique()) <= {"True", "False"}: d[c] = d[c] == "True"
    return d


def sc_tabs(sc):
    """Same as final_eval_v2.sc_tabs (regain = regain ∪ disruption, obe_model_v2 regain_label v1)."""
    so = sc[sc.event_type == "on_ball_engagement"].copy(); so["regain"] = so.end_type.isin(RG_V1)
    sp = sc[sc.event_type == "passing_option"].copy()
    sr = sc[sc.event_type == "off_ball_run"].copy(); sr["grp"] = sr.event_subtype.map(obr_train.GRP)
    return so, sp, sr


_LW = {}; _SEAS = {}


def pitch_LW(gids):
    """Per-match (L, W), from the same source as load.load (phase_rules.pitch). Seasons from align_games."""
    if not _SEAS:
        ag = pd.read_parquet((MP.OUT_TRK + "/align_games.parquet"))
        _SEAS.update({int(g): (lg, int(s)) for g, lg, s in zip(ag.game_id, ag.league, ag.season) if s == s})
    out = {}
    for g in gids:
        g = int(g)
        if g not in _LW:
            lg, seas = _SEAS[g]; L, W, _ = pr.pitch(lg, seas, g); _LW[g] = (L, W)
        out[g] = _LW[g]
    return out


# ---------------- fast matching ----------------
class Pairs:
    """Overlapping candidate pairs o(gid,pid,t0,t1) × s(gid,bp_pid,t0,t1), sorted by score descending (stable)."""

    def __init__(self, o, s, shift=SHIFT, tol=st.TOL):
        O = pd.DataFrame(dict(gid=o.gid.to_numpy(np.int64), pid=o.pid.to_numpy().astype(np.int64), t0=o.t0.to_numpy(float) + shift, t1=o.t1.to_numpy(float) + shift))
        S = pd.DataFrame(dict(gid=s.gid.to_numpy(np.int64), pid=s.bp_pid.to_numpy().astype(np.int64), t0=s.t0.to_numpy(float), t1=s.t1.to_numpy(float)))
        sg = S.groupby(["gid", "pid"]).indices
        ot0, ot1, st0, st1 = O.t0.to_numpy(), O.t1.to_numpy(), S.t0.to_numpy(), S.t1.to_numpy()
        po, ps, pv = [], [], []
        for key, oi in sorted(O.groupby(["gid", "pid"]).indices.items()):
            si = sg.get(key)
            if si is None: continue
            a0 = ot0[oi][:, None] - tol; a1 = ot1[oi][:, None] + tol; b0 = st0[si][None, :]; b1 = st1[si][None, :]
            ov = np.minimum(a1, b1) - np.maximum(a0, b0); dt = np.abs(ot0[oi][:, None] - b0)
            ii, jj = np.nonzero(ov >= 0)
            po.append(oi[ii]); ps.append(si[jj]); pv.append(ov[ii, jj] - 0.01 * dt[ii, jj])
        po = np.concatenate(po) if po else np.zeros(0, np.int64); ps = np.concatenate(ps) if ps else np.zeros(0, np.int64)
        pv = np.concatenate(pv) if pv else np.zeros(0)
        k = np.argsort(-pv, kind="stable"); self.o = po[k].astype(np.int64); self.s = ps[k].astype(np.int64); self.no = len(O); self.ns = len(S)

    def assign(self, om=None, sm=None):
        om = np.ones(self.no, bool) if om is None else np.asarray(om, bool); sm = np.ones(self.ns, bool) if sm is None else np.asarray(sm, bool)
        return _greedy(self.o, self.s, om, sm, self.no, self.ns)

    def f1(self, om, sm):
        om = np.asarray(om, bool); sm = np.asarray(sm, bool)
        mo = _greedy(self.o, self.s, om, sm, self.no, self.ns); n = int((mo >= 0).sum())
        return 2 * n / max(om.sum() + sm.sum(), 1), n / max(om.sum(), 1), n / max(sm.sum(), 1)


try:
    from numba import njit

    @njit(cache=True)
    def _greedy_nb(po, ps, om, sm, no, ns):
        mo = np.full(no, -1, np.int64); us = np.zeros(ns, np.bool_)
        for q in range(len(po)):
            a = po[q]; b = ps[q]
            if not om[a] or not sm[b] or mo[a] >= 0 or us[b]: continue
            mo[a] = b; us[b] = True
        return mo

    def _greedy(po, ps, om, sm, no, ns): return _greedy_nb(po, ps, om, sm, no, ns)
except Exception:  # pure Python if numba is missing
    def _greedy(po, ps, om, sm, no, ns):
        mo = np.full(no, -1, np.int64); us = np.zeros(ns, bool)
        k = om[po] & sm[ps]
        for a, b in zip(po[k].tolist(), ps[k].tolist()):
            if mo[a] >= 0 or us[b]: continue
            mo[a] = b; us[b] = True
        return mo


# ---------------- features ----------------
def feat_po(pe):
    """PO attribute features: po_event_train_v2.FE + position relative to lines + distance and angle to goal (per-pitch L, W)."""
    import po_event_train_v2 as pv2
    d = pe.copy()
    LW = pitch_LW(d.gid.unique()); L = d.gid.map(lambda g: LW[int(g)][0]).to_numpy(float); W = d.gid.map(lambda g: LW[int(g)][1]).to_numpy(float)
    gx = L - d.c_ax.to_numpy(float); gy = d.c_ay.to_numpy(float)
    d["dist_goal"] = np.hypot(gx, gy); d["ang_goal"] = np.degrees(np.arctan2(gy, np.maximum(gx, 1e-3)))
    d["c_axn"] = d.c_ax / L
    for ln in ("l_last", "l_sec", "l_first"):
        d[f"c_m_{ln}"] = d.c_ax - d[ln]; d[f"car_m_{ln}"] = d.pk_car_ax - d[ln]; d[f"ball_m_{ln}"] = d.ball_ax - d[ln]
    d["adv"] = d.c_ax - d.pk_car_ax
    for c in ("ahead", "ahead_ball", "ahead_rule"):
        if c in d: d[c + "_f"] = d[c].astype(float)
    feats = pv2.FE + ["dist_goal", "ang_goal", "c_axn", "adv"] + [f"{p}_m_{ln}" for ln in ("l_last", "l_sec", "l_first") for p in ("c", "car", "ball")] + \
        [c + "_f" for c in ("ahead", "ahead_ball") if c in d]
    feats += [c for c in EXT_PO if c in d]
    if os.environ.get("V5_FEAT_TAG", "") != "ext": feats += [c for c in EXT2_PO if c in d]   # for reproducing ext-tag retraining: exclude ext2 columns
    return d, feats


def feat_obe(ob):
    """OBE attribute features: obe_train_v2.AF (detection and type features + outcome context) + pass dx · PP end type · predicted type."""
    import obe_train_v2 as ov2
    d = ob.copy()
    d["pass_dx_f"] = d.pass_dx.astype(float)
    pe_ = d.p_end.astype(str)
    for k in ("pass", "shot", "clearance", "keep", "other"): d[f"pend_{k}"] = (pe_ == k).astype(float)
    for k in ("pressing", "pressure", "counter_press", "recovery_press", "other"): d[f"st_{k}"] = (d.subtype.astype(str) == k).astype(float)
    d["fb_rule_geom"] = ((d.d_end <= 2.5) & d.gs1.astype(bool)).astype(float)
    feats = list(dict.fromkeys(ov2.AF + ["pass_dx_f"] + [f"pend_{k}" for k in ("pass", "shot", "clearance", "keep", "other")] +
                               [f"st_{k}" for k in ("pressing", "pressure", "counter_press", "recovery_press", "other")] + ["fb_rule_geom"] +
                               [c for c in EXT_OBE if c in d]))
    return d, feats


def feat_obr(rn):
    """OBR attribute and group features: obr_train_v2.AFE (run geometry, linked PO) + linked PO xT + goal distance and angle at the end location."""
    import obr_train_v2 as rv2
    d = rn.copy()
    LW = pitch_LW(d.gid.unique()); L = d.gid.map(lambda g: LW[int(g)][0]).to_numpy(float); W = d.gid.map(lambda g: LW[int(g)][1]).to_numpy(float)
    gx = L - d.ex.to_numpy(float); gy = np.abs(d.ey.to_numpy(float) - W / 2)
    d["e_dist_goal"] = np.hypot(gx, gy); d["e_ang_goal"] = np.degrees(np.arctan2(gy, np.maximum(gx, 1e-3)))
    gx0 = L - d.sx.to_numpy(float); gy0 = np.abs(d.sy.to_numpy(float) - W / 2)
    d["s_dist_goal"] = np.hypot(gx0, gy0); d["gain_goal"] = d.s_dist_goal - d.e_dist_goal
    d["exn"] = d.ex / L
    feats = list(dict.fromkeys(rv2.AFE + ["po_xt_r0", "e_dist_goal", "e_ang_goal", "s_dist_goal", "gain_goal", "exn"] + [c for c in EXT_OBR if c in d]))
    return d, feats


# ---------------- v5 extra features (detections and existing columns unchanged; columns are only added) ----------------
NDEP = 10


def depth_profile(G, f, att_team, K=NDEP):
    """For each frame f, x of opposing outfield players (GK excluded) in att_team attacking-direction coordinates, the K deepest (closest to the opponent goal); NaN if fewer."""
    AX, team, gk, L, pres = G["AX"], G["team"], G["gk"], G["L"], G["pres"]
    f = np.asarray(f, int); att_team = np.asarray(att_team); out = np.full((len(f), K), np.nan)
    for t in np.unique(att_team):
        opp = np.flatnonzero((team != t) & (team > 0) & ~gk); m = att_team == t
        if not len(opp) or not m.any(): continue
        x = np.where(pres[f[m]][:, opp], L - AX[f[m]][:, opp], np.nan)
        xs = -np.sort(-np.nan_to_num(x, nan=-1e9), 1); xs[xs < -1e8] = np.nan
        n = min(K, xs.shape[1]); out[np.flatnonzero(m)[:, None], np.arange(n)[None, :]] = xs[:, :n]
    return out


def augment(G, ob, pe, rn):
    """G = load_v5.load(...) (pass_dy and pass_end_ax in PP). OBE: pass angle, length and end x, PP progression and opponents ahead at the end, time since turnover.
    PO: at the pass moment (fpk) phase pair, time since turnover, number of high defenders, last 3 defenders, candidate and carrier x relative to opponent depth ranks 1-10, opponents between them.
    OBR: end x relative to opponent depths 1-6 at the end frame, phase pair and time since turnover at the start frame."""
    tm = G["tm"]; since = np.clip(tm - G["last_to"], 0, 600); pair = G["pair"].astype(float); PP = G["pp"]; team = G["team"]
    if len(ob):
        pi = ob.pi.to_numpy().astype(int); pdx = ob.pass_dx.to_numpy(float)
        pdy = np.array([PP[i].get("pass_dy", np.nan) for i in pi], float)
        ob["pass_dy_abs"] = np.abs(pdy); ob["pass_len"] = np.hypot(pdx, pdy); ob["pass_ang"] = np.degrees(np.arctan2(np.abs(pdy), pdx))
        ob["pass_end_ax"] = np.array([PP[i].get("pass_end_ax", np.nan) for i in pi], float)
        ob["pp_adv"] = np.array([PP[i]["adv"] for i in pi], float); ob["pp_ahead_end"] = np.array([PP[i]["ahead_end"] for i in pi], float)
        ob["since_to_end"] = since[ob.f1.to_numpy().astype(int)]
    if len(pe):
        fpk = pe.fpk.to_numpy().astype(int); pi = pe.pi.to_numpy().astype(int); k = np.array([PP[i]["k"] for i in pi])
        pe["pair_pk"] = pair[fpk]; pe["since_to_pk"] = since[fpk]; pe["n_high_pk"] = G["n_high"][fpk]; pe["back3_pk"] = G["back3"][fpk]
        D = depth_profile(G, fpk, team[k]); c = pe.c_ax.to_numpy(float); car = pe.pk_car_ax.to_numpy(float)
        for q in range(NDEP): pe[f"c_m_d{q + 1}"] = c - D[:, q]; pe[f"car_m_d{q + 1}"] = car - D[:, q]
        pe["n_between"] = ((D > car[:, None]) & (D < c[:, None])).sum(1).astype(float); pe["n_ahead_car"] = (D > car[:, None]).sum(1).astype(float)
        po_geom2(G, pe, fpk, k)
    if len(rn):
        f1 = rn.f1.to_numpy().astype(int); f0 = rn.f0.to_numpy().astype(int)
        D = depth_profile(G, f1, rn.team.to_numpy()); ex = rn.ex.to_numpy(float)
        for q in range(6): rn[f"e_m_d{q + 1}"] = ex - D[:, q]
        rn["n_ahead_e2"] = (D > ex[:, None]).sum(1).astype(float); rn["pair_s"] = pair[f0]; rn["since_to_s"] = since[f0]
    return ob, pe, rn


def po_geom2(G, pe, fpk, k):
    """(ext2) carrier→candidate pass geometry at the pass moment (fpk): opponents inside wide lanes (3·5 m), nearest lane proximity (perpendicular distance/projection), opponents within 5·10 m of receiver and carrier,
    receiver's second-nearest opponent, pass direction angle, opponents in a ±12 m band beside the candidate (number deeper than the candidate · number between carrier and candidate · deepest opponent − candidate x). Coordinates = carrier attacking direction."""
    AX, AY, team, L, W, pres = G["AX"], G["AY"], G["team"], G["L"], G["W"], G["pres"]
    j = np.array([G["pidx"][int(p)] for p in pe.pid.to_numpy()]); n = len(pe)
    out = {c_: np.full(n, np.nan) for c_ in EXT2_PO}
    for t in np.unique(team[k]):
        m = np.flatnonzero(team[k] == t); opp = np.flatnonzero((team != t) & (team > 0))
        if not len(opp) or not len(m): continue
        f = fpk[m]; cx, cy = AX[f, k[m]], AY[f, k[m]]; mx, my = AX[f, j[m]], AY[f, j[m]]
        pr_ = pres[f][:, opp]; ox = np.where(pr_, L - AX[f][:, opp], np.nan); oy = np.where(pr_, W - AY[f][:, opp], np.nan)
        dx, dy = mx - cx, my - cy; d = np.maximum(np.hypot(dx, dy), 1e-3); ux, uy = dx / d, dy / d
        rx, ry = ox - cx[:, None], oy - cy[:, None]; proj = rx * ux[:, None] + ry * uy[:, None]; perp = np.abs(rx * uy[:, None] - ry * ux[:, None])
        inl = (proj > 0) & (proj < d[:, None]) & np.isfinite(ox)
        out["lane3_n"][m] = (inl & (perp < 3)).sum(1); out["lane5_n"][m] = (inl & (perp < 5)).sum(1)
        out["lane_ang_min"][m] = np.where(inl, perp / np.maximum(proj, 1.0), 9.0).min(1)
        dr = np.hypot(ox - mx[:, None], oy - my[:, None]); dc = np.hypot(rx, ry)
        out["n_opp_r5"][m] = (dr < 5).sum(1); out["n_opp_r10"][m] = (dr < 10).sum(1); out["n_opp_c5"][m] = (dc < 5).sum(1)
        out["sep2_r"][m] = np.sort(np.nan_to_num(dr, nan=99.0), 1)[:, 1] if dr.shape[1] > 1 else 99.0
        out["pass_ang_po"][m] = np.degrees(np.arctan2(np.abs(dy), dx))
        band = (np.abs(oy - my[:, None]) < 12) & np.isfinite(ox)
        out["loc_n_deeper"][m] = (band & (ox > mx[:, None])).sum(1); out["loc_n_between"][m] = (band & (ox > cx[:, None]) & (ox < mx[:, None])).sum(1)
        out["loc_deep_m_c"][m] = np.where(band, ox, -1e9).max(1) - mx; out["loc_deep_m_c"][m] = np.where(band.any(1), out["loc_deep_m_c"][m], np.nan)
    for c_, v_ in out.items(): pe[c_] = v_


EXT2_PO = ["lane3_n", "lane5_n", "lane_ang_min", "n_opp_r5", "n_opp_r10", "n_opp_c5", "sep2_r", "pass_ang_po", "loc_n_deeper", "loc_n_between", "loc_deep_m_c"]
EXT_OBE = ["pass_dy_abs", "pass_len", "pass_ang", "pass_end_ax", "pp_adv", "pp_ahead_end", "since_to_end"]
EXT_PO = ["pair_pk", "since_to_pk", "n_high_pk", "back3_pk"] + [f"{p}_m_d{q + 1}" for q in range(NDEP) for p in ("c", "car")] + ["n_between", "n_ahead_car"]
EXT_OBR = [f"e_m_d{q + 1}" for q in range(6)] + ["n_ahead_e2", "pair_s", "since_to_s"]
