"""Phase v3 — rules matching the SkillCorner Phases of Play spec (ph.txt). phase_v2 (phase_rules.py) is kept as is; this is a separate module.

Possession (spec 'How It Works')
  Team possession from our PPs (source events): a frame belongs to the team of the most recently started PP (possession changes only when an opponent PP starts).
  Ball-out and neutral frames, and frames more than 30 s after the last PP start with no new PP, have no possession (excluded).
Start kind per team possession: set piece (corner, free kick, throw-in, goal kick, penalty) · in-play regain (previous possession was the opponent with no ball-out in between) · other (kick-off etc.).
Phases (higher takes priority)
  set_play    corner, free kick in the attacking half (ball x ≥ SP_X) or with a cross within 10 s, attacking-third throw-in into the box → until possession end, ball back behind halfway, or 20 s, whichever first
  transition  in-play regain possession where the ball advances ≥ P_MIN m (cumulative max from the start position) within T_REACH s → from possession start
  quick_break   ends at possession end · advance stalls for STALL s · T_MAX s, whichever first. Start ball x ≥ half → quick_break, else transition
  chaotic     possession with < 3 completed passes and duration < 5 s (spec) — kept as the structural phase in the output file (abstain=False)
  direct      pass from own half advancing ≥ 32 m in x → from the pass frame to the next PP start — structural phase in the output
  build_up    ball x < BU_X and (pressure distance on the carrier < PRESS_M or ≥ HIGH_N opponent outfield players in our third)
  finish      ball x ≥ FIN_X and mean goal-line distance of the last 3 opponents < LOW_M and possession ≥ FIN_EST s
  create      otherwise
PP-end rule (spec: a PP's phase = the phase at the end of that PP): with PP_END=True, frames of a PP get the label of that PP's end frame.
Output codes (same pair scheme as phase_v2): 0 excluded · 1 transition (transition, quick_break) · 2 build-up · 3 finish · 4 create. chaotic, direct, set_play map to the structural phase.
"""
from __future__ import annotations
import numpy as np, pandas as pd

DEFAULT = dict(P_MIN=18.0, T_REACH=6.0, STALL=2.5, T_MAX=12.0, BU_X=35.0, HIGH_N=2, PRESS_M=0.0, FIN_X=52.5, LOW_M=26.25, FIN_EST=0.0,
               SP_X=52.5, PP_END=False, POSS="pp", OUT_GAP=30.0, CHAOTIC=True, SETPLAY=True, DIRECT=True, TR_FROM="tp")
CODE = {"transition": 1, "quick_break": 1, "build_up": 2, "finish": 3, "create": 4, "chaotic": -1, "direct": -2, "set_play": -3}


def _home(F):
    m = (F.sgn.to_numpy() != 0) & (F.poss.to_numpy() > 0)
    s = F[m]; hh = s[s.sgn == s.sgn_home].poss
    return int(hh.mode().iloc[0]) if len(hh) else -1


def labels(F, P, prm=None, L=105.0, W=68.0, structural_only=False, ctx=None):
    """F: frame table (cache_phase format), P: PP table. Returns (label string array, possession team, in-play, structural label).
    If a dict is passed as ctx, fills per-frame context (since = s since team possession start, kind = 0 other / 1 regain / 2 set piece, npp = number of PPs started so far in that possession)."""
    p_ = dict(DEFAULT); p_.update(prm or {})
    n = len(F); per = F.per.to_numpy(); tm = F.tm.to_numpy(); bs = F.bs.to_numpy()
    home = _home(F); teams = [t for t in pd.unique(F.poss) if t > 0]
    away = next((t for t in teams if t != home), -1)
    sgn_home = F.sgn_home.to_numpy().astype(int)
    dead = (bs == "ballout") | (bs == "nan") | (bs == "None")          # neutral (contested / loose ball) does not break possession — SC treats the gap between PPs as the same team possession
    # ---- Possession team ----
    P = P.sort_values(["po", "f0"]).reset_index(drop=True)
    if p_["POSS"] == "pp" and len(P):
        team = np.full(n, -1, np.int64); tpid = np.full(n, -1, np.int64); since = np.full(n, np.nan)
        # Team possession groups: consecutive same period and same team with no ball-out in between = one possession
        tp = 0; prev = None; tp_start = {}; tp_rows = []
        cum_dead = np.r_[0, np.cumsum(dead)]
        for r in P.itertuples():
            brk = prev is None or r.po != prev.po or r.team != prev.team or (cum_dead[r.f0] - cum_dead[prev.f1 + 1] > 0 if r.f0 > prev.f1 else False) or (tm[r.f0] - tm[prev.f0] > p_["OUT_GAP"])
            if brk:
                tp += 1
                # start kind
                if r.sp_type > 0: kind = "sp"
                elif prev is not None and r.po == prev.po and r.team != prev.team and not (cum_dead[r.f0] - cum_dead[min(prev.f1 + 1, r.f0)] > 0): kind = "regain"
                else: kind = "other"
                tp_rows.append(dict(tp=tp, team=r.team, po=r.po, f_start=r.f0, kind=kind, sp_type=r.sp_type, first_i=r.Index))
            tp_rows[-1]["f_last_pp_start"] = r.f0; tp_rows[-1]["f_last_pp_end"] = r.f1; tp_rows[-1]["last_i"] = r.Index
            prev = r
        TP = pd.DataFrame(tp_rows)
        # frame → possession: from each possession start to before the next possession start (same period); ball-out and OUT_GAP-exceeding frames are excluded
        nxt = np.r_[TP.f_start.to_numpy()[1:], n]
        for r, e in zip(TP.itertuples(), nxt):
            e = min(e, n); s = r.f_start
            seg = np.arange(s, e); seg = seg[per[seg] == r.po]
            seg = seg[tm[seg] - tm[r.f_last_pp_start] <= p_["OUT_GAP"]] if len(seg) else seg
            if not len(seg): continue
            # include the first PP span (a restart PP can still have ball_state ballout), then cut at the first ball-out after it
            first_end = int(P.iloc[r.first_i].f1)
            dd = np.flatnonzero(dead[seg] & (seg > first_end)); seg = seg[:dd[0]] if len(dd) else seg
            team[seg] = r.team; tpid[seg] = r.tp; since[seg] = tm[seg] - tm[s]
    else:
        team = F.poss.to_numpy().astype(np.int64); team[dead] = -1; tpid = None; since = tm - F.last_to.to_numpy(); TP = None
    inplay = team > 0
    if ctx is not None:
        kind = np.full(n, -1, np.int8); npp = np.zeros(n, np.int16)
        if TP is not None and tpid is not None:
            kmap = {r.tp: {"other": 0, "regain": 1, "sp": 2}[r.kind] for r in TP.itertuples()}
            m_ = tpid > 0; kind[m_] = np.array([kmap[t] for t in tpid[m_]], np.int8)
            pf0 = np.zeros(n, np.int16); pf0[P.f0.to_numpy()[P.f0.to_numpy() < n]] = 1
            for r in TP.itertuples():
                fr_ = np.flatnonzero(tpid == r.tp)
                if len(fr_): npp[fr_] = np.cumsum(pf0[fr_])
        ctx.update(since=since, kind=kind, npp=npp, tpid=tpid if tpid is not None else np.full(n, -1))
    # ---- Ball position and structure relative to the possession team ----
    sg_t = np.where(team == home, sgn_home, -sgn_home)
    bx = F.bx.to_numpy(); by = F.by.to_numpy()
    bxt = np.where(sg_t > 0, bx, L - bx)
    same_bs = team == F.poss.to_numpy()                                   # back3, n_high, press are values relative to the ball_state possession team
    back3 = np.where(same_bs, F.back3.to_numpy(), np.nan); n_high = np.where(same_bs, F.n_high.to_numpy(), 0); press = F.press.to_numpy()
    bu = (bxt < p_["BU_X"]) & ((n_high >= p_["HIGH_N"]) | (np.nan_to_num(press, nan=99) < p_["PRESS_M"]))
    fin = (bxt >= p_["FIN_X"]) & (np.nan_to_num(back3, nan=99) < p_["LOW_M"]) & (np.nan_to_num(since, nan=99) >= p_["FIN_EST"])
    struct = np.where(~inplay, "x", np.where(bu, "build_up", np.where(fin, "finish", "create"))).astype(object)
    lab = struct.copy()
    if structural_only or TP is None:
        if TP is None and not structural_only:      # ball_state possession + v2-style transition (3 s after turnover)
            lab[(np.nan_to_num(since, nan=99) < 3.0) & inplay] = "transition"
        return lab, team, inplay, struct
    # ---- Per-possession phases ----
    ppx = P.set_index(P.index)
    for r in TP.itertuples():
        fr = np.flatnonzero(tpid == r.tp)
        if not len(fr): continue
        s, e = fr[0], fr[-1]
        sub = P.iloc[r.first_i:r.last_i + 1]
        n_pass = int(((sub.end == "pass") & (sub.pass_ok == True)).sum())
        dur = tm[e] - tm[s]
        x_s = bxt[s]
        done = np.zeros(len(fr), bool)
        # set play
        if p_["SETPLAY"] and r.kind == "sp":
            cross10 = bool(sub[(tm[sub.f0.to_numpy()] - tm[s] <= 10.0)].cross.any())
            box_end = sub.iloc[0].pass_ex >= L - 16.5 if np.isfinite(sub.iloc[0].pass_ex) else False
            q = (r.sp_type == 3) or (r.sp_type == 2 and (x_s >= p_["SP_X"] or cross10)) or (r.sp_type == 1 and x_s >= 2 * L / 3 and box_end)
            if q:
                t_rel = tm[fr] - tm[s]; back = np.flatnonzero(bxt[fr] < L / 2)
                lim = len(fr) if not len(back) else back[0]
                m = (t_rel <= 20.0) & (np.arange(len(fr)) < lim)
                lab[fr[m]] = "set_play"; done |= m
        # transition / quick break
        if r.kind == "regain":
            xx = bxt[fr]; t_rel = tm[fr] - tm[s]
            cm = np.fmax.accumulate(np.nan_to_num(xx, nan=-1e9)) - x_s
            reach = np.flatnonzero((cm >= p_["P_MIN"]) & (t_rel <= p_["T_REACH"]))
            if len(reach) and np.isfinite(x_s):
                # end: when the cumulative max does not increase for STALL s, or at T_MAX
                inc = np.r_[True, np.diff(cm) > 0.3]
                last_inc_t = np.maximum.accumulate(np.where(inc, t_rel, -1e9))
                stop = np.flatnonzero((t_rel - last_inc_t > p_["STALL"]) | (t_rel > p_["T_MAX"]))
                stop = stop[stop > reach[0]]
                end_k = stop[0] if len(stop) else len(fr)
                m = (np.arange(len(fr)) < end_k) & ~done
                lab[fr[m]] = "quick_break" if x_s >= L / 2 else "transition"; done |= m
        # chaotic
        if p_["CHAOTIC"] and n_pass < 3 and dur < 5.0:
            lab[fr[~done]] = "chaotic"; done[:] = True
        # direct
        if p_["DIRECT"]:
            for q in sub.itertuples():
                if q.end == "pass" and np.isfinite(q.pass_dx) and q.pass_dx >= 32.0 and np.isfinite(q.pass_sx) and q.pass_sx < L / 2:
                    nx = P[(P.po == q.po) & (P.f0 > q.f1)].f0
                    f_end = int(nx.iloc[0]) if len(nx) else q.f1 + 30
                    m = (fr >= q.f1) & (fr < f_end) & ~done
                    lab[fr[m]] = "direct"; done |= m
    if p_["PP_END"] and len(P):
        lab2 = lab.copy()
        for r in P.itertuples():
            if r.f1 < n and team[r.f1] == r.team: lab2[r.f0:r.f1 + 1] = lab[r.f1]
        lab = lab2
    return lab, team, inplay, struct


def to_code(lab, abstain=False):
    """Output pair codes. abstain=False: the caller replaces chaotic, direct, set_play with the structural label."""
    m = {"x": 0, "transition": 1, "quick_break": 1, "build_up": 2, "finish": 3, "create": 4}
    return np.array([m.get(v, 0) for v in lab], np.int8)
