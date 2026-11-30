"""Set plays: build the specification rule (method 1) and the set-play features for training (method 2) from the same inputs.

Inputs: the frame table of the cls2425 cache (F, 10 Hz) and the player-possession table built from the Bepro events (P). SkillCorner labels are not used.
Pitch 105 x 68 m. P.x0, y0 are in the attacking direction of the team in possession; F.bx, by are raw coordinates (F.sgn gives the direction of the team in possession).

Set plays in the specification (SkillCorner Phases of Play CSV Specifications, 2025-02-16):
  corner kicks, free kicks, and long throw-ins into the penalty box. End: the opponent has clear possession, the ball is cleared back over the halfway line, the ball goes out, or 20 s.
  Quick free kicks in the own half and free kicks without a cross attempt within 10 s are excluded, except in the wide channels.
Where the specification gives no number:
  wide = more than 20.16 m from the middle of the pitch width (outside the box width); clear opponent possession = one successful opponent pass (two consecutive opponent player possessions)
  long throw-in = the first possession after the throw-in starts inside the penalty box
"""
import numpy as np, pandas as pd

L, W = 105.0, 68.0
BOX_X, BOX_HW, WIDE = L - 16.5, 20.16, 20.16
RESTART = (1, 2, 3, 4, 5)        # throw-in, free kick, corner kick, goal kick, penalty (cache_phase.SP_TYPES)


def team_sign(F):
    """(period, team) -> sign of that team's attacking direction: F.sgn on the frames where that team has the ball."""
    d = F[(F.poss > 0) & F.sgn.notna()].groupby(["per", "poss"]).sgn.median()
    return {(int(po), int(t)): (1 if s > 0 else -1) for (po, t), s in d.items()}


def restarts(F, P):
    """One row per set-play restart: team, time, location (in that team's direction), whether the first ball is in the box, cross within 10 s, end frame (specification rule)."""
    tm = F.tm.to_numpy(); per = F.per.to_numpy(); bs = F.bs.astype(str).to_numpy(); bx = F.bx.to_numpy()
    sg = team_sign(F); n = len(F)
    Q = P.sort_values(["po", "f0"]).reset_index(drop=True)
    rows = []
    for i, r in Q[Q.setpiece & Q.sp_type.isin(RESTART)].iterrows():
        T, po, f0, t_r = int(r.team), int(r.po), int(r.f0), float(r.t0)
        s = sg.get((po, T), 1)
        nxt = Q[(Q.po == po) & (Q.index > i)].head(1)
        if len(nxt):
            same = int(nxt.team.iloc[0]) == T
            lx = nxt.x0.iloc[0] if same else L - nxt.x0.iloc[0]; ly = nxt.y0.iloc[0] if same else W - nxt.y0.iloc[0]
            box = bool(lx >= BOX_X and abs(ly - W / 2) <= BOX_HW)
        else: box = False
        win = Q[(Q.po == po) & (Q.index >= i) & (Q.t0 <= t_r + 10.0)]
        cross10 = bool(win[win.team == T].cross.fillna(False).astype(bool).any())
        # end frame: the earliest of 20 s, behind the halfway line, ball out, successful opponent pass, next restart
        idx = np.flatnonzero((per == po) & (np.arange(n) >= f0) & (tm <= t_r + 20.0))
        end = (idx[-1] + 1) if len(idx) else f0 + 1
        if len(idx):
            ax = bx[idx] if s > 0 else L - bx[idx]
            back = np.flatnonzero(np.nan_to_num(ax, nan=L) < L / 2)
            if len(back): end = min(end, idx[back[0]])
            out = np.flatnonzero((bs[idx] == "ballout") & (tm[idx] > t_r + 0.5))
            if len(out): end = min(end, idx[out[0]])
        later = Q[(Q.po == po) & (Q.index > i)]
        for j in range(len(later) - 1):
            a, b = later.iloc[j], later.iloc[j + 1]
            if a.f0 >= end: break
            if a.setpiece and a.sp_type in RESTART: end = min(end, int(a.f0)); break
            if int(a.team) != T and int(b.team) == int(a.team): end = min(end, int(b.f0)); break
        rows.append(dict(i=i, team=T, po=po, f0=f0, t0=t_r, type=int(r.sp_type), x=float(r.x0), wide=abs(float(r.y0) - W / 2),
                         box=box, cross10=cross10, end=int(end)))
    return pd.DataFrame(rows), Q


def spec_ok(R):
    """Start condition of the specification: corner kick, free kick (cross within 10 s, or wide in the opponent half), throw-in (first ball in the box)."""
    return ((R.type == 3) | ((R.type == 2) & (R.cross10 | ((R.wide > WIDE) & (R.x >= L / 2)))) | ((R.type == 1) & R.box))


def spec_masks(F, P, team):
    """Method 1: set-play frames (that team has the ball) and disruption frames (the opponent briefly has the ball within the segment)."""
    R, _ = restarts(F, P); sp = np.zeros(len(F), bool); dis = np.zeros(len(F), bool)
    if len(R):
        for r in R[spec_ok(R)].itertuples():
            fr = np.arange(r.f0, r.end)
            sp[fr[team[fr] == r.team]] = True; dis[fr[(team[fr] > 0) & (team[fr] != r.team)]] = True
    return sp, dis


FEATS = ["sp_type", "sp_since", "sp_mine", "sp_x", "sp_wide", "sp_box", "sp_cross10", "sp_opp_pass", "sp_back", "sp_out"]


def frame_features(F, P, team):
    """Method 2: per frame, the features of the most recent restart (same period). Without a restart, sp_type is 0 and the rest NaN."""
    n = len(F); tm = F.tm.to_numpy(); per = F.per.to_numpy(); bs = F.bs.astype(str).to_numpy(); bx = F.bx.to_numpy()
    X = {k: np.full(n, np.nan, np.float32) for k in FEATS}; X["sp_type"][:] = 0
    R, Q = restarts(F, P); sg = team_sign(F)
    if not len(R): return pd.DataFrame(X)
    R = R.sort_values("f0").reset_index(drop=True)
    for k, r in R.iterrows():
        nxt = R[(R.po == r.po) & (R.f0 > r.f0)]
        stop = int(nxt.f0.iloc[0]) if len(nxt) else int(np.flatnonzero(per == r.po)[-1]) + 1
        fr = np.arange(int(r.f0), stop)
        if not len(fr): continue
        s = sg.get((int(r.po), int(r.team)), 1); ax = bx[fr] if s > 0 else L - bx[fr]
        X["sp_type"][fr] = r.type; X["sp_since"][fr] = tm[fr] - r.t0
        X["sp_mine"][fr] = np.where(team[fr] > 0, (team[fr] == r.team).astype(np.float32), np.nan)
        X["sp_x"][fr] = r.x; X["sp_wide"][fr] = r.wide; X["sp_box"][fr] = float(r.box); X["sp_cross10"][fr] = float(r.cross10)
        X["sp_back"][fr] = np.maximum.accumulate(np.nan_to_num(ax, nan=L) < L / 2).astype(np.float32)
        X["sp_out"][fr] = np.maximum.accumulate((bs[fr] == "ballout") & (tm[fr] > r.t0 + 0.5)).astype(np.float32)
        later = Q[(Q.po == r.po) & (Q.f0 >= r.f0) & (Q.f0 < stop)].reset_index(drop=True)
        cnt = np.zeros(len(fr), np.float32)
        for j in range(1, len(later)):
            a, b = later.iloc[j - 1], later.iloc[j]
            if int(a.team) != r.team and int(b.team) == int(a.team): cnt[int(b.f0) - int(r.f0):] += 1
        X["sp_opp_pass"][fr] = cnt
    return pd.DataFrame(X)
