"""Phase assignment for the tensor cells.

Main input = outputs of the label step, <DATA_ROOT>/pipe/labels/phase/<season>/<match_id>.parquet
  columns: match_id, period, t_start, t_end (s), team_id (team in possession), phase (build-up, create, finish, transition, set play)
  - period is 1 or 2 (half). If it comes as 0 or 1, 1 is added.
  - times are seconds elapsed within the half. If the second-half segments start at 2700 s (match clock), 2700 is subtracted.
For sample checks while labels are not yet available: phase5_segments() turns the predictions of the 5-class classifier (cv and test .npy under <DATA_ROOT>/phase5) into the same format.
  SkillCorner-aligned matches of 2024 = y24/cv (5 folds), 2025 = y24/test, 2026 = y2425/test.

Assignment rule (assign)
  - find the segment of the same half that contains the action time t. Otherwise the nearest segment within PHASE_TOL s; if there is none, unknown (-1).
  - segment team = owner team of the unit -> attacking phase 0–4; opponent team -> defending phase 5–9 (paired).
"""
from __future__ import annotations
import repo_paths as RP
import json, os, sys
import numpy as np, pandas as pd
import config as CFG


def label_path(season: int, gid: int):
    return CFG.PHASE_DIR / str(season) / f"{gid}.parquet"


def normalize(S: pd.DataFrame) -> pd.DataFrame:
    S = S.copy()
    if S.period.min() == 0: S["period"] = S.period + 1
    ph = S.phase.map(lambda v: CFG.PHASE_ALIASES.get(v, CFG.PHASE_ALIASES.get(str(v).strip().lower(), -1)))
    if (ph < 0).any(): raise ValueError(f"알 수 없는 phase 값: {sorted(set(S.phase[ph < 0]))[:5]}")
    S["ph"] = ph.astype(int)
    h2 = S[S.period == 2]
    if len(h2) and h2.t_start.min() >= 2000:         # match clock -> seconds elapsed within the half
        off = S.period.map(CFG.PERIOD_OFFSET).astype(float); S["t_start"] = S.t_start - off; S["t_end"] = S.t_end - off
    return S.sort_values(["period", "t_start"]).reset_index(drop=True)


def load_segments(season: int, gid: int):
    p = label_path(season, gid)
    if not p.exists(): return None
    return normalize(pd.read_parquet(p))


def assign(U: pd.DataFrame, S: pd.DataFrame, tol: float = CFG.PHASE_TOL):
    """U(period, t, team_id) -> (phase 0–9 or -1, segment team, time gap)."""
    out = np.full(len(U), -1, np.int8); gap = np.full(len(U), np.nan); steam = np.full(len(U), -1, np.int64)
    if S is None or not len(S): return out, steam, gap
    per = U.period.to_numpy(int); t = U.t.to_numpy(float); tm = U.team_id.to_numpy(float)
    for p in np.unique(per):
        s = S[S.period == p]
        if not len(s): continue
        a = s.t_start.to_numpy(float); b = s.t_end.to_numpy(float); team = s.team_id.to_numpy(np.int64); ph = s.ph.to_numpy(int)
        idx = np.flatnonzero(per == p); tt = t[idx]; n = len(a)
        k = np.searchsorted(a, tt, side="right") - 1          # last segment that starts at or before t (-1 = none)
        has_prev = k >= 0; kp = np.clip(k, 0, n - 1)
        inside = has_prev & (tt < b[kp])
        # if outside: the nearer of the previous segment's end and the next segment's start
        d_prev = np.where(has_prev, tt - b[kp], np.inf)
        kn = np.clip(k + 1, 0, n - 1); d_next = np.where(k + 1 <= n - 1, a[kn] - tt, np.inf)
        kk = np.where(inside, kp, np.where(d_prev <= d_next, kp, kn)); dd = np.where(inside, 0.0, np.minimum(d_prev, d_next))
        ok = (dd <= tol) & np.isfinite(dd)
        att = team[kk] == tm[idx]
        out[idx] = np.where(ok, np.where(att, ph[kk], ph[kk] + 5), -1)
        steam[idx] = np.where(ok, team[kk], -1); gap[idx] = dd
    return out, steam, gap


def assign_prev_opp(U: pd.DataFrame, S: pd.DataFrame):
    """For defensive actions: phase of the last opponent possession segment that started before the action time t -> paired defending phase (5–9).
    Returns (phase or -1, segment team, gap = max(0, t − segment end), found or not). -1 if there is no earlier opponent segment in the same half."""
    out = np.full(len(U), -1, np.int8); gap = np.full(len(U), np.nan); steam = np.full(len(U), -1, np.int64)
    if S is None or not len(S): return out, steam, gap
    per = U.period.to_numpy(int); t = U.t.to_numpy(float); tm = U.team_id.to_numpy(float)
    for p in np.unique(per):
        s = S[S.period == p]
        idx = np.flatnonzero(per == p)
        for team in np.unique(tm[idx]):
            o = s[s.team_id.to_numpy(float) != team]          # opponent possession segments
            if not len(o): continue
            a = o.t_start.to_numpy(float); b = o.t_end.to_numpy(float); ph = o.ph.to_numpy(int); tt_ = o.team_id.to_numpy(np.int64)
            ii = idx[tm[idx] == team]
            k = np.searchsorted(a, t[ii], side="right") - 1
            ok = k >= 0; kk = np.clip(k, 0, len(a) - 1)
            out[ii] = np.where(ok, ph[kk] + 5, -1); steam[ii] = np.where(ok, tt_[kk], -1)
            gap[ii] = np.where(ok, np.maximum(0.0, t[ii] - b[kk]), np.nan)
    return out, steam, gap


def team_before(U: pd.DataFrame, S: pd.DataFrame, delta: float):
    """Team in possession at the action time t − delta (team of the label segment). If no segment covers that moment, the team of the last earlier segment; if there is none, -1."""
    out = np.full(len(U), -1, np.int64)
    if S is None or not len(S): return out
    per = U.period.to_numpy(int); t = U.t.to_numpy(float) - delta
    for p in np.unique(per):
        s = S[S.period == p]
        if not len(s): continue
        a = s.t_start.to_numpy(float); team = s.team_id.to_numpy(np.int64)
        idx = np.flatnonzero(per == p); k = np.searchsorted(a, t[idx], side="right") - 1
        out[idx] = np.where(k >= 0, team[np.clip(k, 0, len(a) - 1)], -1)
    return out


# ── For sample checks: 5-class classifier predictions -> label segments ─────────────────────────
P5_DIRS = {"y24cv": "y24/cv", "y24": "y24/test", "y2425": "y2425/test"}


def phase5_source(season: int, gid: int):
    root = CFG.MD / "phase5"
    for tag in (("y24cv",) if season == 2024 else ("y24",) if season == 2025 else ("y2425",)):
        f = root / P5_DIRS[tag] / f"{gid}.npy"
        if f.exists(): return tag, f
    return None, None


def phase5_segments(season: int, gid: int):
    """Build frame labels with p5lib (read only), then group consecutive frames with the same (team, phase) into segments. Frame step 0.1 s."""
    sys.dont_write_bytecode = True
    sys.path.insert(0, f"{RP.REPO}/model/phase5")
    import p5lib as P5
    tag, f = phase5_source(season, gid)
    if f is None: return None
    F, P, _ = P5.pe.load_game(gid)
    bias = json.load(open(f.parent.parent / "bias.json"))["bias"]
    _, team, _, _ = P5.r3.labels(F, P, P5.PRM)
    lab = np.argmax(P5.lp_game(np.load(f), bias, P, team), 1).astype(np.int8); lab[team <= 0] = -1
    per = F.per.to_numpy(); tm = F.tm.to_numpy(float); rows = []
    for po in np.unique(per):
        idx = np.flatnonzero(per == po); l = lab[idx]; tt = team[idx]
        ch = np.r_[True, (l[1:] != l[:-1]) | (tt[1:] != tt[:-1])]
        st = np.flatnonzero(ch); en = np.r_[st[1:], len(l)]
        for a, b in zip(st, en):
            if l[a] < 0: continue
            off = CFG.PERIOD_OFFSET[int(po) + 1]
            rows.append((gid, int(po) + 1, float(tm[idx[a]]) - off, float(tm[idx[b - 1]]) + 0.1 - off, int(tt[a]), CFG.PHASES[int(l[a])]))
    S = pd.DataFrame(rows, columns=["match_id", "period", "t_start", "t_end", "team_id", "phase"])
    S.attrs["source"] = f"phase5 {tag}"
    return S
