"""Move SkillCorner ground-truth events to Bepro time and player IDs, and match them 1:1 with our reproduced events.

Time: t_bp = bp_p0_ms/1000 + (frame - sc_start_frame)/10 + lag_s   (per-period alignment from sc_align.py)
Player: sc_pid -> bp_pid (via shirt numbers). Events of unmatched players are dropped.
Matching: same player; candidates if the intervals [t0-TOL, t1+TOL] overlap; greedy 1:1 by largest overlap.
Split: among matches passing alignment quality, 2024 = A (calibration, training), 2025-02-15 to 06-29 = B (test). Matches after 2025-06-30 are not used.
"""
from __future__ import annotations
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "..", "..")))
import trk_paths as MP  # noqa: E402
import numpy as np, pandas as pd

VAL = (MP.OUT_TRK + "/sc_rep/val")
TOL = 0.5
SEED = 20261009


def good_games():
    """A = 2024 (calibration, training), B = 2025-02-15 to 06-29 (test). Matches after 2025-06-30 and 2026 are not used for any purpose."""
    import json
    A = pd.read_parquet(f"{VAL}/align.parquet")
    A["good"] = (A.ball_err < 2.5) & (A.player_err < 1.5) & (A.n_map >= 30)
    g = A.groupby("gid").agg(n=("period", "size"), good=("good", "all"), season=("season", "first"))
    g = g[(g.n == 2) & g.good & g.season.isin([2024, 2025])]
    half = {}
    for gid, r in g.iterrows():
        if r.season == 2024: half[int(gid)] = "A"; continue
        i = json.load(open(f"{MP.RAW}/K-LEAGUE1/2025/match/{gid}/info.json"))["data"][0]
        if pd.Timestamp(i["match_start_time"]).tz_convert("Asia/Seoul").strftime("%Y-%m-%d") <= "2025-06-29": half[int(gid)] = "B"
    return A[A.gid.isin(list(half))], half


def sc_events(gid, A=None):
    if A is None: A = pd.read_parquet(f"{VAL}/align.parquet")
    a = A[A.gid == gid].set_index("period")
    dr = a.dir.iloc[0]
    pl = pd.read_parquet(f"{VAL}/players.parquet"); pl = pl[pl.gid == gid]
    pm = dict(zip(pl.sc_pid, pl.bp_pid))
    d = pd.read_csv(dr + "/dynamic_events.csv", low_memory=False)
    d = d[d.period.isin(a.index)].copy()
    off = d.period.map(lambda p: a.loc[p, "bp_p0_ms"] / 1000 - a.loc[p, "sc_start_frame"] / 10 + a.loc[p, "lag_s"])
    d["t0"] = d.frame_start / 10 + off; d["t1"] = d.frame_end / 10 + off
    if "frame_physical_start" in d: d["tphys"] = d.frame_physical_start / 10 + off
    d["bp_pid"] = d.player_id.map(pm)
    d["bp_carrier"] = d.player_in_possession_id.map(pm)
    d["bp_targeted"] = d.player_targeted_id.map(pm) if "player_targeted_id" in d else np.nan
    d["po"] = d.period - 1
    return d[d.bp_pid.notna()].copy()


def match(ours, sc, tol=TOL, key="pid"):
    """ours, sc: DataFrame(pid, t0, t1, ...). Returns (oi, si) paired arrays (original index)."""
    pairs = []
    if not len(ours) or not len(sc): return np.array([], int), np.array([], int)
    so = sc.groupby(key)
    for p, g in ours.groupby(key):
        if p not in so.groups: continue
        h = sc.loc[so.groups[p]]
        a0 = g.t0.to_numpy()[:, None] - tol; a1 = g.t1.to_numpy()[:, None] + tol
        b0 = h.t0.to_numpy()[None, :]; b1 = h.t1.to_numpy()[None, :]
        ov = np.minimum(a1, b1) - np.maximum(a0, b0)
        dt = np.abs(g.t0.to_numpy()[:, None] - b0)
        ii, jj = np.nonzero(ov >= 0)
        for i, j in zip(ii, jj): pairs.append((ov[i, j] - 0.01 * dt[i, j], g.index[i], h.index[j]))
    pairs.sort(key=lambda x: -x[0]); uo, us = set(), set(); oi, si = [], []
    for _, i, j in pairs:
        if i in uo or j in us: continue
        uo.add(i); us.add(j); oi.append(i); si.append(j)
    return np.array(oi, int), np.array(si, int)


def f1(n_match, n_ours, n_sc):
    return 2 * n_match / max(n_ours + n_sc, 1), n_match / max(n_ours, 1), n_match / max(n_sc, 1)


def icc21(x, y):
    """ICC(2,1) absolute agreement: two raters (ours, SC) x n targets."""
    X = np.c_[x, y].astype(float); n, k = X.shape
    gm = X.mean(); rm = X.mean(1); cm = X.mean(0)
    msr = k * ((rm - gm) ** 2).sum() / (n - 1); msc = n * ((cm - gm) ** 2).sum() / (k - 1)
    sse = ((X - rm[:, None] - cm[None, :] + gm) ** 2).sum(); mse = sse / ((n - 1) * (k - 1))
    return (msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n)


def fold_of(gid, half=None):
    """2-fold index (1/2) of A (2024) matches. All training scripts and the production path use the same split: sorted(A) -> first half of default_rng(1).permutation = 1."""
    global _FOLD
    try: _FOLD
    except NameError:
        _, H = good_games(); A = sorted(g for g, h in H.items() if h == "A")
        perm = np.random.default_rng(1).permutation(A); _FOLD = {int(g): (1 if i < len(A) // 2 else 2) for i, g in enumerate(perm)}
    return _FOLD.get(int(gid))
