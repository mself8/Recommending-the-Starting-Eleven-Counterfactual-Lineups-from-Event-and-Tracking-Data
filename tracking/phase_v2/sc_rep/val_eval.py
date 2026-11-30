"""Measure event F1, player-match correlation, type confusion and attribute TRUE rates from the val/ outputs (functions + CLI).

python src/phase_v2/sc_rep/val_eval.py obe base [--half B]
"""
from __future__ import annotations
import sys, os
import numpy as np, pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sc_truth as st

SHIFT = 0.0   # reproduction time offset (s) — set to the median start lag of PP matching on A (shift_from_pp)


def shift_from_pp(pp, sc):
    s = sc[sc.event_type == "player_possession"].rename(columns={"bp_pid": "pid"})
    d = []
    for gid, g in pp.groupby("gid"):
        h = s[s.gid == gid]; oi, si = st.match(g, h, tol=0.5)
        d.append(h.loc[si].t0.to_numpy() - g.loc[oi].t0.to_numpy())
    return float(np.median(np.concatenate(d)))


def matched(ours, sc, shift=SHIFT, tol=st.TOL):
    """Per-match 1:1 matching → m_sc (SC index or −1) on ours, m_ours on sc."""
    o = ours.copy(); o["t0"] += shift; o["t1"] += shift
    o["m_sc"] = -1; s = sc.copy(); s["m_ours"] = -1
    for gid, g in o.groupby("gid"):
        h = s[s.gid == gid].rename(columns={"bp_pid": "pid"})
        oi, si = st.match(g, h, tol=tol)
        o.loc[oi, "m_sc"] = si; s.loc[si, "m_ours"] = oi
    return o, s


def event_f1(o, s):
    n = int((o.m_sc >= 0).sum()); return dict(f1=st.f1(n, len(o), len(s))[0], prec=n / max(len(o), 1), rec=n / max(len(s), 1), n_ours=len(o), n_sc=len(s),
                                              per_game_ours=len(o) / max(o.gid.nunique(), 1), per_game_sc=len(s) / max(s.gid.nunique(), 1))


def pg_counts(o_flag, s_flag, players, o, s):
    """Player-match count correlation. players: set of matched (gid,pid) players (SC player mapping + appearing in Bepro)."""
    co = o[o_flag].groupby(["gid", "pid"]).size().rename("ours")
    cs = s[s_flag].rename(columns={"bp_pid": "pid"}).groupby(["gid", "pid"]).size().rename("sc")
    D = players.set_index(["gid", "pid"]).join(co).join(cs).fillna(0)
    r = spearmanr(D.ours, D.sc).correlation if D.ours.std() > 0 and D.sc.std() > 0 else np.nan
    return dict(spearman=float(r), icc=float(st.icc21(D.ours.to_numpy(), D.sc.to_numpy())), mean_ours=float(D.ours.mean()), mean_sc=float(D.sc.mean()), n=len(D)), D


def val_players(half=None):
    pl = pd.read_parquet(f"{st.VAL}/players.parquet"); pl = pl[pl.bp_pid.notna()]
    A, h = st.good_games()
    pl = pl[pl.gid.isin(list(h))]
    if half: pl = pl[pl.gid.map(h) == half]
    return pl.rename(columns={"bp_pid": "pid"})[["gid", "pid"]].astype(int).drop_duplicates()


def played(players, appear):
    """Only SC-matched players who appear in Bepro tracking for at least 1 minute."""
    ap = appear[appear.frames >= 600][["gid", "pid"]]
    return players.merge(ap, on=["gid", "pid"])


def event_f1_vis(o, s, vis, min_frac=0.5):
    """F1 on events where the SC player is on screen only. SC side = events with vis_frac ≥ min_frac; reproduction side = drop those matched to off-screen SC events (they are correct, so no penalty).
    vis: DataFrame(gid, event_id, vis_frac). o and s are matched() outputs."""
    v = s[["gid", "event_id"]].merge(vis, on=["gid", "event_id"], how="left")
    sv = v.vis_frac.to_numpy() >= min_frac
    s_on = s[sv]; off_idx = set(s.index[~sv].tolist())
    o_keep = o[~o.m_sc.isin(off_idx)]
    n = int(o_keep.m_sc.isin(set(s_on.index.tolist())).sum())
    return dict(f1=2 * n / max(len(o_keep) + len(s_on), 1), prec=n / max(len(o_keep), 1), rec=n / max(len(s_on), 1), n_ours=len(o_keep), n_sc=len(s_on), sc_on_share=float(sv.mean()))


def ours_vis_frac(o, intervals, align, players):
    """For each of our events (gid, pid, t0, t1 — Bepro seconds), the share of frames where the same player is on the SC screen. Time → SC frame is the inverse of the sc_align period alignment."""
    out = np.full(len(o), np.nan)
    pm = players[players.bp_pid.notna()].drop_duplicates(["gid", "bp_pid"]).set_index(["gid", "bp_pid"]).sc_pid
    al = align.set_index(["gid", "period"])
    for gid, g in o.groupby("gid"):
        if gid not in al.index.get_level_values(0): continue
        ivg = intervals[intervals.gid == gid]
        by = {p: (h.f0.to_numpy(), h.f1.to_numpy()) for p, h in ivg.groupby("sc_pid")}
        for per in (1, 2):
            if (gid, per) not in al.index: continue
            a = al.loc[(gid, per)]
            sel = g[(g.t0 >= 2700) == (per == 2)]
            if not len(sel): continue
            f0 = np.round((sel.t0.to_numpy() - a.bp_p0_ms / 1000 - a.lag_s) * 10 + a.sc_start_frame).astype(int)
            f1 = np.round((sel.t1.to_numpy() - a.bp_p0_ms / 1000 - a.lag_s) * 10 + a.sc_start_frame).astype(int)
            for i, (idx, pid) in enumerate(zip(sel.index, sel.pid.to_numpy())):
                sp = pm.get((gid, float(pid)), pm.get((gid, int(pid)), None))
                if sp is None or sp not in by: out[o.index.get_loc(idx)] = 0.0; continue
                A0, A1 = by[sp]; lo, hi = f0[i], max(f1[i], f0[i])
                cov = np.clip(np.minimum(A1, hi) - np.maximum(A0, lo) + 1, 0, None).sum()
                out[o.index.get_loc(idx)] = cov / (hi - lo + 1)
    return out


def event_f1_vis_sym(o, s, vis, o_vis, min_frac=0.5):
    """F1 on events where on both sides 'the player is on the SC screen' (in-window detection share ≥ min_frac). o_vis = ours_vis_frac(o, ...)."""
    v = s[["gid", "event_id"]].merge(vis, on=["gid", "event_id"], how="left"); sv = v.vis_frac.to_numpy() >= min_frac
    ov = np.asarray(o_vis) >= min_frac
    s_on = s[sv]; o_on = o[ov]
    n = int(o_on.m_sc.isin(set(s_on.index.tolist())).sum())
    return dict(f1=2 * n / max(len(o_on) + len(s_on), 1), prec=n / max(len(o_on), 1), rec=n / max(len(s_on), 1), n_ours=len(o_on), n_sc=len(s_on),
                sc_on_share=float(sv.mean()), ours_on_share=float(ov.mean()))
