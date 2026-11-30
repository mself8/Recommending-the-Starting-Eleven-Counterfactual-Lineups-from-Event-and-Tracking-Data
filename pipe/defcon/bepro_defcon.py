"""Bepro new_raw -> DEFCON input converter (tracking, events, lineups).

The original DEFCON implementation is not part of this release and must be obtained from its authors (this code imports it from defcon_src/ and does not modify it).

Tracking
  - 30 Hz long parquet (coordinates as 1e-4 integers, ball = player_id 0) -> 25 Hz wide table (Kloppy-style column names home_<pid>_x ...).
  - coordinates = normalized coordinates x (105, 68). The actual pitch size is not used (the original code fixes 105x68).
  - Each period is flipped so that the home team always attacks toward +x (based on the goalkeeper's mean x).
  - Players on the pitch = starters + intervals set by substitution (changeIn, changeOut) and sending-off (redCard) events. Coordinates outside the intervals are removed.
    Gaps inside an interval are filled by linear interpolation, and the last value is held to the end of the interval. Frames filled over more than 1 s are flagged as bad.
  - There is no ball height, so it is 0. The ball_z feature is off in training (trained without --ball_z_aware).
Events
  - One record (several event_types) is split into rows in the original order: gaining row (interception etc.) -> releasing row (pass etc.) -> foul row.
  - Receptions (passReceived etc.) are not rows; they give the receive time and the receiver of the pass. Duels, step-ins and failed tackles are not rows.
  - dispossessed = a turnoverLost with no pass, cross, shot, clearance, take-on, bad touch or foul in the same record (same definition as the tensor's dispossessed event row).
  - frame = the 25 Hz frame within ±0.5 s of the event time where the ball is closest to the actor (without crossing the order of the neighbouring rows).
  - xG for the labels = <DATA_ROOT>/xg/shot_xg.parquet (the xG used for the targets, fit season-forward), attached by time.
Output: <out>/{tracking,events,lineup,flags,qa}/<match_id>.*
"""
from __future__ import annotations

import repo_paths as RP
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "defcon_src"))
from datatools import preprocess as proc  # noqa: E402  (original DEFCON implementation, to be obtained from its authors)

RAW = Path(f"{RP.RAW}/new_raw")
XG_PATH = Path(f"{RP.DATA}/xg/shot_xg.parquet")
_XG_MERGED = Path(f"{RP.DATA}/pipe/ingest26/a26_merged/ssac27_xg/shot_xg.parquet")
if _XG_MERGED.exists():   # after the 2026 import: a superset with the same existing rows plus rows for the new matches
    XG_PATH = _XG_MERGED
L, W = 105.0, 68.0
FPS = 25
STEP_MS = 40
LONG_GAP_MS = 1000
SAVE_FROM_SHOT = True   # save frame = first goalkeeper contact after the shot (a fix added after the pilot scoring)

PASS_TYPES = ["pass", "cross", "throw_in", "goalkick", "corner_short", "corner_crossed", "freekick_short", "freekick_crossed"]
SHOT_TYPES = ["shot", "shot_freekick", "shot_penalty"]
SET_PIECE_OOP = ["throw_in", "goalkick", "corner_short", "corner_crossed"]
RECEIVE = {"passReceived", "crossReceived", "ballReceived"}
RELEASE = {"pass", "cross", "shot", "clearance", "takeOn", "mistake"}


# ───────────────────────────── raw data ─────────────────────────────
def match_dir(league: str, season: int, mid: int) -> Path:
    return RAW / league / str(season) / "match" / str(mid)


def load_raw(league: str, season: int, mid: int) -> dict:
    d = match_dir(league, season, mid)
    info = json.load(open(d / "info.json"))["data"][0]
    lu = json.load(open(d / "lineup.json"))["data"][0]
    ev = json.load(open(d / "event_data.json"))["data"]
    trk = pd.read_parquet(d / "tracking.parquet", columns=["period_order", "match_time", "frame_index", "ball_state", "player_id", "x", "y"])
    trk = trk[trk.period_order.isin([0, 1])]
    return dict(info=info, lineup=lu, events=ev, tracking=trk, league=league, season=season, match_id=mid)


# ───────────────────────────── lineup and on-pitch intervals ─────────────────────────────
def player_table(raw: dict) -> pd.DataFrame:
    lu = raw["lineup"]
    home = int(lu["home_team_id"])
    rows = []
    for p in lu["lineup"]:
        pid = int(p["player_id"])
        side = "home" if int(p["team_id"]) == home else "away"
        rows.append(dict(player_id=pid, team_id=int(p["team_id"]), side=side, object_id=f"{side}_{pid}",
                         position=p.get("position_name"), is_gk=p.get("position_name") == "GK",
                         starter=bool(p.get("is_starting")), shirt=p.get("shirt_number"),
                         name=p.get("player_full_name"), team_name=p.get("team_full_name"),
                         playing_ms=p.get("playing_time") or 0))
    return pd.DataFrame(rows)


def onpitch_intervals(raw: dict, players: pd.DataFrame, pbounds: dict) -> dict:
    """Per player, the on-pitch intervals per period [(po, a_ms, b_ms)], from substitution and sending-off events."""
    ch = []
    for e in raw["events"]:
        if e.get("player_id") is None or e["period_order"] not in (0, 1):
            continue
        for x in e["events"]:
            if x["event_type"] in ("changeIn", "changeOut", "redCard"):
                ch.append((int(e["player_id"]), x["event_type"], int(e["period_order"]), int(e["event_time"])))
    ch.sort(key=lambda z: (z[2], z[3], 0 if z[1] != "changeIn" else 1))
    out = {}
    for _, r in players.iterrows():
        pid = r.player_id
        cur = (0, pbounds[0][0]) if r.starter else None
        segs = []
        for (p_, typ, po, t) in [c for c in ch if c[0] == pid]:
            if typ == "changeIn" and cur is None:
                cur = (po, t)
            elif typ in ("changeOut", "redCard") and cur is not None:
                segs.append((cur, (po, t)))
                cur = None
        if cur is not None:
            segs.append((cur, (1, pbounds[1][1])))
        iv = []
        for (po0, t0), (po1, t1) in segs:
            for po in (0, 1):
                if po < po0 or po > po1:
                    continue
                a = t0 if po == po0 else pbounds[po][0]
                b = t1 if po == po1 else pbounds[po][1]
                a, b = max(a, pbounds[po][0]), min(b, pbounds[po][1])
                if b > a:
                    iv.append((po, a, b))
        out[pid] = iv
    return out


# ───────────────────────────── tracking ─────────────────────────────
def build_tracking(raw: dict, players: pd.DataFrame):
    """25 Hz wide table (the stage before preprocess of the original code), frame flags, period info."""
    t = raw["tracking"]
    pbounds, frames = {}, {}
    for po in (0, 1):
        g = t[t.period_order == po]
        fr = g[["frame_index", "match_time", "ball_state"]].drop_duplicates("frame_index").sort_values("frame_index")
        pbounds[po] = (int(fr.match_time.iloc[0]), int(fr.match_time.iloc[-1]))
        frames[po] = fr
    iv = onpitch_intervals(raw, players, pbounds)
    meta = players.set_index("player_id")
    tab, flags, pinfo = [], [], {}
    frame_offset = 0
    for po in (0, 1):
        g = t[t.period_order == po]
        fr = frames[po]
        FI = fr.frame_index.to_numpy()
        T = fr.match_time.to_numpy().astype(np.int64)
        assert np.all(np.diff(T) >= 0), "match_time 이 frame_index 순서와 어긋남"
        t0, t1 = pbounds[po]
        grid = np.arange(t0, t1 + 1, STEP_MS, dtype=np.int64)
        G = len(grid)
        row = np.searchsorted(FI, g.frame_index.to_numpy())
        tt = T[row]
        pid = g.player_id.to_numpy()
        xx = g.x.to_numpy().astype(np.float64) / 1e4 * L
        yy = g.y.to_numpy().astype(np.float64) / 1e4 * W
        order = np.lexsort((tt, pid))
        pid, tt, xx, yy = pid[order], tt[order], xx[order], yy[order]
        starts = np.flatnonzero(np.r_[True, pid[1:] != pid[:-1]])
        ends = np.r_[starts[1:], len(pid)]
        pos, bad_long, missing = {}, np.zeros(G, bool), np.zeros(G, bool)
        ball = None
        for s, e in zip(starts, ends):
            p = int(pid[s])
            ts, xs, ys = tt[s:e], xx[s:e], yy[s:e]
            if p == 0:
                ball = (ts, xs, ys)
                continue
            if p not in meta.index:
                continue
            segs = [(a, b) for (q, a, b) in iv.get(p, []) if q == po]
            if not segs:
                continue
            inside = np.zeros(G, bool)
            for a, b in segs:
                inside |= (grid >= a) & (grid <= b)
            ok = np.zeros(len(ts), bool)
            for a, b in segs:
                ok |= (ts >= a - 2000) & (ts <= b + 2000)
            if ok.sum() < 2:
                continue
            ts_, xs_, ys_ = ts[ok], xs[ok], ys[ok]
            X = np.full(G, np.nan)
            Y = np.full(G, np.nan)
            X[inside] = np.interp(grid[inside], ts_, xs_)
            Y[inside] = np.interp(grid[inside], ts_, ys_)
            k = np.clip(np.searchsorted(ts_, grid[inside]), 1, len(ts_) - 1)
            gap = np.minimum(np.abs(grid[inside] - ts_[k - 1]), np.abs(ts_[k] - grid[inside]))
            lg = np.zeros(G, bool)
            lg[np.flatnonzero(inside)[gap > LONG_GAP_MS]] = True
            bad_long |= lg
            pos[p] = (X, Y, inside)
        # players with an on-pitch interval but no coordinates at all in that period
        for p, ivs in iv.items():
            for (q, a, b) in ivs:
                if q == po and p not in pos:
                    missing |= (grid >= a) & (grid <= b)
        # ball
        bts, bxs, bys = ball
        BX = np.interp(grid, bts, bxs)
        BY = np.interp(grid, bts, bys)
        k = np.clip(np.searchsorted(bts, grid), 1, len(bts) - 1)
        bgap = np.minimum(np.abs(grid - bts[k - 1]), np.abs(bts[k] - grid))
        # ball state: nearest 30 Hz frame
        k = np.clip(np.searchsorted(T, grid), 1, len(T) - 1)
        near = np.where(np.abs(T[k - 1] - grid) <= np.abs(T[k] - grid), k - 1, k)
        bs = fr.ball_state.astype(object).to_numpy()[near]
        alive = np.isin(bs, ["home", "away", "neutral"])
        owner = pd.Series(np.where(np.isin(bs, ["home", "away"]), bs, None)).ffill().bfill().fillna("home").to_numpy()
        # direction: flip this period if the home goalkeeper's mean x is on the right
        hk = [p for p in pos if meta.at[p, "side"] == "home" and meta.at[p, "is_gk"]]
        if hk:
            hx = np.nanmean(pos[hk[0]][0])
            flip = hx > L / 2
        else:
            hm = np.nanmean([np.nanmean(pos[p][0]) for p in pos if meta.at[p, "side"] == "home"])
            am = np.nanmean([np.nanmean(pos[p][0]) for p in pos if meta.at[p, "side"] == "away"])
            flip = hm > am
        cols = {}
        for p, (X, Y, _) in pos.items():
            o = meta.at[p, "object_id"]
            cols[f"{o}_x"] = (L - X) if flip else X
            cols[f"{o}_y"] = (W - Y) if flip else Y
        df = pd.DataFrame(cols)
        df.insert(0, "period_id", po + 1)
        df.insert(1, "timestamp", np.round((grid - t0) / 1000.0, 2))
        df.insert(2, "ball_state", np.where(alive, "alive", "dead"))
        df.insert(3, "ball_owning_home_away", owner)
        df["ball_x"] = (L - BX) if flip else BX
        df["ball_y"] = (W - BY) if flip else BY
        df["ball_z"] = 0.0
        tab.append(df)
        flags.append(pd.DataFrame(dict(period_id=po + 1, match_ms=grid, bad_long=bad_long, missing=missing,
                                       ball_gap_ms=bgap, alive=alive)))
        pinfo[po] = dict(t0=t0, t1=t1, n=G, offset=frame_offset, flip=bool(flip),
                         raw_hz=round(len(T) / max((t1 - t0) / 1000, 1), 1), objs_per_frame=round(len(g) / max(len(T), 1), 1))
        frame_offset += int(np.round((grid[-1] - t0) / STEP_MS)) + 1
    wide = pd.concat(tab, ignore_index=True)
    # column order: state columns -> player columns (x, y) -> ball
    state = ["period_id", "timestamp", "ball_state", "ball_owning_home_away"]
    pc = sorted([c for c in wide.columns if c.endswith("_x") and c.startswith(("home_", "away_"))])
    order = state + [c for p in pc for c in (p, p[:-2] + "_y")] + ["ball_x", "ball_y", "ball_z"]
    wide = wide[order]
    flags = pd.concat(flags, ignore_index=True)
    return wide, flags, pinfo, iv


def finalize_tracking(wide: pd.DataFrame) -> pd.DataFrame:
    """preprocess of the original code: frame and episode numbers, velocity and acceleration."""
    trk = proc.label_frames_and_episodes(wide, fps=FPS)
    trk = proc.calc_physical_features(trk, fps=FPS)
    return trk


# ───────────────────────────── events ─────────────────────────────
def _props(e):
    return {x["event_type"]: (x.get("property") or {}) for x in e["events"]}


def split_record(e: dict, is_gk: bool):
    """One record -> [(spadl_type, success, dict of further fields)] in the original order, reception flag, offside flag."""
    P = _props(e)
    kinds = set(P)
    rows = []
    # 1) gaining row (at most one)
    gain = None
    if "defensiveLineSupport" in kinds and is_gk:
        gain = ("keeper_sweeper", True)
    elif "aerialClearance" in kinds and P["aerialClearance"].get("outcome", "success") == "success":
        gain = ("keeper_punch", True) if "clearance" in kinds else ("keeper_claim", True)
    elif "save" in kinds:
        gain = ("keeper_save", True)
    elif "block" in kinds:
        gain = ("shot_block", True) if P["block"].get("type") == "blockShot" else ("interception", True)
    elif "interception" in kinds:
        gain = ("interception", True)
    elif "tackle" in kinds and P["tackle"].get("outcome") == "success":
        gain = ("tackle", True)
    elif "tackle" in kinds and P["tackle"].get("outcome") == "cutoff":
        gain = ("interception", True)
    elif "recovery" in kinds:
        gain = ("ball_recovery", True)
    if gain:
        rows.append((gain[0], gain[1], {}))
    # 2) releasing rows
    sp = P.get("setPiece", {}).get("type")
    if "takeOn" in kinds:
        o = P["takeOn"].get("outcome")
        rows.append(("take_on", o != "fail", {}))
    if "pass" in kinds or "cross" in kinds:
        isc = "cross" in kinds
        p = P["cross"] if isc else P["pass"]
        if sp == "throwIn":
            t = "throw_in"
        elif sp == "goalKick":
            t = "goalkick"
        elif sp == "cornerKick":
            t = "corner_crossed" if isc else "corner_short"
        elif sp in ("freeKick", "penaltyKick"):
            t = "freekick_crossed" if isc else "freekick_short"
        else:
            t = "cross" if isc else "pass"
        rows.append((t, p.get("outcome") == "success", {"to_player_id": e.get("to_player_id")}))
    if "shot" in kinds:
        t = "shot_penalty" if sp == "penaltyKick" else ("shot_freekick" if sp == "freeKick" else "shot")
        o = P["shot"].get("outcome")
        rows.append((t, o == "goal", {"shot_outcome": o, "header": P["shot"].get("body_part") == "header"}))
    if "clearance" in kinds and not (gain and gain[0] == "keeper_punch"):
        rows.append(("clearance", True, {}))
    if "mistake" in kinds and not (kinds & {"pass", "cross", "shot", "clearance"}):
        rows.append(("bad_touch", False, {}))
    if "ownGoal" in kinds:
        rows.append(("bad_touch", False, {"own_goal": True}))
    fouls = P.get("foul", {}).get("type") if "foul" in kinds else None
    if "turnoverLost" in kinds and not (kinds & (RELEASE | {"foul", "ownGoal"})):
        rows.append(("dispossessed", False, {}))
    # 3) foul row
    if fouls in ("foul", "handballFoul", "throwInFoul"):
        rows.append(("foul", False, {}))
    elif fouls == "foulWon":
        rows.append(("foul", True, {}))
    return rows, bool(kinds & RECEIVE), "offside" in kinds


def build_events(raw: dict, players: pd.DataFrame, wide: pd.DataFrame, pinfo: dict):
    meta = players.set_index("player_id")
    objs = set(c[:-2] for c in wide.columns if c.endswith("_x") and c.startswith(("home_", "away_")))
    recs, markers, offs, dropped = [], [], [], {}
    for i, e in enumerate(raw["events"]):
        po = e["period_order"]
        if po not in (0, 1) or e.get("player_id") is None:
            continue
        pid = int(e["player_id"])
        if pid not in meta.index:
            dropped["not_in_lineup"] = dropped.get("not_in_lineup", 0) + 1
            continue
        obj = meta.at[pid, "object_id"]
        rows, has_recv, is_off = split_record(e, bool(meta.at[pid, "is_gk"]))
        t = int(e["event_time"])
        if has_recv and obj in objs:
            markers.append((po, t, obj, i))
        if is_off:
            offs.append((po, t, obj))
        if not rows:
            continue
        if obj not in objs:
            dropped["no_tracking"] = dropped.get("no_tracking", 0) + len(rows)
            continue
        rank = 0 if any(r[0] in ("take_on", "dispossessed", "bad_touch", "clearance") or r[0] in PASS_TYPES or r[0] in SHOT_TYPES for r in rows) else 1
        for j, (typ, succ, ex) in enumerate(rows):
            recs.append(dict(period_id=po + 1, time_ms=t, rec=i, sub=j, rank=rank, player_id=pid, object_id=obj,
                             spadl_type=typ, success=bool(succ), offside=False,
                             to_player_id=ex.get("to_player_id"), shot_outcome=ex.get("shot_outcome"),
                             header=bool(ex.get("header", False)), own_goal=bool(ex.get("own_goal", False)),
                             raw_x=e.get("x"), raw_y=e.get("y")))
    n0 = len(recs)
    recs = [r for r in recs if pinfo[r['period_id'] - 1]['t0'] - 500 <= r['time_ms'] <= pinfo[r['period_id'] - 1]['t1'] + 500]
    if len(recs) < n0:
        dropped['outside_tracking'] = n0 - len(recs)
    ev = pd.DataFrame(recs).sort_values(["period_id", "time_ms", "rank", "rec", "sub"], kind="mergesort").reset_index(drop=True)
    return ev, markers, offs, dropped


def _frame_of(pinfo, po, ms):
    p = pinfo[po]
    k = int(np.clip(np.round((ms - p["t0"]) / STEP_MS), 0, p["n"] - 1))
    return p["offset"] + k


def link_events(ev: pd.DataFrame, markers, offs, trk: pd.DataFrame, pinfo: dict, flags: pd.DataFrame):
    """Frame alignment, receiver and receive frame, next action, offside."""
    ev = ev.copy()
    n = len(ev)
    side = ev.object_id.str[:4].to_numpy()
    bx, by = trk["ball_x"].to_numpy(), trk["ball_y"].to_numpy()
    fid = trk.index.to_numpy()
    assert np.all(fid == np.arange(len(fid))), "frame_id 가 0..N-1 이 아님"
    alive = (trk["ball_state"] == "alive").to_numpy()

    def pos(obj, f):
        return trk.at[f, f"{obj}_x"], trk.at[f, f"{obj}_y"]

    def align(obj, po, ms, lo_f, hi_f):
        """The frame in (ms ±0.5 s) ∩ [lo_f, hi_f] with the smallest ball–player distance."""
        c0 = max(_frame_of(pinfo, po, ms - 500), lo_f)
        c1 = min(_frame_of(pinfo, po, ms + 500), hi_f)
        fc = _frame_of(pinfo, po, ms)
        if c1 < c0 or f"{obj}_x" not in trk.columns:
            return int(np.clip(fc, lo_f, max(lo_f, hi_f))), np.nan
        fr = np.arange(c0, c1 + 1)
        px = trk[f"{obj}_x"].to_numpy()[fr]
        py = trk[f"{obj}_y"].to_numpy()[fr]
        d = np.hypot(px - bx[fr], py - by[fr])
        if np.all(np.isnan(d)):
            return int(np.clip(fc, c0, c1)), np.nan
        k = int(np.nanargmin(d + 1e-3 * np.abs(fr - fc)))
        return int(fr[k]), float(d[k])

    def align_first_touch(obj, po, f_lo, ms_hi, hi_f):
        c1 = min(_frame_of(pinfo, po, ms_hi), max(hi_f, f_lo))
        if f"{obj}_x" not in trk.columns or c1 < f_lo:
            return int(f_lo), np.nan
        fr = np.arange(f_lo, c1 + 1)
        d = np.hypot(trk[f"{obj}_x"].to_numpy()[fr] - bx[fr], trk[f"{obj}_y"].to_numpy()[fr] - by[fr])
        near = np.flatnonzero(d < 2.0)
        k = int(near[0]) if len(near) else int(np.nanargmin(d))
        return int(fr[k]), float(d[k])

    # 1) row frames: aligned while keeping the time order
    frame, dist = np.zeros(n, int), np.full(n, np.nan)
    prev_f, prev_key = -1, None
    for i in range(n):
        po = ev.at[i, "period_id"] - 1
        key = (ev.at[i, "rec"])
        if key == prev_key:  # the next row of the same record gets the same frame
            frame[i], dist[i] = frame[i - 1], dist[i - 1]
            continue
        lo = prev_f if (i > 0 and ev.at[i - 1, "period_id"] == ev.at[i, "period_id"]) else pinfo[po]["offset"]
        nxt_ms = ev.at[i + 1, "time_ms"] if (i + 1 < n and ev.at[i + 1, "period_id"] == ev.at[i, "period_id"]) else ev.at[i, "time_ms"] + 500
        hi = _frame_of(pinfo, po, max(nxt_ms, ev.at[i, "time_ms"]))
        if (ev.at[i, "spadl_type"] == "keeper_save" and i > 0 and ev.at[i - 1, "spadl_type"] in SHOT_TYPES
                and ev.at[i - 1, "period_id"] == ev.at[i, "period_id"] and SAVE_FROM_SHOT):
            # save: the Bepro save time is often later than the actual stop (e.g. the moment of catching after a parry).
            # Take the first frame, from the frame after the shot up to save time + 0.5 s, in which the ball is within 2 m of the goalkeeper (else the closest frame).
            frame[i], dist[i] = align_first_touch(ev.at[i, "object_id"], po, int(frame[i - 1]) + 1, ev.at[i, "time_ms"] + 500, hi)
        else:
            frame[i], dist[i] = align(ev.at[i, "object_id"], po, ev.at[i, "time_ms"], lo, hi)
        prev_f, prev_key = frame[i], key
    ev["frame_id"] = frame
    ev["align_dist"] = dist

    # 2) next action
    same_next = ev.period_id.shift(-1) == ev.period_id
    ev["next_player_id"] = ev.object_id.shift(-1).where(same_next)
    ev["next_type"] = ev.spadl_type.shift(-1).where(same_next)

    # 3) offside: the previous pass of the same team (marker time −5 s to +0.5 s)
    for (po, t, obj) in offs:
        m = (ev.period_id == po + 1) & ev.spadl_type.isin(PASS_TYPES) & (ev.object_id.str[:4] == obj[:4]) & \
            (ev.time_ms >= t - 5000) & (ev.time_ms <= t + 500)
        if m.any():
            j = ev.index[m][-1]
            ev.at[j, "offside"] = True
            ev.at[j, "success"] = False
            ev.at[j, "offside_ms"] = t

    # 4) receiver and receive frame (pass types, shots)
    mk = pd.DataFrame(markers, columns=["po", "t", "obj", "rec"]).sort_values(["po", "t"], kind="mergesort")
    ev["receiver_id"] = None
    ev["receive_frame_id"] = np.nan
    ev["receive_src"] = None
    dead_after = {}

    bgap = flags["ball_gap_ms"].to_numpy()

    def out_frame(f, hi):
        """The moment the ball went out. Bepro marks ballout from the time of the last touch and gives ball coordinates for about 1.1 s more.
        (1) first frame where the real ball coordinates cross the line, (2) else the last frame of the first run of real ball coordinates after the action, (3) else 1 s later. Never beyond hi."""
        lim = min(hi, f + 5 * FPS)
        if lim <= f:
            return int(f)
        idx = np.arange(f + 1, lim + 1)
        real = bgap[idx] <= STEP_MS
        outb = (bx[idx] < -0.3) | (bx[idx] > L + 0.3) | (by[idx] < -0.3) | (by[idx] > W + 0.3)
        cross = idx[real & outb]
        if len(cross):
            return int(cross[0])
        r = idx[real]
        if len(r):
            br = np.flatnonzero(np.diff(r) > 3)
            return int(r[br[0]] if len(br) else r[-1])
        return int(min(f + FPS, hi))

    for i in range(n):
        typ = ev.at[i, "spadl_type"]
        if typ not in PASS_TYPES and typ not in SHOT_TYPES:
            continue
        po = ev.at[i, "period_id"] - 1
        f = int(ev.at[i, "frame_id"])
        has_next = i + 1 < n and ev.at[i + 1, "period_id"] == ev.at[i, "period_id"]
        nf = int(ev.at[i + 1, "frame_id"]) if has_next else min(f + 10 * FPS, pinfo[po]["offset"] + pinfo[po]["n"] - 1)
        nobj = ev.at[i + 1, "object_id"] if has_next else None
        ntyp = ev.at[i + 1, "spadl_type"] if has_next else None
        me = ev.at[i, "object_id"]
        if typ in SHOT_TYPES:
            if ev.at[i, "success"] or ntyp in SET_PIECE_OOP or not has_next:
                ev.at[i, "receive_frame_id"] = out_frame(f, nf)
                ev.at[i, "receive_src"] = "dead"
            else:
                ev.at[i, "receive_frame_id"] = nf
                ev.at[i, "receive_src"] = "next"
            continue
        if not has_next:
            continue
        if ev.at[i, "offside"]:
            rf, _ = align(nobj, po, int(ev.at[i, "offside_ms"]), f, nf) if nobj else (nf, np.nan)
            ev.at[i, "receiver_id"], ev.at[i, "receive_frame_id"], ev.at[i, "receive_src"] = nobj, rf, "offside"
            continue
        if ev.at[i, "success"]:
            t = ev.at[i, "time_ms"]
            cand = mk[(mk.po == po) & (mk.t > t) & (mk.t <= t + 15000) & (mk.obj.str[:4] == me[:4]) & (mk.obj != me)]
            cand = cand[cand.t <= ev.at[i + 1, "time_ms"] + 500]
            to = ev.at[i, "to_player_id"]
            if len(cand):
                pick = cand[cand.obj == f"{me[:4]}_{int(to)}"] if to is not None and not pd.isna(to) else cand.iloc[:0]
                r = (pick if len(pick) else cand).iloc[0]
                rf, _ = align(r.obj, po, int(r.t), f, nf)
                ev.at[i, "receiver_id"], ev.at[i, "receive_frame_id"], ev.at[i, "receive_src"] = r.obj, rf, "marker"
            else:
                ev.at[i, "receiver_id"], ev.at[i, "receive_frame_id"], ev.at[i, "receive_src"] = nobj, nf, "next"
            continue
        # failed pass
        if ntyp in SET_PIECE_OOP:
            ev.at[i, "receiver_id"], ev.at[i, "receive_frame_id"], ev.at[i, "receive_src"] = "out", out_frame(f, nf), "out"
        else:
            ev.at[i, "receiver_id"], ev.at[i, "receive_frame_id"], ev.at[i, "receive_src"] = nobj, nf, "next"
    return ev


def attach_xg(ev: pd.DataFrame, raw: dict, players: pd.DataFrame) -> pd.DataFrame:
    """Attach the xG used for the targets (fit season-forward), matched by match, period, team and time (±3 s)."""
    ev = ev.copy()
    ev["expected_goal"] = np.nan
    ev["xg_src"] = None
    xg = pd.read_parquet(XG_PATH)
    xg = xg[xg.game_id == raw["match_id"]]
    team = players.set_index("object_id").team_id
    used = set()
    for i in ev.index[ev.spadl_type.isin(SHOT_TYPES)]:
        m = xg[(xg.period_id == ev.at[i, "period_id"]) & (xg.team_id == team[ev.at[i, "object_id"]])]
        if len(m):
            dt = (m.minute * 60000 - ev.at[i, "time_ms"]).abs()
            k = dt.idxmin()
            if dt[k] <= 3000 and k not in used:
                ev.at[i, "expected_goal"] = float(m.at[k, "xg"])
                ev.at[i, "xg_src"] = "ssac_xg"
                used.add(k)
    return ev


def lineup_table(raw: dict, players: pd.DataFrame, iv: dict) -> pd.DataFrame:
    info = raw["info"]
    lu = players.copy()
    lu["stats_perform_match_id"] = str(raw["match_id"])
    lu["game_date"] = pd.Timestamp(info["match_start_time"][:19])  # local time (KST) as is
    lu["contestant_name"] = lu.team_name
    lu["shirt_number"] = pd.to_numeric(lu.shirt, errors="coerce").fillna(0).astype(int)
    lu["match_name"] = lu.name
    lu["formation"] = None
    lu["advanced_position"] = np.where(lu.is_gk, "goal_keeper", lu.position.fillna("unknown").str.lower())
    lu["mins_played"] = lu.playing_ms.astype(float) / 60000
    lu["start_time"] = [min([a for (_, a, _) in iv.get(p, [])], default=np.nan) for p in lu.player_id]
    lu["end_time"] = [max([b for (_, _, b) in iv.get(p, [])], default=np.nan) for p in lu.player_id]
    lu["player_id"] = lu.player_id.astype(int)
    return lu


def add_start_xyz(ev: pd.DataFrame, trk: pd.DataFrame) -> pd.DataFrame:
    """Same method as the original code (actor position at the action frame). start_z is 2.0 only for headed shots (for the header variable of the UxG model)."""
    ev = ev.copy()
    ev["start_x"] = [trk.at[f, f"{o}_x"] for f, o in zip(ev.frame_id, ev.object_id)]
    ev["start_y"] = [trk.at[f, f"{o}_y"] for f, o in zip(ev.frame_id, ev.object_id)]
    ev["start_z"] = np.where(ev.header, 2.0, 0.0)
    return ev


def convert_mem(league: str, season: int, mid: int):
    """In-memory conversion. The tracking (about 170 MB per match) is not written to file."""
    raw = load_raw(league, season, mid)
    players = player_table(raw)
    wide, flags, pinfo, iv = build_tracking(raw, players)
    trk = finalize_tracking(wide)
    flags.index = trk.index
    ev, markers, offs, dropped = build_events(raw, players, trk, pinfo)
    ev = link_events(ev, markers, offs, trk, pinfo, flags)
    ev = attach_xg(ev, raw, players)
    ev = add_start_xyz(ev, trk)
    ev, n_san = sanitize_actions(ev, trk)
    dropped["actor_or_receiver_absent"] = n_san
    lu = lineup_table(raw, players, iv)
    qa = qa_summary(ev, flags, pinfo, dropped, league, season, mid)
    return ev, trk, lu, flags, qa, pinfo


def sanitize_actions(ev: pd.DataFrame, trk: pd.DataFrame):
    """Keeps the original code from stopping: if the actor of an action (pass types, shots, take-ons, dispossessed) has no tracking coordinates at its frame, frame_id is cleared.
    If the receiver of a pass (when it is a player) has no coordinates at the action frame or at the receive frame, receive_frame_id is cleared. The original code then skips these actions.
    (Added because 3 matches of the 2024 features stopped in label_intended_receivers and construct_labels of the original code.)"""
    ev = ev.copy()
    cols = set(trk.columns)
    n = 0

    def present(obj, f):
        if not isinstance(obj, str) or f"{obj}_x" not in cols or pd.isna(f):
            return False
        return not np.isnan(trk.at[int(f), f"{obj}_x"])

    act = ev.spadl_type.isin(PASS_TYPES + SHOT_TYPES + ["take_on", "dispossessed"])
    ev["frame_id"] = ev["frame_id"].astype(float)
    for i in ev.index[act]:
        if not present(ev.at[i, "object_id"], ev.at[i, "frame_id"]):
            ev.at[i, "frame_id"] = np.nan
            n += 1
            continue
        if ev.at[i, "spadl_type"] in SHOT_TYPES:
            # the original construct_labels looks up the player after the shot (blocker, goalkeeper, ...) in the player list of the shot frame (no exception handling)
            nx = ev.at[i, "next_player_id"]
            if isinstance(nx, str) and nx.startswith(("home_", "away_")) and not present(nx, ev.at[i, "frame_id"]):
                ev.at[i, "frame_id"] = np.nan
                n += 1
            continue
        if ev.at[i, "spadl_type"] in PASS_TYPES:
            r = ev.at[i, "receiver_id"]
            if isinstance(r, str) and r.startswith(("home_", "away_")) and not (present(r, ev.at[i, "frame_id"]) and present(r, ev.at[i, "receive_frame_id"])):
                ev.at[i, "receive_frame_id"] = np.nan
                ev.at[i, "receiver_id"] = None      # so that the original code also skips it in the shot-augmented samples
                n += 1
    return ev, n


def convert(league: str, season: int, mid: int, out: Path, verbose=True, save_tracking=False) -> dict:
    ev, trk, lu, flags, qa, pinfo = convert_mem(league, season, mid)
    for sub in ("events", "lineup", "flags", "qa"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    if save_tracking:
        (out / "tracking").mkdir(parents=True, exist_ok=True)
        trk.to_parquet(out / "tracking" / f"{mid}.parquet")
    ev.to_parquet(out / "events" / f"{mid}.parquet")
    lu.to_parquet(out / "lineup" / f"{mid}.parquet")
    flags.to_parquet(out / "flags" / f"{mid}.parquet")
    json.dump(dict(qa, pinfo={str(k): v for k, v in pinfo.items()}), open(out / "qa" / f"{mid}.json", "w"),
              ensure_ascii=False, indent=1, default=float)
    if verbose:
        print(json.dumps(qa, ensure_ascii=False, default=float)[:2000])
    return qa


def qa_summary(ev, flags, pinfo, dropped, league, season, mid) -> dict:
    p = ev[ev.spadl_type.isin(PASS_TYPES)]
    sh = ev[ev.spadl_type.isin(SHOT_TYPES)]
    al = ev.dropna(subset=["align_dist"])
    fr_bad = flags.bad_long | flags.missing
    return dict(
        league=league, season=season, match_id=mid, n_rows=len(ev),
        types=ev.spadl_type.value_counts().to_dict(),
        flip=[pinfo[0]["flip"], pinfo[1]["flip"]],
        raw_hz=[pinfo[0]["raw_hz"], pinfo[1]["raw_hz"]], objs_per_frame=[pinfo[0]["objs_per_frame"], pinfo[1]["objs_per_frame"]],
        align_dist_median=float(al.align_dist.median()), align_dist_gt3=float((al.align_dist > 3).mean()),
        pass_recv_src=p.receive_src.value_counts(dropna=False).to_dict(),
        pass_recv_eq_next=float((p.receiver_id == p.next_player_id).mean()),
        pass_kept_rule=float(((p.receiver_id == p.next_player_id) | (p.receiver_id == "out") | p.next_type.isin(["foul", "freekick_short"])).mean()),
        offside=int(ev.offside.sum()), shots=len(sh), shots_xg_matched=int(sh.expected_goal.notna().sum()),
        frames_bad_share=float(fr_bad.mean()), frames_bad_alive_share=float((fr_bad & flags.alive).mean()),
        dropped=dropped,
    )


def match_list(season: int):
    out = []
    for lg in ("K-LEAGUE1", "K-LEAGUE2"):
        for m in sorted(os.listdir(RAW / lg / str(season) / "match")):
            out.append((lg, int(m)))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--league", required=True)
    ap.add_argument("--season", type=int, required=True)
    ap.add_argument("--match", type=int, required=True)
    ap.add_argument("--out", default=f"{RP.DATA}/pipe/defcon/conv")
    a = ap.parse_args()
    convert(a.league, a.season, a.match, Path(a.out))
