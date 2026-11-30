"""[v5 copy] Same as load.py, but adds two pass-geometry keys (pass_dy, pass_end_ax) to PP (other keys and the PP list are unchanged).

One Bepro match -> 10 Hz arrays + player possessions (PP) and passes based on raw events.

Coordinates: m, pitch origin (corner) as is (POS). Attacking-direction coordinates AX/AY = flipped so that each player's team attacks toward +x.
Speed: 0.3 s (3-frame) centered moving average as in trk_rel -> difference (0 at period boundaries and gaps over 0.2 s).
Time: tm = match_time / 1000 (s). Second-half match_time starts at 2,700,000 ms, so it increases monotonically over the match.
Phase: pair from phase_rules.frames (0 excluded, 1 transition, 2 build-up, 3 finishing, 4 progression) + structural code struct (2, 3, 4) without the transition rule.

PP (counterpart of SkillCorner player_possession)
    Order the 'ball-holding' events of the raw event_data.json (TOUCH below) by time and merge consecutive touches of the same player into one PP.
    Start = time of the first touch (for a receive event, that is the first touch). End = time of the last touch. If the last touch is a receive or a regain (no release),
    extend to the last frame with the ball within CARRY_R before the next touch by another player. Cut at ball-out (ballout) frames.
    PPs that start from a set piece get setpiece=True (SC does not create PO or OBR during set pieces).
Pass target (targeted): to_player_id of pass/cross. For a failed pass without a target, the teammate nearest to the pass end point (to_x,to_y) (within 8 m).
"""
from __future__ import annotations
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "..", "..")))
import trk_paths as MP  # noqa: E402
import json, os, sys
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); import phase_rules as pr

RECV = {"passReceived", "ballReceived", "crossReceived", "recovery", "interception", "turnoverWon", "stepIn"}
RELEASE = {"pass", "cross", "shot", "clearance", "aerialClearance", "takeOn", "setPiece", "turnoverLost"}
TOUCH = RECV | RELEASE
CARRY_R = 2.0
XT = np.load((MP.OUT_EVENT + "/xt_grid_12x8.npy")).reshape(-1)   # [x(12)·8 + y]


def xt_at(ax, ay, L, W):
    i = np.clip((np.asarray(ax) / L * 12).astype(int), 0, 11); j = np.clip((np.asarray(ay) / W * 8).astype(int), 0, 7); return XT[i * 8 + j]


def load(lg, season, gid):
    fr, m, P, sign = pr.frames(lg, season, gid, players=True)
    L, W = m["L"], m["W"]
    d = pr.RAW / lg / str(season) / "match" / str(gid)
    lu = json.load(open(d / "lineup.json"))["data"][0]
    shirt = {int(p["player_id"]): int(p["shirt_number"]) for p in lu["lineup"] if str(p.get("shirt_number") or "").isdigit()}
    posn = {int(p["player_id"]): p.get("position_name") for p in lu["lineup"]}
    F = len(fr); fkey = pd.Series(np.arange(F), index=pd.MultiIndex.from_arrays([fr.period_order, fr.frame_index]))
    pl = np.sort(P.player_id.unique()); pidx = {int(p): i for i, p in enumerate(pl)}; NPL = len(pl)
    f_ = fkey.reindex(pd.MultiIndex.from_arrays([P.period_order, P.frame_index])).to_numpy()
    ok = ~np.isnan(f_); fi = f_[ok].astype(int); ki = P.player_id.map(pidx).to_numpy()[ok]
    POS = np.full((F, NPL, 2), np.nan, np.float32); POS[fi, ki, 0] = P.x.to_numpy()[ok] * L; POS[fi, ki, 1] = P.y.to_numpy()[ok] * W
    tg = P.drop_duplicates("player_id").set_index("player_id")
    team = np.zeros(NPL, np.int64); gk = np.zeros(NPL, bool)
    team[[pidx[int(p)] for p in tg.index]] = tg.team.to_numpy(); gk[[pidx[int(p)] for p in tg.index]] = tg.gk.to_numpy()
    per = fr.period_order.to_numpy(); tm = fr.match_time.to_numpy().astype(np.float64) / 1000
    VEL = np.zeros_like(POS)
    for po in np.unique(per):
        s = np.flatnonzero(per == po); X = POS[s]
        sm = X.copy(); sm[1:-1] = (X[:-2] + X[1:-1] + X[2:]) / 3
        dt = np.diff(tm[s]); v = np.diff(sm, axis=0) / np.where((dt > 0) & (dt < 0.2), dt, np.nan)[:, None, None]
        VEL[s[1:]] = np.nan_to_num(v, nan=0.0)
    VEL[np.isnan(POS)] = 0
    sgn = np.zeros((F, NPL), np.int8)
    for (po, t_), sv in sign.items(): sgn[np.ix_(per == po, team == t_)] = sv
    AX = np.where(sgn > 0, POS[..., 0], L - POS[..., 0]); AY = np.where(sgn > 0, POS[..., 1], W - POS[..., 1])
    BX = fr.bx.to_numpy() * L; BY = fr.by.to_numpy() * W
    pres = ~np.isnan(POS[..., 0])
    # structural code (without the transition rule)
    known = (fr.poss > 0) & fr.bx.notna() & (fr.sgn != 0)
    bu = (fr.bax < pr.OWN_THIRD) & (fr.n_high.fillna(0) >= pr.HIGH_N); fin = (fr.bax >= pr.OPP_HALF) & (fr.back3 < pr.LOW_LINE)
    struct = np.select([~known, bu, fin], [0, 2, 3], default=4).astype(np.int8)
    G = dict(gid=gid, lg=lg, season=season, L=L, W=W, m=m, fr=fr, F=F, per=per, tm=tm, POS=POS, VEL=VEL, AX=AX, AY=AY, BX=BX, BY=BY,
             pres=pres, team=team, gk=gk, pl=pl, pidx=pidx, shirt=shirt, posn=posn, sgn=sgn, sign=sign,
             poss=fr.poss.to_numpy(), pair=fr.pair.to_numpy().astype(np.int8), struct=struct,
             back3=fr.back3.to_numpy(), n_high=fr.n_high.fillna(0).to_numpy(),
             bs=fr.ball_state.astype(str).to_numpy(), last_to=fr.last_to.to_numpy() / 1000)
    G["events"] = raw_events(d)
    G["pp"] = possessions(G)
    return G


def raw_events(d):
    ev = json.load(open(d / "event_data.json"))["data"]
    rows = []
    for e in ev:
        kinds = {x["event_type"] for x in e["events"]}
        if not e.get("player_id"): continue
        out = None
        for x in e["events"]:
            if x["event_type"] in ("pass", "cross", "shot"): out = (x.get("property") or {}).get("outcome")
        tany = bool(kinds & TOUCH) or ("block" in kinds) or ("save" in kinds) or any(
            (x["event_type"] == "tackle" and (x.get("property") or {}).get("outcome") in ("success", "cutoff")) or
            (x["event_type"] == "duel" and (x.get("property") or {}).get("outcome") == "success") for x in e["events"])
        akind = 0 if kinds & TOUCH else 1 if "tackle" in kinds else 2 if "duel" in kinds else 3 if "block" in kinds else 4 if "save" in kinds else 5
        rows.append(dict(t=e["event_time"] / 1000, po=e["period_order"], pid=int(e["player_id"]), team=int(e["team_id"]), kinds=kinds, tany=tany, akind=akind,
                         to=int(e["to_player_id"]) if e.get("to_player_id") else None, x=e.get("x"), y=e.get("y"), to_x=e.get("to_x"), to_y=e.get("to_y"),
                         outcome=out, sp=("setPiece" in kinds), dur=bool(e.get("is_duration_event"))))
    return sorted(rows, key=lambda r: (r["po"], r["t"]))


def frame_at(G, po, t):
    s = np.flatnonzero(G["per"] == po)
    if not len(s): return None
    k = np.searchsorted(G["tm"][s], t); k = np.clip(k, 0, len(s) - 1)
    if k > 0 and abs(G["tm"][s][k - 1] - t) < abs(G["tm"][s][k] - t): k -= 1
    return int(s[k]) if abs(G["tm"][s][k] - t) <= 0.5 else None


def possessions(G):
    tch = [e for e in G["events"] if e["kinds"] & TOUCH and e["pid"] in G["pidx"]]
    any_ = [e for e in G["events"] if e["tany"] and e["pid"] in G["pidx"]]; any_t = np.array([e["t"] for e in any_]); any_po = np.array([e["po"] for e in any_])
    pp = []; i = 0
    while i < len(tch):
        j = i
        while j + 1 < len(tch) and tch[j + 1]["pid"] == tch[i]["pid"] and tch[j + 1]["po"] == tch[i]["po"] and tch[j + 1]["t"] - tch[j]["t"] < 15:
            j += 1
        a, b = tch[i], tch[j]; nxt = tch[j + 1] if j + 1 < len(tch) and tch[j + 1]["po"] == a["po"] else None
        f0 = frame_at(G, a["po"], a["t"]); f1 = frame_at(G, b["po"], b["t"])
        if f0 is None or f1 is None: i = j + 1; continue
        k = G["pidx"][a["pid"]]
        if not (b["kinds"] & RELEASE):         # ends with a receive -> extend while the ball stays close
            lim = frame_at(G, a["po"], nxt["t"]) if nxt else None
            lim = (lim - 1) if lim is not None else min(f1 + 50, G["F"] - 1)
            ff = f1
            while ff + 1 <= lim and G["per"][ff + 1] == G["per"][f1] and G["bs"][ff + 1] != "ballout":
                dd = np.hypot(G["POS"][ff + 1, k, 0] - G["BX"][ff + 1], G["POS"][ff + 1, k, 1] - G["BY"][ff + 1])
                if not (dd < CARRY_R): break
                ff += 1
            f1 = ff
        # cut at ball-out frames
        bo = np.flatnonzero(G["bs"][f0:f1 + 1] == "ballout")
        if len(bo): f1 = max(f0, f0 + int(bo[0]) - 1)
        rel = [e for e in tch[i:j + 1] if e["kinds"] & RELEASE]
        last = rel[-1] if rel else None
        tgt, succ, kind = None, None, "keep"
        if last is not None:
            if last["kinds"] & {"pass", "cross"}:
                kind = "pass"; succ = last["outcome"] == "success"; tgt = last["to"]
                if tgt is None and last["to_x"] is not None:
                    tgt = nearest_mate(G, f1, k, last["to_x"] * G["L"], last["to_y"] * G["W"], a["po"])
            elif "shot" in last["kinds"]: kind = "shot"
            elif last["kinds"] & {"clearance", "aerialClearance"}: kind = "clearance"
            else: kind = "other"
        lost = nxt is not None and nxt["team"] != a["team"]
        # next contact including defensive contacts (successful tackle, successful duel, block, save), to strengthen the 'possession lost' rule (v2)
        ka = np.searchsorted(any_t, b["t"], side="right")
        while ka < len(any_) and any_po[ka] == a["po"] and any_[ka]["pid"] == a["pid"]: ka += 1
        na = any_[ka] if ka < len(any_) and any_po[ka] == a["po"] else None
        sg = int(G["sgn"][f1, k]) or 1
        pdx = (last["to_x"] - last["x"]) * G["L"] * sg if (kind == "pass" and last["to_x"] is not None) else 0.0
        # v5: pass geometry (attacking-direction coordinates): lateral component, length, end x (OBE force_backward features). NaN if not a pass or no end point
        has_end = kind == "pass" and all(last[c_] is not None for c_ in ("x", "y", "to_x", "to_y"))
        pdy = (last["to_y"] - last["y"]) * G["W"] * sg if has_end else np.nan
        p_end_ax = ((last["to_x"] * G["L"]) if sg > 0 else (G["L"] - last["to_x"] * G["L"])) if has_end else np.nan
        adv = float(G["AX"][f1, k] - G["AX"][f0, k]) if np.isfinite(G["AX"][f1, k] - G["AX"][f0, k]) else 0.0
        opp = (G["team"] != a["team"]) & (G["team"] > 0) & G["pres"][f1]
        ahead_end = int(((G["L"] - G["AX"][f1, opp]) > G["AX"][f1, k]).sum())
        pp.append(dict(pid=a["pid"], k=k, team=a["team"], po=a["po"], f0=f0, f1=f1, t0=G["tm"][f0], t1=G["tm"][f1],
                       setpiece=a["sp"], end=kind, pass_ok=succ, target=tgt if tgt in G["pidx"] else None, lost=lost,
                       next_pid=nxt["pid"] if nxt else None, next_t=nxt["t"] if nxt else None,
                       start_kind="recv" if a["kinds"] & RECV else ("setpiece" if a["sp"] else "touch"),
                       pass_dx=pdx, adv=adv, ahead_end=ahead_end, pass_dy=pdy, pass_end_ax=p_end_ax,
                       lost_any=(na is not None and na["team"] != a["team"]), next_any_t=na["t"] if na else None, next_any_pid=na["pid"] if na else None,
                       next_any_kind=na["akind"] if na else -1))
        i = j + 1
    return pp


def nearest_mate(G, f, k, x, y, po):
    """Raw to_x,to_y are assumed to be 0-1 coordinates independent of attack direction (same axes as tracking); nearest teammate within 8 m."""
    mates = np.flatnonzero((G["team"] == G["team"][k]) & G["pres"][f]); mates = mates[mates != k]
    if not len(mates): return None
    dd = np.hypot(G["POS"][f, mates, 0] - x, G["POS"][f, mates, 1] - y)
    return int(G["pl"][mates[np.argmin(dd)]]) if np.nanmin(dd) < 8 else None
