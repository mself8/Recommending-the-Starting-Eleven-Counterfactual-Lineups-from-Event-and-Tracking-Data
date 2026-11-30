"""v3 phase input tables: builds frame and PP tables from a Bepro match (G from load.load) (same definition as cache_phase.py, without SC).

frame_tables(G, lg, season, gid) → (FR, PP)
  FR: per·tm·poss(ball_state)·pair(v2)·struct·bs·bx·by·bax·bay·sgn·n_high·back3(m)·last_to·car·ppi·press·bspd·sgn_home
  PP: i·pid·team·po·f0·f1·t0·t1·start_kind·setpiece·sp_type·end·pass_ok·target·lost·cross·pass_dx·pass_dy·pass_sx·pass_ex·x0·x1·y0·y1
"""
from __future__ import annotations
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "..")))
import trk_paths as MP  # noqa: E402
import json, os, sys
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT + "/phase_v2"); sys.path.insert(0, ROOT + "/phase_v2/sc_rep")
SP_TYPES = {"throwIn": 1, "freeKick": 2, "cornerKick": 3, "goalKick": 4, "penaltyKick": 5}


def setpiece_events(lg, season, gid):
    ev = json.load(open(f"{MP.RAW}/{lg}/{season}/match/{gid}/event_data.json"))["data"]
    out = []
    for e in ev:
        sp = 0; cross = False
        for x in e["events"]:
            if x["event_type"] == "setPiece": sp = SP_TYPES.get((x.get("property") or {}).get("type"), 9)
            if x["event_type"] == "cross": cross = True
        if sp or cross: out.append((e["period_order"], e["event_time"] / 1000, int(e["player_id"] or 0), sp, cross))
    return pd.DataFrame(out, columns=["po", "t", "pid", "sp", "cross"])


def frame_tables(G, lg, season, gid):
    fr = G["fr"]; L, W = G["L"], G["W"]; F = G["F"]; POS = G["POS"]; team = G["team"]; pres = G["pres"]
    car = np.full(F, -1); ppi = np.full(F, -1)
    for i, p in enumerate(G["pp"]): car[p["f0"]:p["f1"] + 1] = p["k"]; ppi[p["f0"]:p["f1"] + 1] = i
    BX, BY = G["BX"], G["BY"]
    press = np.full(F, np.nan)
    opp_mask = {t: (team != t) & (team > 0) for t in np.unique(team)}
    for f in np.flatnonzero(car >= 0):
        k = car[f]; o = opp_mask[team[k]] & pres[f]
        if o.any():
            d = np.hypot(POS[f, o, 0] - POS[f, k, 0], POS[f, o, 1] - POS[f, k, 1])
            if np.isfinite(d).any(): press[f] = float(np.nanmin(d))
    sp = G["poss"]; psg = fr.sgn.to_numpy()
    bax = np.where(psg > 0, BX, L - BX); bay = np.where(psg > 0, BY, W - BY)
    tm = G["tm"]; bv = np.zeros(F); dt = np.diff(tm); ok = (dt > 0) & (dt < 0.2)
    bv[1:] = np.where(ok, np.hypot(np.diff(np.nan_to_num(BX)), np.diff(np.nan_to_num(BY))) / np.where(ok, dt, 1), 0)
    FR = pd.DataFrame(dict(per=G["per"].astype(np.int8), tm=tm, poss=sp.astype(np.int64), pair=G["pair"], struct=G["struct"], bs=fr.ball_state.astype(str).to_numpy(),
                           bx=BX.astype(np.float32), by=BY.astype(np.float32), bax=bax.astype(np.float32), bay=bay.astype(np.float32), sgn=psg.astype(np.int8),
                           n_high=fr.n_high.fillna(0).to_numpy().astype(np.int8), back3=(fr.back3.to_numpy() * L).astype(np.float32), last_to=G["last_to"],
                           car=np.where(car >= 0, G["pl"][np.maximum(car, 0)], -1).astype(np.int64), ppi=ppi.astype(np.int32), press=press.astype(np.float32), bspd=bv.astype(np.float32)))
    sh = G["m"]["sign_home"]; FR["sgn_home"] = FR.per.map(lambda p: sh.get(int(p), 0)).astype(np.int8)
    SPE = setpiece_events(lg, season, gid)
    ev_by = {}
    for e in G["events"]:
        if e["kinds"] & {"pass", "cross"} and e["to_x"] is not None: ev_by.setdefault((e["pid"], e["po"]), []).append(e)
    rows = []
    for i, p in enumerate(G["pp"]):
        s = SPE[(SPE.po == p["po"]) & (SPE.pid == p["pid"]) & (np.abs(SPE.t - tm[p["f0"]]) <= 0.6)]
        spt = int(s.sp.max()) if len(s) and (s.sp > 0).any() else 0
        cr = bool(SPE[(SPE.po == p["po"]) & (SPE.pid == p["pid"]) & (SPE.t >= tm[p["f0"]] - 0.3) & (SPE.t <= tm[p["f1"]] + 0.3)].cross.any())
        k = p["k"]; sg = int(G["sgn"][p["f1"], k]) or 1
        rel = [e for e in ev_by.get((p["pid"], p["po"]), []) if abs(e["t"] - tm[p["f1"]]) <= 0.6]
        if rel:
            e = rel[-1]; pdx = (e["to_x"] - e["x"]) * L * sg; pdy = abs(e["to_y"] - e["y"]) * W; ex_att = (e["to_x"] if sg > 0 else 1 - e["to_x"]) * L; sx_att = (e["x"] if sg > 0 else 1 - e["x"]) * L
        else: pdx = pdy = ex_att = sx_att = np.nan
        rows.append(dict(i=i, pid=p["pid"], team=p["team"], po=p["po"], f0=p["f0"], f1=p["f1"], t0=p["t0"], t1=p["t1"], start_kind=p["start_kind"], setpiece=p["setpiece"], sp_type=spt,
                         end=p["end"], pass_ok=p["pass_ok"], target=p["target"] or -1, lost=p["lost"], cross=cr, pass_dx=pdx, pass_dy=pdy, pass_sx=sx_att, pass_ex=ex_att,
                         x0=float(G["AX"][p["f0"], k]), x1=float(G["AX"][p["f1"], k]), y0=float(G["AY"][p["f0"], k]), y1=float(G["AY"][p["f1"], k])))
    return FR, pd.DataFrame(rows)
