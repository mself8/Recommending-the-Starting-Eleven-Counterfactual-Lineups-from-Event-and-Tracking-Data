"""Cache for iterating on v3 phase rules: for each SC comparison match (A=2024, B=2025-02-15~06-29), store frame features, our PPs and SC PPs (phase labels).

frames: per 10 Hz frame: period, time, ball_state, possession, v2 pair, ball position (m), possessing team direction, number of high defenders, depth of the last 3 defenders (m), carrier pressure distance, ball-to-nearest-opponent distance
pp    : our PPs (source events): team, start/end frame, start kind, set-piece type, end kind, forward/lateral pass length, cross, loss
sc    : SC player_possession: team (Bepro id), t0/t1 (lag-corrected), t0_l0/t1_l0 (lag 0 = earlier sc_check convention), phase (in/out of possession), phase_index, start/end kind, x
Output: outputs/t2425_phase/phase_v3/cache/{gid}_{frames,pp,sc}.parquet
python src/phase_v3/cache_phase.py [--workers 40]
"""
from __future__ import annotations
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "..")))
import trk_paths as MP  # noqa: E402
import argparse, json, os, sys
from multiprocessing import Pool
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT + "/phase_v2"); sys.path.insert(0, ROOT + "/phase_v2/sc_rep")
import load, sc_truth as st

OUT = (MP.OUT_TRK + "/phase_v3/cache")
SP_TYPES = {"throwIn": 1, "freeKick": 2, "cornerKick": 3, "goalKick": 4, "penaltyKick": 5}


def setpiece_events(lg, season, gid):
    ev = json.load(open(f"{MP.RAW}/{lg}/{season}/match/{gid}/event_data.json"))["data"]
    out = []
    for e in ev:
        sp = 0; cross = False; head = False
        for x in e["events"]:
            if x["event_type"] == "setPiece": sp = SP_TYPES.get((x.get("property") or {}).get("type"), 9)
            if x["event_type"] == "cross": cross = True
        if sp or cross: out.append((e["period_order"], e["event_time"] / 1000, int(e["player_id"] or 0), sp, cross, e.get("x"), e.get("y"), e.get("to_x"), e.get("to_y")))
    return pd.DataFrame(out, columns=["po", "t", "pid", "sp", "cross", "x", "y", "to_x", "to_y"])


def work(task):
    gid, season = task
    try:
        G = load.load("K-LEAGUE1", season, gid)
        fr = G["fr"]; L, W = G["L"], G["W"]; F = G["F"]; POS = G["POS"]; team = G["team"]; pres = G["pres"]
        # carrier (our PP) per frame
        car = np.full(F, -1); ppi = np.full(F, -1)
        for i, p in enumerate(G["pp"]): car[p["f0"]:p["f1"] + 1] = p["k"]; ppi[p["f0"]:p["f1"] + 1] = i
        BX, BY = G["BX"], G["BY"]
        # carrier pressure: carrier-to-nearest-opponent distance, ball-to-nearest opponent/teammate distance
        press = np.full(F, np.nan); dball_opp = np.full(F, np.nan)
        for f in range(F):
            k = car[f]
            if k >= 0:
                o = (team != team[k]) & (team > 0) & pres[f]
                if o.any(): press[f] = float(np.nanmin(np.hypot(POS[f, o, 0] - POS[f, k, 0], POS[f, o, 1] - POS[f, k, 1])))
        sp = G["poss"]; psg = fr.sgn.to_numpy()
        bax = np.where(psg > 0, BX, L - BX); bay = np.where(psg > 0, BY, W - BY)
        # ball speed
        tm = G["tm"]; bv = np.zeros(F); dt = np.diff(tm); ok = (dt > 0) & (dt < 0.2)
        bv[1:] = np.where(ok, np.hypot(np.diff(np.nan_to_num(BX)), np.diff(np.nan_to_num(BY))) / np.where(ok, dt, 1), 0)
        FR = pd.DataFrame(dict(per=G["per"].astype(np.int8), tm=tm, poss=sp.astype(np.int64), pair=G["pair"], struct=G["struct"], bs=fr.ball_state.astype(str).to_numpy(),
                               bx=BX.astype(np.float32), by=BY.astype(np.float32), bax=bax.astype(np.float32), bay=bay.astype(np.float32), sgn=psg.astype(np.int8),
                               n_high=fr.n_high.fillna(0).to_numpy().astype(np.int8), back3=(fr.back3.to_numpy() * L).astype(np.float32), last_to=G["last_to"],
                               car=np.where(car >= 0, G["pl"][np.maximum(car, 0)], -1).astype(np.int64), ppi=ppi.astype(np.int32), press=press.astype(np.float32), bspd=bv.astype(np.float32)))
        # home attacking direction (per period)
        sh = G["m"]["sign_home"]; FR["sgn_home"] = FR.per.map(lambda p: sh.get(int(p), 0)).astype(np.int8)
        SPE = setpiece_events("K-LEAGUE1", season, gid)
        rows = []
        for i, p in enumerate(G["pp"]):
            # set-piece type if the PP's first touch is a set piece
            s = SPE[(SPE.po == p["po"]) & (SPE.pid == p["pid"]) & (np.abs(SPE.t - G["tm"][p["f0"]]) <= 0.6)]
            spt = int(s.sp.max()) if len(s) and (s.sp > 0).any() else 0
            cr = bool(SPE[(SPE.po == p["po"]) & (SPE.pid == p["pid"]) & (SPE.t >= G["tm"][p["f0"]] - 0.3) & (SPE.t <= G["tm"][p["f1"]] + 0.3)].cross.any())
            k = p["k"]; sg = int(G["sgn"][p["f1"], k]) or 1
            rel = [e for e in G["events"] if e["pid"] == p["pid"] and e["po"] == p["po"] and abs(e["t"] - G["tm"][p["f1"]]) <= 0.6 and e["kinds"] & {"pass", "cross"} and e["to_x"] is not None]
            if rel:
                e = rel[-1]; pdx = (e["to_x"] - e["x"]) * L * sg; pdy = abs(e["to_y"] - e["y"]) * W; ex_att = (e["to_x"] if sg > 0 else 1 - e["to_x"]) * L; sx_att = (e["x"] if sg > 0 else 1 - e["x"]) * L
            else: pdx = pdy = ex_att = sx_att = np.nan
            rows.append(dict(i=i, pid=p["pid"], team=p["team"], po=p["po"], f0=p["f0"], f1=p["f1"], t0=p["t0"], t1=p["t1"], start_kind=p["start_kind"], setpiece=p["setpiece"], sp_type=spt,
                             end=p["end"], pass_ok=p["pass_ok"], target=p["target"] or -1, lost=p["lost"], cross=cr, pass_dx=pdx, pass_dy=pdy, pass_sx=sx_att, pass_ex=ex_att,
                             x0=float(G["AX"][p["f0"], k]), x1=float(G["AX"][p["f1"], k]), y0=float(G["AY"][p["f0"], k]), y1=float(G["AY"][p["f1"], k])))
        PP = pd.DataFrame(rows)
        # SC
        A = pd.read_parquet(f"{st.VAL}/align.parquet"); a = A[A.gid == gid].set_index("period")
        pl = pd.read_parquet(f"{st.VAL}/players.parquet"); pl = pl[pl.gid == gid]
        d = pd.read_csv(a.dir.iloc[0] + "/dynamic_events.csv", low_memory=False)
        d = d[(d.event_type == "player_possession") & d.period.isin(a.index)].copy()
        meta = json.load(open(a.dir.iloc[0] + "/match_meta.json")); tmap = {int(meta["home_team"]["id"]): G["m"]["home"], int(meta["away_team"]["id"]): G["m"]["away"]}
        base = d.period.map(lambda p: a.loc[p, "bp_p0_ms"] / 1000 - a.loc[p, "sc_start_frame"] / 10); lag = d.period.map(lambda p: a.loc[p, "lag_s"])
        S = pd.DataFrame(dict(po=d.period - 1, team=d.team_id.map(tmap), t0=d.frame_start / 10 + base + lag, t1=d.frame_end / 10 + base + lag,
                              t0_l0=d.frame_start / 10 + base, t1_l0=d.frame_end / 10 + base, ph=d.team_in_possession_phase_type, ph_out=d.team_out_of_possession_phase_type,
                              phase_index=d.phase_index, start_type=d.start_type, end_type=d.end_type, x0=d.x_start, x1=d.x_end, y0=d.y_start,
                              first_pp=d.first_player_possession_in_team_possession, last_pp=d.last_player_possession_in_team_possession,
                              n_pp_phase=d.n_player_possessions_in_phase, bp_pid=d.player_id.map(dict(zip(pl.sc_pid, pl.bp_pid)))))
        for nm, D in (("frames", FR), ("pp", PP), ("sc", S)): D.to_parquet(f"{OUT}/{gid}_{nm}.parquet", index=False)
        return gid, "ok"
    except Exception as e:
        import traceback
        return gid, f"error {type(e).__name__}: {e} {traceback.format_exc()[-400:]}"


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=40); ap.add_argument("--limit", type=int, default=0); a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    A_, H = st.good_games(); seas = A_.groupby("gid").season.first().to_dict()
    gids = sorted(H)[: a.limit] if a.limit else sorted(H)
    with Pool(a.workers) as p: R = p.map(work, [(g, int(seas[g])) for g in gids], chunksize=1)
    bad = [r for r in R if r[1] != "ok"]
    print(f"경기 {len(R)} · 오류 {len(bad)}"); [print(b) for b in bad[:5]]
    pd.DataFrame([(g, H[g]) for g in gids], columns=["gid", "half"]).to_csv(f"{OUT}/halves.csv", index=False)
