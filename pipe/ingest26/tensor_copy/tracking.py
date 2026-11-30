"""Part 2: action unit table of the tracking rows (T01–T21), one match at a time.

Sources: v5 detections of the earlier pipeline (config.DET: 2024–25 = v5 of the earlier pipeline, 2026 = det26_m2425) + tracking coordinates (trk_frames.positions, copied from the loader of the earlier pipeline).
  T01–T08 runs (obr)         key run_{dep|wid|sho|box}_{received}. Location = run end (ex, ey) (value stored by the detector, runner team's attacking direction), time = run start t0
                             (same as pipeline_v5 of the earlier pipeline: zone from the end location, phase from the start frame)
  T09–T10 options (po)       drop received options (counted only in the E23 receptions); drop options whose pass moment fpk lies inside a run [f0, f1 + 8 frames] of the same player (counted only in the run rows).
                             key po_line (line_any) / po_other. Location and time = player position at fpk (read again from tracking; the stored c_ay lost the left/right side)
  T11–T19 engagements (obe)  key press_{subtype}_{regain|back|none}, priority regain > forced backwards > none. Location and time = defender position at the engagement frame f_con (same as obe_cell of the earlier pipeline)
  T20–T21 off-ball defence   off-ball responsibility of the earlier pipeline (build_trk_offball_v4ph.py k30) per action: for every opponent action (restarts excluded, VAEP ≠ 0), all our players (goalkeeper included) in the nearest
                             10 Hz frame (±0.5 s) get a share by w = exp(−d²/2σ²), σ = 30 m. Count = share, value = −V·share.
                             V < 0 (the opponent loses value) -> offball_block (T20), V > 0 -> offball_allow (T21). Location and time = location and time of the opponent action.
Player IDs: detections and tracking use v2 IDs (api_pid). They are linked to canonical IDs (player_id) with events.roster.
Time: period (1, 2) + seconds elapsed within it. Coordinates: metres in the attacking direction of the unit's owner team (actual pitch size L × W of that match).
"""
from __future__ import annotations
import numpy as np, pandas as pd
import config as CFG
import trk_frames as TF

PRESS_RES = lambda rg, fb: "regain" if rg else ("back" if fb else "none")


def det_file(gid: int, season: int):
    """Detection file. If USE_DET5 and the season is in DET5_SEASONS, the result of the cls5f chain (detect5); otherwise config.DET."""
    if CFG.USE_DET5 and season in CFG.DET5_SEASONS:
        f = CFG.DET5 / f"{gid}.parquet"
        if not f.exists(): raise FileNotFoundError(f"cls5f(detect5) 검출 파일 없음: {f}")
        return f
    return CFG.DET[season] / f"{gid}.parquet"


def tracking_units(gid: int, season: int, league: str, A: pd.DataFrame | None, home: int, a2c: dict, G=None):
    """A = SPADL action table from events.event_units(..., return_actions=True) (home +x coordinates, VAEP). a2c = v2 ID -> canonical ID."""
    dfile = det_file(gid, season); D = pd.read_parquet(dfile)
    if G is None: G = TF.positions(league, season, gid)
    tm, AX, AY, pidx, team, per = G["tm"], G["AX"], G["AY"], G["pidx"], G["team"], G["per"]
    units = []; qa = dict(game_id=gid, det_src=str(dfile.parent.parent.parent.name if "detect5" not in str(dfile) else "detect5"))

    def pos(f, pid):
        j = pidx.get(int(pid)); f = int(f)
        if j is None or f < 0 or f >= G["F"]: return np.nan, np.nan
        return float(AX[f, j]), float(AY[f, j])

    def when(f):
        f = int(f); p = int(per[f]) + 1
        return p, float(tm[f]) - CFG.PERIOD_OFFSET.get(p, 0.0)

    tteam = lambda pid: int(team[pidx[int(pid)]]) if int(pid) in pidx else -1

    # runs
    rn = D[D.kind == "obr"].copy()
    for r in rn.itertuples():
        p, t = when(r.f0)
        units.append(dict(src="obr", det_i=int(r.Index), api_pid=int(r.pid), team_id=tteam(r.pid), period=p, t=t, t_end=float(r.t1) - CFG.PERIOD_OFFSET.get(p, 0.0),
                          x=float(r.ex), y=float(r.ey), key=f"run_{r.group}_{int(bool(r.received))}", count=1.0,
                          f_ref=int(r.f1), targeted=bool(r.targeted), received=bool(r.received)))
    qa["obr"] = len(rn)
    # passing options
    po = D[D.kind == "po"].copy()
    qa["po"] = len(po); qa["po_received"] = int(po.received.astype(bool).sum())
    po = po[~po.received.astype(bool)]
    win = {}
    for r in rn.itertuples(): win.setdefault(int(r.pid), []).append((int(r.f0), int(r.f1) + CFG.RUN_PO_GAP_F))
    inrun = np.array([any(a <= int(r.fpk) <= b for a, b in win.get(int(r.pid), [])) for r in po.itertuples()], bool)
    qa["po_in_run"] = int(inrun.sum())
    po = po[~inrun]
    for r in po.itertuples():
        x, y = pos(r.fpk, r.pid); p, t = when(r.fpk)
        units.append(dict(src="po", det_i=int(r.Index), api_pid=int(r.pid), team_id=tteam(r.pid), period=p, t=t, x=x, y=y,
                          key="po_line" if bool(r.line_any) else "po_other", count=1.0, f_ref=int(r.fpk), lane_margin=float(r.lane_margin),
                          xt_orig=float(r.xt), targeted=bool(r.targeted)))
    qa["po_kept"] = len(po)
    # engagements
    ob = D[D.kind == "obe"]
    for r in ob.itertuples():
        x, y = pos(r.f_con, r.pid); p, t = when(r.f_con)
        units.append(dict(src="obe", det_i=int(r.Index), api_pid=int(r.pid), team_id=tteam(r.pid), period=p, t=t, x=x, y=y,
                          key=f"press_{r.subtype}_{PRESS_RES(bool(r.regain), bool(r.force_backward))}", count=1.0, f_ref=int(r.f_con),
                          carrier=int(r.carrier) if np.isfinite(r.carrier) else -1))
    qa["obe"] = len(ob)
    U = pd.DataFrame(units)
    if A is not None:
        O, qo = offball_units(A, G, home)
        qa.update(qo)
        U = pd.concat([U, O], ignore_index=True)
    U["player_id"] = [a2c.get(int(p), -1) for p in U.api_pid]
    U["L"] = G["L"]; U["W"] = G["W"]; U["vaep"] = np.nan
    U["match_id"] = gid; U["season"] = season
    qa["pos_missing"] = int((~np.isfinite(U.x) & U.src.isin(["po", "obe"])).sum())
    qa["trk_no_player"] = int((U.player_id < 0).sum())
    return U, qa, G


def offball_units(A: pd.DataFrame, G: dict, home: int):
    """Unroll the k30 allocation of build_trk_offball_v4ph.work() of the earlier pipeline into action units (value −V·share, count = share)."""
    L, W, POS, team, pres, per, tm, pl = G["L"], G["W"], G["POS"], G["team"], G["pres"], G["per"], G["tm"], G["pl"]
    away = G["away"]; sh = G["sign_home"]
    S = A[A.vaep_value.notna() & (A.vaep_value != 0) & ~A.type_id.isin(list(CFG.OFFB_RESTART)) & A.team_id.notna()
          & A.start_x.notna() & A.start_y.notna()]
    rows = []; qa = dict(offb_actions=len(S), offb_alloc=0, offb_miss_frame=0, offb_miss_def=0, offb_v_alloc=0.0, offb_v_total=float(S.vaep_value.sum()))
    for po in (0, 1):
        fsel = np.flatnonzero(per == po)
        s_ = sh.get(po, 0)
        sel = S[S.period_id == po + 1]
        if not len(fsel) or s_ == 0 or not len(sel): qa["offb_miss_frame"] += len(sel); continue
        ft = tm[fsel]
        q = sel.time_seconds.to_numpy(float) + (2700.0 if po == 1 else 0.0)      # tracking match_time starts the second half at 2700 s
        k = np.clip(np.searchsorted(ft, q), 1, len(ft) - 1); k = np.where(np.abs(ft[k - 1] - q) <= np.abs(ft[k] - q), k - 1, k)
        ok = np.abs(ft[k] - q) <= CFG.OFFB_GAP
        ax = sel.start_x.to_numpy(float) / 105.0 * L; ay = sel.start_y.to_numpy(float) / 68.0 * W     # coordinates in the home attacking direction (SPADL)
        vals = sel.vaep_value.to_numpy(float); tms = sel.team_id.to_numpy(float); ts = sel.time_seconds.to_numpy(float)
        for i in range(len(sel)):
            if not ok[i]: qa["offb_miss_frame"] += 1; continue
            f = fsel[k[i]]; opp_team = away if int(tms[i]) == home else home
            dj = np.flatnonzero((team == opp_team) & pres[f])
            if not len(dj): qa["offb_miss_def"] += 1; continue
            X = POS[f, dj, 0] if s_ > 0 else L - POS[f, dj, 0]; Y = POS[f, dj, 1] if s_ > 0 else W - POS[f, dj, 1]
            d2 = (X - ax[i]) ** 2 + (Y - ay[i]) ** 2
            w = np.exp(-(d2 - d2.min()) / (2 * CFG.OFFB_SIGMA ** 2)); sw = w / w.sum()
            # coordinates in the attacking direction of the unit owner's (defender's) team: home defenders keep the home coordinates, away defenders get them flipped
            xo, yo = (ax[i], ay[i]) if opp_team == home else (L - ax[i], W - ay[i])
            key = "offball_allow" if vals[i] > 0 else "offball_block"
            for jj, s in zip(dj, sw):
                rows.append((int(pl[jj]), int(opp_team), po + 1, ts[i], xo, yo, key, float(s), float(-vals[i] * s), int(sel.action_id.iloc[i])))
            qa["offb_alloc"] += 1; qa["offb_v_alloc"] += float(vals[i])
    O = pd.DataFrame(rows, columns=["api_pid", "team_id", "period", "t", "x", "y", "key", "count", "val_direct", "from_action"])
    O["src"] = "offball"
    return O, qa
