"""10 Hz tracking frames and player coordinates (copied from the earlier pipeline).

frames() is copied unchanged from frames() in tracking/phase_v2/phase_rules.py (the frame order must be the same so that
the frame numbers f0, f1, fpk, f_con of the detections point to the same frames). The phase-rule columns (pair etc.) are not needed here but are kept to check the order.
positions() copies only the coordinate part of load_v5.load() (POS, AX, AY, team, gk, pidx).
Paths: TRK_RAW = <RAW_ROOT>/new_raw, pitch size = info.json of the v1 tree (converted version for 2026), the same as in the det26 run (model/run26_det.py).
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np, pandas as pd, pyarrow.parquet as pq
import config as CFG

TRANS_MS = 3000; OWN_THIRD = 1 / 3; HIGH_N = 2; OPP_HALF = 0.5; LOW_LINE = 0.25; BACK_K = 3; STEP = 3
RAW = CFG.NEW_RAW
LEGACY = CFG.V1_TREE
LG = {"K-LEAGUE1": "KLEAGUE1", "K-LEAGUE2": "KLEAGUE2"}


def pitch(lg, season, gid):
    f = LEGACY / LG[lg] / str(season) / "match" / str(gid) / "info.json"
    try:
        v = json.load(open(f))["result"]["venue"]; return float(v["ground_width"]), float(v["ground_height"]), True
    except Exception:
        return 105.0, 68.0, False


def last_turnover(bs, poss, tm):
    out = np.full(len(bs), -1e18); last_p, dead, last_to = None, False, -1e18
    for i in range(len(bs)):
        s = bs[i]
        if s == "ballout": dead = True
        elif s == "home" or s == "away":
            if last_p is not None and poss[i] != last_p and not dead: last_to = tm[i]
            last_p, dead = poss[i], False
        out[i] = last_to
    return out


def frames(lg, season, gid, players=False):
    d = RAW / lg / str(season) / "match" / str(gid)
    t = pq.read_table(d / "tracking.parquet", columns=["period_order", "frame_index", "match_time", "ball_state", "player_id", "x", "y"]).to_pandas()
    t = t[(t.frame_index % STEP) == 0]
    L, W, venue_ok = pitch(lg, season, gid)
    lu = json.load(open(d / "lineup.json"))["data"][0]
    home, away = int(lu["home_team_id"]), int(lu["away_team_id"])
    meta = {int(p["player_id"]): (int(p["team_id"]), p["position_name"] == "GK") for p in lu["lineup"]}
    x = t.x.to_numpy() / 1e4; y = t.y.to_numpy() / 1e4; t = t.assign(x=x, y=y)
    fr = (t.drop_duplicates(["period_order", "frame_index"])[["period_order", "frame_index", "match_time", "ball_state"]]
          .sort_values(["period_order", "match_time", "frame_index"]).reset_index(drop=True))
    fr = fr.merge(t[t.player_id == 0][["period_order", "frame_index", "x", "y"]].drop_duplicates(["period_order", "frame_index"])
                  .rename(columns={"x": "bx", "y": "by"}), on=["period_order", "frame_index"], how="left")
    bs = fr.ball_state.astype(str).to_numpy()
    fr["poss"] = np.where(bs == "home", home, np.where(bs == "away", away, -1))
    fr["last_to"] = np.concatenate([last_turnover(bs[g.index], fr.poss.to_numpy()[g.index], fr.match_time.to_numpy()[g.index])
                                    for _, g in fr.groupby("period_order")])
    P = t[t.player_id != 0][["period_order", "frame_index", "player_id", "x", "y"]].copy()
    tg = np.array([meta.get(int(p), (-1, False)) for p in P.player_id.unique()], dtype=object)
    tmap = dict(zip(P.player_id.unique(), tg[:, 0])); gmap = dict(zip(P.player_id.unique(), tg[:, 1]))
    P["team"] = P.player_id.map(tmap).astype(int); P["gk"] = P.player_id.map(gmap).astype(bool); P = P[P.team > 0]
    sign = {}
    for (po, tm), g in P.groupby(["period_order", "team"]):
        gx = g.x[g.gk].mean() if g.gk.any() else g.x.mean(); sign[(po, tm)] = 1 if gx < 0.5 else -1
    s_p = np.array([sign.get((po, tm), 0) for po, tm in zip(fr.period_order, fr.poss)])
    fr["sgn"] = s_p
    m = dict(game_id=gid, league=lg, season=season, home=home, away=away, L=L, W=W, venue_ok=venue_ok,
             sign_home={int(po): int(sign.get((po, home), 0)) for po in fr.period_order.unique()})
    if players: return fr, m, P, sign
    return fr, m


def positions(lg, season, gid):
    """Coordinate part of load_v5.load(). Returns G: L, W, home, away, per, tm (match clock, s), POS (F×N×2, m), AX, AY (attacking direction of the player's team), team, gk, pl, pidx, pres, sign."""
    fr, m, P, sign = frames(lg, season, gid, players=True)
    L, W = m["L"], m["W"]
    F = len(fr); fkey = pd.Series(np.arange(F), index=pd.MultiIndex.from_arrays([fr.period_order, fr.frame_index]))
    pl = np.sort(P.player_id.unique()); pidx = {int(p): i for i, p in enumerate(pl)}; NPL = len(pl)
    f_ = fkey.reindex(pd.MultiIndex.from_arrays([P.period_order, P.frame_index])).to_numpy()
    ok = ~np.isnan(f_); fi = f_[ok].astype(int); ki = P.player_id.map(pidx).to_numpy()[ok]
    POS = np.full((F, NPL, 2), np.nan, np.float32); POS[fi, ki, 0] = P.x.to_numpy()[ok] * L; POS[fi, ki, 1] = P.y.to_numpy()[ok] * W
    tg = P.drop_duplicates("player_id").set_index("player_id")
    team = np.zeros(NPL, np.int64); gk = np.zeros(NPL, bool)
    team[[pidx[int(p)] for p in tg.index]] = tg.team.to_numpy(); gk[[pidx[int(p)] for p in tg.index]] = tg.gk.to_numpy()
    per = fr.period_order.to_numpy(); tm = fr.match_time.to_numpy().astype(np.float64) / 1000
    sgn = np.zeros((F, NPL), np.int8)
    for (po, t_), sv in sign.items(): sgn[np.ix_(per == po, team == t_)] = sv
    AX = np.where(sgn > 0, POS[..., 0], L - POS[..., 0]); AY = np.where(sgn > 0, POS[..., 1], W - POS[..., 1])
    return dict(gid=gid, L=L, W=W, home=m["home"], away=m["away"], sign_home=m["sign_home"], per=per, tm=tm, POS=POS, AX=AX, AY=AY,
                team=team, gk=gk, pl=pl, pidx=pidx, pres=~np.isnan(POS[..., 0]), sign=sign, F=F)
