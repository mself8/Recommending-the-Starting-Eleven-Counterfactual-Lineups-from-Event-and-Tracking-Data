# Copy of tracking/phase_v2/phase_rules.py; only the sys.path line changed.
"""Phase v2 — rules for 4 attack/defense pairs (8 phases). 10 Hz Bepro tracking, team perspective.

The first matching rule from the top wins (possession-team coordinates: own goal line x=0 → opponent goal line x=1).
  0) excluded    frames with ball_state ballout, neutral or missing, or unknown ball position or attack direction
  1) transition  from an in-play turnover (first frame of the new possession team) for TRANS_MS    → atr (transition attack) / dtr (transition defense)
  2) build-up    ball x < OWN_THIRD and ≥ HIGH_N opponent outfield players at x < OWN_THIRD → bu (build-up) / hb (high block)
  3) finish      ball x ≥ OPP_HALF and mean goal-line distance of the last 3 opponents (outfield) < LOW_LINE → fin (finish) / lb (low block)
  4) create      otherwise                                                  → cr (create) / mb (mid block)
Coordinates are normalized to 0~1 (divided by each pitch length), so the rules are invariant to pitch size. Size (L, W) is read from each pitch info.json for reporting in meters.

pair codes: 0 excluded · 1 transition · 2 build-up · 3 finish · 4 create.  Player phase code (PH8 index): attack = 2(pair−1), defense = 2(pair−1)+1, 8 = none.
"""
from __future__ import annotations
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))   # [ssac27 copy] siblings in this folder
import trk_paths as MP  # noqa: E402
import json, os
from pathlib import Path
import numpy as np, pandas as pd, pyarrow.parquet as pq

# ---- Thresholds (change in one place) ----
TRANS_MS = 3000        # transition window (ms)
OWN_THIRD = 1 / 3      # build-up zone: possession team's own third
HIGH_N = 2             # minimum number of opponent outfield players in that zone
OPP_HALF = 0.5         # finish: ball in the opponent half
LOW_LINE = 0.25        # mean goal-line distance of the last 3 opponents (fraction of pitch length)
BACK_K = 3             # number of last defenders
STEP = 3               # 30 Hz → 10 Hz
P2_OFFSET_MS = 2_700_000   # second-half match_time start (SPADL time_seconds is relative to the period)

PH8 = ["atr", "dtr", "bu", "hb", "fin", "lb", "cr", "mb", "none"]
PH8_KO = {"atr": "전환 공격", "dtr": "전환 수비", "bu": "빌드업", "hb": "높은 블록", "fin": "마무리", "lb": "낮은 블록",
          "cr": "공격 전개", "mb": "중간 블록", "none": "없음"}
# 6 phases (3 pairs): build-up → create, high block → mid block
PH6 = ["atr", "dtr", "fin", "lb", "cr", "mb", "none"]
TO6 = {"atr": "atr", "dtr": "dtr", "bu": "cr", "hb": "mb", "fin": "fin", "lb": "lb", "cr": "cr", "mb": "mb", "none": "none"}

RAW = Path(MP.RAW)
LEGACY = Path(os.environ.get("PH_LEGACY", MP.RAW_LEGACY))   # 2026: read pitch sizes from the v1-format adapter tree (t2026_raw; 2021-25 are links to this path)
LG = {"K-LEAGUE1": "KLEAGUE1", "K-LEAGUE2": "KLEAGUE2"}
EXCLUDED = set(json.load(open(RAW / "excluded_tracking_matches.json"))["match_ids"])
if os.environ.get("PH_EXCLUDED_EXTRA"): EXCLUDED |= set(json.load(open(os.environ["PH_EXCLUDED_EXTRA"]))["match_ids"])   # 2026: extra list under the same criterion (none by default)


def pitch(lg, season, gid):
    f = LEGACY / LG[lg] / str(season) / "match" / str(gid) / "info.json"
    try:
        v = json.load(open(f))["result"]["venue"]; return float(v["ground_width"]), float(v["ground_height"]), True
    except Exception:
        return 105.0, 68.0, False


def last_turnover(bs, poss, tm):
    """Most recent in-play turnover time per frame (same convention as phase_tables.last_turnover: a restart after ballout is not a turnover, neutral is skipped)."""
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
    """One match → 10 Hz frame table (with possession-team pair) and metadata. With players=True also returns the player coordinate table P and attack direction sign."""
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
    # attack direction: attack toward +x if the goalkeeper mean x < 0.5 (team mean if no goalkeeper)
    sign = {}
    for (po, tm), g in P.groupby(["period_order", "team"]):
        gx = g.x[g.gk].mean() if g.gk.any() else g.x.mean(); sign[(po, tm)] = 1 if gx < 0.5 else -1
    s_p = np.array([sign.get((po, tm), 0) for po, tm in zip(fr.period_order, fr.poss)])
    fr["sgn"] = s_p
    fr["bax"] = np.where(s_p > 0, fr.bx, 1 - fr.bx)
    # opponent (non-possession) outfield players, in possession-team coordinates
    Q = P[~P.gk].merge(fr[["period_order", "frame_index", "poss", "sgn"]], on=["period_order", "frame_index"], how="inner")
    Q = Q[(Q.poss > 0) & (Q.team != Q.poss) & (Q.sgn != 0)]
    Q = Q.assign(oax=np.where(Q.sgn > 0, Q.x, 1 - Q.x))
    Q = Q.sort_values(["period_order", "frame_index", "oax"], ascending=[True, True, False])
    Q["rk"] = Q.groupby(["period_order", "frame_index"]).cumcount()
    a1 = Q.assign(inown=Q.oax < OWN_THIRD).groupby(["period_order", "frame_index"]).inown.sum().rename("n_high")
    a2 = Q[Q.rk < BACK_K].assign(dg=lambda q: 1 - q.oax).groupby(["period_order", "frame_index"]).dg.mean().rename("back3")
    fr = fr.merge(a1, on=["period_order", "frame_index"], how="left").merge(a2, on=["period_order", "frame_index"], how="left")
    known = (fr.poss > 0) & fr.bx.notna() & (fr.sgn != 0)
    trans = (fr.match_time - fr.last_to) < TRANS_MS
    bu = (fr.bax < OWN_THIRD) & (fr.n_high.fillna(0) >= HIGH_N)
    fin = (fr.bax >= OPP_HALF) & (fr.back3 < LOW_LINE)
    fr["pair"] = np.select([~known, trans, bu, fin], [0, 1, 2, 3], default=4).astype(np.int8)
    m = dict(game_id=gid, league=lg, season=season, home=home, away=away, L=L, W=W, venue_ok=venue_ok,
             sign_home={int(po): int(sign.get((po, home), 0)) for po in fr.period_order.unique()})
    if players: return fr, m, P, sign
    return fr, m


def segments(fr, m):
    """Runs of the same (possession team, pair) → 2 rows per run, one per team perspective (match, period, start/end ms, frame count, team, phase)."""
    rows = []
    for po, g in fr.groupby("period_order"):
        pr = g.pair.to_numpy(); ps = g.poss.to_numpy(); tm = g.match_time.to_numpy()
        ch = np.r_[True, (pr[1:] != pr[:-1]) | (ps[1:] != ps[:-1])]
        st = np.flatnonzero(ch); en = np.r_[st[1:], len(pr)]
        for a, b in zip(st, en):
            k = int(pr[a]); p = int(ps[a])
            for team in (m["home"], m["away"]):
                if k == 0: ph = "excl"
                else: ph = PH8[2 * (k - 1) + (0 if team == p else 1)]
                rows.append((m["game_id"], int(po), int(tm[a]), int(tm[b - 1]) + 100, b - a, team, ph))
    return pd.DataFrame(rows, columns=["game_id", "period", "t0_ms", "t1_ms", "n_frames", "team", "phase"])
