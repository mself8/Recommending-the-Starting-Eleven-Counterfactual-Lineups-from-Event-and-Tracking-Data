"""exPressV2 pressing value: shared functions.

Sources copied and adapted (the originals are read only)
  - pressure intensity tti and prob, paper direction: src/press_lib.py of the pressure detector
  - 25 Hz loader: src/load_raw.py of the pressure detector (+ acceleration, the 10 Hz frame table of the earlier pipeline, goalkeepers, attacking direction, vectorized ball carrier)
  - 5-second regain test: src/detect.py of the pressure detector (events_of, is_gain)
  - 19-channel features and normalization: datasets.py of the public exPress-V2 code (_generate_features, exPressInputDataset._normalize_features)
  - contact time and position (same rule as the tensor): pipe/tensor/trk_frames.py, tracking.py

Coordinates
  The 25 Hz arrays use centred 105 x 68 m coordinates (x −52.5..52.5, y −34..34) in the raw-data direction (same as load_raw).
  Input features are flipped so that the pressing team attacks toward +x (same as the public code, goal = (52.5, 0)).
  Positions for the tensor follow the rule of the earlier pipeline (attacking direction of the player's team, actual pitch size L x W of that venue).
"""
from __future__ import annotations
import repo_paths as RP
import json
from pathlib import Path
import numpy as np, pandas as pd, pyarrow.parquet as pq
from scipy.signal import savgol_filter

RAW = Path(f"{RP.RAW}/new_raw")
# pitch size (same source as trk_frames.pitch): the merged view that also holds the newly imported 2026 matches (existing matches are links to the same files; 0 differences when compared)
V1_TREE = Path(f"{RP.DATA}/pipe/ingest26/a26_merged/raw-data-2026")
LG1 = {"K-LEAGUE1": "KLEAGUE1", "K-LEAGUE2": "KLEAGUE2"}
PERIOD_OFFSET_S = {1: 0.0, 2: 2700.0, 3: 5400.0, 4: 6300.0}

# ── pressure intensity (Bekkers 2024, exPressV2 settings) ───────────────────────────
RT, VMAX, SIGMA, TH, SPEED_MIN = 0.7, 12.0, 0.45, 1.5, 2.0
FPS = 25
DT_MS = 40
PRESS_P = 0.9          # threshold for the pressing moment
W_P = 0.5              # pressure intensity threshold for the share weight w (paper Sec. 2.5)
WIN_MS = 5000          # input window and label window
NF = 10                # number of input frames
NA = 23                # nodes = 11 of the pressing team + 11 of the team in possession + ball
NCH = 18               # number of continuous and binary channels (the 19th, event type, is stored separately)

# maximum values from config.py of the public code
MAXV_P, MAXA_P, MAXV_B, MAXA_B = 12.0, 6.0, 28.0, 13.5


def tti(p1, v1, p2, v2):
    """Time for p1 to reach p2 (its position 1 s later). p1 [...,n,2], p2 [...,m,2] -> [..., m, n]. (same as press_lib)"""
    d2 = p2 + v2
    v = d2[..., :, None, :] - p1[..., None, :, :]
    um = np.linalg.norm(v1, axis=-1)[..., None, :]
    vm = np.linalg.norm(v, axis=-1)
    cos = np.sum(v1[..., None, :, :] * v, -1) / (um * vm + 1e-10)
    ang = np.arccos(np.clip(cos, -1, 1))
    rr = p1 + v1 * RT
    dd = d2[..., :, None, :] - rr[..., None, :, :]
    return um * ang / np.pi + RT + np.linalg.norm(dd, axis=-1) / VMAX


def prob(t):
    return 1.0 / (1.0 + np.exp(np.clip(-np.pi / np.sqrt(3.0) / SIGMA * (TH - t), -700, 700)))


def pi_one_def(dp, dv, cp, cv, bp, bv):
    """One defender -> ball carrier, pressure intensity per frame (paper direction). All [K, 2] -> [K].
    Uses the sooner of reaching the ball carrier or the ball (= the larger probability); 0 for defenders below 2 m/s; 0 if the defender position is missing."""
    dp0 = np.nan_to_num(dp)[:, None, :]; dv0 = np.nan_to_num(dv)[:, None, :]
    t_car = tti(dp0, dv0, cp[:, None, :], np.nan_to_num(cv)[:, None, :])[:, 0, 0]
    t_ball = tti(dp0, dv0, bp[:, None, :], np.nan_to_num(bv)[:, None, :])[:, 0, 0]
    p = prob(np.minimum(t_car, t_ball))
    p[np.linalg.norm(np.nan_to_num(dv), axis=-1) < SPEED_MIN] = 0.0
    p[np.isnan(dp[:, 0])] = 0.0
    return p


def pi_matrix(dP, dV, aP, aV, ci, bp, bv):
    """Pressure intensity of n_d defenders x n_a attackers in one frame (paper direction). dP,dV [n_d,2], aP,aV [n_a,2], ci = index of the ball carrier.
    Returns p [n_a, n_d]: the ball carrier's entry uses the sooner of reaching him or the ball. 0 for defenders below 2 m/s, 0 if missing (same as pp_share.w_all)."""
    okd = ~np.isnan(dP[:, 0]); oka = ~np.isnan(aP[:, 0])
    dv = np.nan_to_num(dV)
    t = tti(np.nan_to_num(dP), dv, np.nan_to_num(aP), np.nan_to_num(aV))          # [n_a, n_d]
    tb = tti(np.nan_to_num(dP), dv, bp[None], np.nan_to_num(bv)[None])[0]          # [n_d]
    t[ci] = np.minimum(t[ci], tb)
    p = prob(t)
    p[:, np.linalg.norm(dv, axis=-1) < SPEED_MIN] = 0.0
    p[:, ~okd] = 0.0; p[~oka, :] = 0.0
    return p


def credit_weights(p):
    """Paper Sec. 2.5: w_a = Σ_o p_ao (p_ao > 0.5). p [n_a, n_d] -> [n_d]."""
    return np.where(p > W_P, p, 0.0).sum(0)


# ── raw data ─────────────────────────────────────────────────────────────
def match_dir(league, season, mid) -> Path:
    return RAW / league / str(season) / "match" / str(mid)


def pitch(league, season, mid):
    """Same as trk_frames.pitch: pitch size from info.json in the v1 tree, else 105 x 68."""
    f = V1_TREE / LG1[league] / str(season) / "match" / str(mid) / "info.json"
    try:
        v = json.load(open(f))["result"]["venue"]; return float(v["ground_width"]), float(v["ground_height"]), True
    except Exception:
        return 105.0, 68.0, False


def events_raw(md: Path) -> pd.DataFrame:
    """Same as detect.events_of: (period_id, t ms, team, type, outcome, sub)."""
    ev = json.load(open(md / "event_data.json"))["data"]
    rows = []
    for e in ev:
        for it in e.get("events", []):
            pr = it.get("property") or {}
            rows.append((int(e["period_order"]) + 1, int(e["event_time"]), str(e.get("team_id")), it.get("event_type"),
                         str(pr.get("outcome")), str(pr.get("type"))))
    return pd.DataFrame(rows, columns=["period_id", "t", "team", "type", "outcome", "sub"])


SUCCESS_TYPES = {"recovery", "interception", "cross", "shot"}
SETPIECE_OK = {"throwIn", "goalKick", "cornerKick", "freeKick"}


def gain_mask(ev: pd.DataFrame) -> np.ndarray:
    """detect.is_gain, vectorized: actions that mean gaining the ball."""
    ty = ev["type"].astype(str).to_numpy(); oc = ev["outcome"].to_numpy(); sb = ev["sub"].to_numpy()
    return (np.isin(ty, list(SUCCESS_TYPES)) | (np.isin(ty, ["pass", "takeOn"]) & (oc == "success"))
            | ((ty == "setPiece") & np.isin(sb, list(SETPIECE_OK))))


def _smooth(P, win, poly, vmax):
    """P [F, n, 2] (may contain nan) -> time derivative, then smoothing. Per contiguous run; values above vmax are interpolated (same as load_raw._smooth_vel)."""
    V = np.full_like(P, np.nan)
    F, n, _ = P.shape
    for j in range(n):
        ok = ~np.isnan(P[:, j, 0])
        if ok.sum() < win + 2:
            continue
        idx = np.where(ok)[0]
        breaks = np.where(np.diff(idx) > 1)[0]
        for seg in np.split(idx, breaks + 1):
            if len(seg) < win + 2:
                continue
            x = P[seg, j]
            v = np.vstack([x[1:2] - x[0:1], np.diff(x, axis=0)]) / (DT_MS / 1000)
            sp = np.linalg.norm(v, axis=1)
            bad = sp > vmax
            if bad.any() and (~bad).sum() > 2:
                for c in range(2):
                    v[bad, c] = np.interp(np.where(bad)[0], np.where(~bad)[0], v[~bad, c])
            for c in range(2):
                v[:, c] = savgol_filter(v[:, c], win, poly)
            V[seg, j] = v
    return V


def load_match(league, season, mid):
    """Raw tracking -> 25 Hz arrays + the 10 Hz frame table of the earlier pipeline.
    Returns a dict
      F, po[F], ts[F] (ms, match clock), state[F] (str), alive[F]
      ball_p, ball_v, ball_a [F,2]
      teams: {team_id(int): dict(ids[list int], P, V, A [F,n,2], gk[n] bool)}
      home, away, own[F] (team id, -1 none), car_team[F], car_j[F] (index within that team, -1 none)
      fr10: DataFrame(period_order, frame_index, match_time) in the order of frames() of the earlier pipeline (defines the detection frame number f)
      sign: {(period_order, team): ±1} +1 if that team attacks toward +x in raw-data coordinates (same rule as frames() of the earlier pipeline)
      L, W, venue_ok, raw (10 Hz rows: period_order, frame_index, player_id, x, y in raw-data 0–1 units)
    """
    md = match_dir(league, season, mid)
    t = pq.read_table(md / "tracking.parquet", columns=["period_order", "frame_index", "match_time", "ball_state", "player_id", "x", "y"]).to_pandas()
    lu = json.load(open(md / "lineup.json"))["data"][0]
    home, away = int(lu["home_team_id"]), int(lu["away_team_id"])
    meta = {int(p["player_id"]): (int(p["team_id"]), p.get("position_name") == "GK") for p in lu["lineup"]}
    L, W, venue_ok = pitch(league, season, mid)

    # 10 Hz frame table of the earlier pipeline (same order as trk_frames.frames) + attacking direction
    t10 = t[(t.frame_index % 3) == 0]
    fr10 = (t10.drop_duplicates(["period_order", "frame_index"])[["period_order", "frame_index", "match_time"]]
            .sort_values(["period_order", "match_time", "frame_index"]).reset_index(drop=True))
    P10 = t10[t10.player_id != 0][["period_order", "frame_index", "player_id", "x", "y"]].copy()
    P10["team"] = P10.player_id.map(lambda p: meta.get(int(p), (-1, False))[0]).astype(int)
    P10["gk"] = P10.player_id.map(lambda p: meta.get(int(p), (-1, False))[1]).astype(bool)
    P10 = P10[P10.team > 0]
    sign = {}
    for (po, tm), g in P10.groupby(["period_order", "team"]):
        gx = (g.x[g.gk].mean() if g.gk.any() else g.x.mean()) / 1e4
        sign[(int(po), int(tm))] = 1 if gx < 0.5 else -1

    # 25 Hz grid (same as load_raw)
    pers = []
    for po, g in t.groupby("period_order", sort=True):
        g = g.sort_values("match_time")
        t0, t1 = int(g.match_time.min()), int(g.match_time.max())
        grid = np.arange(t0 - t0 % DT_MS + DT_MS, t1 + 1, DT_MS)
        fr = g.drop_duplicates("match_time")[["match_time", "ball_state"]]
        k = np.searchsorted(fr.match_time.values, grid, side="right") - 1
        state = fr.ball_state.astype(str).values[np.clip(k, 0, len(fr) - 1)]
        objs = {}
        for pid, h in g.groupby("player_id"):
            h = h.drop_duplicates("match_time")
            mt = h.match_time.values.astype(float)
            x = h.x.values / 1e4 * 105 - 52.5
            y = h.y.values / 1e4 * 68 - 34
            xi = np.interp(grid, mt, x, left=np.nan, right=np.nan)
            yi = np.interp(grid, mt, y, left=np.nan, right=np.nan)
            j = np.searchsorted(mt, grid)
            near = np.minimum(np.abs(mt[np.clip(j, 0, len(mt) - 1)] - grid), np.abs(mt[np.clip(j - 1, 0, len(mt) - 1)] - grid))
            gap = near > 200
            xi[gap] = np.nan; yi[gap] = np.nan
            objs[int(pid)] = np.stack([xi, yi], -1).astype(np.float32)
        pers.append(dict(po=int(po), grid=grid, state=state, objs=objs))
    F = sum(len(p["grid"]) for p in pers)
    po_arr = np.concatenate([[p["po"]] * len(p["grid"]) for p in pers]).astype(np.int8)
    ts = np.concatenate([p["grid"] for p in pers]).astype(np.int64)
    state = np.concatenate([p["state"] for p in pers])
    off = {}; o = 0
    for p in pers:
        off[p["po"]] = (o, len(p["grid"]), int(p["grid"][0])); o += len(p["grid"])

    def stack(ids):
        P = np.full((F, len(ids), 2), np.nan, np.float32)
        for j, pid in enumerate(ids):
            for p in pers:
                if pid in p["objs"]:
                    s, n, _ = off[p["po"]]; P[s:s + n, j] = p["objs"][pid]
        return P

    def kin(P, win, vmax, amax):
        V = np.full_like(P, np.nan); A = np.full_like(P, np.nan)
        for p in pers:
            s, n, _ = off[p["po"]]
            V[s:s + n] = _smooth(P[s:s + n], win, 1, vmax)
            A[s:s + n] = _smooth(V[s:s + n], win, 1, amax)
        return V, A

    ball_p = stack([0])[:, 0]
    bv, ba = kin(ball_p[:, None, :], 3, MAXV_B, MAXA_B)
    teams = {}
    pids = sorted({pid for p in pers for pid in p["objs"] if pid != 0})
    for tm in (home, away):
        ids = [pid for pid in pids if meta.get(pid, (-1, False))[0] == tm]
        P = stack(ids)
        V, A = kin(P, 7, MAXV_P, MAXA_P)
        teams[tm] = dict(ids=ids, P=P, V=V, A=A, gk=np.array([meta[i][1] for i in ids], bool))

    # team and player in possession (same rule as load_raw, vectorized): if a team has the ball, that team's player closest to the ball (within 25 m);
    # if neutral, the closest player of either team (within 25 m) and his team
    own = np.where(state == "home", home, np.where(state == "away", away, -1)).astype(np.int64)
    neutral = state == "neutral"
    dmin = {}; jmin = {}
    for tm in (home, away):
        d = np.linalg.norm(teams[tm]["P"] - ball_p[:, None, :], axis=-1)
        d = np.where(np.isnan(d), np.inf, d)
        if d.shape[1] == 0:
            dmin[tm] = np.full(F, np.inf); jmin[tm] = np.full(F, -1); continue
        jmin[tm] = d.argmin(1); dmin[tm] = d[np.arange(F), jmin[tm]]
    car_team = np.full(F, -1, np.int64); car_j = np.full(F, -1, np.int64)
    bok = ~np.isnan(ball_p[:, 0])
    for tm in (home, away):
        m = bok & (own == tm) & (dmin[tm] < 25)
        car_team[m] = tm; car_j[m] = jmin[tm][m]
    hb = dmin[home] <= dmin[away]
    best_t = np.where(hb, home, away); best_d = np.where(hb, dmin[home], dmin[away]); best_j = np.where(hb, jmin[home], jmin[away])
    m = bok & neutral & (best_d < 25)
    car_team[m] = best_t[m]; car_j[m] = best_j[m]; own[m] = best_t[m]
    own[neutral & ~m] = -1
    alive = np.isin(state, ["home", "away", "neutral"])
    return dict(F=F, po=po_arr, ts=ts, state=state, alive=alive, off=off, ball_p=ball_p, ball_v=bv[:, 0], ball_a=ba[:, 0],
                teams=teams, home=home, away=away, own=own, car_team=car_team, car_j=car_j,
                fr10=fr10, sign=sign, L=L, W=W, venue_ok=venue_ok, raw10=P10[["period_order", "frame_index", "player_id", "x", "y"]])


def k25(G, po, mt):
    """(period_order, match_time ms) -> 25 Hz index (nearest grid point within that period)."""
    s, n, g0 = G["off"][int(po)]
    i = np.clip(np.rint((np.asarray(mt, float) - g0) / DT_MS).astype(np.int64), 0, n - 1)
    return s + i


# ── input features (_generate_features of the public code + normalization) ─────────────────────
GOAL = np.array([52.5, 0.0])
CH = ["x", "y", "vx", "vy", "v", "ax", "ay", "a", "is_teammate", "is_goalkeeper", "distance_to_goal", "sin_angle_to_goal",
      "cos_angle_to_goal", "distance_to_ball", "sin_angle_to_ball", "cos_angle_to_ball", "cos_velocity_angle", "sin_velocity_angle"]


def raw_features(pos, vel, acc, team_is_att, is_gk, present, ball_idx, car_idx):
    """One frame. pos/vel/acc [23,2] (flipped so that the pressing team attacks toward +x, 0 if missing), team_is_att [23] (team in possession 1, pressing team 0, ball -1),
    is_gk [23], present [23], car_idx = node index of the ball carrier (-1 if none) -> [23, 18] raw values (same as the public code).
    Without ball or ball carrier the derived features (9–17) are 0. Missing nodes are all 0."""
    f = np.zeros((NA, NCH), np.float64)
    v = np.linalg.norm(vel, axis=-1); a = np.linalg.norm(acc, axis=-1)
    isb = np.arange(NA) == ball_idx
    f[:, 0:2] = pos; f[:, 2:4] = vel; f[:, 5:7] = acc
    f[:, 4] = np.minimum(v, np.where(isb, MAXV_B, MAXV_P)); f[:, 7] = np.minimum(a, np.where(isb, MAXA_B, MAXA_P))
    if car_idx >= 0:
        car_team = team_is_att[car_idx]
        f[:, 8] = ((team_is_att == car_team) & ~isb).astype(float)
        f[:, 9] = is_gk.astype(float)
        vg = GOAL - pos; f[:, 10] = np.linalg.norm(vg, axis=1); ag = np.arctan2(vg[:, 1], vg[:, 0])
        f[:, 11] = np.sin(ag); f[:, 12] = np.cos(ag)
        vb = pos[ball_idx] - pos; f[:, 13] = np.linalg.norm(vb, axis=1); ab = np.arctan2(vb[:, 1], vb[:, 0])
        f[:, 14] = np.sin(ab); f[:, 15] = np.cos(ab)
        cv = vel[car_idx]; den = np.linalg.norm(vel, axis=1) * np.linalg.norm(cv) + 1e-8
        f[:, 16] = np.clip((vel * cv).sum(1) / den, -1, 1)
        f[:, 17] = np.clip((vel[:, 0] * cv[1] - vel[:, 1] * cv[0]) / den, -1, 1)
    f[~present] = 0.0
    return f


_LO = np.array([-52.5, -34, -MAXV_P, -MAXV_P, 0, -MAXA_P, -MAXA_P, 0, 0, 0, 0, -1, -1, 0, -1, -1, -1, -1], float)
_HI = np.array([52.5, 34, MAXV_P, MAXV_P, MAXV_P, MAXA_P, MAXA_P, MAXA_P, 1, 1, 110, 1, 1, 125, 1, 1, 1, 1], float)
_LO_B = _LO.copy(); _HI_B = _HI.copy()
_LO_B[2:8] = [-MAXV_B, -MAXV_B, 0, -MAXA_B, -MAXA_B, 0]; _HI_B[2:8] = [MAXV_B, MAXV_B, MAXV_B, MAXA_B, MAXA_B, MAXA_B]
_CAT = np.array([8, 9])


def normalize(f, ball_idx):
    """_normalize_features of the public code: min-max with separate maxima for players and ball; binary channels (8, 9) unchanged. f [..., 23, 18]."""
    out = (f - _LO) / (_HI - _LO)
    out[..., ball_idx, :] = (f[..., ball_idx, :] - _LO_B) / (_HI_B - _LO_B)
    out[..., _CAT] = f[..., _CAT]
    return out
