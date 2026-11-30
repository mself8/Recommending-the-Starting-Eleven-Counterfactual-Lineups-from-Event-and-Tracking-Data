"""Part 1: build the 'action unit table' of the event rows (E01–E38) and the goalkeeper rows (G01–G05), one match at a time.

Sources
  SPADL   a copy of the converter of the earlier pipeline (vendor/.../bepro.py; the actions are the same as in the original, only raw-record markers are added) is run on the v1-format tree.
          It is joined to the stored season-rule VAEP (vaep_all/vaep_oof.parquet) on (game_id, action_id); type, result, time and player are checked to match for every match.
  v2 raw data  new_raw event_data.json: E38 dispossessed (turnoverLost alone)

Player IDs: player_id = canonical ID of the earlier pipeline (same ID space as vaep_all/players.csv = v1 IDs after pid_merge). api_pid = v2 ID (new_raw, tracking).
  Per match, the raw v1 IDs, canonical IDs and v2 IDs are linked by (team, shirt number) (roster). This is the same way the earlier pipeline linked tracking IDs to its canonical IDs.

Row assignment (detail keys of config.ROWS)
  pass(0)            pass_{f|l|b}{s|L}_{1|0}: attacking-direction dx ≥ 10 m forward, ≤ −10 m backward, otherwise lateral · length ≥ 30 m long pass (build_refined.py of the earlier pipeline). A missing end point = start point. Offside counts as failed
  cross·throw_in·goalkick·corner_*·freekick_*   {type}_{1|0}
  take_on            take_on_{1|0}         dribble  carry          foul  foul         clearance  clearance
  tackle·interception  sweep_{DLS result} (G04, G05) if the record has Defensive Line Support, otherwise tackle_/interception_{1|0}
  shot               shot_head (bodypart head) · shot_foot      shot_freekick   shot_penalty (put into no row)
  bad_touch          result owngoal -> own_goal (E37), otherwise -> bad_touch (E27)
  keeper_claim       aerial_1 (G02)        a failed Aerial Clearance in the record (non_action in the converter) -> aerial_0 (G03, no VAEP)
  keeper_save·keeper_punch  not counted as rows. First value of G01 (attached to the linked shot on target)
  reception          if the action after a successful pass, cross, free kick or corner kick is by another player of the same team (same half), it is that player's reception. Location and time = start of the next action (build_refined.py of the earlier pipeline)
  G01                shots on target that are not penalties (Goal, On Target, Keeper Rush-Out). Keeper = owner of the opponent's save action within 5 s, otherwise the owner of Goal Conceded within 10 s; if neither exists, the shot is dropped
  recovery (E34)     Recovery records of the v1 raw data (copied from the v2 recovery). A record that became non_action -> recovery. A record that became a carry (Step-in) -> removed from the carries, recovery.
                     A record that became another SPADL action (pass etc.): config.RECOVERY_WITH_ACTION ('skip' = only in that action's row, 'count' = also counted as a recovery). Location = record location
  E38                v2 records with turnoverLost and without pass, cross, mistake, takeOn, shot or clearance.
                     If config.DISPOSSESSED_DROP_OVERLAP, records that overlap a SPADL action (other row) of the same player, half and time (±0.01 s) are dropped as well
  E39–E44 duels      v2 duel: aerialDuel, groundDuel, looseBallDuel × success (won), fail (lost). Duels without a result are not counted
  E45·E46 blocks     v2 block: blockPass, blockCross, others -> E45, blockShot -> E46
                     if a duel or block is the same record as an action of another row: config.DUEL_BLOCK_WITH_ACTION ('count' = count both)

Time: period (1, 2) + seconds t elapsed within that half.
Coordinates: (x, y) of every unit in metres in 'the attacking direction of the unit's owner team' (SPADL 105 × 68). The flip for defending phases is done in assemble.
"""
from __future__ import annotations
import json, sys, warnings
from functools import lru_cache
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "vendor")); sys.path.insert(0, str(HERE))
import config as CFG  # noqa: E402

warnings.filterwarnings("ignore", category=FutureWarning)
SP_L, SP_W = 105.0, 68.0
TYPE = {n: i for i, n in enumerate(["pass", "cross", "throw_in", "freekick_crossed", "freekick_short", "corner_crossed", "corner_short",
                                    "take_on", "foul", "tackle", "interception", "shot", "shot_penalty", "shot_freekick", "keeper_save",
                                    "keeper_claim", "keeper_punch", "keeper_pick_up", "clearance", "bad_touch", "non_action", "dribble", "goalkick"])}
INV = {v: k for k, v in TYPE.items()}
ON_TARGET = {"Goal", "On Target", "Keeper Rush-Out"}
TOL_EXCL = {"pass", "cross", "mistake", "takeOn", "shot", "clearance"}   # E38: only if the same record has none of these


# ── Match info and player IDs ─────────────────────────────────────────────────
@lru_cache(maxsize=1)
def games() -> pd.DataFrame:
    g = pd.read_csv(CFG.VAEP_DIR / "games.csv")
    g["season"] = g.season.astype(int)
    return g.set_index("game_id", drop=False)


@lru_cache(maxsize=1)
def players_cid() -> pd.DataFrame:
    """vaep_all/players.csv: canonical ID, shirt number, starter flag, minutes in regular time (v1 play_time, definition of the earlier pipeline)."""
    return pd.read_csv(CFG.VAEP_DIR / "players.csv", usecols=["game_id", "team_id", "player_id", "jersey_number", "is_starter",
                                                               "starting_position_name", "minutes_played"])


@lru_cache(maxsize=1)
def pid_merge() -> dict:
    return {int(k): int(v) for k, v in json.load(open(CFG.A26 / "pid_merge.json")).items()}


def v1_dir(gid: int) -> Path:
    g = games().loc[gid]
    return CFG.V1_TREE / CFG.LG1[int(g.competition_id)] / str(int(g.season)) / "match" / str(gid)


def v2_dir(gid: int) -> Path:
    g = games().loc[gid]
    lg = "K-LEAGUE1" if int(g.competition_id) == 587 else "K-LEAGUE2"
    return CFG.NEW_RAW / lg / str(int(g.season)) / "match" / str(gid)


def roster(gid: int) -> pd.DataFrame:
    """Squad table of one match: team_id, shirt, player_id (canonical), pid_raw (raw v1), api_pid (v2), started, minutes, position."""
    a = players_cid(); a = a[a.game_id == gid].rename(columns={"jersey_number": "shirt", "is_starter": "started", "minutes_played": "minutes",
                                                                "starting_position_name": "position"})
    raw = pd.DataFrame([(p["player_id"], p["team_id"], p.get("back_number")) for p in json.load(open(v1_dir(gid) / "lineup.json"))["result"]],
                       columns=["pid_raw", "team_id", "shirt"])
    d2 = json.load(open(v2_dir(gid) / "lineup.json"))["data"][0]
    v2 = pd.DataFrame([(p["player_id"], p["team_id"], p.get("shirt_number")) for p in d2["lineup"]], columns=["api_pid", "team_id", "shirt"])
    for d in (raw, v2): d["shirt"] = pd.to_numeric(d.shirt, errors="coerce")
    R = a[["team_id", "shirt", "player_id", "started", "minutes", "position"]].copy()
    for d in (raw, v2):
        d = d.dropna(subset=["shirt"]); d = d[~d.duplicated(["team_id", "shirt"], keep=False)]
        R = R.merge(d, on=["team_id", "shirt"], how="left")
    R["match_id"] = gid
    return R


def id_maps(R: pd.DataFrame):
    r2c = {int(r.pid_raw): int(r.player_id) for r in R.dropna(subset=["pid_raw"]).itertuples()}
    a2c = {int(r.api_pid): int(r.player_id) for r in R.dropna(subset=["api_pid"]).itertuples()}
    c2a = {v: k for k, v in a2c.items()}
    return r2c, a2c, c2a


# ── SPADL + VAEP ─────────────────────────────────────────────────────
def spadl(gid: int):
    """Copy of the converter of the earlier pipeline -> (actions + raw-data markers, records that became non_action)."""
    from datatools.loaders.bepro import BeproLoader
    from datatools.representation.spadl.bepro import convert_to_actions
    g = games().loc[gid]
    L = BeproLoader(getter="local", root=Path(CFG.V1_TREE))
    L.game_info[gid] = (CFG.LG1[int(g.competition_id)], str(int(g.season)))
    A, D = convert_to_actions(L.events(gid), L.sequences(gid), home_team_id=int(g.home_team_id),
                              xy_fidelity_version=2, shot_fidelity_version=2, return_dropped=True)
    return A.sort_values("action_id").reset_index(drop=True), D


def vaep(gid: int, V: pd.DataFrame | None = None) -> pd.DataFrame:
    if V is None:
        V = pd.read_parquet(CFG.VAEP_DIR / "vaep_oof.parquet", filters=[("game_id", "==", gid)])
    return V[V.game_id == gid].sort_values("action_id").reset_index(drop=True)


def attach_vaep(A: pd.DataFrame, V: pd.DataFrame) -> pd.DataFrame:
    """Attach the stored VAEP. Raises if any of row count, type, result, half, time or player differs."""
    if len(A) != len(V):
        raise ValueError(f"VAEP 행 수 불일치 {len(A)} vs {len(V)}")
    for c in ("action_id", "type_id", "result_id", "period_id"):
        if not (A[c].to_numpy() == V[c].to_numpy()).all():
            raise ValueError(f"VAEP 정렬 불일치: {c}")
    if not np.allclose(A.time_seconds.to_numpy(float), V.time_seconds.to_numpy(float), atol=1e-6):
        raise ValueError("VAEP 정렬 불일치: time_seconds")
    pa, pv = A.player_id.to_numpy(float), V.player_id.to_numpy(float)
    if not ((pa == pv) | (np.isnan(pa) & np.isnan(pv))).all():
        raise ValueError("VAEP 정렬 불일치: player_id")
    A = A.copy()
    for c in ("vaep_value", "offensive_value", "defensive_value"):
        A[c] = V[c].to_numpy(float)
    return A


def own_frame(df: pd.DataFrame, home: int, cols=(("start_x", "start_y"), ("end_x", "end_y"))) -> pd.DataFrame:
    """SPADL (home team +x) -> attacking direction of the acting team (+x)."""
    away = df.team_id.astype(float).to_numpy() != float(home)
    out = {}
    for cx, cy in cols:
        x = df[cx].to_numpy(float); y = df[cy].to_numpy(float)
        out[cx + "_o"] = np.where(away, SP_L - x, x); out[cy + "_o"] = np.where(away, SP_W - y, y)
    return df.assign(**out)


def classify(A: pd.DataFrame) -> np.ndarray:
    ty = A.type_id.to_numpy(int); ok = (A.result_id.to_numpy(int) == 1).astype(int); rs = A.result_id.to_numpy(int)
    sx, sy = A.start_x_o.to_numpy(float), A.start_y_o.to_numpy(float)
    ex = np.where(np.isfinite(A.end_x_o.to_numpy(float)), A.end_x_o.to_numpy(float), sx)
    ey = np.where(np.isfinite(A.end_y_o.to_numpy(float)), A.end_y_o.to_numpy(float), sy)
    dx = ex - sx; dist = np.hypot(ex - sx, ey - sy)
    dirn = np.where(dx >= CFG.PASS_DIR_M, "f", np.where(dx <= -CFG.PASS_DIR_M, "b", "l")); leng = np.where(dist >= CFG.PASS_LONG_M, "L", "s")
    dls = A.ssac_dls.to_numpy(object); bp = A.bodypart_id.to_numpy(int)
    keys = np.empty(len(A), dtype=object)
    for i in range(len(A)):
        t = ty[i]; n = INV.get(t, "non_action")
        if t == TYPE["pass"]: k = f"pass_{dirn[i]}{leng[i]}_{ok[i]}"
        elif t in (TYPE["cross"], TYPE["throw_in"], TYPE["goalkick"], TYPE["corner_short"], TYPE["freekick_short"],
                   TYPE["corner_crossed"], TYPE["freekick_crossed"], TYPE["take_on"]): k = f"{n}_{ok[i]}"
        elif t in (TYPE["tackle"], TYPE["interception"]):
            k = (f"sweep_{int(dls[i] == 'Successful')}" if isinstance(dls[i], str) else f"{n}_{ok[i]}")
        elif t == TYPE["shot"]: k = "shot_head" if bp[i] in (1, 3) else "shot_foot"
        elif t == TYPE["bad_touch"]: k = "own_goal" if rs[i] == 3 else "bad_touch"
        elif t == TYPE["dribble"]: k = "carry"
        elif t == TYPE["keeper_claim"]: k = "aerial_1"
        elif t in (TYPE["foul"], TYPE["clearance"], TYPE["shot_penalty"], TYPE["shot_freekick"], TYPE["keeper_save"],
                   TYPE["keeper_punch"], TYPE["keeper_pick_up"]): k = n
        else: k = f"other_{n}"
        keys[i] = k
    return keys


def _eid(s):
    """Raw event ID (Python int, around 1e18 in 2026) -> pandas Int64 (keeps the precision)."""
    return pd.array([int(v) if v is not None and v == v else None for v in s], dtype="Int64")


def receives(A: pd.DataFrame) -> pd.DataFrame:
    """Reception as in build_refined.py of the earlier pipeline: if the action b after a successful pass, cross, free kick or corner kick a is by another player of the same team -> b's player receives (at b's start location and time)."""
    ty = A.type_id.to_numpy(int); rs = A.result_id.to_numpy(int); tm = A.team_id.to_numpy(float); pl = A.player_id.to_numpy(float)
    per = A.period_id.to_numpy(int)
    i = np.flatnonzero(np.isin(ty[:-1], list(CFG.RECV_FROM)) & (rs[:-1] == 1) & (tm[1:] == tm[:-1]) & (pl[1:] != pl[:-1])
                       & np.isfinite(pl[1:]) & (per[1:] == per[:-1]))
    j = i + 1
    return pd.DataFrame(dict(src="recv", action_id=A.action_id.to_numpy()[j], from_action=A.action_id.to_numpy()[i],
                             pid_raw=pl[j], team_id=tm[j], period=per[j], t=A.time_seconds.to_numpy(float)[j],
                             x=A.start_x_o.to_numpy()[j], y=A.start_y_o.to_numpy()[j], key="receive", vaep=np.nan))


def shots_faced(A: pd.DataFrame, D: pd.DataFrame, home: int, away: int) -> tuple[pd.DataFrame, dict]:
    """G01: one unit per non-penalty shot on target (count 0). First value = VAEP of the linked save action. Keeper attribution as described for G01 in the module docstring."""
    S = A[A.type_id.isin([TYPE["shot"], TYPE["shot_freekick"]]) & A.ssac_shot_out.isin(list(ON_TARGET))]
    K = A[A.type_id.isin([TYPE["keeper_save"], TYPE["keeper_punch"]])]
    GC = D[D.ssac_types.str.contains("Goal Conceded", na=False)]
    used = set(); rows = []; qa = dict(on_target=len(S), linked_save=0, linked_goal=0, unattributed=0)
    for r in S.itertuples():
        kp, val, how, said = None, 0.0, None, -1
        m = np.flatnonzero((K.team_id.to_numpy(float) != r.team_id) & (K.period_id.to_numpy() == r.period_id)
                           & (K.time_seconds.to_numpy(float) >= r.time_seconds) & (K.time_seconds.to_numpy(float) <= r.time_seconds + 5.0))
        m = [k for k in m if int(K.action_id.iloc[k]) not in used]
        if m:
            k = m[0]; kp = K.player_id.iloc[k]; val = float(K.vaep_value.iloc[k]); said = int(K.action_id.iloc[k]); used.add(said); how = "save"
        elif len(GC):
            m2 = np.flatnonzero((GC.team_id.to_numpy(float) != r.team_id) & (GC.period_id.to_numpy() == r.period_id)
                                & (GC.time_seconds.to_numpy(float) >= r.time_seconds - 0.5) & (GC.time_seconds.to_numpy(float) <= r.time_seconds + 10.0))
            if len(m2): kp = GC.player_id.iloc[m2[0]]; how = "goal"
        if kp is None or not np.isfinite(kp):
            qa["unattributed"] += 1; continue
        qa["linked_save" if how == "save" else "linked_goal"] += 1
        # coordinates in the keeper team's attacking direction = the shooter-direction coordinates flipped. In a defending phase assemble flips them back, so the zone is in the shooter's attacking direction
        rows.append(dict(src="gk_shot", action_id=int(r.action_id), from_action=said, pid_raw=float(kp),
                         team_id=float(away if float(r.team_id) == home else home), period=int(r.period_id), t=float(r.time_seconds),
                         x=SP_L - r.start_x_o, y=SP_W - r.start_y_o, key="gk_shot_faced", vaep=val, shot_out=r.ssac_shot_out,
                         event_id=r.original_event_id))
    qa["saves_total"] = len(K); qa["saves_unlinked"] = len(K) - len(used)
    return pd.DataFrame(rows), qa


def aerial_fail(D: pd.DataFrame, home: int) -> pd.DataFrame:
    F = D[(D.ssac_ac == "Unsuccessful") & D.player_id.notna()]
    F = own_frame(F, home, cols=(("start_x", "start_y"),))
    return pd.DataFrame(dict(src="raw_v1", action_id=-1, from_action=-1, pid_raw=F.player_id.to_numpy(float), team_id=F.team_id.to_numpy(float),
                             period=F.period_id.to_numpy(int), t=F.time_seconds.to_numpy(float), x=F.start_x_o.to_numpy(float),
                             y=F.start_y_o.to_numpy(float), key="aerial_0", vaep=np.nan, raw_types=F.ssac_types.to_numpy(object),
                             event_id=F.original_event_id.to_numpy(object)))


def recoveries(A: pd.DataFrame, D: pd.DataFrame, home: int):
    """E34 recovery units and check counts. A is the SPADL action table with keys (here the key of Recovery records that became carries is changed to recovery)."""
    has = lambda df: df.ssac_types.astype(str).str.contains("Recovery", regex=False)
    ra = has(A); rd = has(D) & D.player_id.notna()
    moved = ra & (A.type_id == TYPE["dribble"])
    A.loc[moved, "key"] = "recovery"
    other = ra & ~moved
    qa = dict(rec_records=int(A.loc[ra, "original_event_id"].nunique() + rd.sum()), rec_nonaction=int(rd.sum()), rec_from_carry=int(moved.sum()),
              rec_with_action=int(A.loc[other, "original_event_id"].nunique()),
              rec_with_action_types="|".join(f"{k}:{v}" for k, v in A.loc[other, "type_id"].map(INV).value_counts().items()))
    F = own_frame(D[rd], home, cols=(("start_x", "start_y"),))
    U = pd.DataFrame(dict(src="raw_v1", action_id=-1, from_action=-1, pid_raw=F.player_id.to_numpy(float), team_id=F.team_id.to_numpy(float),
                          period=F.period_id.to_numpy(int), t=F.time_seconds.to_numpy(float), x=F.start_x_o.to_numpy(float), y=F.start_y_o.to_numpy(float),
                          key="recovery", vaep=np.nan, raw_types=F.ssac_types.to_numpy(object), event_id=F.original_event_id.to_numpy(object)))
    if CFG.RECOVERY_WITH_ACTION == "count" and other.any():
        O = A[other].drop_duplicates("original_event_id")
        U = pd.concat([U, pd.DataFrame(dict(src="raw_v1", action_id=O.action_id.to_numpy(), from_action=-1, pid_raw=O.player_id.to_numpy(float),
                                            team_id=O.team_id.to_numpy(float), period=O.period_id.to_numpy(int), t=O.time_seconds.to_numpy(float),
                                            x=O.start_x_o.to_numpy(float), y=O.start_y_o.to_numpy(float), key="recovery", vaep=np.nan,
                                            raw_types=O.ssac_types.to_numpy(object), event_id=O.original_event_id.to_numpy(object)))], ignore_index=True)
    qa["rec_units"] = len(U) + int(moved.sum())
    return U, qa


DUEL_KIND = {"aerialDuel": "aerial", "groundDuel": "ground", "looseBallDuel": "loose"}
BLOCK_KIND = {"blockPass": "block_pass", "blockCross": "block_cross", "blockShot": "block_shot"}


def v2_units(gid: int):
    """E38 (dispossessed), E39–E44 (duels) and E45–E46 (blocks) units from the v2 raw data. Coordinates in the attacking direction of the player's team (SPADL 105 × 68)."""
    ev = json.load(open(v2_dir(gid) / "event_data.json"))["data"]
    rows = []; qa = dict(duel_no_outcome=0, duel_other_type=0, block_others=0, v2_no_player_or_xy=0)
    for e in ev:
        ks = e.get("events") or []
        k = {x["event_type"] for x in ks}
        want_tol = "turnoverLost" in k and not (k & TOL_EXCL)
        if not (want_tol or "duel" in k or "block" in k): continue
        if not e.get("player_id") or e.get("x") is None:
            qa["v2_no_player_or_xy"] += 1; continue
        right = e.get("attack_direction") != "left"
        ax, ay = (e["x"], e["y"]) if right else (1.0 - e["x"], 1.0 - e["y"])
        p = int(e["period_order"]) + 1
        base = dict(src="raw_v2", action_id=-1, from_action=-1, api_pid=int(e["player_id"]), team_id=float(e["team_id"]), period=p,
                    t=e["event_time"] / 1000.0 - CFG.PERIOD_OFFSET.get(p, 0.0), x=ax * SP_L, y=ay * SP_W, vaep=np.nan,
                    raw_types="|".join(sorted(k)), rec_id=str(e["id"]))
        if want_tol: rows.append(dict(base, key="dispossessed"))
        for x in ks:
            pr = x.get("property") or {}
            if x["event_type"] == "duel":
                o = pr.get("outcome"); kind = DUEL_KIND.get(pr.get("type"))
                if o not in ("success", "fail"): qa["duel_no_outcome"] += 1; continue
                if kind is None: qa["duel_other_type"] += 1; continue
                rows.append(dict(base, key=f"duel_{kind}_{int(o == 'success')}"))
            elif x["event_type"] == "block":
                kind = BLOCK_KIND.get(pr.get("type"))
                if kind is None: qa["block_others"] += 1; kind = "block_others"
                rows.append(dict(base, key=kind))
    return pd.DataFrame(rows), qa


def link_same_record(V: pd.DataFrame, U: pd.DataFrame, tol: float = 0.01) -> np.ndarray:
    """For each V unit (v2), the detail keys of the U units with the same player and half and |Δt| ≤ tol ('' if none)."""
    out = np.full(len(V), "", dtype=object)
    if not len(V) or not len(U): return out
    g = {k: d for k, d in U.groupby(["player_id", "period"])}
    for i, r in enumerate(V.itertuples()):
        d = g.get((r.player_id, r.period))
        if d is None: continue
        m = d[(d.t - r.t).abs() <= tol]
        if len(m): out[i] = "|".join(sorted(set(m.key)))
    return out


def event_units(gid: int, V: pd.DataFrame | None = None, return_actions=False):
    """E and G unit table of one match. Columns: src, key, player_id (canonical), api_pid, pid_raw, team_id, period, t, x, y, L, W, count, vaep + check columns."""
    g = games().loc[gid]; home, away = int(g.home_team_id), int(g.away_team_id)
    A, D = spadl(gid)
    A = attach_vaep(A, vaep(gid, V))
    A = own_frame(A, home)
    A["key"] = classify(A)
    REC, qa_rec = recoveries(A, D, home)
    base = pd.DataFrame(dict(src="spadl", action_id=A.action_id.to_numpy(), from_action=-1, pid_raw=A.player_id.to_numpy(float),
                             team_id=A.team_id.to_numpy(float), period=A.period_id.to_numpy(int), t=A.time_seconds.to_numpy(float),
                             x=A.start_x_o.to_numpy(float), y=A.start_y_o.to_numpy(float), key=A.key.to_numpy(object),
                             vaep=A.vaep_value.to_numpy(float), raw_types=A.ssac_types.to_numpy(object), event_id=A.original_event_id.to_numpy(object)))
    R = receives(A)
    G1, qa_g1 = shots_faced(A, D, home, away)
    G3 = aerial_fail(D, home)
    U = pd.concat([base, R, G1, G3, REC], ignore_index=True)
    ros = roster(gid); r2c, a2c, c2a = id_maps(ros)
    pm = pid_merge()
    U["player_id"] = [r2c.get(int(p), pm.get(int(p), int(p))) if np.isfinite(p) else -1 for p in U.pid_raw.to_numpy(float)]
    U["api_pid"] = [c2a.get(int(p), -1) for p in U.player_id]
    V2, qa_v2 = v2_units(gid)
    if len(V2):
        V2["player_id"] = [a2c.get(int(p), -1) for p in V2.api_pid]; V2["pid_raw"] = np.nan
        # same record already in another row: look up SPADL actions (except reception units) and recovery units with the same player and time
        other = U[U.src.isin(["spadl", "raw_v1"]) & U.key.isin(list(CFG.KEY2ROW))]
        V2["same_record"] = link_same_record(V2, other)
        tol_ov = (V2.key == "dispossessed") & (V2.same_record != "")
        qa_v2["e38_overlap"] = int(tol_ov.sum())
        if CFG.DISPOSSESSED_DROP_OVERLAP: V2 = V2[~tol_ov]
        db = V2.key.str.startswith(("duel_", "block_"))
        ov = db & (V2.same_record != "")
        qa_v2["duel_block_units"] = int(db.sum()); qa_v2["duel_block_overlap"] = int(ov.sum())
        qa_v2["duel_block_overlap_rows"] = "|".join(f"{k}:{v}" for k, v in pd.Series(
            [CFG.ROW_IDS[CFG.KEY2ROW[k]] for x in V2.same_record[ov] for k in x.split("|") if k in CFG.KEY2ROW]).value_counts().items())
        # a duel or block and a dispossession in the same v2 record (both are v2 units)
        qa_v2["duel_block_with_e38_same_record"] = int(V2[db].rec_id.isin(set(V2[V2.key == "dispossessed"].rec_id)).sum())
        if CFG.DUEL_BLOCK_WITH_ACTION == "skip": V2 = V2[~ov]
        V2 = V2.drop(columns=["same_record"])
    U = pd.concat([U, V2], ignore_index=True)
    U["event_id"] = _eid(U.event_id) if "event_id" in U else pd.array([None] * len(U), dtype="Int64")
    U["count"] = 1.0; U["L"] = SP_L; U["W"] = SP_W
    U["match_id"] = gid; U["season"] = int(g.season)
    qa = dict(game_id=gid, n_actions=len(A), n_dropped=len(D), n_units=len(U),
              no_player=int((U.player_id < 0).sum()), no_player_raw_nan=int(U.pid_raw.isna().sum() - len(V2)),
              e38_no_player=int(((V2.key == "dispossessed") & (V2.player_id < 0)).sum()) if len(V2) else 0,
              v2_no_player=int((V2.player_id < 0).sum()) if len(V2) else 0, **{f"g01_{k}": v for k, v in qa_g1.items()}, **qa_rec, **qa_v2)
    if return_actions:
        return U, qa, A, D, ros
    return U, qa
