"""2026 season raw-data adapter: Bepro Data API v2 (new_raw) -> tree in the v1 format that the existing loaders read, plus a player-ID bridge.

Why it is needed
  The 2021-25 pipeline (SPADL, substitutions, cards, declared formation grid) reads the v1 responses in <LEGACY_ROOT>/raw-data
  ("result", event_types lists, coordinates oriented by each team's attacking direction). For 2026 there are only v2 responses
  ("data", events lists, absolute coordinates) in <RAW_ROOT>/new_raw.
  For 2024 and 2025 both formats exist for the same matches, so the conversion rules are matched match by match (--validate)
  and then applied to 2026.

Conversion rules (fixed by comparing v1 and v2 of the same 2025 matches)
  Coordinates  v2 (x, y) = absolute coordinates + attack_direction (of the event's team) -> attack-normalized (ax, ay) = (x, y) | (1−x, 1−y)
         v1 x = 1 − ay, v1 y = ax   (pass end points to_x, to_y use the same formula -> relative_event)   shot goal-mouth position goal_position -> ball_position as is
  Time   event_time unchanged (the second half starts at 2,700,000 ms), period_order 0/1/2/3 -> FIRST_HALF/SECOND_HALF/EXTRA_*
  Types  pass/cross -> Pass (cross flag), passReceived -> Pass Received, tackle cutoff -> Intervention, takeOnConceded -> failed Tackle
         (when the same event has no tackle, duel or DLS), shotMissed -> Low Quality Shot, shotHitGoalpost -> Off Target,
         shotSaveByForwardMovement -> Keeper Rush-Out, yellowCard/redCard -> Foul + card, changeIn/Out -> Substitution On/Off ...
         Derived events that exist only in v2 (running, pressure, transition, turnover*, entry, penetration, *Conceded, assist, ...) are dropped.
  Player ID  v2 player_id = root_player_id (person ID) in the v1 player json. To the canonical pid via
         B0 join on (match, team, jersey number) for the same 2024-25 matches (checked 1:1) -> B1 root_player_id of the v1 player json -> B2 name bridge
         (T1-T3 of person_bridge_2026 + GK safeguard + support from one of team continuity, jersey number or position group; candidates are only earlier players without a v2 pid in 2024-25; the T4 fuzzy transliteration match is left out because it made wrong links) -> the rest = new (v2 pid as is,
         +9,000,000 when the number collides with the 2021-25 space, to keep the key encoding gid·10^7+pid). The tree stores the **canonical pid directly** -> pid_bridge_2026 = pid_merge_2026 = {}.
  Minutes  v1 play_time = ms played in regular time (capped at 45 minutes per half). The v2 lineup playing_time includes added time, so
         min(playing_time, regular-time ms computed from substitution and sending-off events) (if one of them is 0, the other; a substitution within ±1 minute of half time counts as 45:00); agrees 99.9% in 2024-25.
  Pitch  v2 info has no pitch size, so ground_width and ground_height of the same venue name (venue in the 2021-25 v1 info.json) are used (105×68 if missing).

Outputs (OUT=$T26_OUT, default <UPSTREAM_ROOT>/t2425_2026)
  raw-data-2026/      2021-25 = links to <LEGACY_ROOT>/raw-data, 2026 = real files in the v1 format (2026 season added to league.json and season.json)
  pid_v2_canon_2026.json · pid_bridge_2026_tiers.csv · pid_bridge_2026.json({}) · pid_merge_2026.json({})
  games_2026_meta.csv (match, league, whether it is in match.json, tracking size)
Run
  python -m experiments.t2026_raw --validate [--limit N]   # build the 2025 v2->v1 tree in a scratch folder and compare it with the existing v1 results
  python -m experiments.t2026_raw --build
"""
from __future__ import annotations

import repo_paths as RP
import argparse, collections, glob, json, os, re, shutil, sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
NEW = Path(f"{RP.RAW}/new_raw")
LEGACY = Path(f"{RP.LEGACY_ROOT}/raw-data")
MAINOUT = Path(f"{RP.UPSTREAM}")
OUT = Path(os.environ.get("T26_OUT", str(MAINOUT / "t2425_2026")))
MAINV = Path(f"{RP.UPSTREAM_VAEP}/output")
LG = {"K-LEAGUE1": "KLEAGUE1", "K-LEAGUE2": "KLEAGUE2"}
CID = {"K-LEAGUE1": 587, "K-LEAGUE2": 588}
H = 2_700_000
OFF = 9_000_000          # offset for new 2026 pids that collide with the 2021-25 space; the keys (gid·10^7 + pid) of onball_vaep_event and of the earlier pipeline's feature builder need pid < 10^7, so this replaces the +10^7 of apply_kl_bridge
PERIOD = {0: "FIRST_HALF", 1: "SECOND_HALF", 2: "EXTRA_FIRST_HALF", 3: "EXTRA_SECOND_HALF"}

DROP = {"acceleration", "running", "pressure", "transition", "turnoverWon", "turnoverLost", "entry", "setPieceConceded",
        "shotConceded", "maxAcceleration", "maxSpeed", "minDeceleration", "run_behind", "assist", "penetration",
        "scoredByOpponentOwnGoal"}
OUTC = {"success": "Successful", "fail": "Unsuccessful"}
DUEL = {"aerialDuel": "Aerial", "groundDuel": "Ground", "looseBallDuel": "Loose Ball"}
SETP = {"throwIn": "Throw-In", "freeKick": "Freekick", "goalKick": "Goal Kick", "cornerKick": "Corner", "penaltyKick": "Penalty Kick"}
FOUL = {"foul": ("Foul", "Foul"), "foulWon": ("Foul Won", None), "handballFoul": ("Foul", "Handball Foul"), "throwInFoul": ("Foul", "Foul Throw")}
SHOT = {"shotOffTarget": "Off Target", "shotHitGoalpost": "Off Target", "shotOnTarget": "On Target", "shotBlocked": "Blocked",
        "goal": "Goal", "shotMissed": "Low Quality Shot", "shotSaveByForwardMovement": "Keeper Rush-Out"}
BODY = {"footRight": "Right Foot", "footLeft": "Left Foot", "header": "Head", "hands": "Hands", "upperBody": "Upper Body",
        "lowerBody": "Lower Body", "head": "Head", None: "Other"}
SIMPLE = {"passReceived": "Pass Received", "crossReceived": "Cross Received", "ballReceived": "Ball Received", "recovery": "Recovery",
          "interception": "Interception", "clearance": "Clearance", "block": "Block", "mistake": "Error", "offside": "Offside",
          "ownGoal": "Own Goal", "gkGoalConceded": "Goal Conceded", "hit": "Hit", "pause": "Pause", "stepIn": "Step-in"}


def jload(p):
    with open(p, encoding="utf-8") as f: return json.load(f)


def jdump(o, p):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f: json.dump(o, f, ensure_ascii=False)


def oid_int(h):
    """v2 event id (24-digit hex ObjectId) -> int64 (last 15 digits = 4.5 random bytes + counter). Uniqueness within a match is checked in build."""
    return int(str(h)[-15:], 16)


# ───────────────────────── events ─────────────────────────
def conv_types(evs):
    """v2 events list -> v1 event_types list."""
    kinds = {x["event_type"] for x in evs}
    out = []
    for x in evs:
        t = x["event_type"]; p = x.get("property") or {}
        if t in DROP: continue
        if t in ("pass", "cross"):
            out.append({"event_type": "Pass", "outcome": OUTC.get(p.get("outcome"), "Unsuccessful"), "cross": t == "cross",
                        "key_pass": bool(p.get("is_key_pass", False)), "assist": "assist" in kinds})
        elif t in SIMPLE: out.append({"event_type": SIMPLE[t]})
        elif t == "tackle":
            o = p.get("outcome")
            out.append({"event_type": "Intervention"} if o == "cutoff" else {"event_type": "Tackle", "outcome": OUTC.get(o, "Unsuccessful")})
        elif t == "takeOnConceded":
            if not (kinds & {"tackle", "duel", "defensiveLineSupport"}): out.append({"event_type": "Tackle", "outcome": "Unsuccessful"})
        elif t == "duel":
            out.append({"event_type": "Duel", "sub_event_type": DUEL.get(p.get("type"), "Ground"), "outcome": OUTC.get(p.get("outcome"), "Unsuccessful")})
        elif t == "setPiece": out.append({"event_type": "Set Piece", "sub_event_type": SETP.get(p.get("type"), p.get("type"))})
        elif t == "foul":
            a, b = FOUL.get(p.get("type"), ("Foul", "Foul"))
            out.append({"event_type": a, **({"sub_event_type": b} if b else {})})
        elif t == "yellowCard": out.append({"event_type": "Foul", "sub_event_type": "Yellow Card"})
        elif t == "redCard": out.append({"event_type": "Foul", "sub_event_type": "Red Card"})
        elif t == "shot":
            out.append({"event_type": "Shot", "outcome": SHOT.get(p.get("outcome"), "Off Target"), "body_part": BODY.get(p.get("body_part"), "Other")})
        elif t == "save":
            out.append({"event_type": "Save", "sub_event_type": "Catch" if p.get("type") == "catch" else "Parry", "body_part": BODY.get(p.get("body_part"), "Other")})
        elif t == "aerialClearance": out.append({"event_type": "Aerial Clearance", "outcome": OUTC.get(p.get("outcome"), "Successful")})
        elif t == "defensiveLineSupport":   # 4 cases (2026) have no outcome in v2 -> majority outcome (success); without it the converter raises and drops the match
            out.append({"event_type": "Defensive Line Support", "outcome": OUTC.get(p.get("outcome"), "Successful")})
        elif t == "takeOn":
            if p.get("outcome") in OUTC: out.append({"event_type": "Take-On", "outcome": OUTC[p["outcome"]]})
        elif t == "changeIn": out.append({"event_type": "Substitution", "sub_event_type": "On"})
        elif t == "changeOut": out.append({"event_type": "Substitution", "sub_event_type": "Off"})
    return out


def to_v1_xy(x, y, att):
    if x is None or y is None: return None, None
    ax, ay = (x, y) if att != "left" else (1.0 - x, 1.0 - y)
    return 1.0 - ay, ax


def conv_events(v2, pmap):
    """v2 event_data['data'] -> event list in the v1 format. pmap: v2 pid -> pid written to the tree."""
    out, ids = [], {}
    for e in v2:
        types = conv_types(e.get("events") or [])
        if not types: continue
        eid = oid_int(e["id"])
        if eid in ids:
            if ids[eid] == e["id"]: continue                    # exact duplicate row in the v2 response (same id); the v1 converter also removes duplicate ids
            raise ValueError(f"이벤트 id 충돌 {e['match_id']} {e['id']} {ids[eid]}")
        ids[eid] = e["id"]
        att = e.get("attack_direction")
        x, y = to_v1_xy(e.get("x"), e.get("y"), att)
        pid = e.get("player_id"); pid = pmap.get(int(pid), int(pid)) if pid is not None else None
        r = {"id": eid, "id_v2": e["id"], "event_period": PERIOD[int(e["period_order"])], "event_time": int(e["event_time"]),
             "match_id": int(e["match_id"]), "team_id": int(e["team_id"]) if e.get("team_id") is not None else None,
             "player_id": pid, "x": x, "y": y, "event_types": types, "attack_direction": att}
        if any(t["event_type"] == "Pass" for t in types) and e.get("to_x") is not None:
            rx, ry = to_v1_xy(e.get("to_x"), e.get("to_y"), att); tp = e.get("to_player_id")
            r["relative_event"] = {"id": None, "event_time": None, "player_id": pmap.get(int(tp), int(tp)) if tp is not None else None, "x": rx, "y": ry}
        if any(t["event_type"] == "Shot" for t in types) and e.get("goal_position_x") is not None:
            r["ball_position"] = {"x": e["goal_position_x"], "y": e["goal_position_y"]}
        out.append(r)
    return out


def conv_sequences(seq):
    return [{"start_time": int(s["start_time"]), "end_time": int(s["end_time"]), "team_id": s.get("team_id"),
             "event_period": PERIOD[int(s["period_order"])], "event_ids": [oid_int(i) for i in s.get("event_ids") or []]}
            for s in seq if s.get("event_ids")]


# ───────────────────────── minutes played ─────────────────────────
def _seg(a, b):
    return sum(max(0.0, min(b, hi) - max(a, lo)) for lo, hi in ((0, H), (H, 2 * H)))


def reg_ms(ev, starter):
    """Substitution and sending-off events (type, match ms, period_order) -> ms played in regular time (capped at 45 minutes per half)."""
    ev = sorted(ev, key=lambda z: (z[1], 0 if z[0] == "changeOut" else 1))
    on = 0 if starter else None; tot = 0.0
    for typ, t, po in ev:
        if po == 0 and t >= H - 60_000: t = H                # half-time substitution -> 45:00
        if po >= 1 and t < H: t = H
        if typ == "changeIn": on = t if on is None else on
        elif on is not None:
            tot += _seg(on, t); on = None
    if on is not None: tot += _seg(on, 10 ** 12)
    return tot


def play_ms(ptime, reg):
    ptime = float(ptime or 0)
    if ptime > 0 and reg > 0: return min(ptime, reg)
    if ptime > 0: return min(ptime, 2 * H)
    return reg


def sub_events(v2):
    out = collections.defaultdict(list)
    for e in v2:
        if e.get("player_id") is None: continue
        for x in e.get("events") or []:
            if x["event_type"] in ("changeIn", "changeOut", "redCard"):
                out[int(e["player_id"])].append((x["event_type"], int(e["event_time"]), int(e["period_order"])))
    return out


# ───────────────────────── pitch size ─────────────────────────
def venue_dims():
    """Venue name in the v1 info.json (2021-25) -> most common (width, height); home team -> most common (fallback when the name is missing)."""
    by_name = collections.defaultdict(collections.Counter); by_home = collections.defaultdict(collections.Counter)
    for f in glob.glob(str(LEGACY / "KLEAGUE*/*/match/*/info.json")):
        try: r = jload(f)["result"]
        except Exception: continue
        v = r.get("venue") or {}
        if isinstance(v, dict) and v.get("ground_width"):
            k = (float(v["ground_width"]), float(v["ground_height"]))
            by_name[str(v.get("display_name") or "").replace(" ", "")][k] += 1; by_home[int(r["home_team"]["id"])][k] += 1
    return {n: c.most_common(1)[0][0] for n, c in by_name.items()}, {t: c.most_common(1)[0][0] for t, c in by_home.items()}


# ───────────────────────── player-ID bridge ─────────────────────────
def v2_lineup_rows(seasons):
    rows = []
    for lg in LG:
        for s in seasons:
            for f in glob.glob(str(NEW / lg / str(s) / "match" / "*" / "lineup.json")):
                gid = int(Path(f).parent.name); d = jload(f)["data"][0]
                for p in d["lineup"]:
                    sh = str(p.get("shirt_number") or "")
                    rows.append((gid, s, lg, int(p["team_id"]), int(sh) if sh.isdigit() else -1, int(p["player_id"]),
                                 (p.get("player_full_name") or "").strip(), p.get("position_name"), bool(p.get("is_starting"))))
    return pd.DataFrame(rows, columns=["game_id", "season", "lg", "team_id", "shirt", "v2pid", "name", "pos", "starter"])


PG = {"GK": "GK", "CB": "DF", "LB": "DF", "RB": "DF", "LWB": "DF", "RWB": "DF", "CM": "MF", "CDM": "MF", "CAM": "MF", "LM": "MF", "RM": "MF", "DM": "MF", "AM": "MF",
      "LW": "FW", "RW": "FW", "CF": "FW", "ST": "FW", "SS": "FW", "LF": "FW", "RF": "FW"}


def _pg(s):
    s = s.dropna().map(PG).dropna(); return s.mode().iloc[0] if len(s) else None


def build_pid_bridge(L26, verbose=True):
    """2026 v2 pid -> canonical pid. Returns (map, tiers DataFrame)."""
    PMo = {int(k): int(v) for k, v in jload(MAINOUT / "pid_merge_old.json").items()}
    pl = pd.read_csv(MAINV / "players.csv"); g = pd.read_csv(MAINV / "games.csv")[["game_id", "season"]]; pl = pl.merge(g, on="game_id")
    # B0: jersey-number join on the same 2024-25 matches
    V = v2_lineup_rows([2024, 2025])
    P = pl[["game_id", "team_id", "jersey_number", "player_id"]].drop_duplicates(["game_id", "team_id", "jersey_number"])
    V = V.merge(P.rename(columns={"jersey_number": "shirt", "player_id": "canon"}), on=["game_id", "team_id", "shirt"], how="left")
    if verbose: print(f"[B0] 2024·25 v2 명단 {len(V):,}행 · 정규 pid 연결 {V.canon.notna().mean():.4f}", flush=True)
    B0 = V.dropna(subset=["canon"]).groupby("v2pid").canon.agg(lambda s: collections.Counter(s.astype(int)).most_common(1)[0][0]).to_dict()
    amb = V.dropna(subset=["canon"]).groupby("v2pid").canon.nunique(); assert (amb == 1).all(), f"B0 모호 {int((amb > 1).sum())}"
    # B1: v1 player json root_player_id
    root = collections.defaultdict(collections.Counter)
    for f in glob.glob(str(LEGACY / "KLEAGUE*/*/player/*.json")):
        for p in jload(f)["result"]:
            if p.get("root_player_id") is not None: root[int(p["root_player_id"])][PMo.get(int(p["id"]), int(p["id"]))] += 1
    B1 = {r: c.most_common(1)[0][0] for r, c in root.items() if len(c) == 1}
    used = set(B0.values())
    # Name-bridge candidates (earlier players): canonical pids without a v2 pid in 2024-25 (those with one are already linked through it)
    sys.path.insert(0, str(ROOT / "experiments"))
    import person_bridge_2026 as PB  # noqa: E402
    old = pl[~pl.player_id.isin(used)]
    O = {}
    for pid, gg in old.groupby("player_id"):
        nk = gg.nickname.dropna(); nick = str(nk.mode().iloc[0]) if len(nk) else ""
        if not re.search(r"[가-힣]", nick): continue
        sur2 = nick[:2] if nick[:2] in ("남궁", "황보", "제갈", "선우", "독고") else None
        sur, giv = (sur2, nick[2:]) if sur2 else (nick[0], nick[1:])
        last = gg[gg.season == gg.season.max()]
        O[int(pid)] = dict(sur=sur, giv=PB.fold(PB.roman(giv)), nick=nick, teams=set(gg.team_id), lastteams=set(last.team_id),
                           lastsea=int(gg.season.max()), jer=set(gg.jersey_number.dropna().astype(int)), gk=(gg.starting_position_name == "GK").any(),
                           pg=_pg(gg.starting_position_name))
    out, tier = {}, {}
    for p in sorted(set(L26.v2pid.astype(int))):
        if p in B0: out[p] = B0[p]; tier[p] = "B0"
        elif p in B1 and B1[p] not in used: out[p] = B1[p]; tier[p] = "B1"
    used |= {v for k, v in out.items()}
    # B2: names (T1-T3), the same rules as person_bridge_2026 plus a support condition
    rest = L26[~L26.v2pid.isin(out)]
    N = {}
    for pid, gg in rest.groupby("v2pid"):
        nm = str(gg.name.mode().iloc[0]) if len(gg.name.mode()) else ""
        N[int(pid)] = dict(name=nm, keys=PB.new_key(nm), teams=set(gg.team_id), jer=set(gg.shirt[gg.shirt >= 0].astype(int)), gk=(gg.pos == "GK").any(),
                           pg=_pg(gg.pos[gg.starter]) if gg.starter.any() else None)
    by_key = collections.defaultdict(list); by_sur = collections.defaultdict(list)
    for pid, d in O.items():
        if pid in used: continue
        by_key[(d["sur"], d["giv"])].append(pid); by_sur[d["sur"]].append(pid)
    B2, t2 = {}, {}
    def take(n, o, t):
        if o in used: return
        B2[n] = o; used.add(o); t2[n] = t
    for n, d in N.items():
        cands = [c for k in d["keys"] if k[0] is not None for c in by_key.get(k, [])]
        cands = [c for c in dict.fromkeys(cands) if c not in used]
        if len(cands) == 1: take(n, cands[0], "B2-T1"); continue
        if len(cands) > 1:
            tm = [c for c in cands if O[c]["lastteams"] & d["teams"]]
            if len(tm) == 1: take(n, tm[0], "B2-T2")
    for n, d in N.items():
        if n in B2: continue
        surs = {k[0] for k in d["keys"] if k[0]}; givs = {k[1] for k in d["keys"]}
        cands = list(dict.fromkeys(c for s in surs for c in by_sur.get(s, []) if c not in used and any(PB.lev1(O[c]["giv"], gv) for gv in givs)))
        sup = [c for c in cands if (O[c]["lastteams"] & d["teams"]) or (O[c]["jer"] & d["jer"])]
        if len(sup) == 1: take(n, sup[0], "B2-T3")
    # T4 (fuzzy transliteration of foreign names) is not used: in the 2026 check it linked foreign players to different people
    drop = [n for n, o in B2.items() if O[o]["gk"] != N[n]["gk"] and not ((O[o]["lastteams"] & N[n]["teams"]) and (O[o]["jer"] & N[n]["jer"]))]
    # Additional support condition (2026): a name match alone links common names to other people, so one of team continuity, jersey number or position group must agree before a link is accepted
    weak = [n for n, o in B2.items() if n not in drop and not ((O[o]["teams"] & N[n]["teams"]) or (O[o]["jer"] & N[n]["jer"]) or (O[o]["pg"] and O[o]["pg"] == N[n]["pg"]))]
    if verbose and weak: print(f"[B2] 지지 없음 기각 {len(weak)}: " + ", ".join(f"{N[n]['name']}→{O[B2[n]]['nick']}" for n in weak), flush=True)
    drop += weak
    for n in drop: used.discard(B2[n]); del B2[n]; del t2[n]
    for n, o in B2.items(): out[n] = o; tier[n] = t2[n]
    # New players: v2 pid as is, +OFF (9,000,000) when it collides with the 2021-25 space
    oldspace = set(pl.player_id.astype(int)) | set(PMo) | set(PMo.values()) | set(out.values())
    for p in sorted(set(L26.v2pid.astype(int))):
        if p in out: continue
        out[p] = p + OFF if p in oldspace else p; tier[p] = "new+off" if p in oldspace else "new"
    T = pd.DataFrame([(p, out[p], tier[p]) for p in out], columns=["v2pid", "canon", "tier"])
    nm = L26.groupby("v2pid").name.agg(lambda s: s.mode().iloc[0] if len(s.mode()) else "")
    T["name_v2"] = T.v2pid.map(nm)
    nick = pl.groupby("player_id").nickname.agg(lambda s: s.mode().iloc[0] if s.notna().any() else None)
    T["nick_canon"] = T.canon.map(nick); T["last_season"] = T.canon.map(pl.groupby("player_id").season.max())
    assert T.canon.is_unique, "정규 pid 중복"
    if verbose:
        print(f"[브릿지] 2026 v2 pid {len(T)} → " + " · ".join(f"{k} {v}" for k, v in T.tier.value_counts().items()) + (f" · GK 불일치 기각 {len(drop)}" if drop else ""), flush=True)
    return out, T, drop


def name_parts_ko(nick):
    nick = str(nick)
    sur = nick[:2] if nick[:2] in ("남궁", "황보", "제갈", "선우", "독고") else nick[:1]
    return sur, nick[len(sur):]


def split_en(nm):
    nm = str(nm or "").strip(); t = nm.split(" ")
    return (" ".join(t[:-1]), t[-1]) if len(t) > 1 else (nm, "")


# ───────────────────────── match folder in the v1 format ─────────────────────────
def write_match(src, dst, gid, lg, season, sid, pmap, names, dims_name, dims_home, keep_ids=False):
    """One new_raw match folder -> v1 format. names: canonical pid -> (ko surname, ko given name, en given name, en surname) or None. Returns a summary dict."""
    info = jload(src / "info.json")["data"][0]; lu = jload(src / "lineup.json")["data"][0]
    ev = jload(src / "event_data.json")["data"]; seq = jload(src / "sequence_data.json")["data"]
    ps = jload(src / "player_stats.json")["data"] if (src / "player_stats.json").exists() else []
    home, away = int(info["home_team"]["id"]), int(info["away_team"]["id"])
    vname = str(info.get("location_name") or ""); key = vname.replace(" ", "")
    gw, gh = dims_name.get(key) or dims_home.get(home) or (105.0, 68.0); vok = key in dims_name or home in dims_home
    rnd = info.get("round") or {}
    st = pd.Timestamp(info["match_start_time"]).tz_convert("UTC")   # game_date in the existing games.csv is UTC wall-clock time (old loader version); use UTC by the same convention
    dst.mkdir(parents=True, exist_ok=True)
    jdump({"result": {
        "id": gid, "start_time": st.strftime("%Y-%m-%d %H:%M:%S") + "+00:00",
        "round": {"id": int(rnd.get("id") or 0), "name": rnd.get("name") or f"Round {rnd.get('id') or 0}"},
        "season": {"id": sid, "name": str(season), "season_group_name": str(season), "league_id": CID[lg], "start_year": season, "end_year": season},
        "home_team": {"id": home, "name": info["home_team"]["name"], "name_en": lu.get("home_team_full_name") or info["home_team"]["name"], "iso_country_code": "KR"},
        "away_team": {"id": away, "name": info["away_team"]["name"], "name_en": lu.get("away_team_full_name") or info["away_team"]["name"], "iso_country_code": "KR"},
        "full_time": 90, "half_time_duration": 45, "extra_full_time": int(info.get("match_extra_time") or 0) // 60000,
        "detail_match_result": {"home_team_score": int(info["score"]["home_team"]), "away_team_score": int(info["score"]["away_team"])},
        "extra_match_result": None,
        "venue": {"id": 0, "display_name": vname, "ground_width": float(gw), "ground_height": float(gh), "dims_from_v1": bool(vok)},
        "is_analysis_finished": bool(info.get("is_analysis_finished", True)), "live_analysing": False, "external_ids": []}}, dst / "info.json")
    subs = sub_events(ev)
    pst = {(int(p["team_id"]), int(p["player_id"])): p.get("stats") or {} for p in ps}
    lineup, by_team, roster = [], collections.defaultdict(list), collections.defaultdict(dict)
    for k, p in enumerate(lu["lineup"], start=1):
        v2p, tid = int(p["player_id"]), int(p["team_id"]); pid = pmap.get(v2p, v2p)
        sh = str(p.get("shirt_number") or ""); bn = int(sh) if sh.isdigit() else 0
        starter = bool(p.get("is_starting")); pos = p.get("position")
        conv = {"x": 1.0 - float(pos["y"]), "y": float(pos["x"])} if (pos and starter) else None
        nmv2 = (p.get("player_full_name") or "").strip(); nm = names.get(pid)
        ko_s, ko_g = (nm[0], nm[1]) if nm and nm[0] is not None else ("", nmv2)
        en_g, en_s = (nm[2], nm[3]) if nm else split_en(nmv2)
        lineup.append({"id": k, "back_number": bn, "player_id": pid, "is_starting_lineup": starter, "position": conv,
                       "position_name": p.get("position_name"), "player_name": ko_g, "player_last_name": ko_s, "team_id": tid,
                       "player_id_v2": v2p})
        ms = play_ms(p.get("playing_time"), reg_ms(subs.get(v2p, []), starter))
        s_ = pst.get((tid, v2p), {})
        if ms > 0:
            r_ = s_.get("rating"); r_ = float(r_) if r_ is not None and np.isfinite(float(r_)) else 0.0
            by_team[tid].append({"player_id": pid, "stats": {"play_time": int(round(ms)), "rating": min(max(r_, 0.0), 10.0)}})
        roster[tid][pid] = {"id": pid, "root_player_id": v2p, "player_name": ko_g, "player_last_name": ko_s, "player_name_en": en_g,
                            "player_last_name_en": en_s, "back_number": str(bn), "player_role": None, "main_position": p.get("position_name"),
                            "team_id": tid, "external_ids": []}
    jdump({"result": lineup}, dst / "lineup.json")
    jdump({"result": [{"team_id": t, "players": v} for t, v in by_team.items()]}, dst / "player_stats.json")
    jdump({"result": conv_events(ev, pmap)}, dst / "event_data.json")
    jdump({"result": conv_sequences(seq)}, dst / "sequence_data.json")
    fm = collections.defaultdict(list)
    for e in lineup:
        if e["is_starting_lineup"] and e["position"]: fm[e["team_id"]].append({"player_id": e["player_id"], "position": e["position"]})
    jdump({"result": [{"team_id": t, "event_period": "FIRST_HALF", "changed_time": 0, "formation": v} for t, v in fm.items()]}, dst / "formation.json")
    teams = {home: (info["home_team"]["name"], lu.get("home_team_full_name") or info["home_team"]["name"]),
             away: (info["away_team"]["name"], lu.get("away_team_full_name") or info["away_team"]["name"])}
    return dict(game_id=gid, roster=roster, teams=teams, venue_ok=vok, gw=gw, gh=gh, n_ev=len(ev))


def finish_season(sdir, season, results):
    """team.json and player/{tid}.json of a season folder (collected from the match results)."""
    tinfo, roster = {}, collections.defaultdict(dict)
    for r in results:
        for t, (ko, en) in r["teams"].items(): tinfo.setdefault(t, {"id": t, "name": ko, "name_en": en, "iso_country_code": "KR", "player_ids": [], "external_ids": []})
        for t, d in r["roster"].items(): roster[t].update(d)
    for t, d in roster.items():
        if t in tinfo: tinfo[t]["player_ids"] = sorted(d)
        jdump({"result": list(d.values())}, sdir / "player" / f"{t}.json")
    jdump({"result": list(tinfo.values())}, sdir / "team.json")


def names_for(canon_ids, T=None):
    """Canonical pid -> (ko surname, ko given name, en given name, en surname). For players with earlier history: the most common nickname and player_name in the existing players.csv."""
    pl = pd.read_csv(MAINV / "players.csv", usecols=["player_id", "player_name", "nickname"])
    pl = pl[pl.player_id.isin(set(canon_ids))]
    out = {}
    for pid, gg in pl.groupby("player_id"):
        nk = gg.nickname.dropna(); en = gg.player_name.dropna()
        nick = str(nk.mode().iloc[0]) if len(nk) else None; enm = str(en.mode().iloc[0]) if len(en) else ""
        s, g = name_parts_ko(nick) if nick else (None, None); eg, es = split_en(enm)
        out[int(pid)] = (s, g, eg, es)
    return out


def match_list(season):
    """Match folders of a new_raw season (league, gid, src, whether listed in match.json)."""
    out = []
    for lg in LG:
        mj = NEW / lg / str(season) / "match.json"
        fin = {int(m["id"]) for m in jload(mj)["data"]} if mj.exists() else set()
        for d in sorted((NEW / lg / str(season) / "match").iterdir(), key=lambda p: int(p.name) if p.name.isdigit() else 0):
            if not d.name.isdigit(): continue
            out.append((lg, int(d.name), d, int(d.name) in fin))
    return out


def season_ids(season):
    s = {}
    for lg, gid, d, _ in match_list(season):
        if lg not in s:
            try: s[lg] = int(jload(d / "info.json")["data"][0]["season"]["id"])
            except Exception: pass
    return s


def make_tree(tree, season, games, pmap, names, link_old=True):
    """Tree in the v1 format (2021-25 as links) + real files for season. With link_old=False (validation), the K League 1 and 2 seasons in league.json are reduced to this one season."""
    tree.mkdir(parents=True, exist_ok=True)
    dn, dh = venue_dims(); sids = season_ids(season)
    lgj = jload(LEGACY / "league.json")
    for r in lgj["result"]:
        for lg, cid in CID.items():
            if r["id"] == cid and lg in sids and sids[lg] not in r["season_ids"]: r["season_ids"] = list(r["season_ids"]) + [sids[lg]]
            if r["id"] == cid and lg in sids and not link_old: r["season_ids"] = [sids[lg]]
    lgj["count"] = len(lgj["result"]); jdump(lgj, tree / "league.json")
    for x in sorted(LEGACY.iterdir()):
        if x.is_dir() and x.name not in LG.values():
            if not (tree / x.name).exists(): (tree / x.name).symlink_to(x)
    res = collections.defaultdict(list); meta = []
    for lg, dname in LG.items():
        root = tree / dname; root.mkdir(exist_ok=True)
        sj = jload(LEGACY / dname / "season.json")
        if lg in sids and not any(r["id"] == sids[lg] for r in sj["result"]):
            sj["result"].append({"id": sids[lg], "name": str(season), "season_group_name": str(season), "league_id": CID[lg], "team_ids": [], "external_ids": []})
        sj["count"] = len(sj["result"])
        if link_old:
            for y in sorted(p.name for p in (LEGACY / dname).iterdir() if p.is_dir()):
                if y != str(season) and not (root / y).exists(): (root / y).symlink_to(LEGACY / dname / y)
        sdir = root / str(season); (sdir / "match").mkdir(parents=True, exist_ok=True)
        for (lg_, gid, src, fin) in games:
            if lg_ != lg: continue
            r = write_match(src, sdir / "match" / str(gid), gid, lg, season, sids[lg], pmap, names, dn, dh)
            res[lg].append(r); meta.append(dict(game_id=gid, league=lg, season=season, in_match_json=fin, venue_dims_ok=r["venue_ok"],
                                                ground_width=r["gw"], ground_height=r["gh"], n_events_v2=r["n_ev"]))
        finish_season(sdir, season, res[lg])
        teams = sorted({t for r in res[lg] for t in r["teams"]})
        for r_ in sj["result"]:
            if r_["id"] == sids.get(lg): r_["team_ids"] = teams
        jdump(sj, root / "season.json")
    return pd.DataFrame(meta)


# ───────────────────────── validation (2025) ─────────────────────────
def validate(limit=0):
    """Rebuild 2025 from v2 and compare with the existing v1 results (SPADL, games, players). pids are mapped from v2 to the raw v1 pids (jersey-number join)."""
    sys.path.insert(0, str(ROOT / "vaep")); sys.path.insert(0, str(ROOT / "vaep" / "lib"))
    import core as C  # noqa: E402
    scratch = Path(os.environ.get("T26_SCRATCH", f"{RP.TMP}/t26_validate")); tree = scratch / "tree"
    if tree.exists(): shutil.rmtree(tree)
    raw = {}
    for f in glob.glob(str(LEGACY / "KLEAGUE*/2025/match/*/lineup.json")):
        gid = int(Path(f).parent.name)
        for p in jload(f)["result"]: raw[(gid, int(p["team_id"]), int(p["back_number"]))] = int(p["player_id"])
    V = v2_lineup_rows([2025]); V["v1raw"] = [raw.get((a, b, c)) for a, b, c in zip(V.game_id, V.team_id, V.shirt)]
    games = [g for g in match_list(2025) if (LEGACY / LG[g[0]] / "2025" / "match" / str(g[1])).exists()]
    if limit: games = games[:limit]
    gl = {g[1] for g in games}
    pmap = {int(a): int(b) for a, b in V[V.game_id.isin(gl)].dropna(subset=["v1raw"])[["v2pid", "v1raw"]].drop_duplicates("v2pid").to_numpy()}
    PMo = {int(k): int(v) for k, v in jload(MAINOUT / "pid_merge_old.json").items()}
    # Names: validation works in the v1 space; Korean names from the v1 lineup.json, English names from player_name in the existing players.csv (most common over all matches)
    en = pd.read_csv(MAINV / "players.csv", usecols=["player_id", "player_name"]).dropna().groupby("player_id").player_name.agg(lambda s: s.mode().iloc[0]).to_dict()
    names = {}
    for f in glob.glob(str(LEGACY / "KLEAGUE*/2025/match/*/lineup.json")):
        for p in jload(f)["result"]:
            q = int(p["player_id"]); eg, es = split_en(en.get(PMo.get(q, q), ""))
            names[q] = (p.get("player_last_name") or "", p.get("player_name") or "", eg, es)
    meta = make_tree(tree, 2025, games, pmap, names, link_old=False)
    print(f"검증 트리 {tree} · 경기 {len(meta)}", flush=True)
    loader = C.build_loader(tree)
    G = C.load_all_games(loader, ["KLEAGUE1", "KLEAGUE2"]); G = G[G.season == "2025"]
    G2, A = C.convert_games_to_spadl(loader, G, verbose=False)
    old = pd.read_parquet(MAINV / "spadl_all.parquet"); old = old[old.game_id.isin(gl)]
    og = pd.read_csv(MAINV / "games.csv"); og = og[og.game_id.isin(gl)].set_index("game_id")
    # games
    G2i = G2.set_index("game_id"); cmp = {}
    for c in ["season_id", "competition_id", "game_day", "home_team_id", "away_team_id", "home_score", "away_score", "venue"]:
        cmp[c] = float((G2i[c].astype(str) == og.loc[G2i.index, c].astype(str)).mean())
    cmp["game_date"] = float((pd.to_datetime(G2i.game_date) == pd.to_datetime(og.loc[G2i.index, "game_date"])).mean())
    print("games.csv 일치율", {k: round(v, 4) for k, v in cmp.items()}, flush=True)
    # players
    T, Pn = C.load_players_and_teams(loader, G2)
    Pn["player_id"] = Pn.player_id.map(lambda p: PMo.get(int(p), int(p)))
    op = pd.read_csv(MAINV / "players.csv"); op = op[op.game_id.isin(gl)]
    M = op.merge(Pn, on=["game_id", "team_id", "player_id"], how="outer", suffixes=("", "_n"), indicator=True)
    print(f"players.csv 행 기존 {len(op):,} · 새 {len(Pn):,} · 양쪽 {int((M._merge == 'both').sum()):,}", flush=True)
    b = M[M._merge == "both"]
    for c in ["is_starter", "jersey_number", "starting_position_name", "minutes_played", "nickname", "player_name"]:
        x, y = b[c], b[c + "_n"]; eq = (x.astype(str) == y.astype(str)) | (x.isna() & y.isna())
        print(f"  {c:24s} 일치 {eq.mean():.4f}", flush=True)
    print(f"  minutes |차| 평균 {(b.minutes_played - b.minutes_played_n).abs().mean():.4f} · >1분 {((b.minutes_played - b.minutes_played_n).abs() > 1).mean():.4f}", flush=True)
    # SPADL
    rows = []
    for gid, a in A.items():
        o = old[old.game_id == gid].sort_values("action_id")
        a = a.sort_values("action_id")
        n_o, n_a = len(o), len(a)
        to = o.type_id.to_numpy(); ta = a.type_id.to_numpy()
        import difflib
        sm = difflib.SequenceMatcher(a=list(zip(to, o.team_id.fillna(-1).astype(int))), b=list(zip(ta, a.team_id.fillna(-1).astype(int))), autojunk=False)
        mb = sum(bk.size for bk in sm.get_matching_blocks())
        # agreement of coordinates, result and player over the aligned pairs
        io, ia = [], []
        for bk in sm.get_matching_blocks():
            io += list(range(bk.a, bk.a + bk.size)); ia += list(range(bk.b, bk.b + bk.size))
        oo = o.iloc[io]; aa = a.iloc[ia]
        rows.append(dict(game_id=gid, n_old=n_o, n_new=n_a, matched=mb,
                         xy_err=float(np.nanmean(np.abs(oo[["start_x", "start_y", "end_x", "end_y"]].to_numpy() - aa[["start_x", "start_y", "end_x", "end_y"]].to_numpy()))) if len(io) else np.nan,
                         xy_exact=float(np.mean(np.isclose(oo[["start_x", "start_y"]].to_numpy(), aa[["start_x", "start_y"]].to_numpy(), atol=1e-4))) if len(io) else np.nan,
                         res_eq=float((oo.result_id.to_numpy() == aa.result_id.to_numpy()).mean()) if len(io) else np.nan,
                         bp_eq=float((oo.bodypart_id.to_numpy() == aa.bodypart_id.to_numpy()).mean()) if len(io) else np.nan,
                         pid_eq=float((oo.player_id.fillna(-1).to_numpy() == aa.player_id.fillna(-1).astype(float).to_numpy()).mean()) if len(io) else np.nan,
                         t_err=float(np.abs(oo.time_seconds.to_numpy() - aa.time_seconds.to_numpy()).max()) if len(io) else np.nan))
    R = pd.DataFrame(rows)
    print(f"SPADL 경기 {len(R)} (변환 실패 {len(G) - len(G2)}) · 액션 기존 {R.n_old.sum():,} · 새 {R.n_new.sum():,} · 정렬 일치 {R.matched.sum() / R.n_old.sum():.4f}"
          f" · 경기별 일치율 최소 {(R.matched / R.n_old).min():.4f} · 좌표 정확 {R.xy_exact.mean():.4f} · 좌표 |차| 평균 {R.xy_err.mean():.4f} · 결과 {R.res_eq.mean():.4f} · 신체 {R.bp_eq.mean():.4f}"
          f" · 선수 {R.pid_eq.mean():.4f} · 시각 최대차 {R.t_err.max():.3f}", flush=True)
    tc = pd.concat([old.type_id.value_counts().rename("old"), pd.concat(A.values()).type_id.value_counts().rename("new")], axis=1).fillna(0).astype(int)
    tc["diff"] = tc.new - tc.old; print("유형별 액션 수 (old/new/diff)\n" + tc.sort_index().to_string(), flush=True)
    R.to_csv(scratch / "validate_spadl.csv", index=False)
    return R


# ───────────────────────── build (2026) ─────────────────────────
def build():
    games = match_list(2026)
    ok = []
    for lg, gid, d, fin in games:
        need = all((d / f).exists() and (d / f).stat().st_size > 100 for f in ("info.json", "lineup.json", "event_data.json", "sequence_data.json"))
        info = jload(d / "info.json")["data"][0] if need else {}
        if need and info.get("is_analysis_finished", False): ok.append((lg, gid, d, fin))
        else: print(f"  제외 {lg} {gid}: 파일/분석 미완", flush=True)
    print(f"2026 경기 폴더 {len(games)} → 사용 {len(ok)} (match.json 포함 {sum(g[3] for g in ok)})", flush=True)
    L26 = v2_lineup_rows([2026]); L26 = L26[L26.game_id.isin({g[1] for g in ok})]
    pmap, T, drop = build_pid_bridge(L26)
    OUT.mkdir(parents=True, exist_ok=True)
    jdump({str(k): int(v) for k, v in pmap.items() if k != v}, OUT / "pid_v2_canon_2026.json")
    T.to_csv(OUT / "pid_bridge_2026_tiers.csv", index=False)
    jdump({}, OUT / "pid_bridge_2026.json"); jdump({}, OUT / "pid_merge_2026.json")
    names = names_for(set(pmap.values()))
    tree = OUT / "raw-data-2026"
    meta = make_tree(tree, 2026, ok, pmap, names)
    tk = pd.DataFrame([(gid, (NEW / lg / "2026" / "match" / str(gid) / "tracking.parquet").stat().st_size if (NEW / lg / "2026" / "match" / str(gid) / "tracking.parquet").exists() else 0)
                       for lg, gid, _, _ in ok], columns=["game_id", "tracking_bytes"])
    meta = meta.merge(tk, on="game_id", how="left"); meta.to_csv(OUT / "games_2026_meta.csv", index=False)
    print(f"트리 {tree} · 경기 {len(meta)} · 경기장 크기 v1 근거 {meta.venue_dims_ok.mean():.3f}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--validate", action="store_true"); ap.add_argument("--build", action="store_true"); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    if a.validate: validate(a.limit)
    if a.build: build()
