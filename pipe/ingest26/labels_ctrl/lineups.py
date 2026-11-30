"""First part of step 3: match table and player appearance spans (starters, substitutions, dismissals).

Scope: every match with events in new_raw (K League 1 and 2, 2024–26). Matches without tracking are included too (so that they can be used in player histories).
Time: period (1 first half, 2 second half) + seconds elapsed within that period. The raw event_time counts the second half from 2,700,000 ms.
Appearance spans
  Starter (lineup.json is_starting) = comes on at (1, 0.0). Substitute coming on = time of the changeIn event (if missing, the to_player of a changeOut; if that is missing too, the time of an unpaired changeOut of the same team;
  if that is missing too, 90 min − lineup playing_time). The source is in the on_source column. (The to_player of changeIn is not used, since that value is tied to the next substitution.)
  In matches with tracking, spans in which the team's head count still differs from 11 − number of dismissals are corrected from the tracking appearances (fix_counts, on_source / off_reason = tracking).
  Going off = time of the changeOut event or of the dismissal (redCard; a second yellow card is also recorded as redCard); if neither, the end of the match ((2, end of the second half)).
  On the pitch = (on_period, on_t) ≤ (period, time) < (off_period, off_t) (lexicographic comparison).
  End of period = the later of the tracking frames (if any) and the events.
Outputs (<DATA_ROOT>/pipe/labels/):
  games.parquet   match_id, league, season, date (local date in Korea), kickoff (UTC), round, home_team_id, away_team_id, home_score, away_score, p1_end, p2_end, n_events, has_tracking
  lineups.parquet match_id, team_id, player_id (canonical ID of the earlier pipeline, −1 if it cannot be matched), api_pid (v2 ID), started, on_t, off_t (s), minutes (minutes actually on the pitch, stoppage time included), minutes_nominal (lineup.json playing_time ÷ 60000, nominal minutes on a 90-minute basis) + on_period, off_period, off_reason (sub, red, end), position, shirt, is_gk, red_card, playing_time_ms (lineup.json value, for comparison)
python lineups.py [--workers 8] [--games ...]
"""
import repo_paths as RP
import sys; sys.path.insert(0, f"{RP.REPO}/pipe/ingest26/labels_ctrl")
import argparse, json, os, time
import numpy as np, pandas as pd
from multiprocessing import Pool

RAW = f"{RP.RAW}/new_raw"; OUT = f"{RP.DATA}/pipe/labels26/control_add_new"; FRAMES = f"{OUT}/frames"
# Player IDs: player_id = canonical ID of the earlier pipeline (the ID space of vaep_all/players.csv, after pid_merge), api_pid = v2 ID (new_raw, tracking, events).
# Matched per match by (team, shirt number) (same rule as pipe/tensor/events.roster of the tensor step: no match when a (team, shirt number) occurs more than once on the v2 side).
PLAYERS = f"{RP.DATA}/pipe/ingest26/a26_merged/vaep_all/players.csv"
OKSET = None   # matches with labels (ok in phase_status.csv); filled in main
_PC = None
def canon_map(gid):
    global _PC
    if _PC is None: _PC = pd.read_csv(PLAYERS, usecols=["game_id", "team_id", "player_id", "jersey_number"]).groupby("game_id")
    try: d = _PC.get_group(gid)
    except KeyError: return {}
    return {(int(r.team_id), int(r.jersey_number)): int(r.player_id) for r in d.itertuples()}
LGS = ("K-LEAGUE1", "K-LEAGUE2"); SEASONS = (2024, 2025, 2026); P2 = 2700.0


def rel(po, ms): return ms / 1000.0 - (P2 if po >= 1 else 0.0)


def minutes_of(r, pend):
    on, off = (r["on_period"], r["on_t"]), (r["off_period"], r["off_t"]); mins = 0.0
    for per, end in ((1, pend[0]), (2, pend[1])):
        a = on[1] if on[0] == per else (0.0 if on[0] < per else end)
        b = off[1] if off[0] == per else (end if off[0] > per else 0.0)
        mins += max(0.0, min(b, end) - max(a, 0.0)) / 60.0
    return mins


def anomalies(rows, reds, team, pend):
    """First span in which the team's number of players on the pitch differs from 11 − (dismissals so far) → (period, start, end, difference) or None. Only spans longer than 15 s."""
    R = [r for r in rows if r["team_id"] == team]; red_t = sorted(v for k, v in reds.items() if any(r["api_pid"] == k for r in R))
    pts = sorted(set([(1, 0.0), (2, 0.0)] + [(r["on_period"], r["on_t"]) for r in R] + [(r["off_period"], r["off_t"]) for r in R] + red_t))
    for i, (p, t) in enumerate(pts):
        nxt = pts[i + 1] if i + 1 < len(pts) and pts[i + 1][0] == p else (p, pend[p - 1])
        if nxt[1] - t <= 15.0: continue                                        # a few seconds between going off and coming on in a substitution are normal
        on = sum(1 for r in R if (r["on_period"], r["on_t"]) <= (p, t) < (r["off_period"], r["off_t"]))
        exp = 11 - sum(1 for x in red_t if x <= (p, t))
        if on != exp: return p, t, nxt[1], on - exp
    return None


def fix_counts(rows, ev, pl, a2c, trk, pend, reds, gid):
    """In matches with tracking, correct the spans with a wrong head count from the tracking appearances (Bepro substitution records that are missing or crossed).
    Too many: a player on the pitch according to the events whose tracking ends before span start + 10 s (going-off time moved earlier) or first appears after span start + 5 s (coming-on time moved later).
    Too few: a squad player whose tracking covers the span start but who is not on the pitch then according to the events (a new row if there is no record; coming-on time moved earlier if he came on late; going-off time moved later if he went off early).
    With several candidates, fix the one whose tracking time is closest to the span start and check again. If nothing changes, try the next candidate.
    Times are snapped to a substitution event time of the same team (within ±20 s). Corrected rows get tracking in on_source / off_reason."""
    teams = sorted(set(r["team_id"] for r in rows))
    if not any(anomalies(rows, reds, tm, pend) for tm in teams): return 0
    import pyarrow.parquet as pq
    t = pq.read_table(trk, columns=["period_order", "match_time", "player_id"]).to_pandas(); t = t[t.player_id != 0]
    g = t.groupby(["player_id", "period_order"]).match_time.agg(["min", "max"])
    pres = {(int(a), int(b) + 1): (max(rel(int(b), mn), 0.0), max(rel(int(b), mx), 0.0)) for (a, b), (mn, mx) in g.iterrows()}
    subt = {}
    for e in ev:
        if any(x["event_type"] in ("changeIn", "changeOut") for x in e["events"]) and e.get("team_id"):
            subt.setdefault((int(e["team_id"]), int(e["period_order"]) + 1), []).append(max(rel(int(e["period_order"]), e["event_time"]), 0.0))
    def snap(team, p, x):
        c = [v for v in subt.get((team, p), []) if abs(v - x) <= 20.0]
        return min(c, key=lambda v: abs(v - x)) if c else x
    nfix = 0; done = set()                                                   # fix the same row and kind only once (prevents flip-flopping)
    for _ in range(30):
        bad = [(tm, a) for tm in teams for a in [anomalies(rows, reds, tm, pend)] if a]
        if not bad: break
        changed = False
        for tm, (p, t0, t1, diff) in bad:
            R = [r for r in rows if r["team_id"] == tm]
            on_at = lambda r: (r["on_period"], r["on_t"]) <= (p, t0) < (r["off_period"], r["off_t"])
            cand = []                                                        # (distance, kind, time, row)
            if diff > 0:                                                     # too many: players who went off early or came on late
                for r in R:
                    if not on_at(r): continue
                    pr = pres.get((r["api_pid"], p))
                    if pr is None: cand.append((0.0, "off", t0, r)); continue
                    if pr[1] < t0 + 10.0: cand.append((abs(pr[1] - t0), "off", pr[1], r))
                    if pr[0] > t0 + 5.0: cand.append((abs(pr[0] - t0), "on", pr[0], r))
            else:                                                            # too few: players who came on earlier or went off later than recorded, or players without a record
                for pid, q in pl.items():
                    if int(q["team_id"]) != tm: continue
                    pr = pres.get((pid, p))
                    if pr is None or not (pr[0] <= t0 + 10.0 and pr[1] >= min(t0 + 10.0, t1)): continue
                    r = next((r for r in R if r["api_pid"] == pid), None)
                    if r is None: cand.append((abs(pr[0] - t0), "new", pr[0], pid))
                    elif on_at(r): continue
                    elif (r["on_period"], r["on_t"]) > (p, t0): cand.append((abs(pr[0] - t0), "on", pr[0], r))
                    elif (r["off_period"], r["off_t"]) <= (p, t0) and not r["red_card"]: cand.append((abs(pr[1] - t0), "late_off", pr[1], r))
            for _, kind, x, r in sorted(cand, key=lambda c: c[0]):
                key = (r if kind == "new" else r["api_pid"], kind)
                if key in done: continue
                x = max(snap(tm, p, x), 0.0)
                if kind == "off":
                    new = (p, x) if (r["on_period"], r["on_t"]) <= (p, x) else (r["on_period"], r["on_t"])
                    if new < (r["off_period"], r["off_t"]): r["off_period"], r["off_t"], r["off_reason"] = new[0], round(new[1], 3), "sub_tracking"; changed = True; done.add(key); break
                elif kind == "on":
                    new = (p, x)
                    if new != (r["on_period"], r["on_t"]) and new < (r["off_period"], r["off_t"]): r["on_period"], r["on_t"], r["on_source"] = p, round(x, 3), "tracking"; changed = True; done.add(key); break
                elif kind == "late_off":
                    new = (p, x)
                    if new > (r["off_period"], r["off_t"]): r["off_period"], r["off_t"], r["off_reason"] = p, round(x, 3), "end_tracking"; changed = True; done.add(key); break
                else:
                    q = pl[r]
                    rows.append(dict(match_id=gid, team_id=tm, player_id=a2c.get(r, -1), api_pid=r, started=False, on_period=p, on_t=round(x, 3), off_period=2, off_t=round(pend[1], 3),
                                     minutes=np.nan, off_reason="end", position=q.get("position_name"), shirt=q.get("shirt_number"), is_gk=q.get("position_name") == "GK",
                                     red_card=r in reds, red_on_bench=False, playing_time_ms=q.get("playing_time"), minutes_nominal=round((q.get("playing_time") or 0) / 60000.0, 2),
                                     on_source="tracking"))
                    changed = True; done.add(key); break
            if changed: nfix += 1
        if not changed: break
    return nfix


def one(task):
    lg, season, gid = task
    d = f"{RAW}/{lg}/{season}/match/{gid}"
    try:
        info = json.load(open(f"{d}/info.json"))["data"][0]
        lu = json.load(open(f"{d}/lineup.json"))["data"][0]
        ev = json.load(open(f"{d}/event_data.json"))["data"]
        home, away = int(lu["home_team_id"]), int(lu["away_team_id"])
        pend = {0: 0.0, 1: 0.0}
        for e in ev:
            po = int(e["period_order"])
            if po in pend: pend[po] = max(pend[po], rel(po, e["event_time"]))
        fr = f"{FRAMES}/{season}/{gid}.parquet"; has_trk = os.path.exists(fr) and (OKSET is None or gid in OKSET)
        if has_trk:
            F = pd.read_parquet(fr, columns=["period", "t"])
            for p, t in F.groupby("period").t.max().items(): pend[int(p) - 1] = max(pend[int(p) - 1], float(t) + 0.1)
        assert set(e["period_order"] for e in ev) <= {0, 1}, "기간 3개 이상"
        kick = pd.Timestamp(info["match_start_time"])
        G = dict(match_id=gid, league=lg, season=season, date=kick.tz_convert("Asia/Seoul").strftime("%Y-%m-%d"), kickoff=kick.tz_convert("UTC").strftime("%Y-%m-%d %H:%M"),
                 round=(info.get("round") or {}).get("name"), home_team_id=home, away_team_id=away,
                 home_score=(info.get("score") or {}).get("home_team"), away_score=(info.get("score") or {}).get("away_team"),
                 p1_end=round(pend[0], 3), p2_end=round(pend[1], 3), n_events=len(ev), has_tracking=has_trk)
        pl = {int(p["player_id"]): p for p in lu["lineup"]}
        ins, outs, reds, src = {}, {}, {}, {}
        lost_out = []; to_in = []                                              # changeOuts with an empty incoming player (team, time); to_player of the changeOuts
        for e in ev:                                                           # first use only the player's own changeIn, changeOut and redCard times (times < 0 become 0)
            po = int(e["period_order"]); t = max(rel(po, e["event_time"]), 0.0); pid = int(e["player_id"]) if e.get("player_id") else None
            to = int(e["to_player_id"]) if e.get("to_player_id") else None
            for x in e["events"]:
                k = x["event_type"]
                if k == "changeIn" and pid: ins.setdefault(pid, (po + 1, t)); src.setdefault(pid, "changeIn")
                elif k == "changeOut" and pid:
                    outs.setdefault(pid, (po + 1, t))
                    if to: to_in.append((to, (po + 1, t)))
                    else: lost_out.append((int(e["team_id"]), (po + 1, t)))
                elif k == "redCard" and pid: reds.setdefault(pid, (po + 1, t))
        for to, w in to_in:                                                    # the to_player of a changeOut only when the player has no changeIn of his own (this value is sometimes crossed with the next substitution)
            if to not in ins: ins[to] = w; src[to] = "changeOut_to"
        # players whose coming-on event is missing: substitutes with playing time in the lineup (playing_time > 0) → time of an unpaired changeOut of the same team, else 90 min − playing_time
        used = set()
        for pid, p in pl.items():
            if p.get("is_starting") or pid in ins or not (p.get("playing_time") or 0) > 0: continue
            c = [i for i, (tm_, w) in enumerate(lost_out) if tm_ == int(p["team_id"]) and i not in used]
            if len(c) >= 1: used.add(c[0]); ins[pid] = lost_out[c[0]][1]; src[pid] = "unmatched_changeOut"
            elif 0 < p["playing_time"] < 5400000:
                ab = 5400000 - p["playing_time"]; po = 1 if ab >= 2700000 else 0; ins[pid] = (po + 1, rel(po, ab)); src[pid] = "playing_time"
        rows = []; cm = canon_map(gid)
        sh = {}
        for pid, p in pl.items():
            x = str(p.get("shirt_number") or "")
            if x.isdigit(): sh.setdefault((int(p["team_id"]), int(x)), []).append(pid)
        a2c = {v[0]: cm[k] for k, v in sh.items() if len(v) == 1 and k in cm}
        for pid, p in pl.items():
            started = bool(p.get("is_starting"))
            on = (1, 0.0) if started else ins.get(pid)
            if on is None: continue                                            # did not play
            off, why = (2, pend[1]), "end"
            cand = []
            if pid in outs and outs[pid] >= on: cand.append((outs[pid], "sub"))
            if pid in reds and reds[pid] >= on: cand.append((reds[pid], "red"))
            if cand: off, why = min(cand)
            rows.append(dict(match_id=gid, team_id=int(p["team_id"]), player_id=a2c.get(pid, -1), api_pid=pid, started=started, on_period=on[0], on_t=round(on[1], 3), off_period=off[0], off_t=round(off[1], 3),
                             minutes=np.nan, off_reason=why, position=p.get("position_name"), shirt=p.get("shirt_number"), is_gk=p.get("position_name") == "GK",
                             red_card=pid in reds, red_on_bench=(pid in reds and not (on <= reds[pid])), playing_time_ms=p.get("playing_time"),
                             minutes_nominal=round((p.get("playing_time") or 0) / 60000.0, 2),
                             on_source="start" if started else src.get(pid, "?")))
        G["n_fix_tracking"] = 0
        if has_trk:
            nfix = fix_counts(rows, ev, pl, a2c, f"{d}/tracking.parquet", pend, reds, gid)
            G["n_fix_tracking"] = nfix
        for r in rows: r["minutes"] = round(minutes_of(r, pend), 2)
        # substitutes found only in the events (not in the lineup)
        G["n_in_not_lineup"] = sum(1 for pid in ins if pid not in pl); G["n_red_not_lineup"] = sum(1 for pid in reds if pid not in pl)
        G["n_on_inferred"] = sum(1 for r in rows if r["on_source"] in ("unmatched_changeOut", "playing_time"))
        G["n_no_canon"] = sum(1 for r in rows if r["player_id"] < 0)
        return G, rows, None
    except Exception as e:
        import traceback
        return None, [], f"{gid} {type(e).__name__}: {e} {traceback.format_exc()[-300:]}"


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=8); ap.add_argument("--games", default=""); ap.add_argument("--out", default=OUT); a = ap.parse_args()
    tasks = []
    for lg in LGS:
        for s in SEASONS:
            dd = f"{RAW}/{lg}/{s}/match"
            for g in sorted(os.listdir(dd)):
                if g.isdigit() and os.path.exists(f"{dd}/{g}/event_data.json"): tasks.append((lg, s, int(g)))
    if a.games: tasks = [t for t in tasks if t[2] in {int(x) for x in a.games.split(",")}]
    FRAMES = f"{a.out}/frames"
    if os.path.exists(f"{a.out}/phase_status.csv"):
        _st = pd.read_csv(f"{a.out}/phase_status.csv"); OKSET = set(_st[_st.status == "ok"].match_id.astype(int))
    t0 = time.time()
    with Pool(min(a.workers, 16)) as p: R = p.map(one, tasks, chunksize=4)
    err = [r[2] for r in R if r[2]]
    G = pd.DataFrame([r[0] for r in R if r[0] is not None]).sort_values(["league", "season", "date", "match_id"])
    Lu = pd.DataFrame([x for r in R for x in r[1]]).sort_values(["match_id", "team_id", "on_period", "on_t", "api_pid"])
    sfx = "_test" if a.games else ""
    G.to_parquet(f"{a.out}/games{sfx}.parquet", index=False); Lu.to_parquet(f"{a.out}/lineups{sfx}.parquet", index=False)
    print(f"경기 {len(G)} · 출전 행 {len(Lu)} · 정규 ID 못 이은 행 {int((Lu.player_id < 0).sum())} · 투입 시각 추정 {int(G.n_on_inferred.sum())} · 트래킹으로 고친 경기 {int((G.n_fix_tracking > 0).sum())}({int(G.n_fix_tracking.sum())}건) · 오류 {len(err)} · {time.time() - t0:.0f}s"); [print(e) for e in err[:5]]
    print("트래킹으로 고친 경기", G[G.n_fix_tracking > 0][["match_id", "n_fix_tracking"]].values.tolist())
