"""Data of Figure 2: one possession passing through the phases and earning phase points. The drawing is done by figures/fig2.py.

Possessions, segments and points = points_clear_seg (the _clear version, points per segment). Actions = the SPADL actions of the
earlier event pipeline (vaep_all/spadl_all.parquet, 105 x 68 m).
  SPADL coordinates are in a fixed frame in which the home team attacks towards +x, so the away team's actions are flipped to
  (105 - x, 68 - y) to make every attack run from left to right.
  Phase and segment of an action = the segment (attempt) of the possession that contains the action time (seconds within the period);
  between or outside segments, the nearest segment.
  Players: SPADL player_id (raw v1 ID) -> events.roster of the input step ((team, shirt number) per match) -> canonical ID ->
  Korean (nickname) and romanized (player_name) names of vaep_all/players.csv.
Candidates: 2025 K League 1, build-up -> create -> finish -> shot (preferably a goal or a big chance), 8-20 actions of the team,
  well-known teams and players; one of the three possessions has a skip (build-up -> finish) or a re-entry after falling back.
python fig2_possessions.py --list            candidate list (check/fig2_candidates.csv)
python fig2_possessions.py --pick a,b,c      table and notes of the chosen possessions (match_id:team_id:poss_id)
  (the paper uses --pick 165428:4640:195,165320:2354:292,165350:316:218)
"""
import repo_paths as RP
import sys; sys.path.insert(0, f"{RP.REPO}/pipe/labels"); sys.path.insert(0, f"{RP.REPO}/pipe/tensor")
import argparse, os
import numpy as np, pandas as pd

OUT = f"{RP.DATA}/pipe/labels"; FIG = f"{RP.REPO}/figures/data"
VA = f"{RP.UPSTREAM}/t2425_2026/vaep_all"
KO = ["빌드업", "창출", "마무리", "전환", "세트피스"]; BU, CR, FIN, TR, SP = range(5)
SPADL_TYPES = ["pass", "cross", "throw_in", "freekick_crossed", "freekick_short", "corner_crossed", "corner_short", "take_on", "foul", "tackle", "interception",
               "shot", "shot_penalty", "shot_freekick", "keeper_save", "keeper_claim", "keeper_punch", "keeper_pick_up", "clearance", "bad_touch", "non_action",
               "dribble", "goalkick"]
RESULTS = ["fail", "success", "offside", "owngoal", "yellow_card", "red_card"]


def load():
    seg = pd.read_parquet(f"{OUT}/points_clear_seg.parquet")
    att = pd.read_parquet(f"{OUT}/attempts_clear.parquet", columns=["attempt_id", "season", "league", "date", "period", "t_start", "t_end", "n_goals", "xg_bepro", "outcome", "end_reason"])
    S = seg.merge(att, on="attempt_id"); return S[(S.season == 2025) & (S.league == "K-LEAGUE1")]


def spadl(gid):
    return pd.read_parquet(f"{VA}/spadl_all.parquet", filters=[("game_id", "==", gid)])


def candidates(S):
    G = pd.read_parquet(f"{OUT}/games.parquet").set_index("match_id"); TN = pd.read_csv(f"{VA}/teams.csv").set_index("team_id")
    rows = []
    for (g, tm, pid), d in S.groupby(["match_id", "team_id", "poss_id"]):
        d = d.sort_values("k"); ph = d.phase_code.to_list()
        if len(ph) < 2 or not (d.n_shot_np > 0).any(): continue
        try: i_bu = ph.index(BU); i_cr = ph.index(CR, i_bu); i_fin = ph.index(FIN, i_cr); full = True
        except ValueError: full = False
        shot_in_fin = bool(((d.phase_code == FIN) & (d.n_shot_np > 0)).any())
        skip = any(a == BU and b == FIN for a, b in zip(ph[:-1], ph[1:])); reent = bool(d.reentry.any())
        if not ((full and shot_in_fin) or ((skip or reent) and shot_in_fin)): continue
        per = int(d.period.iloc[0]); t0, t1 = float(d.t_start.min()), float(d.t_end.max())
        rows.append(dict(match_id=g, team_id=tm, poss_id=pid, date=d.date.iloc[0], team=TN.team_name_ko.get(tm, tm), opp=TN.team_name_ko.get(int(G.away_team_id[g]) if tm == G.home_team_id[g] else int(G.home_team_id[g])),
                         period=per, t0=round(t0, 1), t1=round(t1, 1), path="→".join(KO[p] for p in ph), pts=int(d.pts.sum()), goal=int(d.n_goals.sum() > 0), xg=round(float(d.xg_bepro.sum()), 3),
                         full=full, skip=skip, reentry=reent))
    return pd.DataFrame(rows)


def roster_names(gid):
    import events as EV
    R = EV.roster(gid); P = pd.read_csv(f"{VA}/players.csv", usecols=["game_id", "player_id", "player_name", "nickname"]); P = P[P.game_id == gid]
    R = R.merge(P[["player_id", "player_name", "nickname"]], on="player_id", how="left")
    return {int(r.pid_raw): (int(r.player_id), r.nickname, r.player_name) for r in R.dropna(subset=["pid_raw"]).itertuples()}


def actions(gid, tm, per, t0, t1, home, clean=False):
    """The team's SPADL actions (in time order). With clean=True they are tidied for the figure:
    (1) a carry (dribble) at the same time as the previous action is an artefact of the converter and is dropped (e.g. a carry
        going backwards at the time of an interception or a pass);
    (2) when the end of an action and the start of the next are more than 3 m apart, a carry by the player of the next action is
        interpolated (source = interp; e.g. a 10-second run with the ball after a reception that SPADL does not contain),
        only if the previous action is a successful ball movement and the next one does not win the ball (tackle, interception,
        keeper action, clearance). Tackles, interceptions and keeper actions are points: end = start."""
    A = spadl(gid); A = A[(A.team_id == tm) & (A.period_id == per) & (A.time_seconds >= t0 - 0.3) & (A.time_seconds <= t1 + 0.3)].sort_values(["time_seconds", "action_id"])
    A = A[A.type_id != 20].copy()                                                   # drop non_action
    if not home:
        for c, L_ in (("start_x", 105.0), ("end_x", 105.0), ("start_y", 68.0), ("end_y", 68.0)): A[c] = L_ - A[c]
    A["source"] = "spadl"
    if not clean: return A
    A = A.reset_index(drop=True); dt0 = A.time_seconds.diff().fillna(1.0)
    A = A[~((A.type_id == 21) & (dt0.abs() < 1e-6))].reset_index(drop=True)
    pt = A.type_id.isin([9, 10, 14, 15, 16, 17])                                   # tackles, interceptions, keeper actions are points: end = start
    A.loc[pt, "end_x"] = A.loc[pt, "start_x"]; A.loc[pt, "end_y"] = A.loc[pt, "start_y"]
    rows = []
    for i in range(len(A)):
        if i > 0:
            a, b = A.iloc[i - 1], A.iloc[i]
            gap = float(np.hypot(b.start_x - a.end_x, b.start_y - a.end_y))
            # interpolate only after a successful ball movement (pass, cross, carry, ...) that is not followed by a ball-winning action (no interpolation across a duel or an opponent's touch)
            ok = int(a.result_id) == 1 and int(a.type_id) in (0, 1, 2, 3, 4, 5, 6, 7, 21, 22) and int(b.type_id) not in (9, 10, 14, 15, 16, 17, 18)
            if gap > 3.0 and ok and np.isfinite(gap):
                r = b.copy(); r["type_id"] = 21; r["result_id"] = 1; r["start_x"], r["start_y"], r["end_x"], r["end_y"] = a.end_x, a.end_y, b.start_x, b.start_y
                r["time_seconds"] = float(a.time_seconds) + 0.01; r["source"] = "interp"; r["action_id"] = -1; rows.append(r)
        rows.append(A.iloc[i])
    return pd.DataFrame(rows).reset_index(drop=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--list", action="store_true"); ap.add_argument("--pick", default=""); a = ap.parse_args()
    S = load(); G = pd.read_parquet(f"{OUT}/games.parquet").set_index("match_id")
    if a.list:
        C = candidates(S); n = []
        for r in C.itertuples():
            home = r.team_id == G.home_team_id[r.match_id]; n.append(len(actions(r.match_id, r.team_id, r.period, r.t0, r.t1, home)))
        C["n_act"] = n; C = C[(C.n_act >= 8) & (C.n_act <= 20)].sort_values(["goal", "xg"], ascending=False)
        os.makedirs(f"{OUT}/check", exist_ok=True); C.to_csv(f"{OUT}/check/fig2_candidates.csv", index=False)
        pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 60)
        print(f"후보 {len(C)} (득점 {int(C.goal.sum())}, 건너뛰기 {int(C.skip.sum())}, 재진입 {int(C.reentry.sum())})"); print(C.head(40).to_string(index=False))
    if a.pick:
        rows = []; md = []
        TN = pd.read_csv(f"{VA}/teams.csv").set_index("team_id")
        for n_, key in enumerate(a.pick.split(","), 1):
            g, tm, pid = map(int, key.split(":")); d = S[(S.match_id == g) & (S.team_id == tm) & (S.poss_id == pid)].sort_values("k")
            per = int(d.period.iloc[0]); t0, t1 = float(d.t_start.min()), float(d.t_end.max()); home = tm == G.home_team_id[g]
            A = actions(g, tm, per, t0, t1, home, clean=True); nm = roster_names(g)
            ss = d.t_start.to_numpy(); ee = d.t_end.to_numpy()
            for r in A.itertuples():
                t = float(r.time_seconds); inside = np.flatnonzero((ss <= t + 1e-6) & (t < ee + 1e-6))
                j = int(inside[-1]) if len(inside) else int(np.argmin(np.minimum(np.abs(ss - t), np.abs(ee - t))))
                cid, ko, ro = nm.get(int(r.player_id), (-1, None, None)) if r.player_id == r.player_id else (-1, None, None)
                rows.append(dict(possession=n_, match_id=g, date=G.date[g], team=TN.team_name_ko.get(tm), team_en=TN.team_name.get(tm), period=per, t=round(t, 2),
                                 player_id=cid, player_ko=ko, player_en=ro, action=SPADL_TYPES[int(r.type_id)], result=RESULTS[int(r.result_id)],
                                 start_x=round(r.start_x, 2), start_y=round(r.start_y, 2), end_x=round(r.end_x, 2), end_y=round(r.end_y, 2),
                                 phase=KO[int(d.phase_code.iloc[j])], segment=int(d.k.iloc[j]) + 1, segment_pts=int(d.pts.iloc[j]), source=r.source))
            opp = int(G.away_team_id[g]) if home else int(G.home_team_id[g])
            segs = " · ".join(f"{k + 1} {KO[p]} {q}점" for k, p, q in zip(d.k, d.phase_code, d.pts))
            md.append((n_, g, G.date[g], TN.team_name_ko.get(tm), TN.team_name_ko.get(opp), per, t0, t1, "→".join(KO[p] for p in d.phase_code), int(d.pts.sum()), segs,
                       int(d.n_goals.sum() > 0), float(d.xg_bepro.sum()), len(A)))
        T = pd.DataFrame(rows); os.makedirs(FIG, exist_ok=True); T.to_csv(f"{FIG}/fig2_possessions.csv", index=False)
        print(T.to_string(index=False))
        for m in md: print(m)
