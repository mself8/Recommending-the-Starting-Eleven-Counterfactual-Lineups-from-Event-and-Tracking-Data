"""Numbers of Sections 5 and 6 (and Figures 3-9) that the other scripts do not print in the form the paper uses.
Nothing is fitted: every value is read or counted from the saved match tables and the figure data of the other steps.
  Match facts  dates, scores, goal and substitution minutes, starts, league positions, runs of results and back lines:
               labels26 games and line-ups, the shot table of the event pipeline (goals with minute and period),
               the recommender cases of 2025 (coach's formation of every test team-match).
  Derived      opponent records of Figure 3 (the record enters the model as a log, see story_fig3_decomp.py), shares,
               percentages, card averages and ranks that the text quotes from the figure data.
Conventions of the paper:
  minutes      broadcast minutes: a goal at 47:30 of the first half is 45+3', at 58:30 of the second half 59' (the shot
               table and the line-ups give the clock of the second half from 45).
  positions    league points, then goals scored, goal difference and wins (K League rules); K League 1 splits into the
               top six and the bottom six after round 33 and the final positions keep the two groups apart.
  scores       the team named first in the sentence comes first.
  dates        American style: "March 15, 2026", "March 16" without the year, "Mar 2" in Figure 7.
Inputs: <DATA_ROOT>/pipe/labels26, <DATA_ROOT>/pipe/ingest26/a26_merged/ssac27_xg/shot_xg.parquet,
<DATA_ROOT>/pipe/recommend/cases/cases_A.pkl, <DATA_ROOT>/pipe/model/points_v3_auxd/{A,B}_aux/splits.json,
<REPO_ROOT>/figures/data_auxdfrn/*, <REPO_ROOT>/figures/data_auxd/fig6_players_all.csv,
<DATA_ROOT>/pipe/player_phase_points/final (player-match minutes of the Figure 8 panel), <DATA_ROOT>/pipe/tensor_v3_prov1119 (event counts),
<DATA_ROOT>/pipe/recommend_auxdfrn/opp_examples/triple_2025_2354_165326_165386_206638.json, <SCRATCH_DIR>/fig3_decomp.csv
(story_fig3_decomp.py) and, if present, <REPO_ROOT>/plan/logs/story_fig4_levels.out (printed by story_fig4_levels.py).
python paper/numbers_B.py   (output: printed and <REPO_ROOT>/plan/numbers_B.json)"""
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

import repo_paths as RP

PIPE = Path(f"{RP.DATA}/pipe"); LAB = PIPE / "labels26"; FD = Path(f"{RP.REPO}/figures/data_auxdfrn")
K1, K2 = "K-LEAGUE1", "K-LEAGUE2"
ANYANG, GANGWON, JEONBUK, JEJU, DAEJEON, INCHEON = 4654, 4643, 4640, 4641, 4657, 4646
G = pd.read_parquet(LAB / "games.parquet"); GI = G.set_index("match_id")
L = pd.read_parquet(LAB / "lineups.parquet")
P = pd.read_parquet(LAB / "points_clear.parquet")
SHOT = pd.read_parquet(PIPE / "ingest26" / "a26_merged" / "ssac27_xg" / "shot_xg.parquet")
DASH, PRIME = "–", "′"


def day(d, year=True, short=False):
    d = pd.Timestamp(d); s = f"{d.strftime('%b' if short else '%B')} {d.day}"
    return f"{s}, {d.year}" if year else s


def score(m, team):
    g = GI.loc[m]; a, b = (g.home_score, g.away_score) if g.home_team_id == team else (g.away_score, g.home_score)
    return f"{int(a)}{DASH}{int(b)}"


def results(team, season, league=K1):
    g = G[(G.season == season) & (G.league == league) & ((G.home_team_id == team) | (G.away_team_id == team))].sort_values(["date", "match_id"])
    home = (g.home_team_id == team).to_numpy(); gf = np.where(home, g.home_score, g.away_score); ga = np.where(home, g.away_score, g.home_score)
    return pd.DataFrame(dict(match_id=g.match_id.to_numpy(), date=g.date.to_numpy(), res=np.select([gf > ga, gf == ga], ["W", "D"], "L")))


def table(season, league, before=None, upto_round=None):
    g = G[(G.season == season) & (G.league == league)].copy(); g["rnd"] = g["round"].str.extract(r"(\d+)")[0].astype(int)
    if before is not None: g = g[g.date < before]
    if upto_round is not None: g = g[g.rnd <= upto_round]
    h = pd.DataFrame(dict(team=g.home_team_id, gf=g.home_score, ga=g.away_score)); a = pd.DataFrame(dict(team=g.away_team_id, gf=g.away_score, ga=g.home_score))
    r = pd.concat([h, a]); r["pts"] = np.select([r.gf > r.ga, r.gf == r.ga], [3, 1], 0); r["w"] = (r.gf > r.ga).astype(int)
    t = r.groupby("team")[["pts", "gf", "ga", "w"]].sum(); t["gd"] = t.gf - t.ga
    return t.sort_values(["pts", "gf", "gd", "w"], ascending=False)


def position(team, season, league, before):
    return list(table(season, league, before=before).index).index(team) + 1


def final_position(team, season, league):
    t = table(season, league)
    if league == K1:                                                          # split after round 33
        top = set(table(season, league, upto_round=33).index[:6]); t["grp"] = [0 if x in top else 1 for x in t.index]
        t = t.sort_values(["grp", "pts", "gf", "gd", "w"], ascending=[True, False, False, False, False])
    return list(t.index).index(team) + 1


def run_before(team, season, before, keep):
    """Length of the run of league results just before a date for which keep(result) holds."""
    n = 0
    for x in results(team, season).query("date < @before").res.tolist()[::-1]:
        if not keep(x): break
        n += 1
    return n


def fminute(period, clock):
    n = int(math.floor(clock)) + 1
    if period == 1 and n > 45: return f"45+{n - 45}{PRIME}"
    if period == 2 and n > 90: return f"90+{n - 90}{PRIME}"
    return f"{n}{PRIME}"


def fminute_n(period, clock):
    return int(math.floor(clock)) + 1


def goals(m):
    s = SHOT[(SHOT.game_id == m) & (SHOT.goal == 1)].sort_values(["period_id", "minute"])
    assert len(s) == int(GI.loc[m, "home_score"] + GI.loc[m, "away_score"]), f"goals of match {m} do not add up to the score"
    return s


def score_at(m, team, period, clock):
    s = goals(m); b = s[(s.period_id < period) | ((s.period_id == period) & (s.minute < clock))]
    a = int((b.team_id == team).sum()); return f"{a}{DASH}{len(b) - a}"


def clock_of(m, p, which):
    r = L[(L.match_id == m) & (L.player_id == p)].iloc[0]; per, t = (r.on_period, r.on_t) if which == "on" else (r.off_period, r.off_t)
    return int(per), (45.0 if per == 2 else 0.0) + float(t) / 60.0


def starts(p, team, season, through=None, before=None):
    ids = results(team, season).match_id.tolist(); j = ids.index(through if through is not None else before)
    ids = ids[: j + 1] if through is not None else ids[:j]
    return int(L[L.match_id.isin(ids) & (L.player_id == p)].started.sum()), len(ids)


def s51():
    out = {}
    out["gangwon_anyang_date"] = day(GI.loc[219079, "date"])
    # Anyang's create points let through per match in 2025 (mean of the opponents' create points), rank among K League 1 sides
    p = P[(P.season == 2025) & (P.league == K1)]
    oc = p.merge(p[["match_id", "team_id", "P_cr"]].rename(columns={"team_id": "opp_id", "P_cr": "opp_cr"}), on=["match_id", "opp_id"])
    r = oc.groupby("team_id").opp_cr.mean().rank(ascending=False, method="min")
    out["season_anyang_most_create_conceded_k1"] = 2025 if int(r[ANYANG]) == 1 else None
    # Jeju's first matches of 2026 before 15 March: create points of the opponents
    j = P[(P.season == 2026) & (P.league == K1) & (P.team_id == JEJU) & (P.date < "2026-03-15")]
    o = P.set_index(["match_id", "team_id"]).P_cr
    out["jeju_2026_matches_before"] = int(len(j)); out["jeju_2026_create_conceded_per_match"] = float(np.mean([o[(m, t)] for m, t in zip(j.match_id, j.opp_id)]))
    # Figure 3 data and the decomposition of Gangwon's create points (log scale)
    F3 = pd.read_csv(FD / "fig3a_v5_mu.csv").set_index("opp_id"); out["n_opponents"] = int(len(F3))
    pct = {k: 100 * (float(F3.loc[t, "us_cr"]) / float(F3.loc[INCHEON, "us_cr"]) - 1) for k, t in (("Jeju", JEJU), ("Anyang", ANYANG))}
    out["create_more_than_incheon_pct"] = pct; out["create_more_than_incheon_pct_nearest_10"] = {k: int(round(v / 10) * 10) for k, v in pct.items()}
    Dc = pd.read_csv(Path(RP.SCRATCH) / "fig3_decomp.csv"); Dc = Dc[Dc.phase == "cr"].set_index("opp")
    out["opp_create_conceded_record"] = {k: float(np.exp(Dc.loc[k, "raw_conceded"])) for k in ("Jeju", "Anyang", "Incheon")}
    # Figure 4 (Ulsan HD FC, three rounds of 2025): dates and the card of the outlined striker = mean of his cards against the
    # strikers of the other two rounds who were in that round's squad (same rule as figures/fig4_ulsan_v11.py)
    T = json.load(open(PIPE / "recommend_auxdfrn" / "opp_examples" / "triple_2025_2354_165326_165386_206638.json", encoding="utf-8"))
    story = {0: ("Lee Hui-gyun", 1), 1: ("Erick Samuel Farias", 8), 2: ("Heo Yool", 2)}          # striker, card row in the text
    out["ulsan_n_rounds"] = len(T["rounds"]); out["ulsan_rounds"] = []
    for j, rd in enumerate(T["rounds"]):
        p = [x for x in rd["per"] if x["name"].split(" (")[0] == story[j][0]][0]
        cards = np.array([q["card"] for q in p["pairs"] if q["in_pools"][j]])
        out["ulsan_rounds"].append(dict(match_id=rd["match_id"], date=day(rd["date"], year=False), date_full=day(rd["date"]), home=bool(rd["home"]),
                                        venue="home" if rd["home"] else "away",
                                        striker=story[j][0], card_row=float(cards[:, story[j][1]].mean()), card_total=float(cards.sum(1).mean()), n_pairs=int(len(cards))))
    return out


def s52():
    m, out = 219228, {}
    out["date"] = day(GI.loc[m, "date"])
    out["gangwon_position_before"] = position(GANGWON, 2026, K1, GI.loc[m, "date"]); out["jeonbuk_position_before"] = position(JEONBUK, 2026, K1, GI.loc[m, "date"])
    out["jeonbuk_unbeaten_run_before"] = run_before(JEONBUK, 2026, GI.loc[m, "date"], lambda x: x != "L")
    g = goals(m); first = g.iloc[0]; out["first_goal_team"] = int(first.team_id); out["first_goal_minute"] = fminute_n(int(first.period_id), float(first.minute))
    xi = L[(L.match_id == m) & (L.team_id == GANGWON) & L.started]; out["gangwon_midfield_starters"] = int(xi.position.isin(["CDM", "CM", "CAM"]).sum())
    per, c_on = clock_of(m, 692380, "on"); out["sub_minutes_played"] = int(math.floor(c_on))
    eq = g[g.team_id == GANGWON].iloc[0]; out["equalizer_minutes_after_sub"] = fminute_n(int(eq.period_id), float(eq.minute)) - fminute_n(per, c_on)
    out["score_at_sub"] = score_at(m, GANGWON, per, c_on); out["final"] = score(m, GANGWON)
    # the substitute's league goals of 2026 before this match, and how many of them came after he came on from the bench
    k1 = G[(G.season == 2026) & (G.league == K1) & (G.date < GI.loc[m, "date"])].match_id
    h = SHOT[(SHOT.player_id == 692380) & (SHOT.goal == 1) & SHOT.game_id.isin(k1)].merge(L[["match_id", "player_id", "started"]], left_on=["game_id", "player_id"], right_on=["match_id", "player_id"])
    out["sub_goals_2026_before"] = int(len(h)); out["sub_goals_2026_before_from_bench"] = int((~h.started).sum())
    # Gangwon's expected points with the coach's eleven (printed by story_fig4_levels.py)
    log = Path(f"{RP.REPO}/plan/logs/story_fig4_levels.out")
    if log.exists():
        txt = log.read_text(encoding="utf-8"); mu = {k: float(re.search(rf"^{k}\s+([0-9.]+)", txt, re.M).group(1)) for k in ("build-up", "create", "finish", "transition", "set play")}
        out["gangwon_mu_coach_xi"] = mu; out["gangwon_mu_coach_xi_total"] = sum(mu.values())
    return out


def s53():
    out = {}
    red = L[(L.player_id == 62069) & L.red_card & L.match_id.isin(G[(G.season == 2025) & (G.league == K1)].match_id)]
    m = int(red.match_id.iloc[0]); out["red_card_date"] = day(GI.loc[m, "date"])
    out["starts_through_red_card_match"], out["jeonbuk_matches_through"] = starts(62069, JEONBUK, 2025, through=m)
    per, c = clock_of(m, 62069, "off"); out["score_at_red_card"] = score_at(m, JEONBUK, per, c); out["final_red_card_match"] = score(m, JEONBUK)
    nxt = 165334; out["next_match_date"] = day(GI.loc[nxt, "date"], year=False); out["next_match_date_full"] = day(GI.loc[nxt, "date"])
    out["absent_in_squad_next_match"] = bool(((L.match_id == nxt) & (L.player_id == 62069)).any())
    out["pick_starts_before"], _ = starts(411440, JEONBUK, 2025, before=nxt)
    out["final_next_match"] = score(nxt, JEONBUK); out["only_goal_penalty"] = bool(goals(nxt).pen.iloc[0] == 1) and len(goals(nxt)) == 1
    ca = pd.read_csv(FD / "absence_cands_morning.csv"); ca = ca[(ca.match_id == nxt) & (ca.team_id == JEONBUK) & (ca.absent_id == 62069)]
    out["pick_rank"] = 1 + int((ca.total > 0).sum())                            # the pick scores 0 (the change is measured from it)
    r = results(JEONBUK, 2025); i = r.index[r.match_id == nxt][0]; n = 1
    for x in r.loc[: i - 1].res.tolist()[::-1]:
        if x == "W": break
        n += 1
    out["first_win_in"] = n
    return out


def s54():
    out = {}
    out["anyang_k2_title_season"] = [s for s in (2024,) if final_position(ANYANG, s, K2) == 1][0]
    out["anyang_k1_2025_final_position"] = final_position(ANYANG, 2025, K1)
    C = pd.read_pickle(PIPE / "recommend" / "cases" / "cases_A.pkl"); C = C[(C.team_id == ANYANG) & (C.split == "test")]
    back = [int(np.asarray(g)[0].sum()) for g in C.coach_G]; out["anyang_2025_back_four"] = int(sum(b == 4 for b in back)); out["anyang_2025_matches"] = int(len(back)); out["anyang_2025_season"] = int(GI.loc[int(C.match_id.iloc[0]), "season"])
    SH = pd.read_csv(FD / "fig7_anyang2026_shapes.csv").sort_values("date").reset_index(drop=True)
    out["season"] = int(pd.Timestamp(SH.date.iloc[0]).year); out["n_matches"] = int(len(SH))
    out["coach_first_back"] = int(SH.coach_back.iloc[0]); k = int((SH.coach_back == 4).idxmax())
    out["coach_back_four_from"] = day(SH.date.iloc[k], year=False); out["coach_back_four_from_back"] = int(SH.coach_back.iloc[k]); out["coach_back_four_from_home"] = bool(SH.home.iloc[k])
    out["rec_back_four"] = int((SH.rec_back == 4).sum()); out["rec_first_back_four_match"] = int((SH.rec_back == 4).idxmax()) + 1
    out["first_date"] = day(SH.date.iloc[0], year=False); out["last_date"] = day(SH.date.iloc[-1], year=False)
    for tag, d in (("back_three", SH[SH.coach_back == 3]), ("back_four", SH[SH.coach_back == 4])):
        out[tag] = dict(n=int(len(d)), w=int((d.points == 3).sum()), d=int((d.points == 1).sum()), l=int((d.points == 0).sum()), ppm=float(d.points.mean()),
                        period=f"{day(d.date.iloc[0], False, True)} {DASH} {day(d.date.iloc[-1], False, True)}")
    out["coach_matches_before_back_four"] = k
    return out


def s55():
    """Section 5.5 (player map, Figure 8): ranks of the four players in the text.
    Phase points: figures/data_auxd/fig6_players_all.csv (per 90, minutes-weighted over 2025-26; rank 1 = highest, ties share the lower rank).
    Event rates per 90 over the same player-matches: counts of the input tensor, minutes of player_phase_points/final."""
    F = pd.read_csv(f"{RP.REPO}/figures/data_auxd/fig6_players_all.csv").set_index("player_id")
    R = F[[c for c in F.columns if c.startswith("m_")]].rank(ascending=False, method="min").astype(int)
    mf = F.grp == "MF"; RM = F.loc[mf, [c for c in F.columns if c.startswith("m_")]].rank(ascending=False, method="min").astype(int)
    YAZAN, LINGARD, PARK, SABBAG = 530218, 500124, 145654, 600202
    mins, cnt = [], []
    for s in (2025, 2026):
        q = set(pd.read_csv(PIPE / "player_phase_points" / "final" / f"fig6_players_{s}.csv").player_id)
        pm = pd.read_parquet(PIPE / "player_phase_points" / "final" / f"{s}.parquet", columns=["match_id", "player_id", "minutes", "match_excluded"])
        pm = pm[(~pm.match_excluded) & pm.player_id.isin(q)]; mins.append(pm.groupby("player_id").minutes.sum())
        tv = PIPE / "tensor_v3_prov1119" / str(s); rows = {r["id"]: r["i"] for r in json.load(open(tv / "rows.json", encoding="utf-8"))["rows"]}
        c = pd.read_parquet(tv / "cells.parquet", columns=["match_id", "player_id", "row", "count"])
        cnt.append(c.merge(pm[["match_id", "player_id"]], on=["match_id", "player_id"]))
    M = pd.concat(mins, axis=1).fillna(0.0).sum(axis=1).reindex(F.index); C = pd.concat(cnt, ignore_index=True)
    assert float((M - F.minutes).abs().max()) < 1e-6                         # same minutes as the map
    per90 = lambda ids: C[C.row.isin([rows[i] for i in ids])].groupby("player_id")["count"].sum().reindex(F.index).fillna(0.0) / M * 90.0   # noqa: E731
    shots, tackles = per90(["E28", "E29", "E30"]), per90(["E31"])              # shots (foot, head, direct free kick; penalties are not in the tensor), tackles won
    return dict(n_players=int(len(F)), n_midfielders=int(mf.sum()),
                yazan_rank_build_up=int(R.loc[YAZAN, "m_bu"]), yazan_rank_create=int(R.loc[YAZAN, "m_cr"]),
                lingard_rank_finish_mf=int(RM.loc[LINGARD, "m_fin"]), lingard_shots_per90=float(shots[LINGARD]),
                lingard_rank_shots_per90_mf=int(shots[mf].rank(ascending=False, method="min")[LINGARD]),
                park_rank_high_block_mf=int(RM.loc[PARK, "m_hb"]), park_rank_low_block_mf=int(RM.loc[PARK, "m_lb"]),
                park_tackles_won_per90=float(tackles[PARK]), park_rank_tackles_won_per90=int(tackles.rank(ascending=False, method="min")[PARK]),
                sabbag_rank_transition=int(R.loc[SABBAG, "m_tr"]), sabbag_rank_finish=int(R.loc[SABBAG, "m_fin"]),
                **goals_k1_2025(LINGARD, SABBAG))


def goals_k1_2025(lingard, sabbag):
    """League goals of 2025 (K League 1, shot table, penalties included) of the two forwards quoted in Section 5.5."""
    g = SHOT[SHOT.game_id.isin(G[(G.season == 2025) & (G.league == K1)].match_id) & (SHOT.goal == 1)].groupby("player_id").size()
    return dict(lingard_goals_k1_2025=int(g.get(lingard, 0)), sabbag_goals_k1_2025=int(g.get(sabbag, 0)),
                sabbag_rank_goals_k1_2025=int(g.rank(ascending=False, method="min")[sabbag]))


def s6():
    m, out = 165460, {}
    out["date"] = day(GI.loc[m, "date"])
    out["anyang_position_before"] = position(ANYANG, 2025, K1, GI.loc[m, "date"]); out["daejeon_position_before"] = position(DAEJEON, 2025, K1, GI.loc[m, "date"])
    out["anyang_losing_run_before"] = run_before(ANYANG, 2025, GI.loc[m, "date"], lambda x: x == "L")
    out["dm_starts_through"], _ = starts(500836, ANYANG, 2025, through=m)
    N = json.load(open(FD / "fig8_anyang_daejeon_numbers.json", encoding="utf-8"))
    C = pd.read_csv(FD / "fig8_anyang_daejeon_card.csv"); c = C[C.card.str.contains("Han Ga-ram → Matheus Oliveira", regex=False)].iloc[0]
    Pr = pd.read_csv(FD / "fig8_anyang_daejeon_pred.csv"); assert len(Pr) == 4           # rows: coach's eleven (Anyang, Daejeon), recommended eleven (Anyang, Daejeon)
    out["swap_pct"] = dict(create=100 * c.cr / Pr.mu_cr.iloc[0], finish=100 * c.fin / Pr.mu_fin.iloc[0], opp_create_medium_block=100 * c.mb / Pr.mu_cr.iloc[1])
    S = pd.read_csv(FD / "fig8_anyang_daejeon_segments.csv"); t1 = float(N["first_rec_sub_elapsed"])
    out["points_before_change"] = {str(t): int(S[(S.team_id == t) & (S.elapsed <= t1)].pts.sum()) for t in (ANYANG, DAEJEON)}
    out["points_after_change"] = {str(t): int(S[(S.team_id == t) & (S.elapsed > t1)].pts.sum()) for t in (ANYANG, DAEJEON)}
    g = goals(m); us = them = 0; out["goals"] = []
    for x in g.itertuples():
        mine = int(x.team_id) == ANYANG; us += mine; them += (not mine)
        out["goals"].append(dict(team=int(x.team_id), minute=fminute(int(x.period_id), float(x.minute)), minute_n=fminute_n(int(x.period_id), float(x.minute)), score=f"{us}{DASH}{them}"))
    out["final"] = score(m, ANYANG)
    X = pd.read_csv(FD / "fig8_anyang_daejeon_xi.csv"); ins = X[(X["shape"] == N["rec_shape"]) & X.changed].player_id.tolist()
    on = L[(L.match_id == m) & L.player_id.isin(ins) & (~L.started)]; out["rec_ins_on_at_half_time"] = int(((on.on_period == 2) & (on.on_t < 1.0)).sum()); out["rec_ins"] = len(ins)
    lab = {}
    for p, nm, which in ((500836, "Han Ga-ram", "off"), (375700, "Yago Cesar", "off"), (145741, "Kim Jeong-hyeon", "on"), (500848, "Matheus Oliveira", "on")):
        per, c_ = clock_of(m, p, which); lab[nm] = f"{which} {fminute(per, c_)}"
    out["figure_sub_labels"] = lab
    return out


def common():
    seasons = set()
    for te in ("A", "B"):
        sp = json.load(open(PIPE / "model" / "points_v3_auxd" / f"{te}_aux" / "splits.json")); seasons |= set(GI.loc[sp["test"], "season"].astype(int))
    return dict(test_seasons=sorted(seasons), n_test_seasons=len(seasons))


def main():
    out = dict(common=common(), s51=s51(), s52=s52(), s53=s53(), s54=s54(), s55=s55(), s6=s6())   # v6.70 sections: 5.4 changing shape, 5.5 players seen by phase
    print(json.dumps(out, indent=1, ensure_ascii=False))
    d = Path(f"{RP.REPO}/plan"); d.mkdir(parents=True, exist_ok=True); json.dump(out, open(d / "numbers_B.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
