"""[Variant: regular starter = started at least 4 of the team's previous 5 matches (after the team has played at least 5 matches in that season); everything else as in absence.py]
Analysis of absent regular starters: test team-matches of 2025 and 2026. Uses pre-match information only. Outputs numbers only, no interpretation.
Regular starter = started at least a share thr of the team's matches of that season before that match (from the squad data), with at least 5 starts. thr = 0.6 (default), sensitivity 0.5 and 0.7.
Absence = the regular starter is not in the match-day squad of that match (a26 vaep_all/players.csv).
Reason: suspension (sending-off) = sent off in the team's previous match (lineups off_reason 'red' or red_card) / suspension (yellow-card accumulation) = in the previous match, the season's accumulated yellow cards (one card per match counted; two yellows = sending-off)
  reached 5, 8, 10 or 12 / otherwise = unknown reason. The card records (a26_merged/cards.parquet) cover only part of the 2026 matches, so for the later 2026 matches yellow-card accumulation cannot be determined (flagged).
Coach's replacement (pick) = among the coach's starters in the same position group as the absent regular (fc.GROUP; group of the absent regular = his most frequent starting position in that season before the match), the player with the lowest start share before the match.
Candidates = pick + bench players of the same group. Card = the change when only pick's place in the coach's eleven is replaced (opponent = expected eleven = the opponent's starters in its previous match, as in Section 5.3 of the paper; if missing, the confirmed eleven).
'If the absent regular had played' = the absent regular in pick's place (rating as of that date). Model replacement (one place) = the candidate with the largest ΔD̂. Agreement = pick is that maximum (all candidates ΔD̂ ≤ 0).
Recommender agreement (for reference) = pick is in the recommended eleven of that match (dump). Outcomes = npxG difference (team − opponent), points (3/1/0).
Output: figures/data/absence_cases_morning.csv (absence cases), absence_cands_morning.csv (candidate cards)
"""
import json
from collections import Counter

import numpy as np
import pandas as pd

import fc
from rcommon import A26

THR = (0.5, 0.6, 0.7)


def main():
    g = fc.games(); pl = fc.squads().copy(); pl["date"] = pl.game_id.map(g.date).astype(str).str[:10]; pl["season"] = pl.game_id.map(g.season)
    L = fc.lineups(); pm = {int(k): int(v) for k, v in json.load(open(A26 / "pid_merge.json")).items()}
    cd = pd.read_parquet(A26 / "cards.parquet"); cd["pid"] = cd.player_id.map(lambda p: pm.get(int(p), int(p))); cd = cd[cd.game_id.isin(g.index)]
    cd["date"] = cd.game_id.map(g.date).astype(str).str[:10]; cd["season"] = cd.game_id.map(g.season)
    card_last = cd.groupby(["season", cd.game_id.map(g.league)]).date.max().to_dict()
    reds = set(zip(L[(L.off_reason == "red") | L.red_card.astype(bool)].match_id.astype(int), L[(L.off_reason == "red") | L.red_card.astype(bool)].player_id.astype(int)))
    tn = pd.read_parquet(fc.XG / "team_npxg.parquet"); npx = dict(zip(zip(tn.game_id.astype(int), tn.team_id.astype(int)), tn.npxg.astype(float)))
    rows, cands = [], []
    for season, te in ((2025, "A"), (2026, "B")):
        C = fc.crow(te); D = fc.dump(season); P = pl[pl.season == season]
        for (m, t), r in C.items():
            d = r.date; lg = g.loc[m, "league"]; tm = P[P.team_id == t]; before = tm[tm.date < d]; nb = before.game_id.nunique()
            if nb == 0: continue
            st = before[before.is_starter.astype(bool)]; starts = st.groupby("player_id").game_id.nunique(); rate = (starts / nb).to_dict()
            squad = set(P[(P.game_id == m) & (P.team_id == t)].player_id.astype(int))
            prev_m = before.sort_values(["date", "game_id"]).game_id.iloc[-1] if nb else None
            gl = before.drop_duplicates("game_id").sort_values(["date", "game_id"]).game_id.tolist()
            if len(gl) < 5: continue
            last5 = set(gl[-5:]); recent = st[st.game_id.isin(last5)].groupby("player_id").game_id.nunique().to_dict()
            regs = [int(p) for p, n in recent.items() if n >= 4 and int(p) not in squad]
            if not regs: continue
            mpos = st.groupby("player_id").starting_position_name.agg(lambda s: Counter(s.dropna()).most_common(1)[0][0] if s.notna().any() else "").to_dict()
            used = set(); oc = C.get((m, int(r.opp_id))); exp = list(oc.prev) if oc is not None and oc.prev is not None and len(oc.prev) == 11 else None
            hs, as_ = int(g.loc[m, "home_score"]), int(g.loc[m, "away_score"]); us, th = (hs, as_) if r.home else (as_, hs); pts = 3 if us > th else 1 if us == th else 0
            for a in sorted(regs, key=lambda p: (-recent.get(p, 0), -rate[p])):
                gp = fc.GROUP.get(mpos.get(a, ""), "")
                if not gp or gp == "GK": continue
                stand = [p for p in r.coach if fc.GROUP.get(fc.pos_of(m, p, season), "") == gp and p not in used]
                if not stand: continue
                pick = min(stand, key=lambda p: rate.get(p, 0.0)); used.add(pick)
                # reason
                reason = "사유 미상"; ycount = None; yc_ok = d <= card_last.get((season, lg), "0000")
                if prev_m is not None and (int(prev_m), a) in reds: reason = "징계(퇴장)"
                elif yc_ok and prev_m is not None:
                    ys = cd[(cd.pid == a) & (cd.season == season) & (cd.date < d) & (cd.yellow == 1)]
                    n_all = len(ys); n_prev = len(ys[ys.game_id != int(prev_m)]) if (ys.game_id == int(prev_m)).any() else None; ycount = n_all
                    if n_prev is not None and any(n_prev < k <= n_all for k in (5, 8, 10, 12)): reason = "징계(경고 누적)"
                bench = [q for q in P[(P.game_id == m) & (P.team_id == t) & (~P.is_starter.astype(bool))].player_id.astype(int) if fc.GROUP.get(fc.pos_of(m, q, season), "") == gp]
                ox = exp if exp else None
                att, dfn, dD = fc.swap(te, m, t, pick, a, opp_xi=ox)
                best, best_d = pick, 0.0
                for q in bench:
                    at2, df2, d2 = fc.swap(te, m, t, pick, q, opp_xi=ox)
                    cands.append(dict(season=season, match_id=m, team_id=t, absent_id=a, cand_id=q, is_pick=False, **fc.card_row("", at2, df2, d2)))
                    if d2 > best_d: best, best_d = q, d2
                rec = D[(m, t)]["rec"]
                rows.append(dict(season=season, match_id=m, team_id=t, date=d, league=lg, team=fc.tname(t), opp=fc.tname(r.opp_id), home=bool(r.home), absent_id=a, absent_group=gp,
                                 absent_rate=round(rate[a], 3), absent_starts=int(starts[a]), recent_starts=int(recent.get(a, 0)), team_matches_before=nb, reason=reason, yellow_before=ycount, yellow_data=yc_ok,
                                 pick_id=pick, pick_rate=round(rate.get(pick, 0.0), 3), n_bench=len(bench), best_id=best, slot_agree=best == pick, gap_slot=best_d, rec_has_pick=pick in set(rec),
                                 rec_has_absent_group_new=any(fc.GROUP.get(fc.pos_of(m, p, season), "") == gp for p in rec if p not in set(r.coach)), opp_xi="예상" if ox else "확정",
                                 **fc.card_row("loss_", att, dfn, dD), loss_sD=dD / fc.sD(te), npxg_diff=(npx.get((m, t), np.nan) - npx.get((m, int(r.opp_id)), np.nan)), points=pts, score=f"{us}-{th}"))
        print(f"  {season}: 결장 사례 {sum(1 for x in rows if x['season'] == season)} (기준 직전 5경기 중 4경기 이상 선발)", flush=True)
    A = pd.DataFrame(rows); A.to_csv(fc.FIGD / "absence_cases_recent.csv", index=False); pd.DataFrame(cands).to_csv(fc.FIGD / "absence_cands_recent.csv", index=False)
    print("경고 기록 마지막 날짜:", card_last)


if __name__ == "__main__":
    main()
