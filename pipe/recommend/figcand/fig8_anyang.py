"""Case data for Figure 8 and Section 6: 2025-08-24, FC Anyang vs Daejeon Hana Citizen (home, 3–2), match 165460. Does not draw.
Left: formation and slots of the coach's eleven and the recommended eleven (5 lines × 3 lanes; coach = line-up coordinates, recommendation = recommender assignment), changed players, one-player card of Matheus Oliveira.
Right: time course of both teams' phase points. Observed = points segments at their end time (same data as the flow D computation), predicted = pre-match μ (coach's eleven and recommended eleven) divided by the match length, per 90 minutes.
  Time: elapsed = actual elapsed minutes including first-half stoppage time (as in the flow computation), clock = match clock (second half = 45 + elapsed minutes of the second half).
Output: figures/data/fig8_anyang_daejeon_xi.csv, _card.csv, _segments.csv, _minute.csv, _events.csv, _pred.csv, _numbers.json
"""
import json

import numpy as np
import pandas as pd

import fc
import fig8
import press_tab as PT

M, T_ID, SEASON, TE = 165460, 4654, 2025, "A"
PRE = fc.FIGD / "fig8_anyang_daejeon"


def main():
    r = fc.crow(TE)[(M, T_ID)]; d = fc.dump(SEASON)[(M, T_ID)]; O_ID = int(r.opp_id); g = fc.games(); L = fc.lineups()
    T = (g.loc[M, "p1_end"] + g.loc[M, "p2_end"]) / 60.0; P1 = g.loc[M, "p1_end"] / 60.0
    clock = lambda per, t: (0.0 if int(per) == 1 else 45.0) + float(t) / 60.0; elapsed = lambda per, t: (0.0 if int(per) == 1 else P1) + float(t) / 60.0
    coach, rec = list(d["coach"]), list(d["rec"]); ins = [p for p in rec if p not in set(coach)]; outs = [p for p in coach if p not in set(rec)]
    # ── left: elevens and slots ──
    res, cs = fc.rerec(TE, M, T_ID, list(r.opp_xi)); assert set(res["rec"]) == set(rec), "덤프와 다름"
    rows = []
    for who, xi, cells, shp in (("감독", coach, dict(r.coach_cell), fc.lab(r.coach_G)), ("추천", rec, dict(res["slot"]), fc.lab(res["G"]))):
        for p in xi:
            k, l = cells.get(p, (-1, 1))
            rows.append(dict(xi=who, shape=shp, player_id=int(p), name=fc.roman(p, M), listed_pos=fc.pos_of(M, p, SEASON) if p in cells else "GK", line=int(k), lane=int(l),
                             changed=(who == "추천" and p in ins) or (who == "감독" and p in outs)))
    X = pd.DataFrame(rows); X.to_csv(f"{PRE}_xi.csv", index=False)
    # one-player card (Matheus Oliveira ← the coach's starter of the same group) + card of the whole recommendation
    mo = next(p for p in ins if fc.roman(p, M) == "Matheus Oliveira"); gp = fc.GROUP.get(fc.pos_of(M, mo, SEASON), "")
    y = next(q for q in outs if fc.GROUP.get(fc.pos_of(M, q, SEASON), "") == gp)
    a1, d1, z1 = fc.swap(TE, M, T_ID, y, mo); aR, dR, zR = fc.card(TE, M, T_ID, coach, rec)
    cards = [dict(card=f"한 명: {fc.roman(y, M)} → Matheus Oliveira", **fc.card_row("", a1, d1, z1)), dict(card="추천 11명 전체(감독 11명 대비)", **fc.card_row("", aR, dR, zR))]
    for x in ins:                                                            # one-player cards for the other recommended players too (if a partner of the same group exists)
        if x == mo: continue
        yy = next((q for q in outs if fc.GROUP.get(fc.pos_of(M, q, SEASON), "") == fc.GROUP.get(fc.pos_of(M, x, SEASON), "")), None)
        if yy is not None: a_, d_, z_ = fc.swap(TE, M, T_ID, yy, x); cards.append(dict(card=f"한 명: {fc.roman(yy, M)} → {fc.roman(x, M)}", **fc.card_row("", a_, d_, z_)))
    pd.DataFrame(cards).to_csv(f"{PRE}_card.csv", index=False)
    # ── right: segment points, cumulative per minute, events ──
    S = fig8.seg_points()[M].copy(); S["clock_match"] = [clock(p, t) for p, t in zip(S.period, S.t_end)]; S["elapsed"] = [elapsed(p, t) for p, t in zip(S.period, S.t_end)]
    assert np.allclose(S.clock, S.elapsed), "fig8 구간 시각(clock)은 경과 분이어야 한다"          # fig8.per90 uses the column clock in elapsed minutes
    S["team"] = np.where(S.team_id == T_ID, "FC안양", "대전"); S["phase"] = S.phase_code.map(dict(enumerate(fc.PH)))
    S[["team", "team_id", "phase", "phase_code", "pts", "period", "t_end", "clock_match", "elapsed"]].rename(columns={"clock_match": "clock"}).sort_values("elapsed").to_csv(f"{PRE}_segments.csv", index=False)
    muA_c, muB_c, D_c = fc.mu(TE, M, T_ID, coach); muA_r, muB_r, D_r = fc.mu(TE, M, T_ID, rec)
    pred = pd.DataFrame([dict(xi=xi, team=tm, **{f"mu_{c}": float(v) for c, v in zip(fc.PC, mu)}, mu_total=float(mu.sum()), per90_total=float(mu.sum()) * 90.0 / T, per90_cr=float(mu[1]) * 90.0 / T)
                         for xi, A_, B_ in (("감독 11명", muA_c, muB_c), ("추천 11명", muA_r, muB_r)) for tm, mu in (("FC안양", A_), ("대전", B_))])
    pred.to_csv(f"{PRE}_pred.csv", index=False)
    mins = np.arange(1, int(np.ceil(T)) + 1); out = []
    for t in mins:
        rowm = dict(elapsed_min=int(t))
        for tm, tid in (("anyang", T_ID), ("daejeon", O_ID)):
            x = S[(S.team_id == tid) & (S.elapsed <= t)]; w = S[(S.team_id == tid) & (S.elapsed <= t) & (S.elapsed > t - 15)]
            rowm[f"{tm}_cum"] = float(x.pts.sum()); rowm[f"{tm}_cum_cr"] = float(x[x.phase_code == 1].pts.sum())
            rowm[f"{tm}_per90_cum"] = float(x.pts.sum()) * 90.0 / t; rowm[f"{tm}_per90_last15"] = float(w.pts.sum()) * 90.0 / min(15, t)
        out.append(rowm)
    Mn = pd.DataFrame(out); Mn["diff_per90_cum"] = Mn.anyang_per90_cum - Mn.daejeon_per90_cum; Mn.to_csv(f"{PRE}_minute.csv", index=False)
    # events: substitutions and goals
    ev = []
    for x in L[(L.match_id == M) & (~L.started)].itertuples():
        ev.append(dict(kind="투입", team="FC안양" if x.team_id == T_ID else "대전", player=fc.roman(x.player_id, M), rec_player=bool(x.team_id == T_ID and x.player_id in ins),
                       clock=round(clock(x.on_period, x.on_t), 1), elapsed=round(elapsed(x.on_period, x.on_t), 1)))
    for x in L[(L.match_id == M) & L.started & L.off_reason.isin(["sub", "sub_tracking"])].itertuples():
        ev.append(dict(kind="교체 아웃", team="FC안양" if x.team_id == T_ID else "대전", player=fc.roman(x.player_id, M), rec_player=bool(x.player_id in outs),
                       clock=round(clock(x.off_period, x.off_t), 1), elapsed=round(elapsed(x.off_period, x.off_t), 1)))
    sh = pd.read_parquet(fc.XG / "shot_xg.parquet"); sh = sh[(sh.game_id == M) & (sh.goal == 1)].sort_values("minute")
    us = them = 0
    for x in sh.itertuples():
        mine = int(x.team_id) == T_ID; us += mine; them += (not mine)
        ev.append(dict(kind="골", team="FC안양" if mine else "대전", player=fc.roman(int(x.player_id), M), rec_player=bool(int(x.player_id) in ins), pen=bool(x.pen), head=bool(x.head),
                       clock=round(float(x.minute), 1), elapsed=round(float(x.minute) if x.period_id == 1 else P1 + float(x.minute) - 45.0, 1), score=f"{us}-{them}"))
    E = pd.DataFrame(ev).sort_values("elapsed"); E.to_csv(f"{PRE}_events.csv", index=False)
    hs, as_ = int(g.loc[M, "home_score"]), int(g.loc[M, "away_score"])
    # ── numbers for Section 6 ──
    seg = S; t1 = float(E[(E.kind == "투입") & E.rec_player].elapsed.min())
    shn = fig8.shots()[M]; shn = shn[shn.pen == 0]
    oc = fc.crow(TE)[(M, O_ID)]; exp = list(oc.prev); res_e, cs_e = fc.rerec(TE, M, T_ID, exp)
    D_exp = float(cs_e.dhat(np.array([[cs_e.idx[p] for p in res_e["rec"]]]))[0]); _, _, D_conf = fc.mu(TE, M, T_ID, rec)
    mean5, nhi, n5 = PT.prev5(O_ID, r.date)
    N = dict(date=r.date, team="FC안양", opp="대전 하나 시티즌", home=True, final=f"{hs}-{as_}", opp_high_press_prev5=nhi, opp_press_mean_prev5=round(mean5, 1),
             coach_shape=fc.lab(r.coach_G), rec_shape=fc.lab(res["G"]), kept=len(set(rec) & set(coach)), changed=len(ins),
             ins=[fc.roman(p, M) for p in ins], outs=[fc.roman(p, M) for p in outs], rec_gain=round(zR, 2), rec_gain_sD=round(zR / fc.sD(TE), 3),
             rec_us_total=round(float(aR.sum()), 2), rec_opp_total=round(float(dR.sum()), 2), rec_card={k: round(float(v), 2) for k, v in zip(fc.PH + fc.DPH, list(aR) + list(dR))},
             mo_card={k: round(float(v), 2) for k, v in zip(fc.PH + fc.DPH, list(a1) + list(d1))}, mo_total=round(z1, 2), mo_replaces=fc.roman(y, M),
             cr60_actual=float(seg[(seg.elapsed <= 60) & (seg.team_id == T_ID) & (seg.phase_code == 1)].pts.sum()), cr60_expected=round(float(muA_c[1]) * 60.0 / T, 1),
             pd90_to60=round(fig8.per90(seg, T_ID, -1e-9, 60.0, "pts"), 1), first_rec_sub_elapsed=round(t1, 1),
             pd90_before=round(fig8.per90(seg, T_ID, -1e-9, t1 - 1e-9, "pts"), 1), pd90_after=round(fig8.per90(seg, T_ID, t1, T + 1e-9, "pts"), 1),
             npxg90_before=round(fig8.per90(shn, T_ID, -1e-9, t1 - 1e-9, "xg"), 2), npxg90_after=round(fig8.per90(shn, T_ID, t1, T + 1e-9, "xg"), 2),
             opp_xi_diff=11 - len(set(exp) & set(r.opp_xi)), rec_exp_changed=11 - len(set(res_e["rec"]) & set(rec)), D_rec_exp_on_exp=round(D_exp, 2), D_rec_conf_on_conf=round(D_conf, 2),
             pred_coach_per90={"FC안양": round(float(muA_c.sum()) * 90 / T, 1), "대전": round(float(muB_c.sum()) * 90 / T, 1)}, T=round(T, 1))
    json.dump(N, open(f"{PRE}_numbers.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps(N, ensure_ascii=False, indent=1)); print(E.to_string(index=False)); print(X.to_string(index=False)); print(pd.DataFrame(cards).round(2).to_string(index=False)); print(pred.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
