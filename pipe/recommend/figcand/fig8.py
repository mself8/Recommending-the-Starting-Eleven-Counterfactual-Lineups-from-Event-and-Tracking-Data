"""Candidates for Figure 8 and the case study of Section 6 (one match). Picks team-matches that meet as many of three conditions as possible.
 (a) The opponent had many high-pressing matches among its previous 5 (press_tab: the team-match's number of strong-pressure situations is in the top third of the season).
 (b) The coach brought on a bench player who was in the recommended eleven, and the flow improved afterwards (from the time of the first such substitution, npxG difference per 90 after − before > 0; flow definition of Appendix C: brought on after minute 15 and at least 5 minutes before the end).
 (c) The recommendation rerun with the opponent's expected eleven (its starters in its previous match) differs from the recommendation with the confirmed eleven (dump). This rerun is done only for candidate matches.
Match numbers: actual build-up points up to minute 60 (segment points, by segment end time) and the expectation (coach's eleven μ_A,build-up × 60/T, T = length of that match),
  phase-points difference per 90 (up to minute 60 and after the substitution), npxG difference per 90 (after the substitution, penalties excluded), goal times (shot table goal = 1, penalties included; own goals are not in the shot table, so the goals are checked against the final score).
Output: figures/data/fig8_screen_morning.csv (full screening table), fig8_cases_morning.csv (numbers of the candidate matches)
"""
import numpy as np
import pandas as pd

import fc
import press_tab as PT


def seg_points():
    S = pd.read_parquet(fc.LAB / "points_clear_seg.parquet", columns=["attempt_id", "match_id", "team_id", "phase_code", "pts"])
    A = pd.read_parquet(fc.LAB / "attempts_clear.parquet", columns=["attempt_id", "period", "t_end"])
    S = S.merge(A, on="attempt_id"); g = fc.games(); S = S[S.pts > 0]
    S["clock"] = np.where(S.period == 1, S.t_end / 60.0, S.match_id.map(g.p1_end) / 60.0 + S.t_end / 60.0)
    return {int(m): d for m, d in S.groupby("match_id")}


def shots():
    sh = pd.read_parquet(fc.XG / "shot_xg.parquet", columns=["game_id", "team_id", "period_id", "minute", "xg", "goal", "pen"]); g = fc.games()
    sh = sh[sh.game_id.isin(g.index)].copy(); sh["clock"] = np.where(sh.period_id == 1, sh.minute, sh.game_id.map(g.p1_end) / 60.0 + sh.minute - 45.0)
    return {int(m): d for m, d in sh.groupby("game_id")}


def per90(d, t, a, b, col):
    if d is None or b - a <= 0: return np.nan
    x = d[(d.clock > a) & (d.clock <= b)]; own = x.team_id == t
    return float(x.loc[own, col].sum() - x.loc[~own, col].sum()) * 90.0 / (b - a)


def screen():
    SEG, SH = seg_points(), shots(); g = fc.games(); L = fc.lineups(); rows = []
    for season in (2025, 2026):
        te = fc.TE[season]; D = fc.dump(season); C = fc.crow(te)
        for (m, t), d in D.items():
            r = C[(m, t)]; mean5, nhi, n5 = PT.prev5(r.opp_id, r.date); T = (g.loc[m, "p1_end"] + g.loc[m, "p2_end"]) / 60.0
            ins = [p for p in d["rec"] if p not in set(d["coach"])]
            on = L[(L.match_id == m) & (L.team_id == t) & (~L.started) & L.player_id.isin(ins)].copy()
            on["clock"] = np.where(on.on_period == 1, on.on_t / 60.0, g.loc[m, "p1_end"] / 60.0 + on.on_t / 60.0); on = on.sort_values("clock")
            t1 = float(on.clock.iloc[0]) if len(on) else np.nan
            ok = len(on) and t1 >= 15 and T - t1 >= 5
            fx = (per90(SH.get(m), t, t1, T, "xg_np") if False else np.nan)
            sh = SH.get(m); shn = sh[sh.pen == 0] if sh is not None else None
            f_np = (per90(shn, t, t1, T + 1e-9, "xg") - per90(shn, t, -1e-9, t1 - 1e-9, "xg")) if ok else np.nan
            f_pts = (per90(SEG.get(m), t, t1, T + 1e-9, "pts") - per90(SEG.get(m), t, -1e-9, t1 - 1e-9, "pts")) if ok else np.nan
            rows.append(dict(season=season, match_id=m, team_id=t, date=r.date, league=g.loc[m, "league"], team=fc.tname(t), opp=fc.tname(r.opp_id), home=bool(r.home),
                             opp_press_mean5=mean5, opp_high5=nhi, opp_n5=n5, n_change=len(ins), gap=float(d["gap"]), n_rec_subs=len(on), first_rec_sub=t1,
                             rec_sub_ids=list(on.player_id.astype(int)), rec_sub_clock=list(np.round(on.clock, 1)), flow_npxg=f_np, flow_pts=f_pts))
    return pd.DataFrame(rows)


def details(row, SEG, SH):
    season, m, t = int(row.season), int(row.match_id), int(row.team_id); te = fc.TE[season]; r = fc.crow(te)[(m, t)]; d = fc.dump(season)[(m, t)]; g = fc.games()
    T = (g.loc[m, "p1_end"] + g.loc[m, "p2_end"]) / 60.0; out = dict(row._asdict()) if hasattr(row, "_asdict") else dict(row)
    coach, rec = list(d["coach"]), list(d["rec"]); ins = [p for p in rec if p not in set(coach)]; outs = [p for p in coach if p not in set(rec)]
    att, dfn, dD = fc.card(te, m, t, coach, rec); out.update(fc.card_row("rec_", att, dfn, dD))
    out.update(coach_shape=fc.lab(d["coach_G"]), rec_shape=fc.lab(d["G"]), kept=len(set(rec) & set(coach)), changed=len(ins))
    pos = {p: fc.pos_of(m, p, season) for p in ins + outs}
    sw = []
    for x in ins:                                                            # one at a time: pair with a removed player of the same group (skip if none)
        y = next((q for q in outs if fc.GROUP.get(pos[q], "") == fc.GROUP.get(pos[x], "") and fc.GROUP.get(pos[x], "")), None)
        if y is None: continue
        a1, d1, z = fc.swap(te, m, t, y, x); sw.append(dict(x=x, x_name=fc.roman(x, m), x_pos=pos[x], y=y, y_name=fc.roman(y, m), y_pos=pos[y], **fc.card_row("", a1, d1, z)))
    out["swaps"] = sw
    A, B, _ = fc.mu(te, m, t, coach); seg = SEG.get(m); own = seg.team_id == t if seg is not None else None
    bu60 = float(seg[(seg.clock <= 60) & own & (seg.phase_code == 0)].pts.sum()) if seg is not None else np.nan
    out.update(bu60_actual=bu60, bu60_expected=float(A[0]) * 60.0 / T, T=T, pd90_to60=per90(seg, t, -1e-9, 60.0, "pts"),
               coach_mu=[round(float(x), 2) for x in A], opp_mu=[round(float(x), 2) for x in B])
    t1 = row.first_rec_sub; sh = SH.get(m); shn = sh[sh.pen == 0] if sh is not None else None
    out.update(pd90_after=per90(seg, t, t1, T + 1e-9, "pts"), pd90_before=per90(seg, t, -1e-9, t1 - 1e-9, "pts"), npxg90_after=per90(shn, t, t1, T + 1e-9, "xg"), npxg90_before=per90(shn, t, -1e-9, t1 - 1e-9, "xg"))
    gl = sh[sh.goal == 1].sort_values("clock") if sh is not None else pd.DataFrame()
    hs, as_ = int(g.loc[m, "home_score"]), int(g.loc[m, "away_score"]); us, them = (hs, as_) if r.home else (as_, hs)
    out.update(goals=[(round(float(c), 1), "득점" if int(tt) == t else "실점", bool(p)) for c, tt, p in zip(gl.clock, gl.team_id, gl.pen)], score=f"{us}-{them}",
               goals_match_score=(int((gl.team_id == t).sum()), int((gl.team_id != t).sum())) == (us, them))
    oc = fc.crow(te).get((m, int(r.opp_id))); exp = list(oc.prev) if oc is not None and oc.prev is not None and len(oc.prev) == 11 else None
    if exp:
        res, cs = fc.rerec(te, m, t, exp); rexp = [int(p) for p in res["rec"]]
        d_exp_exp = float(cs.dhat(np.array([[cs.idx[p] for p in rexp]]))[0]); _, _, d_conf_conf = fc.mu(te, m, t, rec); _, _, d_exp_conf = fc.mu(te, m, t, rexp)
        out.update(opp_xi_diff=11 - len(set(exp) & set(r.opp_xi)), rec_exp_changed=11 - len(set(rexp) & set(rec)), rec_exp_shape=fc.lab(res["G"]),
                   D_rec_exp_on_exp=d_exp_exp, D_rec_conf_on_conf=d_conf_conf, D_rec_exp_on_conf=d_exp_conf, rec_exp_ids=rexp)
    else:
        out.update(opp_xi_diff=np.nan, rec_exp_changed=np.nan)
    return out


def main():
    S = screen(); S.to_csv(fc.FIGD / "fig8_screen_morning.csv", index=False)
    S["c_a"] = S.opp_high5 >= 3; S["c_b"] = (S.n_rec_subs > 0) & (S.flow_npxg > 0)
    print(f"선별: 팀-경기 {len(S)} · (가) 상대 직전 5경기 중 높은 압박 3경기 이상 {int(S.c_a.sum())} · (나) 추천 교체 투입 후 흐름 개선 {int(S.c_b.sum())} · 둘 다 {int((S.c_a & S.c_b).sum())}")
    P = S[S.c_a & S.c_b].copy(); P["k1"] = P.league == "K-LEAGUE1"
    P = P.sort_values(["k1", "opp_high5", "flow_npxg"], ascending=False)
    SEG, SH = seg_points(), shots(); res = []
    for r in P.head(25).itertuples():
        x = details(r, SEG, SH); x["c_c"] = bool(x.get("rec_exp_changed", 0) and x["rec_exp_changed"] > 0); res.append(x)
        bus = max([s["bu"] for s in x["swaps"]] or [np.nan]); trs = max([s["tr"] for s in x["swaps"]] or [np.nan])
        print(f"  {r.season} {r.date} {r.team} 대 {r.opp} ({r.match_id}) 상대 높은 압박 {r.opp_high5}/5 · 흐름 npxG {r.flow_npxg:+.2f} · 페이즈 {r.flow_pts:+.1f} · (다) {x['c_c']}({x.get('rec_exp_changed')}명) · 한 명 교체 최대 빌드업 {bus:+.2f} 전환 {trs:+.2f}")
    R = pd.DataFrame(res); R.to_csv(fc.FIGD / "fig8_cases_morning.csv", index=False)


if __name__ == "__main__":
    main()
