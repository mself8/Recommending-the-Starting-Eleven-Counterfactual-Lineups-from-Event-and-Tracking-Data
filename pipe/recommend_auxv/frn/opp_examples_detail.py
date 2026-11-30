"""Details of the candidate examples for Section 5.1 (companion of opp_examples_dump.py). Read-only: existing code, results, paper and figures are not changed.
Case = (season, team, m1, m2, P1, P2): P1 in the recommendation of m1, P2 in the recommendation of m2. Scorer = the same as for the final dump (the actual opponent's confirmed eleven, the team terms of that match).
Outputs
  the recommended elevens of both matches (formation, slot, squad position, name, whether the coach started him), whether P1 and P2 are in the match-day squad, whether the coach started P1 and P2
  the phase conceding records pc_φ of the two opponents with the league means mu_φ (the row of team t in that match, pre-match values), and their scoring records pp_φ
  swap cards: in m1, X1[P1→P2] → X1; in m2, X2[P2→P1] → X2 (10 bars, raw units). Cards from the coach's eleven (when the coach started P2 in m1, or P1 in m2)
  phase prices μ_A, μ_B (recommended eleven), the ratings a_φ, d_φ of the two players (both dates, seed mean)
  reference check (opponent swap only, opp_swap rule): with the opponent replaced by o2 on the date of m1 and by o1 on the date of m2, the sum of the swap card and whether P1 and P2 are in the recommended eleven
Output: <DATA_ROOT>/pipe/recommend_auxdfrn/opp_examples/<season>_<team>_<m1>_<m2>_<P1>_<P2>.json (and printed)
Run: nice -n 19 python opp_examples_detail.py season:team:m1:m2:P1:P2 ...
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import opp_swap_final as OSF                                                   # noqa: E402  (environment of the final setting)
import numpy as np                                                             # noqa: E402
import pandas as pd                                                            # noqa: E402
import torch                                                                   # noqa: E402

fc, auxfc, OS, recsys_frn = OSF.fc, OSF.auxfc, OSF.OS, OSF.recsys_frn
OD = fc.OUT / "opp_examples"; BARS = fc.PC + fc.DC; KO = fc.PH + fc.DPH; _B = {}


def build(te):
    if te not in _B: _B[te] = OS.build(te)
    return _B[te]


def name(p, m, season):
    nm = fc.roman(p, m, season); q = fc.squads(); k = q[q.player_id == int(p)].nickname.dropna()
    return f"{nm} ({k.iloc[0]})" if len(k) else nm


def scorer(te, m, t, extra=()):
    r = fc.crow(te)[(m, t)]; d = auxfc._dump(fc.SEASON[te])[(m, t)]
    pool = list(dict.fromkeys(list(r.pool) + list(r.coach) + [int(p) for p in d["rec"]] + list(extra)))
    return fc.PM(te).case(m, t, r.opp_id, pool, list(r.opp_xi), fc.sD(te))


def swap_scorer(te, m, t, o2, extra=()):
    """opp_swap rule (the eleven of opponent o2 in its previous match; records and Elo from its previous team-match row)."""
    B = build(te); PM = B["PM"]; r = fc.crow(te)[(m, t)]; date = str(r.date)[:10]
    FA, FB, mr = OS.team_rows(B, m, t, int(r.opp_id), o2, date); xi, mx = OS.last_xi(B, o2, date)
    cs = PM.case(m, t, int(r.opp_id), list(dict.fromkeys(list(r.pool) + list(extra))), xi, fc.sD(te))
    cs.zA = OS.zlin_from(PM, B["sc"], FA); cs.zB = OS.zlin_from(PM, B["sc"], FB); cs.mu0A, cs.mu0B = torch.exp(cs.zA), torch.exp(cs.zB)
    return cs, mx, mr


def card(cs, xa, xb):
    dA, dB, _ = cs.card([cs.idx[p] for p in xa], [cs.idx[p] for p in xb]); return np.r_[np.asarray(dA), -np.asarray(dB)]


def mu(cs, xi):
    a, b = cs.mu(np.asarray([[cs.idx[p] for p in xi]])); return a.mean(0)[0].numpy(), b.mean(0)[0].numpy()


def rating(te, m, p):
    _, ab = fc.PM(te).vecs(m, [int(p)]); v = ab.mean(0)[0].double().numpy(); return v[:5], v[5:]


def fmt(v): return " · ".join(f"{k} {x:+.2f}" for k, x in zip(KO, v)) + f" | 합 {float(np.sum(v)):+.2f}"


def detail(season, t, m1, m2, P1, P2):
    te = fc.TE[season]; dump = auxfc._dump(season); CR = fc.crow(te); TT = pd.read_parquet(fc.LAB / "team_terms_points_clear.parquet").set_index(["match_id", "team_id"]).sort_index()
    g = fc.games(); out = dict(season=season, team_id=t, team=fc.tname(t), team_en=fc.tname(t, True), league=g.loc[m1, "league"], P1=P1, P2=P2,
                               P1_name=name(P1, m1, season), P2_name=name(P2, m2, season), P1_pos=fc.pos_of(m1, P1, season), P2_pos=fc.pos_of(m2, P2, season))
    X = {}
    for tag, m in (("m1", m1), ("m2", m2)):
        r = CR[(m, t)]; d = dump[(m, t)]; o = int(r.opp_id); us, th = TT.loc[(m, t)], TT.loc[(m, o)]
        pc = us[[f"pc_{e}" for e in fc.PC]].to_numpy(float); mu_ = us[[f"mu_{e}" for e in fc.PC]].to_numpy(float); pp = th[[f"pp_{e}" for e in fc.PC]].to_numpy(float)
        sl = d["slot"]; rec = [int(p) for p in d["rec"]]; gk = [p for p in rec if p not in sl]; X[tag] = rec
        hs, as_ = int(g.loc[m, "home_score"]), int(g.loc[m, "away_score"]); home = bool(r.home)
        out[tag] = dict(match_id=m, date=r.date, opp_id=o, opp=fc.tname(o), opp_en=fc.tname(o, True), home=home, score=f"{hs if home else as_}-{as_ if home else hs}",
                        shape=fc.lab(d["G"]), coach_shape=fc.lab(r.coach_G) if r.coach_G is not None else None, overlap_coach=len(set(rec) & set(r.coach)),
                        pc=pc.tolist(), mu=mu_.tolist(), pc_rel=(pc / mu_ - 1).tolist(), pp=pp.tolist(), pp_rel=(pp / mu_ - 1).tolist(), opp_n_hist=int(us.opp_n_hist), elo_diff=float(us.elo_diff),
                        P1_in_pool=P1 in set(r.pool), P2_in_pool=P2 in set(r.pool), P1_coach=P1 in set(r.coach), P2_coach=P2 in set(r.coach),
                        rec=[dict(pid=p, name=name(p, m, season), pos=fc.pos_of(m, p, season), cell="GK" if p in gk else f"{sl[p][0]}줄·{'왼가오'[sl[p][1]]}", coach=p in set(r.coach))
                             for p in gk + sorted(sl, key=lambda q: (sl[q][0], sl[q][1]))],
                        coach=[dict(pid=int(p), name=name(p, m, season), pos=fc.pos_of(m, p, season)) for p in r.coach], dump_J=float(d["J"]), dhat_rec=float(d["dhat_rec"]), dhat_coach=float(d["dhat_coach"]))
    cs1, cs2 = scorer(te, m1, t, [P2]), scorer(te, m2, t, [P1])
    c1 = card(cs1, [P2 if p == P1 else p for p in X["m1"]], X["m1"]); c2 = card(cs2, [P1 if p == P2 else p for p in X["m2"]], X["m2"])
    out["card_h2h"] = dict(m1=c1.tolist(), m2=c2.tolist())
    co = {}
    for tag, m, cs, a_, b_ in (("m1", m1, cs1, P2, P1), ("m2", m2, cs2, P1, P2)):                      # from the coach's eleven, a_ → b_ (when the coach started a_ and not b_)
        r = CR[(m, t)]; ch = [int(p) for p in r.coach]
        if a_ in ch and b_ not in ch: co[tag] = card(cs, ch, [b_ if p == a_ else p for p in ch]).tolist()
    out["card_coach"] = co
    for tag, cs, xi in (("m1", cs1, X["m1"]), ("m2", cs2, X["m2"])):
        a, b = mu(cs, xi); out[tag]["muA"] = a.tolist(); out[tag]["muB"] = b.tolist()
    out["ratings"] = {f"{nm}|{tag}": dict(a=rating(te, m, p)[0].tolist(), d=rating(te, m, p)[1].tolist()) for nm, p in (("P1", P1), ("P2", P2)) for tag, m in (("m1", m1), ("m2", m2))}
    # reference check: swap the opponent only (opp_swap rule)
    chk = {}
    for tag, m, oo, base, keep in (("m1_vs_o2", m1, out["m2"]["opp_id"], X["m1"], (P1, P2)), ("m2_vs_o1", m2, out["m1"]["opp_id"], X["m2"], (P2, P1))):
        cs, mx, mr = swap_scorer(te, m, t, oo, [P1, P2]); pin, pout = keep                            # pin = the player in that match's recommendation, pout = the other player
        c = card(cs, [pout if p == pin else p for p in base], base); r = CR[(m, t)]
        res = recsys_frn.recommend(r, cs, fc.ctx(te), fc.const(), fc.ctx(te)["LIB"]); rec = set(int(p) for p in res["rec"])
        csa, _, _ = swap_scorer(te, m, t, int(r.opp_id), [P1, P2]); ra = recsys_frn.recommend(r, csa, fc.ctx(te), fc.const(), fc.ctx(te)["LIB"]); reca = set(int(p) for p in ra["rec"])
        chk[tag] = dict(card=c.tolist(), total=float(c.sum()), rec_has_P1=P1 in rec, rec_has_P2=P2 in rec, shape=fc.lab(res["G"]), opp_xi_match=mx, team_row_match=mr,
                        rule_actual_has_P1=P1 in reca, rule_actual_has_P2=P2 in reca, rule_actual_eq_dump=reca == set(X[tag[:2]]))
    out["swap_check"] = chk
    OD.mkdir(exist_ok=True); json.dump(out, open(OD / f"{season}_{t}_{m1}_{m2}_{P1}_{P2}.json", "w"), ensure_ascii=False, indent=1, default=str)
    show(out); return out


def show(d):
    print(f"\n=== {d['season']} {d['team']} ({d['team_en']}, {d['league']}) · P1 {d['P1_name']}[{d['P1_pos']}] · P2 {d['P2_name']}[{d['P2_pos']}]")
    for tag in ("m1", "m2"):
        x = d[tag]
        print(f"  {tag} {x['date']} {'홈' if x['home'] else '원정'} vs {x['opp']} ({x['opp_en']}) {x['score']} · 추천 {x['shape']} (감독 {x['coach_shape']}, 겹침 {x['overlap_coach']}) · 명단 P1 {x['P1_in_pool']} P2 {x['P2_in_pool']} · 감독 선발 P1 {x['P1_coach']} P2 {x['P2_coach']}")
        print("    추천: " + " · ".join(f"{p['name']}[{p['pos']},{p['cell']}{',감독' if p['coach'] else ''}]" for p in x["rec"]))
        print("    감독: " + " · ".join(f"{p['name']}[{p['pos']}]" for p in x["coach"]))
        print(f"    상대 실점 기록(리그 평균 대비): " + " · ".join(f"{k} {a:.1f}/{b:.1f}({100 * c:+.0f}%)" for k, a, b, c in zip(fc.PH, x["pc"], x["mu"], x["pc_rel"])) + f" · 상대 기록 경기 수 {x['opp_n_hist']}")
        print(f"    상대 득점 기록(리그 평균 대비): " + " · ".join(f"{k} {a:.1f}({100 * c:+.0f}%)" for k, a, c in zip(fc.PH, x["pp"], x["pp_rel"])) + f" · Elo 차 {x['elo_diff']:+.0f}")
        print(f"    가격 μ_A " + " · ".join(f"{a:.1f}" for a in x["muA"]) + " | μ_B " + " · ".join(f"{a:.1f}" for a in x["muB"]) + f" | D̂ 추천 {x['dhat_rec']:+.2f} 감독 {x['dhat_coach']:+.2f}")
    print("  맞바꿈 카드 m1 (P2→P1):", fmt(d["card_h2h"]["m1"])); print("  맞바꿈 카드 m2 (P1→P2):", fmt(d["card_h2h"]["m2"]))
    for k, v in d["card_coach"].items(): print(f"  감독 기준 카드 {k}:", fmt(v))
    for k, v in d["ratings"].items(): print(f"  평점 {k}: a " + " ".join(f"{x:+.3f}" for x in v["a"]) + " | d " + " ".join(f"{x:+.3f}" for x in v["d"]))
    for k, v in d["swap_check"].items(): print(f"  점검 {k}: 맞바꿈 카드 합 {v['total']:+.2f} · 추천에 P1 {v['rec_has_P1']} P2 {v['rec_has_P2']} ({v['shape']}) · 규칙대로 실제 상대: P1 {v['rule_actual_has_P1']} P2 {v['rule_actual_has_P2']} = 덤프 {v['rule_actual_eq_dump']}")


if __name__ == "__main__":
    for a in sys.argv[1:]:
        s, t, m1, m2, p1, p2 = (int(v) for v in a.split(":")); detail(s, t, m1, m2, p1, p2)
