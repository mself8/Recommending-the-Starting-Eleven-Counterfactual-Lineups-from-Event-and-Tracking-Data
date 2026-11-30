"""Details of a three-round example (opp_examples_triple.py). Read-only: existing code, results, paper and figures are not changed.
Case = (season, team, m1, m2, m3). Per round: the recommended eleven (slot, squad position; players only in that round marked ★), the opponent's conceding and scoring records (versus the league mean), and the cards of the players only in that round (paired player → this player, against that opponent).
Pair = the player of another round's recommendation matched 1:1 by slot distance (line difference + 0.5 × lane difference). Card = mean over the pairs who are in all three squads (if there are none, over all pairs, and the player cannot be the representative).
Representative player = among the players who are themselves in all three squads, have a positive card sum, whose largest bar has an opponent record above the league mean and the highest of the three opponents, and whose gain is concentrated (A 35% / B 50%), the one with the largest such bar.
Reference check: in every round only the opponent is replaced by the opponents of the other two rounds (opp_swap rule) and the recommender is run again. The recommendation with the actual opponent under the same rule is given as well (baseline for the comparison).
Output: <DATA_ROOT>/pipe/recommend_auxdfrn/opp_examples/triple_<season>_<team>_<m1>_<m2>_<m3>.json (and printed)
Run: nice -n 19 python opp_examples_triple_detail.py season:team:m1:m2:m3 ...
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import opp_examples_detail as DT                                               # noqa: E402
import opp_examples_triple as TR                                               # noqa: E402
import numpy as np                                                             # noqa: E402
import pandas as pd                                                            # noqa: E402

fc, auxfc = DT.fc, DT.auxfc; KO = DT.KO; OD = DT.OD


def fmt(v): return " · ".join(f"{k} {x:+.2f}" for k, x in zip(KO, v)) + f" | 합 {float(np.sum(v)):+.2f}"


def detail(season, t, ms):
    te = fc.TE[season]; dump = auxfc._dump(season); CR = fc.crow(te); g = fc.games(); TT = pd.read_parquet(fc.LAB / "team_terms_points_clear.parquet").set_index(["match_id", "team_id"]).sort_index()
    D = [dump[(m, t)] for m in ms]; X = [[int(p) for p in d["rec"]] for d in D]; opp = [int(CR[(m, t)].opp_id) for m in ms]; pools = [set(int(p) for p in CR[(m, t)].pool) for m in ms]
    P = [TR.prof(TT, m, t, o) for m, o in zip(ms, opp)]; out = dict(season=season, team=fc.tname(t), team_en=fc.tname(t, True), rounds=[])
    for r in range(3):
        m = ms[r]; cr = CR[(m, t)]; d = D[r]; others = [s for s in range(3) if s != r]; sl = d["slot"]; gk = [p for p in X[r] if p not in sl]
        hs, as_ = int(g.loc[m, "home_score"]), int(g.loc[m, "away_score"]); home = bool(cr.home)
        U = [p for p in X[r] if all(p not in X[s] for s in others)]; mp = {s: TR.pairs_between(D[r], D[s]) for s in others}
        cs = DT.scorer(te, m, t, [q for s in others for q in X[s]]); per = []
        for p in U:
            qs = [(s, mp[s].get(p)) for s in others if mp[s].get(p) is not None]; cc = []
            for s, q in qs: cc.append(DT.card(cs, [q if x == p else x for x in X[r]], X[r]))
            if not cc: continue
            allp = set.intersection(*pools); ok = [c for (s, q), c in zip(qs, cc) if q in allp]        # condition 5: only pairs who are in all three squads are used for the card
            C = np.mean(ok if ok else cc, 0); b = int(np.argmax(C)); pos = C[C > 0].sum(); R = P[r]
            share = C[b] / pos if pos > 0 else np.nan; cons = (np.clip(C, 0, None) * (R > 0)).sum() / pos if pos > 0 else np.nan
            best = bool(ok and p in allp and C.sum() > 0 and R[b] > 0 and R[b] > max(P[s][b] for s in others) and (share >= 0.35 or cons >= 0.5))
            per.append(dict(p=p, name=DT.name(p, m, season), pos=fc.pos_of(m, p, season), cell="GK" if p in gk else f"{sl[p][0]}줄·{'왼가오'[sl[p][1]]}",
                            pairs=[dict(round=s, q=q, name=DT.name(q, ms[s], season), pos=fc.pos_of(ms[s], q, season), in_pools=[q in pl for pl in pools], card=c.tolist()) for (s, q), c in zip(qs, cc)],
                            card=C.tolist(), bar=KO[b], rec=float(R[b]), share=float(share), cons=float(cons), story_ok=best, in_pools=[p in pl for pl in pools]))
        rep = max([x for x in per if x["story_ok"]], key=lambda x: max(x["card"]), default=None)
        rec_list = [dict(pid=p, name=DT.name(p, m, season), pos=fc.pos_of(m, p, season), cell="GK" if p in gk else f"{sl[p][0]}줄·{'왼가오'[sl[p][1]]}", only=p in U,
                         shared=[s for s in others if p in X[s]], coach=p in set(cr.coach)) for p in gk + sorted(sl, key=lambda q: (sl[q][0], sl[q][1]))]
        sw = []
        for s in [s for s in range(3) if s != r] + [r]:                       # opponent swap only (the last one = the actual opponent under the same rule)
            try: c2, mx, mr = DT.swap_scorer(te, m, t, opp[s], [q for k in range(3) for q in X[k]])
            except TypeError: sw.append(dict(opp=opp[s], ok=False)); continue
            res = DT.recsys_frn.recommend(cr, c2, fc.ctx(te), fc.const(), fc.ctx(te)["LIB"]); rec = [int(p) for p in res["rec"]]
            sw.append(dict(opp=opp[s], opp_name=fc.tname(opp[s]), actual=s == r, ok=True, shape=fc.lab(res["G"]), same_as_dump=set(rec) == set(X[r]), out=[DT.name(p, m, season) for p in X[r] if p not in rec],
                           inn=[DT.name(p, m, season) for p in rec if p not in X[r]], rep_kept=(rep is None) or (rep["p"] in rec)))
        out["rounds"].append(dict(match_id=m, date=cr.date, home=home, opp=opp[r], opp_name=fc.tname(opp[r]), opp_en=fc.tname(opp[r], True), score=f"{hs if home else as_}-{as_ if home else hs}",
                                  shape=fc.lab(d["G"]), coach_shape=fc.lab(cr.coach_G) if cr.coach_G is not None else None, rec=rec_list, prof=P[r].tolist(), per=per, rep=rep, swap=sw))
    OD.mkdir(exist_ok=True); json.dump(out, open(OD / f"triple_{season}_{t}_{ms[0]}_{ms[1]}_{ms[2]}.json", "w"), ensure_ascii=False, indent=1, default=str)
    show(out); return out


def show(d):
    print(f"\n######## {d['season']} {d['team']} ({d['team_en']})")
    for r, x in enumerate(d["rounds"]):
        p = x["prof"]
        print(f"[{r + 1}] {x['date']} {'홈' if x['home'] else '원정'} vs {x['opp_name']} {x['score']} · 추천 {x['shape']} (감독 {x['coach_shape']})")
        print("    추천: " + " · ".join(f"{'★' if q['only'] else ''}{q['name'].split(' (')[0]}[{q['pos']},{q['cell']}{',감독' if q['coach'] else ''}]" for q in x["rec"]))
        print("    실점 " + " ".join(f"{k} {100 * v:+.0f}%" for k, v in zip(KO[:5], p[:5])) + " | 득점 " + " ".join(f"{k} {100 * v:+.0f}%" for k, v in zip(KO[:5], p[5:])))
        for y in x["per"]:
            print(f"    ★{y['name'].split(' (')[0]}[{y['pos']},{y['cell']}] 명단 {y['in_pools']} · 가장 큰 막대 {y['bar']}(기록 {100 * y['rec']:+.0f}%, 몰림 {y['share']:.2f}/{y['cons']:.2f}) · 이야기 {y['story_ok']}")
            for q in y["pairs"]: print(f"        ← {q['name'].split(' (')[0]}[{q['pos']}, {q['round'] + 1}라운드] 명단 {q['in_pools']}: {fmt(q['card'])}")
        print(f"    대표: {x['rep']['name'].split(' (')[0] if x['rep'] else '-'}")
        for s in x["swap"]:
            if s.get("ok"): print(f"    상대만 {s['opp_name']}{'(실제, 같은 규칙)' if s['actual'] else ''}: {s['shape']} · 덤프와 같음 {s['same_as_dump']} · 빠짐 {s['out']} · 들어옴 {s['inn']} · 대표 유지 {s['rep_kept']}")


if __name__ == "__main__":
    for a in sys.argv[1:]:
        s, t, m1, m2, m3 = (int(v) for v in a.split(":")); detail(s, t, (m1, m2, m3))
