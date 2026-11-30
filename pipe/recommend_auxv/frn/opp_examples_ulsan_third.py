"""Alternatives for the third match of the Ulsan 2025 example (Figure 4), as the finish value of the Jeju round looked low. Read-only: existing results, paper and figures are not changed.
Fixed: match 1 = 2025-03-16 away at Suwon FC (165326), match 2 = 2025-05-24 at home against Gimcheon (165386). Scorer = the same as for the final dump (the actual opponent's confirmed eleven, the team terms of that match).
Candidates: all other 2025 K League 1 matches of Ulsan whose opponent is neither Suwon FC nor Gimcheon (no limit on the period).
Card rule (new rule): pairing by opp_examples_triple.pairs_between (1:1 by slot distance). Card of a player p only in a round = against that round's opponent, the mean of the cards against p's paired players q of the other two rounds.
  Only the q who were in that match's squad (pool) enter the mean (no card if there are none). Matches 1 and 2 use the same rule, so when the third match changes, the cards of Lee Hui-gyun and Erick are computed again.
Story player = among the players only in a round, the one with the largest card sum. Match = the opponent record of the largest bar (attacking bar = conceding in that phase, defending bar = scoring in the paired phase, versus the league mean) is positive.
Output: <DATA_ROOT>/pipe/recommend_auxdfrn/opp_examples/ulsan_third.csv (all candidates), triple_2025_2354_165326_165386_<m3>.json (the top 5, same format as opp_examples_triple_detail.py)
  The Jeju (206638) file is saved as triple_2025_2354_165326_165386_206638_newrule.json so that it does not overwrite the earlier file with the old rule.
Run: nice -n 19 python opp_examples_ulsan_third.py [--top 5]
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import opp_examples_detail as DT                                               # noqa: E402
import opp_examples_triple as TR                                               # noqa: E402
import numpy as np                                                             # noqa: E402
import pandas as pd                                                            # noqa: E402

fc, auxfc = DT.fc, DT.auxfc; KO = DT.KO; OD = DT.OD
SEASON, T, M1, M2 = 2025, 2354, 165326, 165386
REC = ["빌드업 실점", "창출 실점", "마무리 실점", "전환 실점", "세트피스 실점", "빌드업 득점", "창출 득점", "마무리 득점", "전환 득점", "세트피스 득점"]


def build(ms, swap=False):
    """Three rounds (order = ms) → a dict in the same format as opp_examples_triple_detail.py (cards with the new rule)."""
    te = fc.TE[SEASON]; dump = auxfc._dump(SEASON); CR = fc.crow(te); g = fc.games(); TT = build.TT
    D = [dump[(m, T)] for m in ms]; X = [[int(p) for p in d["rec"]] for d in D]; opp = [int(CR[(m, T)].opp_id) for m in ms]; pools = [set(int(p) for p in CR[(m, T)].pool) for m in ms]
    P = [TR.prof(TT, m, T, o) for m, o in zip(ms, opp)]; out = dict(season=SEASON, team=fc.tname(T), team_en=fc.tname(T, True), rule="card = 그 경기 명단에 있던 짝만 평균", rounds=[])
    for r in range(3):
        m = ms[r]; cr = CR[(m, T)]; d = D[r]; others = [s for s in range(3) if s != r]; sl = d["slot"]; gk = [p for p in X[r] if p not in sl]
        hs, as_ = int(g.loc[m, "home_score"]), int(g.loc[m, "away_score"]); home = bool(cr.home)
        U = [p for p in X[r] if all(p not in X[s] for s in others)]; mp = {s: TR.pairs_between(D[r], D[s]) for s in others}
        cs = DT.scorer(te, m, T, [q for s in others for q in X[s]]); per = []
        for p in U:
            qs = [(s, mp[s].get(p)) for s in others if mp[s].get(p) is not None]
            if not qs: continue
            cc = [DT.card(cs, [q if x == p else x for x in X[r]], X[r]) for s, q in qs]; ok = [c for (s, q), c in zip(qs, cc) if q in pools[r]]   # new rule: only pairs who were in this match's squad
            C = np.mean(ok, 0) if ok else None; R = P[r]
            if C is not None:
                b = int(np.argmax(C)); pos = C[C > 0].sum(); share = C[b] / pos if pos > 0 else np.nan; cons = (np.clip(C, 0, None) * (R > 0)).sum() / pos if pos > 0 else np.nan
                story = bool(C.sum() > 0 and R[b] > 0)
            per.append(dict(p=p, name=DT.name(p, m, SEASON), pos=fc.pos_of(m, p, SEASON), cell="GK" if p in gk else f"{sl[p][0]}줄·{'왼가오'[sl[p][1]]}",
                            pairs=[dict(round=s, q=q, name=DT.name(q, ms[s], SEASON), pos=fc.pos_of(ms[s], q, SEASON), in_pools=[q in pl for pl in pools], card=c.tolist()) for (s, q), c in zip(qs, cc)],
                            card=C.tolist() if C is not None else None, bar=KO[b] if C is not None else None, rec=float(R[b]) if C is not None else None,
                            share=float(share) if C is not None else None, cons=float(cons) if C is not None else None, story_ok=story if C is not None else False, in_pools=[p in pl for pl in pools]))
        rep = max([x for x in per if x["card"] is not None], key=lambda x: sum(x["card"]), default=None)            # story player = the player only in this round with the largest card sum
        rec_list = [dict(pid=p, name=DT.name(p, m, SEASON), pos=fc.pos_of(m, p, SEASON), cell="GK" if p in gk else f"{sl[p][0]}줄·{'왼가오'[sl[p][1]]}", only=p in U,
                         shared=[s for s in others if p in X[s]], coach=p in set(cr.coach)) for p in gk + sorted(sl, key=lambda q: (sl[q][0], sl[q][1]))]
        sw = []
        if swap:
            for s in [s for s in range(3) if s != r] + [r]:
                try: c2, mx, mr = DT.swap_scorer(te, m, T, opp[s], [q for k in range(3) for q in X[k]])
                except TypeError: sw.append(dict(opp=opp[s], ok=False)); continue
                res = DT.recsys_frn.recommend(cr, c2, fc.ctx(te), fc.const(), fc.ctx(te)["LIB"]); rec = [int(p) for p in res["rec"]]
                sw.append(dict(opp=opp[s], opp_name=fc.tname(opp[s]), actual=s == r, ok=True, shape=fc.lab(res["G"]), same_as_dump=set(rec) == set(X[r]), out=[DT.name(p, m, SEASON) for p in X[r] if p not in rec],
                               inn=[DT.name(p, m, SEASON) for p in rec if p not in X[r]], rep_kept=(rep is None) or (rep["p"] in rec)))
        out["rounds"].append(dict(match_id=m, date=cr.date, home=home, opp=opp[r], opp_name=fc.tname(opp[r]), opp_en=fc.tname(opp[r], True), score=f"{hs if home else as_}-{as_ if home else hs}",
                                  shape=fc.lab(d["G"]), coach_shape=fc.lab(cr.coach_G) if cr.coach_G is not None else None, rec=rec_list, prof=P[r].tolist(), per=per, rep=rep, swap=sw))
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--top", type=int, default=5); a = ap.parse_args()
    te = fc.TE[SEASON]; dump = auxfc._dump(SEASON); CR = fc.crow(te); g = fc.games()
    build.TT = pd.read_parquet(fc.LAB / "team_terms_points_clear.parquet").set_index(["match_id", "team_id"]).sort_index()
    o12 = {int(CR[(M1, T)].opp_id), int(CR[(M2, T)].opp_id)}; rows, keep = [], {}
    for m3 in sorted([m for (m, t) in dump if t == T and g.loc[m, "league"] == "K-LEAGUE1" and m not in (M1, M2)], key=lambda m: CR[(m, T)].date):
        if int(CR[(m3, T)].opp_id) in o12: continue
        d = build((M1, M2, m3)); r1, r2, r3 = d["rounds"]
        def who(r, nm):
            y = next((y for y in r["per"] if y["name"].split(" (")[0] == nm), None)
            return (None, None) if y is None or y["card"] is None else (float(sum(y["card"])), y["bar"])
        lhg, eri = who(r1, "Lee Hui-gyun"), who(r2, "Erick Samuel Farias"); rep = r3["rep"]
        if rep is None: continue
        C = np.array(rep["card"]); b = int(np.argmax(C)); R = np.array(r3["prof"]); bars = [lhg[1], eri[1], KO[b]]
        rows.append(dict(m3=m3, date=r3["date"], home="홈" if r3["home"] else "원정", opp=r3["opp_name"], score=r3["score"], shape=r3["shape"], only=" · ".join(y["name"].split(" (")[0] for y in r3["per"]),
                         story=rep["name"].split(" (")[0], story_pos=rep["pos"], story_pairs=" / ".join(f"{q['name'].split(' (')[0]}({q['round'] + 1}R{'' if q['in_pools'][2] else ', 명단 밖'})" for q in rep["pairs"]),
                         card=" ".join(f"{v:+.2f}" for v in C), total=float(C.sum()), top_bar=KO[b], top=float(C[b]), top_rec=REC[b], top_rec_val=float(R[b]), weak_match=bool(R[b] > 0),
                         standout=REC[int(np.argmax(R))], is_standout=int(np.argmax(R)) == b, prof=" ".join(f"{100 * v:+.0f}" for v in R),
                         lhg_sum=lhg[0], lhg_bar=lhg[1], eri_sum=eri[0], eri_bar=eri[1], lhg_ok=lhg[1] == "창출", eri_ok=eri[1] == "전환 수비",
                         shapes=" / ".join(x["shape"] for x in d["rounds"]), bars=" / ".join(str(x) for x in bars), bars_distinct=None not in bars and len(set(bars)) == 3))
        keep[m3] = d
    S = pd.DataFrame(rows); S.to_csv(OD / "ulsan_third.csv", index=False)
    M = S[S.weak_match].sort_values("top", ascending=False)
    pd.set_option("display.width", 420); pd.set_option("display.max_colwidth", 90); pd.set_option("display.max_rows", 100)
    print(f"후보 경기 {len(S)} · 이야기 선수의 가장 큰 막대가 상대 약점과 맞음 {len(M)}")
    print(M[["m3", "date", "home", "opp", "score", "shape", "only", "story", "story_pos", "story_pairs", "top_bar", "top", "total", "top_rec_val", "is_standout", "lhg_sum", "lhg_bar", "eri_sum", "eri_bar", "shapes", "bars_distinct"]].to_string())
    for m3 in M.m3.head(a.top):
        f = OD / f"triple_2025_2354_{M1}_{M2}_{int(m3)}{'_newrule' if int(m3) == 206638 else ''}.json"   # the 206638 (Jeju) version does not overwrite the earlier file (old rule) used by the figure draft
        d = build((M1, M2, int(m3)), swap=True); json.dump(d, open(f, "w"), ensure_ascii=False, indent=1, default=str); print("저장", f)


if __name__ == "__main__":
    main()
