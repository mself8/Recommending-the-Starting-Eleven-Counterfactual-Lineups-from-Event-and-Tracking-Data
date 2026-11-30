"""Examples for Section 5.1: scans the actual recommendations (final dump) of three rounds in which one team met three different opponents within a short period. Read-only.
Final setting = recommend_auxdfrn (points_v3_auxd + recsys_frn), dump = rec_grid_auxdfrn/prop_<season>.pkl. The scorer is the same as for the dump (the actual opponent's confirmed eleven, the team terms of that match = pre-match values).
For every set of three rounds (K League 1, same team and season, at most 56 days between the first and the last match, three different opponents):
  Condition 2: the three recommended elevens differ and use at least two formations (three formations are flagged).
  Pairing: the players of the recommendations of rounds r and s who are not in the other one are matched 1:1 by slot distance (line difference + 0.5 × lane difference; goalkeepers only with goalkeepers).
  Player p only in round r = a player in neither of the other two recommendations. Card of p = against the opponent of r, putting the paired player q of another round in p's place in the recommendation of r and then changing back to p (one card per q).
  Round card = the sum of the cards of the players only in that round (per player, the mean of his two paired cards).
  Condition 4: the round card sum is positive, and the largest bar is a phase the opponent gives away a lot (attacking bar = conceding record, defending bar = scoring record of the paired phase, at least 10% above the league mean).
          Concentration: A = that bar is at least 35% of the positive gain, B = such bars together are at least 50% (A or B).
  Condition 3: the largest bars of the three rounds differ, and in every round the record of that bar's phase is higher for that round's opponent than for the other two opponents.
  Condition 5: whether the players involved (players only in a round and their pairs) are in all three squads (flag only).
Output: <DATA_ROOT>/pipe/recommend_auxdfrn/opp_examples/triples_k1.pkl (all sets of three rounds), triples_k1.csv (summary)
Run: nice -n 19 python opp_examples_triple.py [--nw 12] [--days 56]
"""
import argparse
import sys
from itertools import combinations
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import opp_examples_detail as DT                                               # noqa: E402  (environment of the final setting)
import numpy as np                                                             # noqa: E402
import pandas as pd                                                            # noqa: E402
from scipy.optimize import linear_sum_assignment                               # noqa: E402

fc, auxfc = DT.fc, DT.auxfc; BARS = DT.BARS; KO = DT.KO; PC = fc.PC; OD = DT.OD; G_ = {}


def slot_of(d, p):
    s = d["slot"].get(p)
    return (-1, 1) if s is None else (int(s[0]), int(s[1]))


def dist(a, b):
    if (a[0] < 0) != (b[0] < 0): return 100.0                                   # goalkeepers are never paired with outfield players
    return abs(a[0] - b[0]) + 0.5 * abs(a[1] - b[1])


def pairs_between(dr, ds):
    """1:1 assignment by slot distance between the players of the recommendations of rounds r and s who are not in the other one → {player of r: player of s}."""
    Xr, Xs = [int(p) for p in dr["rec"]], [int(p) for p in ds["rec"]]; A = [p for p in Xr if p not in set(Xs)]; B = [q for q in Xs if q not in set(Xr)]
    if not A: return {}
    C = np.array([[dist(slot_of(dr, p), slot_of(ds, q)) for q in B] for p in A]); ri, ci = linear_sum_assignment(C)
    return {A[i]: B[j] for i, j in zip(ri, ci) if C[i, j] < 100}


def prof(TT, m, t, o):
    us, th = TT.loc[(m, t)], TT.loc[(m, o)]
    pc = us[[f"pc_{e}" for e in PC]].to_numpy(float); mu = us[[f"mu_{e}" for e in PC]].to_numpy(float); pp = th[[f"pp_{e}" for e in PC]].to_numpy(float)
    return np.r_[pc / mu - 1, pp / mu - 1]                                      # order of the 10 bars: attacking bars = conceding record, defending bars = scoring record of the paired phase


def team_season(key):
    season, t = key; te = fc.TE[season]; dump = auxfc._dump(season); CR = fc.crow(te); TT = G_["TT"]; LG = G_["LG"]
    ms = sorted([m for (m, tt) in dump if tt == t and LG.get(m) == "K-LEAGUE1"], key=lambda m: (CR[(m, t)].date, m))
    day = {m: pd.Timestamp(CR[(m, t)].date) for m in ms}; cs, cards, out = {}, {}, []

    def scorer(m, extra):
        if m not in cs:
            r = CR[(m, t)]; cs[m] = fc.PM(te).case(m, t, r.opp_id, list(dict.fromkeys(list(r.pool) + list(r.coach) + [int(p) for p in dump[(m, t)]["rec"]])), list(r.opp_xi), fc.sD(te))
        c = cs[m]; need = [p for p in extra if p not in c.idx]
        if need:                                                               # add the players of the other rounds to the candidates (ratings as of this match date)
            r = CR[(m, t)]; c = cs[m] = fc.PM(te).case(m, t, r.opp_id, list(c.pool) + need, list(r.opp_xi), fc.sD(te))
        return c

    def card(m, p, q):
        k = (m, p, q)
        if k not in cards:
            X = [int(x) for x in dump[(m, t)]["rec"]]; c = scorer(m, [q]); dA, dB, _ = c.card([c.idx[q if x == p else x] for x in X], [c.idx[x] for x in X])
            cards[k] = np.r_[np.asarray(dA), -np.asarray(dB)]
        return cards[k]

    for a, b, c3 in combinations(ms, 3):
        if (day[c3] - day[a]).days > G_["days"]: continue
        trio = (a, b, c3); opp = [int(CR[(m, t)].opp_id) for m in trio]
        if len(set(opp)) < 3: continue
        D = [dump[(m, t)] for m in trio]; X = [set(int(p) for p in d["rec"]) for d in D]
        if X[0] == X[1] or X[0] == X[2] or X[1] == X[2]: continue
        shapes = [fc.lab(d["G"]) for d in D]
        if len(set(shapes)) < G_["min_shapes"]: continue
        P = [prof(TT, m, t, o) for m, o in zip(trio, opp)]; pools = [set(int(p) for p in CR[(m, t)].pool) for m in trio]
        rounds = []
        for r in range(3):
            others = [s for s in range(3) if s != r]; U = [p for p in D[r]["rec"] if all(int(p) not in X[s] for s in others)]
            mp = {s: pairs_between(D[r], D[s]) for s in others}; per = []
            for p in U:
                p = int(p); qs = [mp[s].get(p) for s in others]; cc = [card(trio[r], p, q) for q in qs if q is not None]
                if not cc: continue
                per.append(dict(p=p, qs=[q for q in qs if q is not None], card=np.mean(cc, 0), cards=cc, in_all=all(p in pl for pl in pools) and all(q in pl for q in qs if q is not None for pl in pools)))
            C = np.sum([x["card"] for x in per], 0) if per else np.zeros(10)
            b_ = int(np.argmax(C)); pos = C[C > 0].sum(); R = P[r]
            share = C[b_] / pos if pos > 0 else np.nan; cons = (np.clip(C, 0, None) * (R >= 0.10)).sum() / pos if pos > 0 else np.nan
            ok4 = bool(C.sum() > 0 and R[b_] >= 0.10 and (share >= 0.35 or cons >= 0.5))
            rounds.append(dict(m=trio[r], opp=opp[r], shape=shapes[r], U=[x["p"] for x in per], per=per, C=C, bar=b_, rec=R[b_], share=share, cons=cons, ok4=ok4, in_all=all(x["in_all"] for x in per)))
        bars = [x["bar"] for x in rounds]
        cross = all(P[r][bars[r]] > max(P[s][bars[r]] for s in range(3) if s != r) for r in range(3))
        out.append(dict(season=season, team_id=t, team=fc.tname(t), ms=trio, dates=[CR[(m, t)].date for m in trio], opp=opp, opp_names=[fc.tname(o) for o in opp], shapes=shapes,
                        n_shapes=len(set(shapes)), span=(day[c3] - day[a]).days, nU=[len(x["U"]) for x in rounds], rounds=rounds, prof=P,
                        ok4_all=all(x["ok4"] for x in rounds), n_ok4=sum(x["ok4"] for x in rounds), bars_distinct=len(set(bars)) == 3, cross=cross, in_all=all(x["in_all"] for x in rounds)))
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--nw", type=int, default=12); ap.add_argument("--days", type=int, default=56)
    ap.add_argument("--min-shapes", type=int, default=2, help="포메이션 종류 수 하한(1 = 같은 포메이션도 포함, 출력 이름에 _any)"); a = ap.parse_args()
    g = fc.games(); G_.update(TT=pd.read_parquet(fc.LAB / "team_terms_points_clear.parquet").set_index(["match_id", "team_id"]).sort_index(), LG=g.league.to_dict(), days=a.days, min_shapes=a.min_shapes)
    tag = "" if a.min_shapes == 2 else "_any"
    keys = sorted({(s, t) for s in (2025, 2026) for (m, t) in auxfc._dump(s) if g.loc[m, "league"] == "K-LEAGUE1"})
    with Pool(a.nw) as pool: res = pool.map(team_season, keys, chunksize=1)
    T = [x for r in res for x in r]; pd.to_pickle(T, OD / f"triples_k1{tag}.pkl")
    S = pd.DataFrame([{k: v for k, v in x.items() if k not in ("rounds", "prof")} | {f"bar{i}": KO[r["bar"]] for i, r in enumerate(x["rounds"])} | {f"ok4_{i}": r["ok4"] for i, r in enumerate(x["rounds"])}
                      | {f"sum{i}": float(r["C"].sum()) for i, r in enumerate(x["rounds"])} for x in T])
    S.to_csv(OD / f"triples_k1{tag}.csv", index=False)
    full = S[S.ok4_all & S.bars_distinct & S.cross]
    print(f"세 라운드 {len(S)} · 포메이션 셋 다 다름 {int((S.n_shapes == 3).sum())} · 조건 4 셋 다 {int(S.ok4_all.sum())} · + 조건 3 {len(full)} · 그중 포메이션 셋 다 다름 {int((full.n_shapes == 3).sum())} · 명단 모두 {int(full.in_all.sum())}")
    print(full.groupby(["season", "team"]).size().to_string())


if __name__ == "__main__":
    main()
