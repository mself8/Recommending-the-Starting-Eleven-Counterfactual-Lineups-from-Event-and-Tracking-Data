"""Summary of the opponent-effect exploration (results of opp_swap.py): statistics, changing places, phase reasons, gain differences, three cases.
Reference recommendation (modal) = the recommended eleven that appears most often for that team-match across opponents. Changed recommendation = an eleven that differs from it.
Gain difference = D̂(recommendation for that opponent) − D̂(reference recommendation), against that opponent (raw units and s_D units). Card = per-phase change from the reference recommendation to that opponent's recommendation (against that opponent).
Case = a pair of opponents (A, B) with different recommendations for the same team-match. Clarity = min(D̂(rec_A | A) − D̂(rec_B | A), D̂(rec_B | B) − D̂(rec_A | B)).
  Pairs of opponents that the team actually met around that time (within 3 matches before or after) come first.
Output: figures/data/oppswap_cases_morning.csv (summary per team-match), oppswap_changes_morning.csv (card per changed recommendation), oppswap_pairs_morning.csv (case candidates)
"""
import json
import sys
from collections import Counter

import numpy as np
import pandas as pd
import torch

import fc
import opp_swap as OS

OUTD = fc.OUT / "oppswap"


def scorer_for(B, r, o2, sD):
    m, t, o = int(r["match_id"]), int(r["team_id"]), int(r["opp_id"]); date = r["date"]
    FA, FB, _ = OS.team_rows(B, m, t, o, o2, date); xi, _ = OS.last_xi(B, o2, date)
    PM = B["PM"]; cs = PM.case(m, t, o, list(r["pool"]), xi, sD)
    cs.zA = OS.zlin_from(PM, B["sc"], FA); cs.zB = OS.zlin_from(PM, B["sc"], FB); cs.mu0A, cs.mu0B = torch.exp(cs.zA), torch.exp(cs.zB)
    return cs


def card_cs(cs, xa, xb):
    dA, dB, dD = cs.card([cs.idx[p] for p in xa], [cs.idx[p] for p in xb]); return np.asarray(dA), -np.asarray(dB), float(dD)


def main():
    rows, chg, pairs = [], [], []
    for season, te in ((2025, "A"), (2026, "B")):
        R = pd.read_pickle(OUTD / f"oppswap_{season}.pkl"); sD = fc.sD(te); B = OS.build(te); g = fc.games()
        T = pd.read_parquet(fc.LAB / "team_terms_points_clear.parquet"); T["date"] = T.date.astype(str).str[:10]
        for r in R:
            res = r["res"]
            if not res: continue
            cnt = Counter(x["rec"] for x in res); modal = cnt.most_common(1)[0][0]; shapes = {fc.lab(x["G"]) for x in res}
            rows.append(dict(season=season, match_id=r["match_id"], team_id=r["team_id"], date=r["date"], league=r["league"], n_opp=len(res), n_rec=len(cnt), n_shape=len(shapes),
                             n_off_modal=sum(1 for x in res if x["rec"] != modal), max_changed=max(11 - len(set(x["rec"]) & set(modal)) for x in res)))
            if len(cnt) == 1: continue
            m, t = int(r["match_id"]), int(r["team_id"])
            for x in res:
                if x["rec"] == modal: continue
                cs = scorer_for(B, r, x["opp"], sD); att, dfn, dD = card_cs(cs, list(modal), list(x["rec"]))
                ins = [p for p in x["rec"] if p not in set(modal)]; outs = [p for p in modal if p not in set(x["rec"])]
                chg.append(dict(season=season, match_id=m, team_id=t, date=r["date"], league=r["league"], opp=x["opp"], actual=x["actual"], n_changed=len(ins),
                                ins=ins, outs=outs, in_groups=[fc.GROUP.get(fc.pos_of(m, p, season), "?") for p in ins], out_groups=[fc.GROUP.get(fc.pos_of(m, p, season), "?") for p in outs],
                                shape_modal=fc.lab(next(y["G"] for y in res if y["rec"] == modal)), shape=fc.lab(x["G"]), gain=dD, gain_sD=dD / sD, **fc.card_row("", att, dfn, dD)))
            # case pairs: opponents actually met (within 3 matches before or after) first
            tm = T[(T.team_id == t) & (T.season == season)].sort_values("date").reset_index(drop=True); k = tm.index[tm.match_id == m]
            near = set(tm.loc[max(0, k[0] - 3):k[0] + 3].opp_id.astype(int)) if len(k) else set()
            by = {x["opp"]: x for x in res}; opps = list(by)
            for i in range(len(opps)):
                for j in range(i + 1, len(opps)):
                    A_, B_ = by[opps[i]], by[opps[j]]
                    if A_["rec"] == B_["rec"]: continue
                    csA = scorer_for(B, r, A_["opp"], sD); csB = scorer_for(B, r, B_["opp"], sD)
                    dAA = float(csA.dhat(np.array([[csA.idx[p] for p in A_["rec"]], [csA.idx[p] for p in B_["rec"]]]))[0]); dAB = float(csA.dhat(np.array([[csA.idx[p] for p in B_["rec"]]]))[0])
                    dBB = float(csB.dhat(np.array([[csB.idx[p] for p in B_["rec"]]]))[0]); dBA = float(csB.dhat(np.array([[csB.idx[p] for p in A_["rec"]]]))[0])
                    pairs.append(dict(season=season, match_id=m, team_id=t, date=r["date"], league=r["league"], oppA=A_["opp"], oppB=B_["opp"], near=(A_["opp"] in near) + (B_["opp"] in near),
                                      n_diff=11 - len(set(A_["rec"]) & set(B_["rec"])), gainA=dAA - dAB, gainB=dBB - dBA, clarity=min(dAA - dAB, dBB - dBA) / sD,
                                      shapeA=fc.lab(A_["G"]), shapeB=fc.lab(B_["G"]), recA=A_["rec"], recB=B_["rec"]))
        print(f"  {season} 끝")
    S = pd.DataFrame(rows); Cg = pd.DataFrame(chg); P = pd.DataFrame(pairs)
    S.to_csv(fc.FIGD / "oppswap_cases_morning.csv", index=False); Cg.to_csv(fc.FIGD / "oppswap_changes_morning.csv", index=False); P.to_csv(fc.FIGD / "oppswap_pairs_morning.csv", index=False)
    for season in (2025, 2026, None):
        s = S if season is None else S[S.season == season]
        print(f"[{'두 시즌' if season is None else season}] 팀-경기 {len(s)} · 상대 수 평균 {s.n_opp.mean():.1f} · 추천이 한 명이라도 바뀌는 팀-경기 {int((s.n_rec > 1).sum())} ({100 * (s.n_rec > 1).mean():.1f}%) · "
              f"형태가 바뀌는 팀-경기 {int((s.n_shape > 1).sum())} ({100 * (s.n_shape > 1).mean():.1f}%) · 서로 다른 추천 수 분포 {s.n_rec.value_counts().sort_index().to_dict()} · "
              f"바뀐 경우 최빈 추천과 다른 상대 비율 {(s[s.n_rec > 1].n_off_modal / s[s.n_rec > 1].n_opp).mean():.2f} · 최대 바뀐 인원 분포 {s[s.n_rec > 1].max_changed.value_counts().sort_index().to_dict()}")
    if len(Cg):
        print(f"바뀐 추천 {len(Cg)}건 · 바뀐 인원 {Cg.n_changed.value_counts().sort_index().to_dict()} · 이득 차이(s_D) 중앙 {Cg.gain_sD.median():.3f} · 90% {Cg.gain_sD.quantile(.9):.3f} · 최대 {Cg.gain_sD.max():.3f}")
        gp = Counter(f"{a}→{b}" for o, i in zip(Cg.out_groups, Cg.in_groups) for a, b in zip(sorted(o), sorted(i))); print("  자리(뺀 무리→넣은 무리) 상위:", gp.most_common(8))
        bars = fc.PC + fc.DC; top = Counter(bars[int(np.argmax(np.abs(v)))] for v in Cg[bars].to_numpy()); print("  가장 큰 막대:", top.most_common())
    return S, Cg, P


if __name__ == "__main__":
    main()
