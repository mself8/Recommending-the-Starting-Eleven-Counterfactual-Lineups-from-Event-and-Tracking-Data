"""Figure 7 and Section 5.5: redo the recommendations for the 35 matches of FC Anyang (4654) in 2026 with the player auxiliary model (B_aux).
The coach's formations come from the data (coach_G), so they do not change.
Output: figures/data_aux/story_anyang35.csv, .json (the recommended elevens are also collected in rec_aux/prop_2026.pkl for the other cases)"""
import auxfc                                                                   # noqa: F401
import json
import time

import numpy as np
import pandas as pd
import torch

import fc
from rcommon import OUT

torch.set_num_threads(8); T = 4654; C = fc.crow("B"); g = fc.games(); old = {(int(x["match_id"]), int(x["team_id"])): x for x in pd.read_pickle(fc.OUT.parent / "recommend" / "rec_grid_best_nat2" / "prop_2026.pkl")}
ms = sorted((str(r.date)[:10], m) for (m, t), r in C.items() if t == T); rows = []; dumps = []; T0 = time.time()
for date, m in ms:
    r = C[(m, T)]; res, cs = fc.rerec("B", m, T, list(r.opp_xi)); rec = [int(p) for p in res["rec"]]; o = old[(m, T)]; h, a = int(g.loc[m, "home_score"]), int(g.loc[m, "away_score"]); us, th = (h, a) if r.home else (a, h)
    mA, mB = cs.mu(np.asarray([[cs.idx[p] for p in rec], [cs.idx[p] for p in r.coach]])); A = mA.mean(0).numpy(); Bm = mB.mean(0).numpy(); gap = float((A[0].sum() - Bm[0].sum()) - (A[1].sum() - Bm[1].sum()))
    rows.append(dict(date=date, match_id=m, opp=fc.tname(r.opp_id), home=bool(r.home), score=f"{us}-{th}", rec_shape=fc.lab(res["G"]), rec_back=fc.back(res["G"]), coach_shape=fc.lab(r.coach_G), coach_back=fc.back(r.coach_G), n_same_as_old_rec=len(set(rec) & set(int(p) for p in o["rec"])), old_rec_shape=fc.lab(o["G"]), old_rec_back=fc.back(o["G"]), gap=round(gap, 2), old_gap=round(float(o["gap"]), 2), overlap_coach=len(set(rec) & set(int(p) for p in r.coach))))
    dumps.append(dict(match_id=m, team_id=T, opp_id=int(r.opp_id), season=2026, coach=list(r.coach), rec=rec, coach_G=r.coach_G, G=res["G"], slot=res["slot"], J=float(res["J"]), gap=gap, pool=list(r.pool)))
    print(date, rows[-1]["opp"], rows[-1]["rec_shape"], "(옛", rows[-1]["old_rec_shape"] + ")", rows[-1]["coach_shape"], "| 추천 중 옛 추천과 같은 선수", rows[-1]["n_same_as_old_rec"], "/11 | 이득", rows[-1]["gap"], "(옛", rows[-1]["old_gap"], ")", f"{time.time() - T0:.0f}초", flush=True)
S = pd.DataFrame(rows); S.to_csv(fc.FIGD / "story_anyang35.csv", index=False)

pd.to_pickle(dumps, OUT / "rec_part" / "anyang2026.pkl")
print("추천 뒷줄:", "".join(str(int(b)) for b in S.rec_back), "| 감독 뒷줄:", "".join(str(int(b)) for b in S.coach_back)); print("옛 추천 뒷줄:", "".join(str(int(b)) for b in S.old_rec_back)); print("포백 경기:", int((S.rec_back == 4).sum()), "/", len(S), "| 스리백 추천 경기:", S[S.rec_back == 3][["date", "opp", "rec_shape"]].values.tolist()); print("추천 형태:", S.rec_shape.value_counts().to_dict()); print("추천 11명이 옛 추천과 완전히 같은 경기:", int((S.n_same_as_old_rec == 11).sum()), "평균 공통", round(float(S.n_same_as_old_rec.mean()), 2), "| 이득 평균 새/옛", round(float(S.gap.mean()), 2), round(float(S.old_gap.mean()), 2), "| 스리백 구간(6) 이득", S.gap.iloc[:6].tolist())
json.dump(dict(n_back4=int((S.rec_back == 4).sum()), n=len(S), rec_shapes=S.rec_shape.value_counts().to_dict(), seq_rec="".join(str(int(b)) for b in S.rec_back), seq_coach="".join(str(int(b)) for b in S.coach_back)), open(fc.FIGD / "story_anyang35.json", "w"), ensure_ascii=False, indent=1)
