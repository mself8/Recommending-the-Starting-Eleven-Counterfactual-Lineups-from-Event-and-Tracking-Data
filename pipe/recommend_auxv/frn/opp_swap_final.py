"""Reruns the opponent-swap experiment (figcand/opp_swap.py) with the final setting, to find examples for Section 5.1 ('What the opponent changes'). Read-only: existing code, results, paper and figures are not changed.
Final setting = recommend_auxdfrn (points model points_v3_auxd {A,B}_aux, recommender with the foreign-player limit recsys_frn). Modules are loaded in the same order as in pipe/model/runtime_final.py.
The rule is the same as in opp_swap.py (its functions build, team_rows, last_xi and zlin_from are used unchanged).
  The squad, player ratings (as of that match date), formation habits and nationalities of the team stay as in that match; only the opponent is replaced by every team of the same league and season (the actual opponent included).
  Eleven of opponent o' = o''s starters in its last match before that date. Records and Elo of o' = o''s last team-match row before that date (pre-match values). The team terms are rebuilt for the pair of teams.
Also
  ① check of the dump setting: whether the recommendation with the actual opponent's confirmed eleven and the actual team terms equals the final dump (rec_grid_auxdfrn/prop_<season>.pkl)
  ② cross evaluation: for every distinct recommended eleven of that team-match and every opponent, the expected points per phase μ_A, μ_B and the set blocks g_A, g_B (seed mean)
Output: <DATA_ROOT>/pipe/recommend_auxdfrn/oppswap_final/oppswap_<season>.pkl (_check for a check run), run.log
Run: nice -n 19 python opp_swap_final.py [--tests A,B] [--limit N] [--nw 16]
"""
import repo_paths as RP
import os
import sys
os.environ.update(AUXTAG="auxdfrn", AUXSRC="points_v3_auxd", AUXABL="points_v3_auxd_abl", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="")
AUXV, FRN = f"{RP.REPO}/pipe/recommend_auxv", f"{RP.REPO}/pipe/recommend_auxv/frn"
sys.path.insert(0, AUXV); sys.path.insert(0, FRN); os.chdir(AUXV)
import recsys_frn                                                              # noqa: E402
sys.modules["recsys"] = recsys_frn                                             # as in runtime_final.py: the recsys read by fc, scorer and opp_swap becomes the final copy
import auxfc                                                                   # noqa: E402  (aux_env: model and data paths set to auxdfrn)
import fc                                                                      # noqa: E402
import opp_swap as OS                                                          # noqa: E402  (figcand; only the rule functions are used)
import argparse                                                                # noqa: E402
import fcntl                                                                   # noqa: E402
import time                                                                    # noqa: E402
from multiprocessing import Pool                                               # noqa: E402

import numpy as np                                                             # noqa: E402
import pandas as pd                                                            # noqa: E402
import torch                                                                   # noqa: E402

torch.set_num_threads(1)
OD = fc.OUT / "oppswap_final"; G_ = {}


def mu_parts(cs, idx):
    """Elevens [nX, 11] → μ_A, μ_B, g_A, g_B [nX, 5] (seed mean)."""
    mA, mB = cs.mu(idx); gA, gB = cs._g(torch.as_tensor(np.asarray(idx), dtype=torch.long))
    return mA.mean(0).numpy(), mB.mean(0).numpy(), gA.mean(0).numpy(), gB.mean(0).numpy()


def one_case(i):
    r = G_["C"].iloc[i]; B = G_["B"]; PM = B["PM"]; ctx, const, sD = G_["ctx"], G_["const"], G_["sD"]; LIB = ctx["LIB"]
    m, t, o = int(r.match_id), int(r.team_id), int(r.opp_id); date = str(r.date)[:10]
    lg, ss = G_["LG"][m], G_["SS"][m]; teams = sorted(G_["TEAMS"][(lg, ss)] - {t})
    # ① dump setting (the actual opponent's confirmed eleven, the actual team terms)
    cs0 = PM.case(m, t, o, list(r.pool), list(r.opp_xi), sD); r0 = recsys_frn.recommend(r, cs0, ctx, const, LIB); d = G_["dump"][(m, t)]
    chk = dict(rec=tuple(sorted(int(p) for p in r0["rec"])), G=np.asarray(r0["G"]), same_rec=set(int(p) for p in r0["rec"]) == set(int(p) for p in d["rec"]),
               same_G=bool(np.array_equal(np.asarray(r0["G"]), np.asarray(d["G"]))))
    out, css = [], []
    for o2 in teams:
        tr = OS.team_rows(B, m, t, o, o2, date); xi, mx = OS.last_xi(B, o2, date)
        if tr is None or xi is None: continue
        FA, FB, mr = tr
        cs = PM.case(m, t, o, list(r.pool), xi, sD)
        cs.zA = OS.zlin_from(PM, B["sc"], FA); cs.zB = OS.zlin_from(PM, B["sc"], FB); cs.mu0A, cs.mu0B = torch.exp(cs.zA), torch.exp(cs.zB)
        res = recsys_frn.recommend(r, cs, ctx, const, LIB); rec = tuple(sorted(int(p) for p in res["rec"]))
        out.append(dict(opp=int(o2), actual=o2 == o, opp_xi=[int(p) for p in xi], opp_xi_match=mx, team_row_match=mr, rec=rec, rec_list=[int(p) for p in res["rec"]], G=np.asarray(res["G"]),
                        slot={int(k): v for k, v in res["slot"].items()}, J=float(res["J"]), parts={k: float(v) for k, v in res["parts"].items()}, n_iter=int(res["n_iter"]),
                        D=float(cs.dhat(np.array([[cs.idx[p] for p in rec]]))[0]), FA=FA, FB=FB, zA=cs.zA.mean(0).numpy(), zB=cs.zB.mean(0).numpy(), Do=cs.Do.mean(0).numpy(), Ao=cs.Ao.mean(0).numpy()))
        css.append(cs)
    # ② cross evaluation: distinct recommended elevens × opponents
    X, seen = [], set()
    for x in out:
        if x["rec"] in seen: continue
        seen.add(x["rec"]); p = x["parts"]
        X.append(dict(rec=x["rec"], G=x["G"], slot=x["slot"], parts=p, pen=p["pen"] + p["dev"] + p["prior"] + p["foreign"], first_opp=x["opp"]))
    nX, nO = len(X), len(out); MA, MB, GA, GB = (np.zeros((nX, nO, 5)) for _ in range(4))
    for j, cs in enumerate(css):
        idx = np.array([[cs.idx[p] for p in xx["rec"]] for xx in X]); MA[:, j], MB[:, j], GA[:, j], GB[:, j] = mu_parts(cs, idx)
    return dict(match_id=m, team_id=t, opp_id=o, date=date, league=lg, season=ss, home=bool(r.home), coach=[int(p) for p in r.coach], pool=[int(p) for p in r.pool],
                dump_rec=[int(p) for p in d["rec"]], dump_G=np.asarray(d["G"]), chk=chk, res=out, X=X, MA=MA, MB=MB, GA=GA, GB=GB, sD=sD)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--tests", default="A,B"); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--nw", type=int, default=16); a = ap.parse_args()
    assert fc.recommend is recsys_frn.recommend and OS.recommend is recsys_frn.recommend and fc.OUT.name == "recommend_auxdfrn" and OS.OUT == fc.OUT, (fc.recommend, OS.recommend, fc.OUT, OS.OUT)
    OD.mkdir(exist_ok=True); fh = open(OD / "run.log", "a"); T0 = time.time(); lock = open(f"{RP.REPO}/.heavy.lock", "a")
    const = dict(fc.const())
    for k in ("topk", "fcap", "max_iter"): const[k] = int(const[k])
    for te in a.tests.split(","):
        C = fc.cases(te)
        if a.limit: C = C.iloc[:a.limit].reset_index(drop=True)
        B = OS.build(te); g = B["games"]; assert B["PM"].dir.parent.name == "points_v3_auxdfrnroot" and B["PM"].use_set, B["PM"].dir
        LG = dict(zip(g.match_id.astype(int), g.league)); SS = dict(zip(g.match_id.astype(int), g.season.astype(int))); TEAMS = {}
        for x in g.itertuples(): TEAMS.setdefault((x.league, int(x.season)), set()).update({int(x.home_team_id), int(x.away_team_id)})
        G_.update(C=C, B=B, ctx=fc.ctx(te), const=const, sD=fc.sD(te), LG=LG, SS=SS, TEAMS=TEAMS, dump=auxfc._dump(fc.SEASON[te]))
        OS.log(f"=== {time.strftime('%F %T')} 최종 설정 상대 바꾸기 · 시험 {te} · 모델 {B['PM'].dir} (집합 블록 {B['PM'].use_set}) · s_D {fc.sD(te):.3f} · 사례 {len(C)} · "
               f"팀 항 표준화 점검(실제 키 최대 차) {B['chk']:.1e} · 작업자 {a.nw}", fh)
        try: fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError: OS.log("  .heavy.lock 대기", fh); fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            with Pool(a.nw) as pool: res = pool.map(one_case, range(len(C)), chunksize=2)
        finally: fcntl.flock(lock, fcntl.LOCK_UN)
        season = fc.SEASON[te]; pd.to_pickle(res, OD / f"oppswap_{season}{'_check' if a.limit else ''}.pkl")
        n_var = sum(len({x["rec"] for x in r["res"]}) > 1 for r in res); n_chk = sum(r["chk"]["same_rec"] and r["chk"]["same_G"] for r in res)
        act = [next((x for x in r["res"] if x["actual"]), None) for r in res]; n_act = sum(1 for r, x in zip(res, act) if x is not None and set(x["rec"]) == set(r["dump_rec"]))
        OS.log(f"[{te} {season}] 사례 {len(res)} · 상대에 따라 추천이 바뀌는 팀-경기 {n_var} ({100 * n_var / max(len(res), 1):.1f}%) · 덤프 설정 = 덤프 {n_chk}/{len(res)} · "
               f"규칙대로 넣은 실제 상대의 추천 = 덤프 {n_act}/{sum(x is not None for x in act)} · {(time.time() - T0) / 60:.1f}분", fh)


if __name__ == "__main__":
    main()
