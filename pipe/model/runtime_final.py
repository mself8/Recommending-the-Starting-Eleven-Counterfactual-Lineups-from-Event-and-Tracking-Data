"""Run time (the run time quoted in Sections 1 and 7 of the paper). Read-only: the recommendation code, results and paper are not changed.
Final setting = recommend_auxdfrn (attack-and-defence player points model points_v3_auxd + recommender with the league's foreign-player limit recsys_frn). The recommendation path is the same as in pipe/recommend_auxv/frn/run_story_frn.py
(recsys_frn put in place of recsys, then auxfc → fc. Scorer = scorer.PointsModel, recommender = recsys_frn.recommend, constants = grid/best_const.json, s_D = units/sD_auxdfrn.json).
Timed per case (one CPU thread, no GPU):
  ① recommendation: build the scorer (PM.case: team-record terms, player vectors of the match-day squad and of the opponent's starting eleven) + recommend (full search of the formation library) → recommended eleven and formation
  ② phase cards: one card per changed player of the coach's eleven (the incoming player in the outgoing player's place, the rest fixed; the card of the paper's formula = cs.card). Players are paired in the order of the two lists (the cost per card does not depend on the pairing)
  ③ total = ① + ②
Preparation (timed separately): import, loading the model of each test (5 seeds, player tokens, standardization of the team records), reading the case tables, context, constants and s_D, and a first call on one case outside the sample.
Sample: 100 random team-matches (np.random.default_rng(1129)) from the 2025 and 2026 test team-matches (one list for both seasons). The player-vector cache is cleared for every case, so every request computes them anew.
On a shared machine the time varies with the load: the same 100 cases are run --reps times (default 3) one after another, and the median over the repetitions is the time of a case (statistics per repetition are kept as well).
Check: whether the measured recommended eleven and formation equal the final dump (recommend_auxdfrn/rec_grid_auxdfrn/prop_<season>.pkl).
Output: <DATA_ROOT>/pipe/model/runtime_final/{times.csv, summary.json}
Run: nice -n 19 python runtime_final.py [--n 100] [--out DIR]"""
import repo_paths as RP
import os
import sys
import time
os.environ.update(AUXTAG="auxdfrn", AUXSRC="points_v3_auxd", AUXABL="points_v3_auxd_abl", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="")
T00 = time.perf_counter()
import argparse, json, resource, subprocess                                    # noqa: E401,E402
from pathlib import Path                                                       # noqa: E402
AUXV, FRN = f"{RP.REPO}/pipe/recommend_auxv", f"{RP.REPO}/pipe/recommend_auxv/frn"
sys.path.insert(0, AUXV); sys.path.insert(0, FRN); os.chdir(AUXV)
import recsys_frn                                                              # noqa: E402
sys.modules["recsys"] = recsys_frn                                             # as in run_story_frn.py: the recsys read by fc and scorer becomes the final copy (foreign-player limit)
import auxfc                                                                   # noqa: E402,F401  (aux_env: model and data paths set to auxdfrn)
import fc                                                                      # noqa: E402
import numpy as np                                                             # noqa: E402
import pandas as pd                                                            # noqa: E402
import torch                                                                   # noqa: E402
torch.set_num_threads(1)
try: torch.set_num_interop_threads(1)
except RuntimeError: pass
T_IMPORT = time.perf_counter() - T00


def one(te, m, t, check=None):
    """One team-match: ① recommendation ② cards → times (wall clock, CPU) and results."""
    PM, r, ctx, const = fc.PM(te), fc.crow(te)[(m, t)], fc.ctx(te), fc.const(); PM._vcache.clear()           # player vectors computed anew for every request
    w0, c0 = time.perf_counter(), time.process_time()
    cs = PM.case(m, t, r.opp_id, list(r.pool), list(r.opp_xi), fc.sD(te)); res = fc.recommend(r, cs, ctx, const, ctx["LIB"])
    w1, c1 = time.perf_counter(), time.process_time()
    rec, coach = [int(p) for p in res["rec"]], [int(p) for p in r.coach]; ins = [p for p in rec if p not in set(coach)]; outs = [p for p in coach if p not in set(rec)]
    base = [cs.idx[p] for p in coach]; dD = []
    for po, pi in zip(outs, ins):
        _, _, d = cs.card(base, [cs.idx[pi if p == po else p] for p in coach]); dD.append(d)
    w2, c2 = time.perf_counter(), time.process_time()
    out = dict(test=te, season=fc.SEASON[te], match_id=m, team_id=t, n_pool=len(r.pool), n_iter=int(res["n_iter"]), n_gain=len(res["ob"].cache), G=fc.lab(res["G"]), n_cards=len(dD),
               t_rec=w1 - w0, t_cards=w2 - w1, t_total=w2 - w0, cpu_rec=c1 - c0, cpu_cards=c2 - c1, cpu_total=c2 - c0, t_card_each=(w2 - w1) / len(dD) if dD else np.nan)
    if check is not None:
        d = check[(m, t)]; out.update(same_rec=set(rec) == set(int(p) for p in d["rec"]), same_G=bool(np.array_equal(np.asarray(res["G"]), np.asarray(d["G"]))))
    return out


def stats(x):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    return dict(n=int(len(x)), median=float(np.median(x)), p95=float(np.percentile(x, 95)), max=float(x.max()), mean=float(x.mean()), min=float(x.min())) if len(x) else dict(n=0)


def main():
    p = argparse.ArgumentParser(); p.add_argument("--n", type=int, default=100); p.add_argument("--seed", type=int, default=1129); p.add_argument("--reps", type=int, default=3); p.add_argument("--out", default=f"{RP.DATA}/pipe/model/runtime_final")
    a = p.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    assert fc.recommend is recsys_frn.recommend and fc.OUT.name == "recommend_auxdfrn", (fc.recommend, fc.OUT)
    load0 = os.getloadavg(); prep = dict(import_s=T_IMPORT); dumps = {}
    for te in ("A", "B"):
        t0 = time.perf_counter(); PM = fc.PM(te); t1 = time.perf_counter(); fc.crow(te); fc.ctx(te); fc.const(); fc.sD(te); t2 = time.perf_counter()
        dumps[te] = auxfc._dump(fc.SEASON[te])                                                                   # for the check (not timed)
        prep[te] = dict(model_load_s=t1 - t0, tables_s=t2 - t1, model_dir=str(PM.dir), result_json=str((PM.dir / "result.json").resolve()), use_set=PM.use_set, sD=fc.sD(te), n_lib=len(fc.ctx(te)["LIB"]))
    keys = [(te, m, t) for te in ("A", "B") for (m, t) in sorted(fc.crow(te))]; pick = np.random.default_rng(a.seed).choice(len(keys), a.n, replace=False); sample = [keys[i] for i in pick]
    for te in ("A", "B"):                                                                                         # first call (one case outside the sample) = preparation
        k = next(k for k in keys if k[0] == te and k not in set(sample)); w = one(*k, check=dumps[te]); prep[te].update(first_call_s=w["t_total"], first_call_case=[k[1], k[2]], first_call_same=bool(w["same_rec"] and w["same_G"]))
    rows, loads = [], []
    for rp in range(a.reps):
        loads.append(os.getloadavg())
        for te, m, t in sample: d = one(te, m, t, check=dumps[te]); d["rep"] = rp; rows.append(d)
    load1 = os.getloadavg(); R = pd.DataFrame(rows); R.to_csv(out / "times_all.csv", index=False)
    agg = {k: (k, "median") for k in ("t_total", "t_rec", "t_cards", "t_card_each", "cpu_total")}; agg.update(n_cards=("n_cards", "first"), G=("G", "first"), n_gain=("n_gain", "first"), n_pool=("n_pool", "first"), same_rec=("same_rec", "all"), same_G=("same_G", "all"))
    T = R.groupby(["test", "season", "match_id", "team_id"], sort=False).agg(**agg).reset_index(); T.to_csv(out / "times.csv", index=False)     # median over the repetitions for each case
    try:
        import threadpoolctl; pools = [dict(api=d.get("user_api"), lib=d.get("internal_api"), threads=d.get("num_threads")) for d in threadpoolctl.threadpool_info()]
    except Exception as e: pools = str(e)
    cpu = subprocess.run(["lscpu"], capture_output=True, text=True).stdout; name = next((l.split(":", 1)[1].strip() for l in cpu.splitlines() if l.startswith("Model name")), "")
    S = dict(sample_seed=a.seed, n=len(T), by_season=T.season.value_counts().sort_index().to_dict(), prep=prep,
             total=stats(T.t_total), rec=stats(T.t_rec), cards=stats(T.t_cards), card_each=stats(T.t_card_each), cpu_total=stats(T.cpu_total), n_cards=stats(T.n_cards),
             season={int(s): dict(total=stats(g.t_total), rec=stats(g.t_rec), cards=stats(g.t_cards)) for s, g in T.groupby("season")},
             same_as_final_dump=dict(rec=int(T.same_rec.sum()), G=int(T.same_G.sum()), of=len(T)), cpu_model=name, nproc=os.cpu_count(), torch_threads=torch.get_num_threads(),
             torch_interop=torch.get_num_interop_threads(), blas_pools=pools, cuda_available=torch.cuda.is_available(), maxrss_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
             reps=a.reps, by_rep={int(rp): dict(total=stats(g.t_total), rec=stats(g.t_rec), load_at_start=loads[rp]) for rp, g in R.groupby("rep")}, rec_same_across_reps=bool(R.groupby(["match_id", "team_id"]).G.nunique().max() == 1),
             loadavg_before=load0, loadavg_after=load1, nice=os.nice(0), wall_s=time.perf_counter() - T00, started=time.strftime("%F %T"))
    json.dump(S, open(out / "summary.json", "w"), ensure_ascii=False, indent=1, default=str)
    f = lambda d: f"중앙값 {d['median']:.3f} · 95% {d['p95']:.3f} · 최대 {d['max']:.3f} · 평균 {d['mean']:.3f}초 (n {d['n']})"   # noqa: E731
    print(f"준비: import {T_IMPORT:.1f}초 · " + " · ".join(f"{te} 모델 {prep[te]['model_load_s']:.1f}초·표 {prep[te]['tables_s']:.1f}초·첫 호출 {prep[te]['first_call_s']:.2f}초" for te in ("A", "B")))
    for k in ("total", "rec", "cards", "card_each", "cpu_total"): print(f"{k}: {f(S[k])}")
    for s, d in S["season"].items(): print(f"{s}: 합 {f(d['total'])} | 추천 {f(d['rec'])}")
    for rp, d in S["by_rep"].items(): print(f"반복 {rp}: 합 {f(d['total'])} · 시작 부하 {tuple(round(x, 1) for x in d['load_at_start'])}")
    print("카드 수", S["n_cards"], "| 최종 덤프와 같음", S["same_as_final_dump"], "| CPU", name, "| 스레드", S["torch_threads"], S["torch_interop"], pools, "| 부하", load0, load1, "| 최대 RSS", round(S["maxrss_gb"], 2), "GB")


if __name__ == "__main__":
    main()
