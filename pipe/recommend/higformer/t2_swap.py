"""HIGFormer T2 swap search (HIGFormer row of table 3): a direct port of t2() from our HIGFormer reimplementation in the earlier pipeline (the original is left unchanged).
Model = model_{A,B}.pt saved by run_train.sh (setting chosen by the earlier grid run, 5 seeds, target = phase-points difference D, home perspective).
Prediction = mean of the 5 seeds (the same model as T1).
Search (same as the original)
  · start = the coach's eleven, at most 3 rounds. Each round evaluates all candidates: outgoing player u = a current starter who is not a goalkeeper,
    incoming player p = a non-goalkeeper on the bench (squad − the coach's eleven) who is not a current starter,
    lv = argmax qmap[u] (2 if qmap[u] is missing); p is skipped if qmap[p] is missing and allowed only if qmap[p][lv] > 0.05.
    If the best candidate beats the current eleven by more than 1e-6, swap; otherwise stop
  · opponent = the actual starting eleven of that match's opponent (case-table column opp_xi; same as HIG_OPP=actual in the original)
  · team perspective: for an away team, the sign of the home-perspective prediction is flipped
  · gap = prediction(recommendation) − prediction(coach), plc = prediction(previous match's eleven) − prediction(coach)
    (when the previous eleven exist, else nan). Unit = D (points difference)
  · n_swaps = number of accepted swaps. A player brought in during an earlier round can be taken out in a later round (as in the original),
    so the number of changed players (11 − overlap) is at most n_swaps
Input = rows with split == 'test' of the recommendation step's case table recommend/cases/cases_{A,B}.pkl (the READY file must exist)
Output = recommend/rec/higformer_{2025,2026}.pkl (list of dicts), summary = recommend/higformer/t2_{A,B}.log and t2_{A,B}.json,
per-case diagnostics = t2_{A,B}_diag.parquet
python t2_swap.py --test A
"""
import repo_paths as RP
import argparse, json, os, sys, time
from collections import Counter
from pathlib import Path
import numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import higformer_points as HF                                              # the copy in this folder: model classes, history index, predict

PIPE = Path(f"{RP.DATA}/pipe"); REC = PIPE / "recommend"; O = REC / "higformer"; CASES = REC / "cases"
SEASON = {"A": 2025, "B": 2026}


def log(msg, fh=None): HF.log(msg, fh)


class CachedH:
    """Caches the HistIndex.get results per (player, date) (it only avoids recomputing the same value; the results are identical)."""
    def __init__(self, H): self.H = H; self.c = {}
    def get(self, p, date):
        k = (p, date)
        if k not in self.c: self.c[k] = self.H.get(p, date)
        return self.c[k]


def load(path):
    """Saved bundle -> (bundle, graphs, team index, team graph, [(net, ym, ys, history index)] in seed order)"""
    B = torch.load(path, map_location="cpu")
    HF.T_HIST = B["T_HIST"]; HF.PAT1, HF.LR2, HF.WD2, HF.DROP2 = (B["hp"][k] for k in ("PAT1", "LR2", "WD2", "DROP2"))
    gs, tid2i = B["gs"], B["tid2i"]; AT = torch.as_tensor(B["AT"], dtype=torch.float32, device=HF.DEV); nets = []
    for s in B["seeds"]:
        net = HF.Stage2(len(tid2i)).to(HF.DEV); net.load_state_dict(s["stage2"]); net.eval()
        nets.append((net, s["ym"], s["ys"], CachedH(HF.HistIndex(gs, s["Z"], B["hist_keys"]))))
    return B, gs, tid2i, AT, nets


def as_list(x):
    return [int(v) for v in x] if isinstance(x, (list, tuple, np.ndarray)) else None


def main():
    p = argparse.ArgumentParser(); p.add_argument("--test", choices=["A", "B"], required=True); p.add_argument("--model", default=""); p.add_argument("--cases", default="")
    p.add_argument("--out", default=""); p.add_argument("--force", action="store_true", help="READY 파일 없이도 돈다")
    p.add_argument("--logdir", default=str(O), help="요약 로그·진단 폴더"); p.add_argument("--limit", type=int, default=0, help="시험용: 앞 N개 사례만")
    a = p.parse_args(); S = SEASON[a.test]; T0 = time.time()
    model = Path(a.model or O / f"model_{a.test}.pt"); cases = Path(a.cases or CASES / f"cases_{a.test}.pkl"); out = Path(a.out or REC / "rec" / f"higformer_{S}.pkl")
    assert a.force or (cases.parent / "READY").exists(), f"{cases.parent}/READY가 없다(사례 표 준비 전)"
    L = Path(a.logdir); L.mkdir(parents=True, exist_ok=True); fh = open(L / f"t2_{a.test}.log", "a"); log(f"=== {time.strftime('%F %T')} HIGFormer T2 · 시험 {a.test}({S}) · 모형 {model} · 사례 {cases} · 장치 {HF.DEV}", fh)
    B, gs, tid2i, AT, nets = load(model)

    # 1) check the saved models: redo the test predictions from the bundle alone and compare them with the predictions made at training time
    te = B["test_keys"]; Pm = np.zeros(len(te)); dmax = 0.0
    for (net, ym, ys, H), s in zip(nets, B["seeds"]):
        pr = HF.predict(net, ym, ys, gs, te, H, tid2i, AT); Pm += pr / len(nets); dmax = max(dmax, float(np.abs(pr - s["pred_test"]).max()))
    log(f"저장 모형 재현: 시드별 시험 예측 최대 절대 차 {dmax:.2e} · 시드 평균 {np.abs(Pm - B['pred_test']).max():.2e} (D 단위)", fh)
    t1 = {(k, gs[k]["home"]): float(v) for k, v in zip(te, B["pred_test"])} | {(k, gs[k]["away"]): -float(v) for k, v in zip(te, B["pred_test"])}

    # 2) swap search
    C = pd.read_pickle(cases); C = C[C.split == "test"].reset_index(drop=True)
    if a.limit: C = C.head(a.limit)
    log(f"사례 표: 시험 행 {len(C)} · 시즌 {sorted(C.season.unique().tolist())} · 경기 {C.match_id.nunique()}", fh)
    recs, diag, skip = [], [], Counter()
    for r in C.itertuples(index=False):
        gid, tid, oid = int(r.match_id), int(r.team_id), int(r.opp_id)
        if gid not in gs: skip["그래프 없음"] += 1; continue
        if (gid, tid) not in t1: skip["모형 시험 팀-경기 아님"] += 1; continue
        d = gs[gid]; home = d["home"] == tid
        assert tid in (d["home"], d["away"]) and oid == (d["away"] if home else d["home"]) and bool(r.home) == home, f"{gid} {tid}: 홈·원정이 그래프와 다르다"
        coach = [int(x) for x in r.coach]; opp = [int(x) for x in r.opp_xi]; pool = [int(x) for x in r.pool]; gks = set(int(x) for x in r.gks); qmap = r.qmap
        if len(coach) != 11 or len(opp) != 11: skip["11명 아님"] += 1; continue
        bench = [x for x in pool if x not in set(coach)]
        act_own, act_opp = (d["nodes"][:11], d["nodes"][11:]) if home else (d["nodes"][11:], d["nodes"][:11])

        def mk(xi): return (list(xi) + list(opp)) if home else (list(opp) + list(xi))

        def score(xis):
            P = np.mean([HF.predict(net, ym, ys, gs, [gid] * len(xis), H, tid2i, AT, lineup=[mk(x) for x in xis]) for net, ym, ys, H in nets], axis=0) if len(xis) else np.array([])
            return P if home else -P

        base = float(score([coach])[0]); cur = list(coach); cur_v = base; ns = 0; nc = []
        for _ in range(3):
            cands = []
            for u in cur:
                if u in gks: continue
                lv = int(np.argmax(qmap[u])) if qmap.get(u) is not None else 2
                for p_ in bench:
                    if p_ in gks or p_ in cur: continue
                    q = qmap.get(p_)
                    if q is None or q[lv] <= 0.05: continue
                    cands.append([p_ if x == u else x for x in cur])
            nc.append(len(cands))
            if not cands: break
            v = score(cands); j = int(np.argmax(v))
            if v[j] > cur_v + 1e-6: cur, cur_v = cands[j], float(v[j]); ns += 1
            else: break
        prev = as_list(r.prev)
        plc = float(score([prev])[0]) - base if prev is not None and len(prev) == 11 else np.nan
        recs.append(dict(match_id=gid, team_id=tid, opp_id=oid, season=int(r.season), rec=[int(x) for x in cur], coach=coach, prev=prev, G=None, coach_G=r.coach_G,
                         gap=float(cur_v - base), plc=plc, pool=pool, n_swaps=ns))
        diag.append(dict(match_id=gid, team_id=tid, home=int(home), hit=len(set(cur) & set(coach)), n_swaps=ns, gap=cur_v - base, plc=plc, base=base, t1=t1[(gid, tid)],
                         coach_is_actual=set(coach) == set(act_own), opp_is_actual=set(opp) == set(act_opp), n_pool=len(pool), n_bench=len(bench), n_cand1=nc[0] if nc else 0))
    out.parent.mkdir(parents=True, exist_ok=True); pd.to_pickle(recs, out)
    D = pd.DataFrame(diag); D.to_parquet(L / f"t2_{a.test}_diag.parquet", index=False)

    # 3) summary
    g = D.gap.to_numpy(); q = np.quantile(g, [0, .1, .25, .5, .75, .9, 1]); pl = D.plc.dropna()
    ca = D[D.coach_is_actual & D.opp_is_actual]; dbase = float(np.abs(ca.base - ca.t1).max()) if len(ca) else np.nan
    summ = dict(test=a.test, season=S, n_cases=len(C), n_used=len(D), skipped=dict(skip), mean_overlap=float(D.hit.mean()), zero_swap=float((D.n_swaps == 0).mean()),
                no_candidate=float((D.n_cand1 == 0).mean()), n_swaps=D.n_swaps.value_counts().sort_index().to_dict(), gap_mean=float(g.mean()), gap_sd=float(g.std()),
                gap_q=dict(zip(["min", "p10", "p25", "p50", "p75", "p90", "max"], map(float, q))), gap_pos=float((g > 0).mean()),
                plc_n=int(len(pl)), plc_mean=float(pl.mean()) if len(pl) else None, plc_q=dict(zip(["p10", "p50", "p90"], map(float, np.quantile(pl, [.1, .5, .9])))) if len(pl) else None,
                coach_is_actual=float(D.coach_is_actual.mean()), opp_is_actual=float(D.opp_is_actual.mean()), base_vs_t1_maxabs=dbase, reload_maxabs=dmax,
                mean_pool=float(D.n_pool.mean()), mean_cand1=float(D.n_cand1.mean()), out=str(out), minutes=(time.time() - T0) / 60)
    json.dump(summ, open(L / f"t2_{a.test}.json", "w"), ensure_ascii=False, indent=1, default=str)
    log(f"사례 {len(C)} → 사용 {len(D)} (건너뜀 {dict(skip) or '없음'}) · 감독 11명 = 실제 선발 {D.coach_is_actual.mean() * 100:.1f}% · 상대 = 실제 선발 {D.opp_is_actual.mean() * 100:.1f}%", fh)
    log(f"감독 11명 예측 vs T1 시험 예측(실제 선발인 사례) 최대 절대 차 {dbase:.2e}", fh)
    log(f"평균 겹침 {D.hit.mean():.3f}/11 · 교체 0번 {np.mean(D.n_swaps == 0) * 100:.1f}%(후보 없음 {np.mean(D.n_cand1 == 0) * 100:.1f}%) · 교체 횟수 {summ['n_swaps']} · 명단 평균 {D.n_pool.mean():.1f}명 · 첫 회 후보 평균 {D.n_cand1.mean():.1f}개", fh)
    log(f"gap(D) 평균 {g.mean():+.4f} · 표준편차 {g.std():.4f} · 분위 " + " ".join(f"{k} {v:+.4f}" for k, v in summ["gap_q"].items()) + f" · gap>0 {np.mean(g > 0) * 100:.1f}%", fh)
    if len(pl): log(f"plc(D) n {len(pl)} · 평균 {pl.mean():+.4f} · p10 {summ['plc_q']['p10']:+.4f} · p50 {summ['plc_q']['p50']:+.4f} · p90 {summ['plc_q']['p90']:+.4f}", fh)
    log(f"덤프 → {out} · {(time.time() - T0) / 60:.1f}분", fh)


if __name__ == "__main__":
    main()
