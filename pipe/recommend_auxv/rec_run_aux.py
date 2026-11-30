"""Recommendation runs: test-season recommendation dumps for Table 3 (stage 2), shuffle nulls, realism on the training seasons (stage 1, task 4).

Families (rows)
  prop, prop_notrk         the main model (morning version) and the version without the 21 tracking rows -> our recommender,
                           gain = D̂/s_D (s_D of the training part of each run)
  vaepsum, mins, rapm, linear, linear_notrk  the Table 2 baselines (fit of the morning version, baselines/bscore.py) -> our recommender,
                           gain = baseline D̂ / s_D of that baseline's training part
  teambuilder              ilp_baseline.py of the earlier pipeline: maximize the sum of the vaepsum player scores with the line eligibility
                           (q_k > 0.05) enforced (formation = the one of the library with the largest objective)
  (higformer is made by a separate step: rec/higformer_<season>.pkl)
Constants: --const conv (default) = the constants of the earlier pipeline divided by s_W (orig/orig_gain.json const_conv, fixed before
  looking at any result) · raw = those values unchanged
Dump fields (format of the evaluation code evalc): match_id, team_id, opp_id, season, rec, coach, prev, G, coach_G,
  gap (= the family's own D̂(rec) − D̂(coach), raw units), plc (= D̂(prev) − D̂(coach)),
  pool, J and its terms (gain, position fit, role balance, formation habit, foreign players), the same terms for the coach's eleven
  (coach slots and formation), number of iterations, number of foreign players
Shuffle nulls (--nulls 24, prop only): for each seed the player vectors within the squad are shuffled, the recommender runs again and the gap
  is measured with the same shuffled scores (null-test protocol of the earlier pipeline) -> rec/<family>_<season>_nulls.npy [24, cases]
python rec_run.py --families prop,... --part test|train --const conv|raw [--nulls 24] [--tag name]
"""
import repo_paths as RP
import aux_env  # paths of the player auxiliary model (A_aux, B_aux, *_auxnotrk)
import argparse
import json
import os
import sys
import time
from collections import Counter
from multiprocessing import Pool

import numpy as np
import pandas as pd
import torch

from rcommon import OUT, TESTS, ORIG_CONST, log
from scorer import PointsModel
from recsys import recommend, teambuilder, Objective
sys.path.insert(0, str(OUT.parent.parent.parent / "pipe" / "recommend" / "baselines")); sys.path.insert(0, f"{RP.REPO}/pipe/recommend/baselines")
import bscore

BASES = ["vaepsum", "mins", "rapm", "linear", "linear_notrk"]
G_ = {}


def lab(G): return "-".join(str(int(x)) for x in np.asarray(G).sum(1) if x > 0) if G is not None else None


class BaseCase:
    """Baseline scores -> the scorer interface of the recommender (.pool, .idx, .sD, .dhat, .contrib)."""
    def __init__(self, B, name, m, t, pool, opp_xi, sD):
        self.B, self.name, self.m, self.t, self.pool, self.opp, self.sD = B, name, int(m), int(t), list(pool), list(opp_xi), float(sD)
        self.idx = {p: i for i, p in enumerate(self.pool)}

    def dhat(self, idx, chunk=512):
        idx = np.asarray(idx); out = []
        for c0 in range(0, len(idx), chunk):
            out.append(np.asarray(self.B.predict(self.name, self.m, self.t, [[self.pool[j] for j in row] for row in idx[c0:c0 + chunk]], self.opp), float))
        return np.concatenate(out)

    def contrib(self): return np.asarray(self.B.contrib(self.name, self.m, self.t, self.pool), float) / self.sD

    def permuted(self, perm): raise NotImplementedError


def scorer_for(fam, r, extra=()):
    pool = list(r.pool) + [p for p in extra if p not in set(r.pool)]
    if fam in ("prop", "prop_notrk", "prop_home"): return G_["PM"].case(r.match_id, r.team_id, r.opp_id, pool, r.opp_xi, G_["sD"])
    return BaseCase(G_["B"], "vaepsum" if fam == "teambuilder" else fam, r.match_id, r.team_id, pool, r.opp_xi, G_["sD"])


def one_case(i):
    r = G_["C"].iloc[i]; fam, ctx, const, LIB = G_["fam"], G_["ctx"], G_["const"], G_["LIB"]
    prev = list(r.prev) if r.prev is not None and len(r.prev) == 11 else None
    cs = scorer_for(fam, r)
    out = dict(match_id=int(r.match_id), team_id=int(r.team_id), opp_id=int(r.opp_id), season=int(r.season), coach=list(r.coach), prev=prev, coach_G=r.coach_G, pool=list(r.pool))
    if fam == "teambuilder":
        ct = cs.contrib() * cs.sD; sc = {p: float(ct[cs.idx[p]]) for p in r.pool}; res = teambuilder(r, sc, LIB)
        if res is None: return None, None
        out.update(rec=[int(p) for p in res[0]], G=np.asarray(res[1]), J=np.nan)
    else:
        res = recommend(r, cs, ctx, const, LIB); ob = res["ob"]
        out.update(rec=[int(p) for p in res["rec"]], G=res["G"], slot=res["slot"], J=res["J"], n_iter=res["n_iter"], **{f"rec_{k}": v for k, v in res["parts"].items()})
        cp = ob.J_parts(r.coach_G, list(r.coach), r.coach_cell or {}); out.update({f"coach_{k}": v for k, v in cp.items()})
        out["coach_J"] = cp["gain"] - cp["pen"] - cp["dev"] - cp["prior"] - cp["foreign"]
        out["nf_rec"] = ob.nf(res["rec"]); out["nf_coach"] = ob.nf(r.coach)
    cs2 = scorer_for(fam, r, extra=prev or ())
    xs = [out["rec"], list(r.coach)] + ([prev] if prev else [])
    v = cs2.dhat(np.array([[cs2.idx[p] for p in x] for x in xs]))
    out.update(dhat_rec=float(v[0]), dhat_coach=float(v[1]), gap=float(v[0] - v[1]), plc=float(v[2] - v[1]) if prev else np.nan,
               overlap=len(set(out["rec"]) & set(r.coach)), same=bool(r.coach_G is not None and np.array_equal(np.asarray(out["G"]), np.asarray(r.coach_G))))
    nulls = None
    if G_["nulls"]:
        nulls = np.zeros(G_["nulls"])
        for s in range(G_["nulls"]):
            perm = np.random.default_rng(1000 * s + i).permutation(len(cs.pool)); csp = cs.permuted(perm)
            rp = recommend(r, csp, ctx, const, LIB)
            vv = csp.dhat(np.array([[csp.idx[p] for p in rp["rec"]], [csp.idx[p] for p in r.coach]])); nulls[s] = vv[0] - vv[1]
    return out, nulls


def main():
    p = argparse.ArgumentParser(); p.add_argument("--families", default="prop"); p.add_argument("--part", choices=["test", "train"], default="test")
    p.add_argument("--const", choices=["conv", "raw"], default="conv"); p.add_argument("--nulls", type=int, default=0); p.add_argument("--tag", default=""); p.add_argument("--tests", default="A,B")
    p.add_argument("--limit", type=int, default=0, help="앞 N 사례만(점검용, 출력은 rec_check/)"); p.add_argument("--nulls-only", action="store_true", help="귀무 파일만 쓰고 추천 덤프는 쓰지 않는다")
    p.add_argument("--sd", choices=["train", "test", "val"], default="train",
                   help="이득 척도 s_D: train = 학습 구간 D̂ SD(원고 B.5, 기본) · test = 시험 시즌 감독 11명 D̂ SD(결과 안 씀) · val = 기준선만 앞 80% 적합 → 뒤 20% 예측 SD(본 모델은 train 유지)")
    p.add_argument("--bio", default="", help="외국인 판정에 쓸 국적 표(.parquet, pid·foreign). 비우면 사례 표의 player_bio_cur")
    p.add_argument("--outdir", default="", help="덤프 폴더 이름(OUT 아래). 비우면 rec / rec_sd<안>")
    p.add_argument("--const-json", default="", help="상수를 이 JSON(사전)에서 읽는다(상수 격자에서 고른 설정). 주면 --const보다 앞선다")
    a = p.parse_args(); T0 = time.time(); torch.set_num_threads(1)
    sub = a.outdir or ("rec" if a.sd == "train" else f"rec_sd{a.sd}")
    od = OUT / ("rec_check" if a.limit else (sub if a.part == "test" else "rec_train")); od.mkdir(exist_ok=True); fh = open(OUT / "logs" / "rec_run_aux.log", "a")
    W = json.load(open(OUT / "orig" / "orig_gain.json")); const = dict(W["const_conv"]) if a.const == "conv" else dict(ORIG_CONST)
    if a.const_json: const = dict(json.load(open(a.const_json)))
    for k in ("topk", "fcap", "max_iter"): const[k] = int(const[k])
    sDj = json.load(open(aux_env.aux_tag.SDJ))
    log(f"=== {time.strftime('%F %T')} 추천 · 가족 {a.families} · 구간 {a.part} · 상수 {a.const} {json.dumps({k: round(v, 5) for k, v in const.items()})} · 귀무 {a.nulls}", fh)
    for te in a.tests.split(","):
        spec = TESTS[te]; C = pd.read_pickle(OUT / "cases" / f"cases_{te}.pkl"); C = C[(C.split == "test") if a.part == "test" else (C.split != "test")].reset_index(drop=True)
        if a.limit: C = C.iloc[:a.limit].reset_index(drop=True)
        ctx = pd.read_pickle(OUT / "cases" / f"ctx_{te}.pkl"); B = bscore.load(te); PMs = {}
        if a.bio:                                                            # replace the set of foreign players with the extended nationality table (web crawl)
            bio = pd.read_parquet(a.bio); n0 = len(ctx["FRN"]); ctx["FRN"] = set(bio[bio.foreign == 1].pid.astype(int))
            log(f"  [{te}] 외국인 집합: {a.bio} → {len(ctx['FRN'])}명(이전 {n0}명)", fh)
        for fam in a.families.split(","):
            if fam in ("prop", "prop_notrk", "prop_home"):
                PMs.setdefault(fam, PointsModel(te, fam)); sD = sDj[f"{te}_{fam}"]["sD_test" if a.sd == "test" else "sD"]; PM = PMs[fam]
            else:
                PM = None; bn = "vaepsum" if fam == "teambuilder" else fam
                sD = {"train": B.sD, "test": B.sD_test, "val": getattr(B, "sD_val", None)}[a.sd][bn]
            log(f"  [{te} {fam}] 이득 척도 s_D({a.sd}) = {sD:.4f}", fh)
            G_.update(C=C, ctx=ctx, const=const, LIB=ctx["LIB"], fam=fam, PM=PM, B=B, sD=sD, nulls=a.nulls if fam in ("prop", "prop_home", "prop_notrk") else 0)
            with Pool(int(os.environ.get("NW", 12))) as pool: res = pool.map(one_case, range(len(C)), chunksize=4)
            recs = [x[0] for x in res if x[0] is not None]; nulls = [x[1] for x in res if x[0] is not None]
            seasons = sorted({d["season"] for d in recs}); name = fam + (f"_{a.tag}" if a.tag else "")
            for s in seasons:
                R = [d for d in recs if d["season"] == s]
                if not a.nulls_only: pd.to_pickle(R, od / f"{name}_{s}.pkl")
                if a.nulls and fam in ("prop", "prop_home", "prop_notrk"): np.save(od / f"{name}_{s}_nulls.npy", np.stack([n for d, n in zip(recs, nulls) if d["season"] == s], 1))
                D = pd.DataFrame(R); cs_ = Counter(lab(G) for G in D.coach_G); ms = Counter(lab(G) for G in D.G); n = len(D)
                msg = (f"[{te} {name} {s}] 사례 {n}/{int((C.season == s).sum())} · 겹침 {D.overlap.mean():.3f} · 형태 일치 {100 * D.same.mean():.1f}% · 격차/s_D 평균 {D.gap.mean() / sD:+.3f} 중앙 {D.gap.median() / sD:+.3f}"
                       f" · 플라시보/s_D 평균 {D.plc.mean() / sD:+.3f}")
                if "J" in D and D.J.notna().any():
                    msg += (f" · 반복 평균 {D.n_iter.mean():.1f} · 추천 항 평균 이득 {D.rec_gain.mean():+.3f} 적합도 {D.rec_pen.mean():.3f} 역할 {D.rec_dev.mean():.3f} 습관 {D.rec_prior.mean():.3f} 외국인 {D.rec_foreign.mean():.3f}"
                            f" · 감독 항 평균 적합도 {D.coach_pen.mean():.3f} 역할 {D.coach_dev.mean():.3f} 습관 {D.coach_prior.mean():.3f} 외국인 {D.coach_foreign.mean():.3f} · 외국인 수 추천 {D.nf_rec.mean():.2f}(최대 {D.nf_rec.max()}) 감독 {D.nf_coach.mean():.2f}(최대 {D.nf_coach.max()})")
                log(msg, fh)
                log(f"    형태(감독 % / 추천 %): " + " · ".join(f"{k} {100 * cs_[k] / n:.1f}/{100 * ms[k] / n:.1f}" for k, _ in (cs_ + ms).most_common(10)), fh)
            log(f"    {fam} 끝 {(time.time() - T0) / 60:.1f}분", fh)
    log(f"끝 {(time.time() - T0) / 60:.1f}분", fh)


if __name__ == "__main__":
    main()
