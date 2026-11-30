"""Gain scale of the earlier pipeline's recommender (reference for comparison) and the conversion factor for its constants. The outputs of the earlier pipeline are only read.

The gain in the earlier pipeline's objective is Σ_{p∈X} sc_p (player scores rescaled to npxG-difference units by the SD of the production scores)
and is not divided by a standard deviation. So when the constants are carried over to the gain of this study (D̂/s_D), they are divided by s_W.
  s_W = SD of the between-team difference of the coach's-eleven score sums Σ_A sc − Σ_B sc over the 2025 cases (case table of the earlier pipeline's main setting; two viewpoints per match) = the counterpart of s_D.
Also recorded: SD of the earlier model's predictions (npz 'set', 2025), the distribution of Δ for one-player swaps, the difference between the eleven chosen by gain alone (best goalkeeper + top 10 outfield players) and the coach's eleven,
and the change in penalty for a one-player swap in the same slot under the original constants (position fit only; the role-balance τ is not in the case table).
Output: <OUT>/orig/orig_gain.json, log logs/orig_gain.log
"""
import repo_paths as RP
import json
import math
import time

import numpy as np
import pandas as pd

from rcommon import OUT, ORIG_CONST, log

ORIG = f"{RP.TRK_OUT}"
CASES = f"{ORIG}/gap_soft_fullonball_gk_resid_merged_m64v5_pc20_all_npxg_nozvzn_fixsd.pkl"
NPZ = f"{RP.UPSTREAM}/t2425s/player_encoder_set_ssn2025-set1-cross0-H16-L1-none-full-stage2-days-warm-m64s16v5-s5.npz"


def qpen(qk, c):
    qk = max(float(qk), c["qfloor"])
    if qk < c["theta0"]: return c["Lam"]
    return 0.0 if qk >= c["theta"] else -math.log(qk)


def main():
    od = OUT / "orig"; od.mkdir(exist_ok=True); fh = open(OUT / "logs" / "orig_gain.log", "a"); log(f"=== {time.strftime('%F %T')} ORIG 이득 크기", fh)
    C = pd.read_pickle(CASES); c = ORIG_CONST
    ctx = pd.read_pickle(OUT / "cases" / "ctx_A.pkl"); PER = ctx["PER"]                       # 2025 coach slots (canonical IDs, a26 raw data)
    cs = {(int(r.gid), int(r.tid)): sum(r.sc[p] for p in r.coach_xi) for r in C.itertuples(index=False)}; opp = {(int(r.gid), int(r.tid)): int(r.oid) for r in C.itertuples(index=False)}
    d = np.array([cs[k] - cs[(k[0], opp[k])] for k in cs if (k[0], opp[k]) in cs]); sW = float(d.std())
    z = np.load(NPZ); g = pd.read_csv(f"{RP.DATA}/pipe/ingest26/a26_merged/vaep_all/games.csv").set_index("game_id").season
    ss = g.reindex(z["game_id"]).to_numpy(); m = (ss == 2025) & np.isfinite(z["set"]); s_pred = float(z["set"][m].std())
    swaps, best1, opt_gap, dpen, frac_forbid, n_cell = [], [], [], [], [], 0
    for r in C.itertuples(index=False):
        sc = r.sc; gks = set(int(p) for p in r.gks); pool = [int(p) for p in r.pool if int(p) in sc]; coach = [int(p) for p in r.coach_xi]
        bench_o = [p for p in pool if p not in set(coach) and p not in gks]; bench_g = [p for p in pool if p not in set(coach) and p in gks]
        dl = []
        for u in coach:
            for b in (bench_g if u in gks else bench_o):
                dl.append(sc[b] - sc[u])
                cell = PER.get((int(r.gid), int(r.tid), u))
                if u not in gks and cell is not None:
                    k, l = cell; LP = r.LPk
                    def pen(p):
                        q = r.qmap.get(p); qk = float(q[k]) if q is not None else 0.2; mo = int(np.argmax(q)) if q is not None else 2
                        return c["beta"] * (qpen(qk, c) - LP[r.lane.get(p, 1)][l]) + c["beta_f"] * max(0, k - mo)
                    pb, pu = pen(b), pen(u); n_cell += 1
                    if pb > 10: frac_forbid.append(1)                         # the incoming player is forbidden on that line (q < θ0)
                    else:
                        frac_forbid.append(0)
                        if pu <= 10: dpen.append(pb - pu)                     # compare sizes only when the outgoing player is not at the forbidden level either
        swaps += dl; best1.append(max(dl) if dl else np.nan)
        gk_c = [p for p in pool if p in gks]; of = sorted([p for p in pool if p not in gks], key=lambda p: -sc[p])[:10]
        xi = ([max(gk_c, key=lambda p: sc[p])] if gk_c else []) + of; opt_gap.append(sum(sc[p] for p in xi) - sum(sc[p] for p in coach))
    sw = np.array(swaps); b1 = np.array(best1); og = np.array(opt_gap); dp = np.array(dpen)
    q = lambda a: [float(x) for x in np.nanquantile(a, [.05, .25, .5, .75, .95])]
    out = dict(sW=sW, n_pairs=int(len(d)), sd_model_pred_2025=s_pred, n_cases=int(len(C)),
               swap=dict(n=int(len(sw)), sd=float(sw.std()), q=q(sw), frac_pos=float((sw > 0).mean()), sd_in_sW=float(sw.std() / sW)),
               best_swap=dict(mean=float(np.nanmean(b1)), q=q(b1), mean_in_sW=float(np.nanmean(b1) / sW)),
               opt_gap=dict(mean=float(og.mean()), q=q(og), mean_in_sW=float(og.mean() / sW)),
               dpen_same_cell=dict(n=int(len(dp)), q=q(dp), mean_abs=float(np.abs(dp).mean()), frac_forbidden=float(np.mean(frac_forbid))),
               const_raw=c, const_conv={k: (v / sW if k in ("beta", "beta_f", "lam_dev", "beta_s", "kappa") else v) for k, v in c.items()})
    json.dump(out, open(od / "orig_gain.json", "w"), indent=1)
    log(f"s_W = {sW:.4f}(2025 감독 11명 Σsc 팀 간 차, {len(d)} 관점) · ORIG 모형 예측 SD(2025) {s_pred:.4f}", fh)
    log(f"한 명 교체 Δ(Σsc): n {len(sw):,} · SD {sw.std():.4f} (= {sw.std() / sW:.3f} s_W) · 분위 {np.round(q(sw), 4).tolist()} · 양수 {100 * (sw > 0).mean():.1f}%", fh)
    log(f"사례별 최선 한 명 교체: 평균 {np.nanmean(b1):.4f} (= {np.nanmean(b1) / sW:.3f} s_W) · 이득만 최적 − 감독: 평균 {og.mean():.4f} (= {og.mean() / sW:.3f} s_W) 분위 {np.round(q(og), 4).tolist()}", fh)
    log(f"같은 칸 교체의 포지션 적합도 변화(ORIG 상수, 금지 제외): n {len(dp):,} · |Δ| 평균 {np.abs(dp).mean():.4f} · 분위 {np.round(q(dp), 4).tolist()} · 금지(Λ) 비율 {100 * np.mean(frac_forbid):.1f}%", fh)
    log("옮긴 상수(÷ s_W): " + ", ".join(f"{k} {v:.4g}" for k, v in out["const_conv"].items() if k in ("beta", "beta_f", "lam_dev", "beta_s", "kappa")), fh)


if __name__ == "__main__":
    main()
