"""Metrics. Input is the attempt-level prediction table P: attempt_id, match_id, league, team_id, ph, y, one probability column per model.

Main metric      : attempt-level log loss (p clipped to [1e-6, 1−1e-6]), reduction = (LL_base − LL_model) / LL_base (main baseline B2, B0 as well)
Secondary metrics: match-level weighted R² (cell = (match, attacking team, phase); the denominator uses the per-phase attempt-weighted mean of the test segment),
                   calibration table (per-phase deciles)
Intervals        : match-level bootstrap, 1,000 draws, 95% percentiles
Unit test        : python evaluate.py --selftest
"""
import sys
import numpy as np
import pandas as pd
from mcommon import CLIP, PH5, DEF5


def ll_vec(y, p):
    p = np.clip(p, CLIP, 1 - CLIP); return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def ll(y, p): return float(ll_vec(y, p).mean())


def reduction(l_base, l_model): return (l_base - l_model) / l_base


def wr2(P, col):
    """Match-level weighted R²: per phase and overall. The overall denominator is also measured around the per-phase means."""
    c = P.groupby(["match_id", "team_id", "ph"]).agg(n=("y", "size"), yb=("y", "mean"), pb=(col, "mean")).reset_index()
    ybar = P.groupby("ph").y.mean()
    c["num"] = c.n * (c.yb - c.pb) ** 2; c["den"] = c.n * (c.yb - c.ph.map(ybar)) ** 2
    out = {PH5[k]: float(1 - g.num.sum() / g.den.sum()) for k, g in c.groupby("ph")}
    out["전체"] = float(1 - c.num.sum() / c.den.sum())
    return out


def calib(P, col, nb=10):
    """Per-phase deciles of the predicted probability (equal-size bins by rank): mean prediction, observed success rate, number of attempts."""
    rows = []
    for k, g in P.groupby("ph"):
        r = g[col].rank(method="first").to_numpy(); b = np.minimum((r - 1) * nb // len(g), nb - 1).astype(int)
        for j, h in g.groupby(b):
            rows.append(dict(phase=PH5[k], bin=int(j), mean_pred=float(h[col].mean()), obs=float(h.y.mean()), n=int(len(h))))
    return pd.DataFrame(rows)


def boot_weights(M, B=1000, seed=0):
    """Counts [B, M] from resampling M matches with replacement. All attempts of a match enter together."""
    return np.random.default_rng(seed).multinomial(M, np.full(M, 1.0 / M), size=B).astype(np.float64)


def boot_reduction(P, base, model, B=1000, seed=0):
    """Match-bootstrap 95% interval of the reduction."""
    g = P.assign(lb=ll_vec(P.y.to_numpy(), P[base].to_numpy()), lm=ll_vec(P.y.to_numpy(), P[model].to_numpy())).groupby("match_id")[["lb", "lm"]].sum()
    W = boot_weights(len(g), B, seed); Lb = W @ g.lb.to_numpy(); Lm = W @ g.lm.to_numpy(); r = (Lb - Lm) / Lb
    return [float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))]


def report(P, models, main="model_pre", seed_cols=(), B=1000, extra=()):
    """extra: further matched baselines to compare the main model against (e.g. B2n). Adds their reduction and match-bootstrap interval."""
    """→ (metrics dict, calibration table). Scopes: all and per league × the 5 phases and all."""
    out = {"n_attempts": int(len(P)), "n_matches": int(P.match_id.nunique()), "scopes": {}}
    scopes = [("전체", P)] + [(str(lg), g) for lg, g in P.groupby("league")]
    for sc, Q in scopes:
        d = {}
        for ph in [None] + list(range(5)):
            R = Q if ph is None else Q[Q.ph == ph]
            if not len(R): continue
            e = {"n": int(len(R)), "obs": float(R.y.mean())}
            for m in models: e[f"LL_{m}"] = ll(R.y.to_numpy(), R[m].to_numpy()); e[f"mean_{m}"] = float(R[m].mean())
            for m in models:                                                  # reduction vs. baselines B0, B1, B2 (B2es vs. B2 only, a reference line)
                for base in (("B2",) if m == "B2es" else ("B0", "B1", "B2")):
                    if m != base and m not in ("B0", "B1", "B2"): e[f"red_vs_{base}_{m}"] = reduction(e[f"LL_{base}"], e[f"LL_{m}"])
            if main in models:
                for base in ("B0", "B1", "B2"): e[f"ci_red_vs_{base}_{main}"] = boot_reduction(R, base, main, B)
            if "B2es" in models: e["ci_red_vs_B2_B2es"] = boot_reduction(R, "B2", "B2es", B)
            for base in extra:
                if main in models and base in models:
                    e[f"red_vs_{base}_{main}"] = reduction(e[f"LL_{base}"], e[f"LL_{main}"]); e[f"ci_red_vs_{base}_{main}"] = boot_reduction(R, base, main, B)
            if seed_cols:
                v = [reduction(e["LL_B2"], ll(R.y.to_numpy(), R[c].to_numpy())) for c in seed_cols]
                e["seed_red_vs_B2_mean"] = float(np.mean(v)); e["seed_red_vs_B2_sd"] = float(np.std(v, ddof=1)) if len(v) > 1 else 0.0
            d["전체" if ph is None else PH5[ph]] = e
        d["R2"] = {m: wr2(Q, m) for m in models}
        out["scopes"][sc] = d
    cal = pd.concat([calib(P, m).assign(model=m) for m in models], ignore_index=True)
    return out, cal


def table(rep, models, scope="전체"):
    """Report table: phase × (LL, reduction vs. B2, R²)."""
    d = rep["scopes"][scope]; rows = []
    for ph in ["전체"] + PH5:
        if ph not in d: continue
        e = d[ph]; r = {"페이즈": ph, "시도": e["n"], "관측": round(e["obs"], 4)}
        for m in models:
            r[f"LL {m}"] = round(e[f"LL_{m}"], 4)
            for base in ("B0", "B1", "B2"):
                if f"red_vs_{base}_{m}" in e: r[f"{base} 대비 {m}"] = round(e[f"red_vs_{base}_{m}"], 4)
            r[f"R2 {m}"] = round(d["R2"][m][ph], 4)
        rows.append(r)
    return pd.DataFrame(rows)


def score_diag(S):
    """Per-player scores [n, 10] (5 attack + 5 defence) -> attack-defence correlation of paired phases (build-up with high block, ...)
    and reference correlations (attack with attack, defence with defence)."""
    S = np.asarray(S, float); R = np.corrcoef(S.T); off = ~np.eye(5, dtype=bool); sd = S.std(0)
    return {"n_players": int(len(S)), "paired_att_def": {f"{PH5[k]}·{DEF5[k]}": float(R[k, 5 + k]) for k in range(5)},
            "sd_att": sd[:5].round(5).tolist(), "sd_def": sd[5:].round(5).tolist(),       # standard deviation of the scores across players (logit); if it is small, the correlations mean nothing
            "mean_paired_att_def": float(np.mean([R[k, 5 + k] for k in range(5)])),
            "mean_att_att": float(R[:5, :5][off].mean()), "mean_def_def": float(R[5:, 5:][off].mean()),
            "att_att": R[:5, :5].round(4).tolist(), "def_def": R[5:, 5:].round(4).tolist(), "att_def": R[:5, 5:].round(4).tolist()}


def cross_recovery(M, T):
    """Correlation of the model scores M [n, 10] with the planted effects T [n, 10]. Same slot (recovery) and crossed slots
    (attack score vs. true defence, defence score vs. true attack)."""
    C = np.corrcoef(np.asarray(M, float).T, np.asarray(T, float).T)[:10, 10:]
    return {"att_vs_true_att": [float(C[k, k]) for k in range(5)], "def_vs_true_def": [float(C[5 + k, 5 + k]) for k in range(5)],
            "att_vs_true_def": [float(C[k, 5 + k]) for k in range(5)], "def_vs_true_att": [float(C[5 + k, k]) for k in range(5)], "matrix": C.round(4).tolist()}


def selftest():
    # 1. log loss of a constant prediction = hand calculation
    y = np.array([1, 0, 1, 1.0]); assert abs(ll(y, np.full(4, .75)) - (-(3 * np.log(.75) + np.log(.25)) / 4)) < 1e-12
    assert abs(ll(np.array([1.0]), np.array([0.0])) + np.log(CLIP)) < 1e-9                       # clipping
    # 2. weighted R² denominator = per-phase mean: predicting the phase mean gives R² = 0, predicting the overall mean gives a negative R²
    rng = np.random.default_rng(1); rows = []
    for m in range(40):
        for ph, p in ((0, .6), (1, .2)):
            n = rng.integers(5, 30); rows += [dict(match_id=m, team_id=1, ph=ph, y=float(v)) for v in rng.random(n) < p]
    P = pd.DataFrame(rows); P["p_ph"] = P.ph.map(P.groupby("ph").y.mean()); P["p_all"] = P.y.mean()
    r_ph = wr2(P, "p_ph"); r_all = wr2(P, "p_all")
    assert all(abs(v) < 1e-12 for v in r_ph.values()), r_ph
    assert r_all["전체"] < 0 and r_all[PH5[0]] < 0 and r_all[PH5[1]] < 0, r_all
    c = P.groupby(["match_id", "team_id", "ph"]).agg(n=("y", "size"), yb=("y", "mean")).reset_index()   # compare with a hand calculation
    den = (c.n * (c.yb - c.ph.map(P.groupby("ph").y.mean())) ** 2).sum(); num = (c.n * (c.yb - P.y.mean()) ** 2).sum()
    assert abs(r_all["전체"] - (1 - num / den)) < 1e-12
    # 3. the bootstrap is match-level: the number of drawn attempts can only be an integer combination of the per-match attempt counts
    sizes = np.array([10, 20, 30.0]); W = boot_weights(3, 500, 0)
    assert np.allclose(W.sum(1), 3) and set(np.unique(W @ sizes)) <= {10 * a + 20 * b + 30 * (3 - a - b) for a in range(4) for b in range(4 - a)}
    Q = pd.DataFrame(dict(match_id=np.repeat([0, 1, 2], [10, 20, 30]), y=rng.random(60) < .5)).astype({"y": float})
    Q["a"], Q["b"] = .5, .4; lo, hi = boot_reduction(Q, "a", "b", 200); assert np.isfinite([lo, hi]).all() and lo <= hi
    # 4. score diagnostics: attack and defence scores generated separately have a paired correlation near 0; attack scores generated from the same latent value correlate highly
    z = rng.normal(size=(4000, 2)); Sx = np.c_[np.outer(z[:, 0], [1, .9, .8, .7, .6]) + .1 * rng.normal(size=(4000, 5)), np.outer(z[:, 1], [1, 1, 1, 1, 1]) + .1 * rng.normal(size=(4000, 5))]
    d = score_diag(Sx); assert abs(d["mean_paired_att_def"]) < 0.05 and d["mean_att_att"] > 0.9 and d["mean_def_def"] > 0.9, d
    r = cross_recovery(Sx, Sx); assert min(r["att_vs_true_att"] + r["def_vs_true_def"]) > 0.999 and max(map(abs, r["att_vs_true_def"])) < 0.05
    print("evaluate selftest 통과: 상수 LL 손 계산 · 자르기 · R² 분모(페이즈 평균) · 경기 단위 부트스트랩 · 점수 진단")


if __name__ == "__main__":
    if "--selftest" in sys.argv: selftest()
