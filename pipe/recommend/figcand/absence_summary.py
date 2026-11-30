"""Summary of the absent-regular analysis (results of absence.py). Outputs numbers only.
Comparisons and gap effects are per team-match (with several absences in one match, agreement = all agree, gap = sum of the per-place gaps) and are slopes with team-season fixed effects (centring within team-season).
Intervals = 95% from 2,000 bootstrap resamples of team-seasons (default_rng([1, season]) per season). For the two seasons together, team-seasons are drawn jointly (per-season values are reported too).
Output: figures/data/absence_summary_morning.json, absence_teammatch_morning.csv
"""
import json

import numpy as np
import pandas as pd

import fc

NB = 2000


def fe_slope(x, y, cell, rng_cells, nb=NB, seed=0):
    df = pd.DataFrame(dict(x=x, y=y, c=cell)).dropna()
    df["xc"] = df.x - df.groupby("c").x.transform("mean"); df["yc"] = df.y - df.groupby("c").y.transform("mean")
    sxy = df.groupby("c").apply(lambda d: (d.xc * d.yc).sum(), include_groups=False); sxx = df.groupby("c").apply(lambda d: (d.xc ** 2).sum(), include_groups=False)
    est = sxy.sum() / sxx.sum() if sxx.sum() > 0 else np.nan; cells = sxy.index.to_numpy(); rng = np.random.default_rng(seed); bs = []
    for _ in range(nb):
        s = rng.choice(len(cells), len(cells), replace=True); a, b = sxy.to_numpy()[s].sum(), sxx.to_numpy()[s].sum(); bs.append(a / b if b > 0 else np.nan)
    lo, hi = np.nanpercentile(bs, [2.5, 97.5]); return float(est), float(lo), float(hi), int(len(df)), int((sxx > 0).sum())


def summarize(A, thr, keep=None):
    x = A[A.absent_rate >= thr] if keep is None else A[(A.absent_rate >= thr) & keep]
    out = dict(threshold=thr, n=len(x), by_reason=x.reason.value_counts().to_dict(), by_season={int(k): int(v) for k, v in x.season.value_counts().items()},
               loss_mean=round(x.loss_total.mean(), 2), loss_median=round(x.loss_total.median(), 2), loss_q10=round(x.loss_total.quantile(.1), 2), loss_q90=round(x.loss_total.quantile(.9), 2),
               loss_sD_mean=round(x.loss_sD.mean(), 3), loss_pos_share=round((x.loss_total > 0).mean(), 3),
               loss_by_reason={k: round(v, 2) for k, v in x.groupby("reason").loss_total.mean().items()}, slot_agree_share=round(x.slot_agree.mean(), 3), rec_has_pick_share=round(x.rec_has_pick.mean(), 3),
               gap_slot_mean=round(x.gap_slot.mean(), 2))
    # per team-match
    T = x.groupby(["season", "match_id", "team_id"]).agg(agree=("slot_agree", "all"), gap=("gap_slot", "sum"), rec_pick=("rec_has_pick", "all"), npxg=("npxg_diff", "first"), pts=("points", "first"), n_abs=("absent_id", "size")).reset_index()
    T["cell"] = T.season.astype(str) + "_" + T.team_id.astype(str); sd = T.gap.std(); T["gap_z"] = T.gap / sd if sd > 0 else 0.0
    comp = {}
    for yv in ("npxg", "pts"):
        comp[f"agree_{yv}"] = fe_slope(T.agree.astype(float), T[yv], T.cell, None); comp[f"recpick_{yv}"] = fe_slope(T.rec_pick.astype(float), T[yv], T.cell, None)
        comp[f"gap_{yv}"] = fe_slope(T.gap_z, T[yv], T.cell, None)
        comp[f"raw_{yv}"] = dict(agree=round(T[T.agree][yv].mean(), 3), disagree=round(T[~T.agree][yv].mean(), 3), n_agree=int(T.agree.sum()), n_disagree=int((~T.agree).sum()))
    out["teammatch_n"] = len(T); out["gap_sd"] = round(float(sd), 3); out["comparisons"] = comp
    return out, T


def main():
    A = pd.read_csv(fc.FIGD / "absence_cases_morning.csv"); g = fc.games(); pl = fc.squads().copy(); pl["date"] = pl.game_id.map(g.date).astype(str).str[:10]; pl["season"] = pl.game_id.map(g.season)
    last_app = pl.groupby(["season", "team_id", "player_id"]).date.max().to_dict()
    A["returns_same_team"] = [last_app.get((s, t, p), "0") > d for s, t, p, d in zip(A.season, A.team_id, A.absent_id, A.date)]
    A.to_csv(fc.FIGD / "absence_cases_morning.csv", index=False)
    S = {}
    for thr in (0.5, 0.6, 0.7):
        S[f"thr{thr}"], T = summarize(A, thr)
        if thr == 0.6: T.to_csv(fc.FIGD / "absence_teammatch_morning.csv", index=False)
        S[f"thr{thr}_returns"], _ = summarize(A, thr, keep=A.returns_same_team)
    for s in (2025, 2026):
        S[f"thr0.6_season{s}"], _ = summarize(A[A.season == s], 0.6)
    S["susp_thr0.6"], _ = summarize(A, 0.6, keep=A.reason.str.startswith("징계"))
    json.dump(S, open(fc.FIGD / "absence_summary_morning.json", "w"), ensure_ascii=False, indent=1, default=float)
    for k, v in S.items():
        c = v["comparisons"]
        print(f"[{k}] 사례 {v['n']} · 사유 {v['by_reason']} · 손실 평균 {v['loss_mean']}(중앙 {v['loss_median']}, 10–90% {v['loss_q10']}–{v['loss_q90']}, s_D {v['loss_sD_mean']}, 양수 {v['loss_pos_share']}) · 사유별 손실 {v['loss_by_reason']}"
              f" · 자리 일치 {v['slot_agree_share']} · 추천기에 pick {v['rec_has_pick_share']} · 팀-경기 {v['teammatch_n']}")
        for yv in ("npxg", "pts"):
            a, r_, gz = c[f"agree_{yv}"], c[f"raw_{yv}"], c[f"gap_{yv}"]
            print(f"     {yv}: 일치 − 불일치(팀-시즌 안) {a[0]:+.3f} [{a[1]:+.3f}, {a[2]:+.3f}] (원 평균 {r_['agree']} / {r_['disagree']}, {r_['n_agree']}/{r_['n_disagree']}) · 격차 효과(1 SD) {gz[0]:+.3f} [{gz[1]:+.3f}, {gz[2]:+.3f}]")


if __name__ == "__main__":
    main()
