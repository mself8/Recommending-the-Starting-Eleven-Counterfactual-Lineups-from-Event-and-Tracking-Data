"""Analysis of the combination test: per run, rating structure, stability, absence validity and face validity
(the prediction metrics are computed by combos_report.py from pred_test.parquet).
For each season (--test) the input tensor is read once (tensor_v3_prov1119, standardized on the first 80% of training = as in train_points),
then the seed models of the run folders are read in turn.
Rating = the 10 scores (5 attack + 5 defence) of the pre-match player vector computed from the history up to the day before the target match
(last 96 matches; a zero row if there is none). Same definition as diag_points and scorer.
  Player rating = mean of the ratings over the test-season matches in which the player played (started or minutes > 0).
  Players = outfield players with ≥ 900 minutes, as in figure 6.
Stability = Pearson correlation between the player ratings of single seed models (mean over seed pairs, per phase).
Absence validity: for each case of the absence analysis (pipe/recommend/figcand/absence.py; regular starter = starter share ≥ 0.6 before that match in that season),
the per-phase change if the absent regular had played in the place of the coach's replacement (pick).
  attack φ: model loss = μ_own,φ × (exp(a_regular,φ − a_replacement,φ) − 1), actual = mean own φ points over the earlier matches of that season − own φ points in that match
  defence φ: model loss = μ_opp,φ × (1 − exp(−(d_regular,φ − d_replacement,φ))), actual = φ points conceded in that match − mean φ points conceded over the earlier matches
  μ = the run's pre-match prediction (model_pre, with the actual starters). Runs with the set block are also judged on the player-score difference only (approximation).
  Only cases with ≥ 3 earlier matches. Pearson correlation per phase (positive = right direction).
Output: <run>/analysis.json, <run>/player_ratings.parquet (player × 10 seed means + per seed)
python combos_analyze.py --test A --runs <run dirs>
"""
import repo_paths as RP
import argparse, json, os, sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mcommon import HIST_K
import inputs, data, labels
import train_points as TP

TEN = f"{RP.DATA}/pipe/tensor_v3_prov1119"; ROOT = f"{RP.DATA}/pipe/model/points_v3/root"
FIG = {"A": (f"{RP.REPO}/figures/data/fig6_player_phase_scores_morning.csv", "minutes_2025"), "B": (f"{RP.REPO}/figures/data/fig6_player_phase_scores_2026_morning.csv", "minutes_2026")}
ABS = f"{RP.REPO}/figures/data/absence_cases_morning.csv"; KO_SB = 78025; SEASON = {"A": 2025, "B": 2026}
NAMES = ["빌드업", "창출", "마무리", "전환", "세트피스", "하이 블록", "미드 블록", "로우 블록", "전환 수비", "세트피스 수비"]; PC = ["P_bu", "P_cr", "P_fin", "P_tr", "P_sp"]


def pct(series, x): return float(100.0 * ((series < x).sum() + 0.5 * (series == x).sum()) / len(series))


def corr(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float); ok = np.isfinite(x) & np.isfinite(y)
    return float(np.corrcoef(x[ok], y[ok])[0, 1]) if ok.sum() > 2 and x[ok].std() > 0 and y[ok].std() > 0 else float("nan")


def main():
    p = argparse.ArgumentParser(); p.add_argument("--test", choices=["A", "B"], required=True); p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--thr", type=float, default=0.6); p.add_argument("--min-prev", type=int, default=3)
    a = p.parse_args(); dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); torch.set_num_threads(4)
    PI = inputs.load_input("tensor", ROOT, TEN); excl = labels.read_match_list(f"{ROOT}/exclude_v3.csv"); Pts = TP.load_points(ROOT, "points_clear")
    G, L, fit_m, val_m, te_m, _ = TP.team_matches(ROOT, a.test, excl, PI, Pts)
    # input standardization (same computation as train_points.main)
    rows_fit = np.flatnonzero(PI.meta.match_id.isin(fit_m).to_numpy()); s1 = np.zeros(PI.X.shape[1]); s2 = np.zeros(PI.X.shape[1])
    for c0 in range(0, len(rows_fit), 4096):
        B_ = PI.X[rows_fit[c0:c0 + 4096]].astype(np.float64); s1 += B_.sum(0); s2 += (B_ ** 2).sum(0)
    mu = s1 / len(rows_fit); sd = np.sqrt(np.maximum(s2 / len(rows_fit) - mu ** 2, 0.0)).clip(1e-6); mu[PI.rawcols] = 0.0; sd[PI.rawcols] = 1.0
    mu32, sd32 = mu.astype(np.float32), sd.astype(np.float32); Xs = np.empty((len(PI.X) + 1, PI.X.shape[1]), np.float32); Xs[-1] = 0.0
    for c0 in range(0, len(PI.X), 4096):
        c1 = min(c0 + 4096, len(PI.X)); Xs[c0:c1] = np.clip((PI.X[c0:c1] - mu32) / sd32, -5, 5)
    Xg = torch.as_tensor(Xs).to(dev); del Xs
    prow = data.player_rows(PI); day = PI.meta.day.to_numpy()
    # targets (player, date): player-matches played in test matches + the regulars and replacements of the absence cases
    Lte = L[L.match_id.isin(te_m) & (L.started.astype(bool) | (L.minutes > 0))]
    tm_pairs = list(zip(Lte.player_id.astype(int), [int(PI.match_day[m]) for m in Lte.match_id]))
    AB = pd.read_csv(ABS); AB = AB[(AB.season == SEASON[a.test]) & (AB.absent_rate >= a.thr) & AB.match_id.isin(te_m)].reset_index(drop=True)
    ab_pairs = [(int(r.absent_id), int(PI.match_day[r.match_id])) for r in AB.itertuples()] + [(int(r.pick_id), int(PI.match_day[r.match_id])) for r in AB.itertuples()]
    U = list(dict.fromkeys(tm_pairs + ab_pairs)); ui = {q: i for i, q in enumerate(U)}
    batches = []
    for c0 in range(0, len(U), 1024):
        rows, dts, seg = [], [], []
        for i, (pid, dm) in enumerate(U[c0:c0 + 1024]):
            rr = prow.get(pid, np.zeros(0, np.int64)); rr = rr[day[rr] < dm][-HIST_K:]
            if len(rr) == 0: rr = np.array([-1]); dt = np.zeros(1, np.float32)
            else: dt = (dm - day[rr]).astype(np.float32)
            rows.append(rr); dts.append(dt); seg.append(np.full(len(rr), i))
        batches.append(dict(rows=torch.as_tensor(np.concatenate(rows), device=dev), dt=torch.as_tensor(np.concatenate(dts), device=dev), seg=torch.as_tensor(np.concatenate(seg), device=dev), n_tgt=len(rows)))
    # actual change in the absence cases (vs. the mean over the earlier matches of that season)
    PR = pd.read_parquet(f"{ROOT}/labels/points_clear.parquet"); PR = PR[PR.season == SEASON[a.test]].copy(); PR["date"] = pd.to_datetime(PR.date)
    opp = PR.set_index(["match_id", "team_id"])[PC]; PR = PR.join(opp, on=["match_id", "opp_id"], rsuffix="_c")
    act = {}
    for t, d in PR.sort_values("date").groupby("team_id"):
        Y, C, dts = d[PC].to_numpy(float), d[[c + "_c" for c in PC]].to_numpy(float), d.date.to_numpy()
        for j, m in enumerate(d.match_id.astype(int)):
            prev = dts < dts[j]
            if prev.sum() >= a.min_prev: act[(m, int(t))] = (Y[prev].mean(0) - Y[j], C[j] - C[prev].mean(0))   # (actual attack decrease, actual defence increase)
    # figure-6 players
    F6 = pd.read_csv(FIG[a.test][0]).set_index("player_id"); mins = F6[FIG[a.test][1]]; tm_idx = np.array([ui[q] for q in tm_pairs]); tm_pid = Lte.player_id.astype(int).to_numpy()
    for run in [Path(r) for r in a.runs]:
        R = json.load(open(run / "result.json")); seeds = R.get("seeds", list(range(5))); nf = len(TP.TEAMCOLS[R.get("team_cols", "full")][0]); RS = []
        sp = json.load(open(run / "splits.json")); assert [int(m) for m in sp["test"]] == [int(m) for m in te_m], f"{run.name}: 시험 경기가 다르다"
        with torch.no_grad():
            for s in seeds:
                net = TP.PointsNet(PI, 16, 0.2, nf=nf, phase_vec=R.get("phase_vec", False), phase_corr=R.get("phase_corr", False), groups=R.get("groups")).to(dev)
                net.load_state_dict(torch.load(run / f"seed{s}.pt", map_location=dev)); net.eval()
                RS.append(np.concatenate([net.scores(Xg, b)[0].double().cpu().numpy() for b in batches]))
        RS = np.stack(RS)                                                           # [seed, target, 10]
        # player ratings (mean over test matches): per seed and seed mean
        per = pd.DataFrame(RS[:, tm_idx].transpose(1, 0, 2).reshape(len(tm_idx), -1)); per["pid"] = tm_pid
        PM = per.groupby("pid").mean(); idx = F6.index.intersection(PM.index); Sx = PM.loc[idx].to_numpy().reshape(len(idx), len(seeds), 10); Sm = Sx.mean(1)
        out = pd.DataFrame(Sm, index=idx, columns=[f"s{k}" for k in range(10)])
        for i, s in enumerate(seeds): out[[f"s{k}_seed{s}" for k in range(10)]] = Sx[:, i]
        out.reset_index().rename(columns={"index": "player_id"}).to_parquet(run / "player_ratings.parquet", index=False)
        Rm = pd.DataFrame(Sm, index=idx, columns=NAMES); mi = mins.loc[idx]; res = dict(n_players=int(len(idx)), seeds=seeds)
        res["sd"] = {nm: float(Rm[nm].std()) for nm in NAMES}
        res["pair_corr"] = {NAMES[k]: corr(Rm[NAMES[k]], Rm[NAMES[k + 5]]) for k in range(5)}; res["pair_corr_mean"] = float(np.nanmean(list(res["pair_corr"].values())))
        res["bu_vs_cf"] = corr(Rm["빌드업"], Rm["창출"] + Rm["마무리"])
        x, y = Rm["빌드업"], Rm["창출"] + Rm["마무리"]; res["quad"] = [int(((x > 0) & (y > 0)).sum()), int(((x > 0) & (y <= 0)).sum()), int(((x <= 0) & (y > 0)).sum()), int(((x <= 0) & (y <= 0)).sum())]
        res["min_corr"] = {nm: corr(Rm[nm], mi) for nm in NAMES}; res["min_corr_abs_mean"] = float(np.nanmean(np.abs(list(res["min_corr"].values())))); res["bu_vs_min"] = res["min_corr"]["빌드업"]
        st = {}
        for k in range(10):
            cs = [corr(Sx[:, i, k], Sx[:, j, k]) for i in range(len(seeds)) for j in range(i + 1, len(seeds))]; st[NAMES[k]] = float(np.nanmean(cs)) if cs else float("nan")
        res["stability"] = st; res["stability_mean"] = float(np.nanmean(list(st.values()))); res["stability_min"] = float(np.nanmin(list(st.values())))
        if KO_SB in idx:
            g = F6.loc[KO_SB, "group"]; grp = idx[F6.loc[idx, "group"] == g]; res["ko_bu_pct_group"] = pct(Rm.loc[grp, "빌드업"], Rm.loc[KO_SB, "빌드업"]); res["ko_bu_pct_all"] = pct(Rm["빌드업"], Rm.loc[KO_SB, "빌드업"])
        res["top10"] = {nm: [dict(player_id=int(q), name=str(F6.loc[q, "name"]), position=str(F6.loc[q, "position"]), team=str(F6.loc[q, "team_ko"]), value=float(v)) for q, v in Rm[nm].sort_values(ascending=False).head(10).items()] for nm in NAMES}
        res["top10"]["창출 + 마무리"] = [dict(player_id=int(q), name=str(F6.loc[q, "name"]), position=str(F6.loc[q, "position"]), team=str(F6.loc[q, "team_ko"]), value=float(v)) for q, v in (Rm["창출"] + Rm["마무리"]).sort_values(ascending=False).head(10).items()]
        # absence validity
        Pd = pd.read_parquet(run / "pred_test.parquet"); MU = Pd.pivot_table(index=["match_id", "team_id"], columns="ph", values="model_pre").sort_index(axis=1)
        Ra = RS.mean(0); n_ = len(AB); L_ = np.full((n_, 10), np.nan); A_ = np.full((n_, 10), np.nan)
        for i, r in enumerate(AB.itertuples()):
            key = (int(r.match_id), int(r.team_id)); oppk = (int(r.match_id), int(G.loc[int(r.match_id), "away_team_id"] if int(r.team_id) == int(G.loc[int(r.match_id), "home_team_id"]) else G.loc[int(r.match_id), "home_team_id"]))
            if key not in act or key not in MU.index or oppk not in MU.index: continue
            ra, rp = Ra[ui[(int(r.absent_id), int(PI.match_day[r.match_id]))]], Ra[ui[(int(r.pick_id), int(PI.match_day[r.match_id]))]]
            L_[i, :5] = MU.loc[key].to_numpy() * (np.exp(ra[:5] - rp[:5]) - 1); L_[i, 5:] = MU.loc[oppk].to_numpy() * (1 - np.exp(-(ra[5:] - rp[5:])))
            A_[i, :5], A_[i, 5:] = act[key]
        ok = np.isfinite(L_[:, 0]); res["absence_n"] = int(ok.sum()); res["absence_corr"] = {NAMES[k]: corr(L_[ok, k], A_[ok, k]) for k in range(10)}
        res["absence_corr_mean"] = float(np.nanmean(list(res["absence_corr"].values()))); res["absence_corr_att_mean"] = float(np.nanmean([res["absence_corr"][NAMES[k]] for k in range(5)]))
        res["absence_corr_def_mean"] = float(np.nanmean([res["absence_corr"][NAMES[k + 5]] for k in range(5)]))
        json.dump(res, open(run / "analysis.json", "w"), ensure_ascii=False, indent=1)
        print(f"{run.name}: 짝 상관 평균 {res['pair_corr_mean']:+.2f} · 빌드업 대 창출+마무리 {res['bu_vs_cf']:+.2f} · 분면 {res['quad']} · 안정성 {res['stability_mean']:.2f} · 결장 상관 {res['absence_corr_mean']:+.3f}(n {res['absence_n']}) · 고승범 {res.get('ko_bu_pct_group', float('nan')):.1f}", flush=True)


if __name__ == "__main__":
    main()
