"""Evaluation of the player-auxiliary-target test (method A) -> Markdown report (--doc) and <aux run dir>/aux_eval.json
Criteria (pre-registered):
  1) Difference of the two-season mean D R² (λ run − λ = 0 run; per season the pair is a deterministic retraining with λ = 0, same 5 seeds):
     95% lower bound of the paired match-cluster bootstrap (2,000 draws) ≥ −0.01
  2) Point estimate of the two-season mean D R² ≥ 0.190 (two-season mean of baseline B2, which has no player terms; a point estimate, not a lower bound).
     The paired difference to B2 and its interval are reported as facts only (an interval that contains 0 is not a reason to reject)
  3) Player ratings: the Spearman correlation between ratings frozen from pre-season history only (last 96 matches before the season start date, no test-season matches)
     and the actual player phase points of the test season (stage 0, per 90 minutes, outfield players with ≥ 900 minutes) is within −0.05 of the baseline
     that predicts from last-season values only (re-measured on the same data and players, players with ≥ 900 minutes in both seasons:
     2024→2025 n 246: build-up 0.91 · create 0.86 · finish 0.81 · transition 0.83 · set play 0.63, 2025→2026 n 240: 0.89 · 0.87 · 0.76 · 0.82 · 0.62)
     in at least 4 phases (each season judged separately)
  For reference (not used for acceptance): rating correlation on same-season data (season mean of the per-match vectors), seed stability, phase-pair correlation,
  top 10 players, the example player Ko Seung-beom (KO).
  Leakage: train_points guarantees 0 history-date violations and no targets outside training (run record result.json aux_info);
  leak_check.py produces the comparison that mixes in the test targets.
Decision: the paired bootstrap (match = cluster, seed 0) gives the intervals of (1) and (2) and whether the λ run is worse than λ = 0. The example player is only shown.
python aux_report.py --aux-dir <model/points_v3_aux> --stage0 <stage-0 dir (<season>.parquet)> [--unit v] [--seasons A B] [--no-ratings]
"""
import repo_paths as RP_
import argparse, json, os, sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mcommon import OUT, PH5, HIST_K
import inputs, data, labels
import train_points as TP
import report_points as RP
import combos_analyze as CA

BASE = {"A": OUT / "points_v3_setA_stage1" / "A_full", "B": OUT / "points_v3" / "B_full"}                        # for reference: the main model (2025: points_v3_setA_stage1/A_full · 2026: points_v3/B_full)
SEAS = {"A": 2025, "B": 2026}; PREV = {"A": 2024, "B": 2025}; NAME5 = PH5; KO = CA.KO_SB; ROOT, TEN = CA.ROOT, CA.TEN; B_BOOT = 2000
MARGIN, LOW_LIM, B2_LIM = 0.05, -0.01, 0.190                                                                          # the phase Spearman baselines are re-measured on the data (prediction from last-season values, ≥ 900 minutes in both seasons)
V_COL = lambda unit: [f"{unit}_{p}" for p in labels.PHS]                                                               # noqa: E731


def sp_(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float); ok = np.isfinite(x) & np.isfinite(y)
    return float(spearmanr(x[ok], y[ok]).statistic) if ok.sum() > 3 and x[ok].std() > 0 and y[ok].std() > 0 else float("nan")


def pear(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float); ok = np.isfinite(x) & np.isfinite(y)
    return float(np.corrcoef(x[ok], y[ok])[0, 1]) if ok.sum() > 2 and x[ok].std() > 0 and y[ok].std() > 0 else float("nan")


# ── team predictions ─────────────────────────────────────────────────────────────────
def load_run(d, tag="run"):
    """Run folder -> wide form (predictions and B2): dict(mid, tid, y, pre, B2) and result.json."""
    P = pd.read_parquet(d / "pred_test.parquet"); mid, tid, y, p = RP.wide(P, ["model_pre", "B2"]); return dict(mid=mid, tid=tid, y=y, pre=p["model_pre"], B2=p["B2"], P=P, res=json.load(open(d / "result.json")), dir=d)


def d_r2(yT, pT, rows):
    """rows = team-match row indices (in consecutive pairs) -> D R² (denominator around the sample mean)."""
    i = rows ^ 1; D, Dp = yT[rows] - yT[i], pT[rows] - pT[i]; return RP.r2(D, Dp)


def paired_boot(seasons, get, B=B_BOOT, seed=0):
    """Paired match-cluster bootstrap (per season, matches resampled with replacement, both team-match rows together, the same indices for all models).
    get(te) -> dict(yT, {name: pT}, n_match).
    -> {name: [B]} replicates of the two-season mean D R², and the dict of observed values."""
    rng = {te: np.random.default_rng(seed + i) for i, te in enumerate(seasons)}; G = {te: get(te) for te in seasons}; names = list(G[seasons[0]]["p"]); obs = {}
    for nm in names: obs[nm] = float(np.mean([d_r2(G[te]["y"], G[te]["p"][nm], np.arange(2 * G[te]["n"])) for te in seasons]))
    out = {nm: np.empty(B) for nm in names}
    for b in range(B):
        ssum = {nm: 0.0 for nm in names}
        for te in seasons:
            n = G[te]["n"]; ms = rng[te].integers(0, n, n); rows = np.stack([2 * ms, 2 * ms + 1], 1).ravel()
            for nm in names: ssum[nm] += d_r2(G[te]["y"], G[te]["p"][nm], rows)
        for nm in names: out[nm][b] = ssum[nm] / len(seasons)
    return obs, out


# ── player ratings ─────────────────────────────────────────────────────────────────
def frozen_ratings(te, run_dirs, stage0_dir, unit):
    """Ratings frozen from the history before the test-season start date (last 96 matches) [run, seed, player, 5]
    (att = attacking rating of the points head, aux = log expected points per 90 minutes of the auxiliary head), and stage-0 values (test season and last season, per 90 minutes).
    Players = outfield players with ≥ 900 minutes played in the test season (te_m). Minutes and points come from the lineup and stage-0 files."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); torch.set_num_threads(4)
    PI = inputs.load_input("tensor", ROOT, TEN); excl = labels.read_match_list(f"{ROOT}/exclude_v3.csv"); Pts = TP.load_points(ROOT, "points_clear"); G, L, fit_m, val_m, te_m, _ = TP.team_matches(ROOT, te, excl, PI, Pts)
    rows_fit = np.flatnonzero(PI.meta.match_id.isin(fit_m).to_numpy()); s1 = np.zeros(PI.X.shape[1]); s2 = np.zeros(PI.X.shape[1])
    for c0 in range(0, len(rows_fit), 4096):
        B_ = PI.X[rows_fit[c0:c0 + 4096]].astype(np.float64); s1 += B_.sum(0); s2 += (B_ ** 2).sum(0)
    mu = s1 / len(rows_fit); sd = np.sqrt(np.maximum(s2 / len(rows_fit) - mu ** 2, 0.0)).clip(1e-6); mu[PI.rawcols] = 0.0; sd[PI.rawcols] = 1.0; mu32, sd32 = mu.astype(np.float32), sd.astype(np.float32)
    Xs = np.empty((len(PI.X) + 1, PI.X.shape[1]), np.float32); Xs[-1] = 0.0
    for c0 in range(0, len(PI.X), 4096): c1 = min(c0 + 4096, len(PI.X)); Xs[c0:c1] = np.clip((PI.X[c0:c1] - mu32) / sd32, -5, 5)
    Xg = torch.as_tensor(Xs).to(dev); del Xs
    prow = data.player_rows(PI); day = PI.meta.day.to_numpy(); d0 = int(min(PI.match_day[m] for m in te_m))                                      # date of the first test-season match
    Lte = L[L.match_id.isin(te_m)]; mn = Lte.groupby("player_id").minutes.sum(); GKL = pd.read_parquet(f"{ROOT}/labels/lineups.parquet", columns=["match_id", "player_id", "is_gk", "position", "minutes"]); GKL = GKL[GKL.match_id.isin(te_m) & (GKL.minutes > 0)]; gk_sh = GKL.groupby("player_id").is_gk.mean(); pos = GKL.groupby("player_id").position.agg(lambda s: s.mode().iloc[0] if len(s.mode()) else "")
    ids = np.array(sorted(p for p in mn.index if mn[p] >= 900 and gk_sh.get(p, 0.0) < 0.5), np.int64)                                                # outfield players with ≥ 900 minutes in the test season
    S0 = pd.read_parquet(Path(stage0_dir) / f"{SEAS[te]}.parquet"); S0 = S0[S0.match_id.isin(set(te_m))]; Sp = pd.read_parquet(Path(stage0_dir) / f"{PREV[te]}.parquet"); Sp = Sp[~Sp.match_excluded] if "match_excluded" in Sp else Sp
    def per90(P):
        g = P.groupby("player_id"); m = g.minutes.sum(); V = g[V_COL(unit)].sum(); v = V.div(m, axis=0) * 90.0; v[m < 900] = np.nan; return v.reindex(ids), m.reindex(ids)
    truth, min_te = per90(S0); truth[min_te < 900] = np.nan; prev, min_pr = per90(Sp)
    batches = []
    for c0 in range(0, len(ids), 1024):
        rows, dts, seg = [], [], []
        for i, pid in enumerate(ids[c0:c0 + 1024]):
            rr = prow.get(PI.pid_map.get(int(pid), int(pid)), np.zeros(0, np.int64)); rr = rr[day[rr] < d0][-HIST_K:]
            if len(rr) == 0: rr, dt = np.array([-1]), np.zeros(1, np.float32)
            else: dt = (d0 - day[rr]).astype(np.float32)
            rows.append(rr); dts.append(dt); seg.append(np.full(len(rr), i))
        batches.append(dict(rows=torch.as_tensor(np.concatenate(rows), device=dev), dt=torch.as_tensor(np.concatenate(dts), device=dev), seg=torch.as_tensor(np.concatenate(seg), device=dev), n_tgt=len(rows)))
    R = {}
    for name, d in run_dirs.items():
        res = json.load(open(d / "result.json")); seeds = res.get("seeds", list(range(5))); aux = bool(res.get("aux", False)); nf = len(TP.TEAMCOLS[res.get("team_cols", "full")][0]); A_, X_ = [], []
        with torch.no_grad():
            for s in seeds:
                net = TP.PointsNet(PI, 16, 0.2, nf=nf, aux=aux).to(dev); net.load_state_dict(torch.load(d / f"seed{s}.pt", map_location=dev)); net.eval(); a_, x_ = [], []
                for b in batches:
                    sc, vs = net.scores(Xg, b); a_.append(sc[:, :5].double().cpu().numpy())
                    if aux: x_.append((net.ax_c + vs @ net.ax_w.t()).double().cpu().numpy())
                A_.append(np.concatenate(a_)); X_.append(np.concatenate(x_)) if aux else None
        R[name] = dict(att=np.stack(A_), aux=np.stack(X_) if aux else None)
    F6 = pd.read_csv(CA.FIG[te][0]).set_index("player_id"); nm = {int(i): str(F6.loc[i, "name"]) if i in F6.index else str(i) for i in ids}
    return dict(ids=ids, names=nm, pos=pos, R=R, truth=truth, prev=prev, d0=d0, minutes=min_te, F6=F6, te_m=te_m, per_prev_ids=(prev.dropna(how="all").index))


def rating_rows(FR, te, unit, rng=0):
    """Rating metrics of the seed-mean rating, per run and rating type: (a) Spearman with the test-season values (frozen ratings)
    (b) for reference, Spearman of the last-season values on the same data (c) seed stability and phase-pair correlation."""
    ids, T, Pv = FR["ids"], FR["truth"].to_numpy(), FR["prev"].to_numpy(); ok = np.isfinite(T).all(1); prev_ok = np.isfinite(Pv).all(1) & ok
    F6_ = FR["F6"]; grp = np.array([str(F6_.loc[int(q), "group"]) if int(q) in F6_.index else "" for q in ids])
    def within(M, mask):                                                  # per phase: player-count weighted mean of the Spearman within position groups (DF, MF, FW) (reference, not pre-registered)
        o = []
        for k in range(5):
            num = den = 0.0
            for gname in ("DF", "MF", "FW"):
                sel = mask & (grp == gname)
                if sel.sum() >= 15: v_ = sp_(M[sel, k], T[sel, k]); num += (v_ if np.isfinite(v_) else 0.0) * sel.sum(); den += sel.sum() if np.isfinite(v_) else 0
            o.append(float(num / den) if den else float("nan"))
        return o
    out = {"n_ids": int(len(ids)), "n_truth": int(ok.sum()), "n_prev": int(prev_ok.sum()), "n_group_prev": {gname: int((prev_ok & (grp == gname)).sum()) for gname in ("DF", "MF", "FW")}, "within_group_prev": within(Pv, prev_ok),  "ref_prev_same_data": [sp_(Pv[prev_ok, k], T[prev_ok, k]) for k in range(5)], "ref_prev_same_data_all": [sp_(Pv[ok, k], T[ok, k]) for k in range(5)], "truth_pair_signed": {f"{NAME5[i]}–{NAME5[j]}": pear(T[ok, i], T[ok, j]) for i in range(5) for j in range(i + 1, 5)}, "runs": {}}
    for name, r in FR["R"].items():
        rr = {}
        for rname in ("att", "aux"):
            M = r[rname]
            if M is None or M.mean(0).std(0).max() < 1e-9: continue                                                                             # skip an untrained auxiliary head (λ = 0, the same value for all players)
            m = M.mean(0); seeds_sp = [[sp_(M[s][ok, k], T[ok, k]) for k in range(5)] for s in range(M.shape[0])]
            rr[rname] = dict(within_group=within(m, prev_ok), spearman=[sp_(m[ok, k], T[ok, k]) for k in range(5)], spearman_seed_mean=np.nanmean(np.array(seeds_sp), 0).tolist(), spearman_prev_sample=[sp_(m[prev_ok, k], T[prev_ok, k]) for k in range(5)],
                             seed_stability=float(np.nanmean([pear(M[a][:, k], M[b][:, k]) for k in range(5) for a in range(M.shape[0]) for b in range(a + 1, M.shape[0])])) if M.shape[0] > 1 else float("nan"),
                             phase_pair_abs_mean=float(np.nanmean([abs(pear(m[:, i], m[:, j])) for i in range(5) for j in range(i + 1, 5)])), pair_signed={f"{NAME5[i]}–{NAME5[j]}": pear(m[ok, i], m[ok, j]) for i in range(5) for j in range(i + 1, 5)}, sd=[float(m[:, k].std()) for k in range(5)])
        out["runs"][name] = rr
    return out


def acceptance(sp_vals, ref):
    """Within baseline − 0.05 in at least 4 phases? ref = baseline Spearman [5] (prediction from last-season values). -> pass flag, per-phase pass."""
    ok = [np.isfinite(v) and np.isfinite(r) and v >= r - MARGIN for v, r in zip(sp_vals, ref)]; return int(sum(ok)) >= 4, [bool(x) for x in ok]


def top_list(FR, run, rname, k, n=10):
    M = FR["R"][run][rname]
    if M is None or M.mean(0).std(0).max() < 1e-9: return []
    m = M.mean(0)[:, k]; idx = np.argsort(-m)[:n]; return [f"{FR['names'][int(FR['ids'][i])]} ({FR['pos'].get(FR['ids'][i], '')}) {m[i]:+.2f}" for i in idx]


def main():
    p = argparse.ArgumentParser(); p.add_argument("--aux-dir", required=True); p.add_argument("--stage0", required=True); p.add_argument("--unit", default="v"); p.add_argument("--seasons", nargs="+", default=["A", "B"]); p.add_argument("--no-ratings", action="store_true"); p.add_argument("--doc", default=f"{RP_.REPO}/plan/results_aux.md"); a = p.parse_args()
    ad = Path(a.aux_dir); seasons = a.seasons; runs = {te: {"λ=0": ad / f"{te}_l0", "보조": ad / f"{te}_aux"} for te in seasons}; O = {"settings": dict(aux_dir=str(ad), stage0=a.stage0, unit=a.unit, boot=B_BOOT, margin=MARGIN, low_lim=LOW_LIM, b2=B2_LIM), "team": {}, "ratings": {}, "flags": {}}
    # 1) team predictions: paired comparison and decision
    obs, boot = paired_boot(seasons, lambda te: _season_preds(te, ad)); O["team"]["per_season"] = {te: _season_table(te, ad) for te in seasons}
    O["team"]["two_season_mean"] = obs; diffs = {}; O["team"]["per_season_diff"] = {}
    for te in seasons:
        ob1, bt1 = paired_boot([te], lambda t: _season_preds(t, ad))
        if "보조" in bt1 and "λ=0" in bt1:
            d1 = bt1["보조"] - bt1["λ=0"]; b1 = bt1["보조"] - bt1["B2"]; O["team"]["per_season_diff"][te] = dict(point=ob1["보조"] - ob1["λ=0"], ci=[float(np.percentile(d1, 2.5)), float(np.percentile(d1, 97.5))], vs_b2=ob1["보조"] - ob1["B2"], vs_b2_ci=[float(np.percentile(b1, 2.5)), float(np.percentile(b1, 97.5))])
    def seed_r2(d):
        P_ = pd.read_parquet(d / "pred_test.parquet"); ss = [c for c in P_.columns if c.startswith("model_pre_s")]; mid_, tid_, y_, pp_ = RP.wide(P_, ss); rr_ = np.arange(len(mid_)); return [float(RP.scores(y_, pp_[c], rr_)[6]) for c in ss]
    O["team"]["seeds"] = {}
    for te in seasons:
        if (ad / f"{te}_l0" / "pred_test.parquet").exists() and (ad / f"{te}_aux" / "pred_test.parquet").exists():
            a0, a1 = seed_r2(ad / f"{te}_l0"), seed_r2(ad / f"{te}_aux"); O["team"]["seeds"][te] = dict(l0=a0, aux=a1, diff=[x - y for x, y in zip(a1, a0)])
    if "보조" in boot and "λ=0" in boot:
        d = boot["보조"] - boot["λ=0"]; diffs["보조 − λ=0"] = dict(point=obs["보조"] - obs["λ=0"], ci=[float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))], p_worse=float((d < 0).mean()), lower=float(np.percentile(d, 2.5)))
        db = boot["보조"] - boot["B2"]; diffs["보조 − B2"] = dict(point=obs["보조"] - obs["B2"], ci=[float(np.percentile(db, 2.5)), float(np.percentile(db, 97.5))]); lo, hi = np.percentile(boot["보조"], [2.5, 97.5]); O["team"]["보조 평균 구간"] = [float(lo), float(hi)]
        O["flags"]["비열등(차의 하한 ≥ −0.01)"] = bool(diffs["보조 − λ=0"]["lower"] >= LOW_LIM); O["flags"]["점 추정 ≥ 0.190"] = bool(obs["보조"] >= B2_LIM)
    O["team"]["differences"] = diffs
    # 2) player ratings (frozen before the season)
    if not a.no_ratings:
        for te in seasons:
            rd = {k: d for k, d in runs[te].items() if (d / "seed0.pt").exists()}
            if not rd: continue
            FR = frozen_ratings(te, rd, a.stage0, a.unit); rr = rating_rows(FR, te, a.unit); O["ratings"][te] = rr; O["ratings"][te]["_frozen_start_day"] = FR["d0"]; O["ratings"][te]["_n_players"] = len(FR["ids"]); O["ratings"][te]["_top"] = {f"{k}/{rn}": {NAME5[j]: top_list(FR, k, rn, j) for j in range(5)} for k in FR["R"] for rn in ("att", "aux") if FR["R"][k][rn] is not None}
            ko = None
            if KO in set(FR["ids"]): i = list(FR["ids"]).index(KO); ko = {f"{k}/{rn}": [float(x) for x in FR["R"][k][rn].mean(0)[i]] for k in FR["R"] for rn in ("att", "aux") if FR["R"][k][rn] is not None}
            O["ratings"][te]["_ko"] = ko
            for name, rr_ in rr["runs"].items():
                for rn in ("aux", "att"):
                    if rn in rr_: ok_, det = acceptance(rr_[rn]["spearman_prev_sample"], rr["ref_prev_same_data"]); rr_[rn]["accept_vs_given"] = ok_; rr_[rn]["accept_detail"] = det
    (ad / "aux_eval.json").write_text(json.dumps(O, ensure_ascii=False, indent=1, default=float)); print("→", ad / "aux_eval.json")
    Path(a.doc).write_text(render(O, seasons) + "\n"); print("→", a.doc)


def _season_preds(te, ad):
    """Paired predictions of one season: runs (λ=0, aux) + B2 -> (target team points, {name: predicted team points}, number of matches)."""
    runs = {"λ=0": ad / f"{te}_l0", "보조": ad / f"{te}_aux"}; R = {k: load_run(d) for k, d in runs.items() if (d / "pred_test.parquet").exists()}; assert R, f"{te}: 실행이 없다"
    ref = R.get("λ=0", next(iter(R.values()))); n = len(ref["mid"])
    for k, r in R.items(): assert (r["mid"] == ref["mid"]).all() and np.allclose(r["y"], ref["y"]), f"{te}: 표본이 다르다({k})"
    P = {k: r["pre"].sum(1) for k, r in R.items()}; P["B2"] = ref["B2"].sum(1); return dict(y=ref["y"].sum(1), p=P, n=n // 2)


def _season_table(te, ad):
    runs = {"λ=0": ad / f"{te}_l0", "보조": ad / f"{te}_aux", "B2 · 가": None}; out = {}
    for k, d in runs.items():
        if d is None or not (d / "pred_test.parquet").exists(): continue
        r = load_run(d); rows = np.arange(len(r["mid"])); s = RP.scores(r["y"], r["pre"], rows); res = r["res"]; out[k] = dict(D_R2=float(s[6]), T_R2=float(s[5]), dev=float(s[7]), R2_phase=[float(x) for x in s[:5]], lr=res.get("lr"), ep1=res.get("ep1"), ep2=res.get("ep2"), aux_lam=res.get("aux_lam"), aux_norm=res.get("aux_norm"), aux_info=res.get("aux_info"), lr_grid=res.get("lr_grid"), val1=res.get("val_dev_stage1"), val2=res.get("val_dev_stage2"), start=res.get("val_dev_start"), minutes=res.get("minutes"), hist=(res.get("aux_info") or {}).get("history_rows_checked"), n_ok=(res.get("aux_info") or {}).get("n_ok"), n_miss=(res.get("aux_info") or {}).get("n_miss"))
        if "B2" in r["P"].columns: s2 = RP.scores(r["y"], r["B2"], rows); out["B2(" + k + ")"] = dict(D_R2=float(s2[6]), T_R2=float(s2[5]), dev=float(s2[7]))
    return out


def render(O, seasons):
    f = lambda x: "–" if x is None or not np.isfinite(x) else f"{x:+.4f}"; g = lambda x: "–" if x is None or not np.isfinite(x) else f"{x:.3f}"                # noqa: E731
    o = ["# 선수 보조 정답 시험(방식 A) 결과", "", "- 판정 요약: 아래 팀 예측의 사전 등록 1·2와 선수 평점의 사전 등록 3 줄을 본다.", f"- 설정: {json.dumps(O['settings'], ensure_ascii=False)}", "- 실행: λ = 0 판(보조 손실 끔)과 λ 판(λ = 0.1·0.3·1.0을 검증 팀 이탈도로 고름, 시드 0으로 선택)을 시즌마다 같은 설정·시드 5개·결정적으로 학습. 집합 블록은 두 시즌 모두 포함(2단계, 0에폭 시작점은 후보가 아님).", "",
         "## 팀 예측(경기 전 모드, 시험 시즌)", "", "| 시즌 | 실행 | D R² | T R² | 이탈도 | 고른 λ | 1·2단계 에폭 |", "|---|---|---|---|---|---|---|"]
    for te in seasons:
        for k, v in O["team"]["per_season"][te].items():
            if k.startswith("B2"): continue
            o.append(f"| {'2025' if te == 'A' else '2026'} | {k} | {g(v['D_R2'])} | {g(v['T_R2'])} | {g(v['dev'])} | {v.get('aux_lam') if v.get('aux_lam') is not None else '–'} | {v.get('ep1')}·{v.get('ep2')} |")
        o += [f"| {'2025' if te == 'A' else '2026'} | B2(팀 선형) | {g(O['team']['per_season'][te].get('B2(λ=0)', O['team']['per_season'][te].get('B2(보조)', {})).get('D_R2'))} | | | | |"]
    o += ["", "선택 기록(시드 0, 검증 팀 이탈도; 같은 설정이면 낮을수록 좋음)", "", "| 시즌 | 실행 | 검증 이탈도 시작 → 1단계 → 2단계 | λ 후보 × 학습률: 검증 팀 이탈도(최선 에폭 · 검증 선수 이탈도) | 표시 |", "|---|---|---|---|---|"]
    for te in seasons:
        for k, v in O["team"]["per_season"][te].items():
            if k.startswith("B2") or not v.get("lr_grid"): continue
            gd = " · ".join(f"λ {c.get('aux_lam', 0):g}·{c['lr']:g}: {c['val_dev']:.4f}({c['ep1']}" + (f", {c['player_val_dev']:.4f}" if c.get("player_val_dev") is not None and np.isfinite(c["player_val_dev"]) else "") + ")" for c in v["lr_grid"]); warn = " · ".join(f"λ {c.get('aux_lam', 0):g}·{c['lr']:g} 1단계 최선 {c['ep1']}에폭" for c in v["lr_grid"] if c["ep1"] <= 2)
            o.append(f"| {'2025' if te == 'A' else '2026'} | {k} | {g(v['start'])} → {g(v['val1'])} → {g(v['val2'])} | {gd} | {'학습이 거의 안 된 후보: ' + warn if warn else '–'} |")
    o += ["", "시드별 D R²(시드마다 따로 잰 값, 경기 전 모드)와 차(보조 − λ=0)", ""]
    for te in seasons:
        sd = O["team"].get("seeds", {}).get(te)
        if sd: o.append(f"- {'2025' if te == 'A' else '2026'}: λ=0 " + " ".join(g(x) for x in sd["l0"]) + " · 보조 " + " ".join(g(x) for x in sd["aux"]) + " · 차 " + " ".join(f(x) for x in sd["diff"]) + f"(양수 {sum(x > 0 for x in sd['diff'])}/5, 평균 {f(float(np.mean(sd['diff'])))})")
    o += ["", "시즌별 짝 차(보조 − λ=0, 짝지은 경기 군집 부트스트랩 2,000회)", ""]
    for te in seasons:
        e = O["team"].get("per_season_diff", {}).get(te)
        if e: o.append(f"- {'2025' if te == 'A' else '2026'}: ΔD R² {f(e['point'])} [{f(e['ci'][0])}, {f(e['ci'][1])}]; 보조 − B2 {f(e['vs_b2'])} [{f(e['vs_b2_ci'][0])}, {f(e['vs_b2_ci'][1])}].")
    d = O["team"]["differences"]; m = O["team"]["two_season_mean"]
    o += ["", "두 시즌 평균 D R²: " + " · ".join(f"{k} {g(v)}" for k, v in m.items()), ""]
    if "보조 − λ=0" in d:
        e = d["보조 − λ=0"]; o += [f"- **비열등 판정(사전 등록 1):** 두 시즌 평균 D R² 차(보조 − λ=0) = {f(e['point'])}, 짝지은 경기 군집 부트스트랩({B_BOOT}회) 95% 구간 [{f(e['ci'][0])}, {f(e['ci'][1])}]. 하한 {f(e['lower'])}이 −0.01 이상이면 통과 → **{'통과' if O['flags']['비열등(차의 하한 ≥ −0.01)'] else '통과 못 함'}**. 보조가 λ=0보다 낮은 비율(부트스트랩) {e['p_worse']:.2f}."]
        z = O["team"]["보조 평균 구간"]; o += [f"- **기준선 판정(사전 등록 2):** 보조 판 두 시즌 평균 D R² 점 추정 {f(m['보조'])} (부트스트랩 구간 [{f(z[0])}, {f(z[1])}]) ≥ 0.190이면 통과 → **{'통과' if O['flags']['점 추정 ≥ 0.190'] else '통과 못 함'}**. 사실로만 적는 것: 같은 부트스트랩에서 보조 − B2 = {f(d['보조 − B2']['point'])} [{f(d['보조 − B2']['ci'][0])}, {f(d['보조 − B2']['ci'][1])}](구간이 0을 포함해도 탈락 사유가 아님; 지금 본 모델도 같다)."]
    for te in seasons:
        r = O["ratings"].get(te)
        if not r: continue
        yr = "2025" if te == "A" else "2026"; names = list(r["runs"])
        o += ["", f"## 선수 평점(시즌 전 고정) — {yr} 시즌", "", f"- 대상: 시험 시즌 뛴 분 900분 이상 필드 선수 {r['n_ids']}명(시험 시즌 값 있는 {r['n_truth']}명, 지난 시즌 값도 있는 {r['n_prev']}명; 판정은 두 시즌 값이 모두 있는 선수로만). 고정 평점 = 시즌 시작일 전 이력(최근 96경기)으로 낸 선수 벡터의 평점, 시드 평균. 평점과 시험 시즌 선수 점수(0단계 " + O["settings"]["unit"] + " 단위, 90분당)의 스피어만이다.", "",
              f"| 실행 · 평점(두 시즌 값 있는 {r['n_prev']}명) | " + " | ".join(NAME5) + " | 시드 안정성 | 페이즈 쌍 상관(절댓값 평균) |", "|---|" + "---|" * 7,
              "| 기준(지난 시즌 값으로 예측) | " + " | ".join(g(x) for x in r["ref_prev_same_data"]) + " | | |", "| 기준 − 0.05 | " + " | ".join(g(x - MARGIN) for x in r["ref_prev_same_data"]) + " | | |"]
        for k in names:
            for rn, nm_ in (("att", "공격 평점"), ("aux", "보조 평점(로그 90분당)")):
                if rn in r["runs"][k]: q = r["runs"][k][rn]; o.append(f"| {k} · {nm_} | " + " | ".join(g(x) for x in q["spearman_prev_sample"]) + f" | {g(q['seed_stability'])} | {g(q['phase_pair_abs_mean'])} |")
        o += ["", "참고(판정 표본이 아님): 시험 시즌 900분 이상 선수 전체(지난 시즌 값 유무와 무관)의 스피어만", "", "| 실행 · 평점 | " + " | ".join(NAME5) + " |", "|---|" + "---|" * 5]
        for k in names:
            for rn, nm_ in (("att", "공격 평점"), ("aux", "보조 평점")):
                if rn in r["runs"][k]: q = r["runs"][k][rn]; o.append(f"| {k} · {nm_} | " + " | ".join(g(x) for x in q["spearman"]) + " |")
        o += [""]
        for k in names:
            for rn in ("aux", "att"):
                if rn in r["runs"][k]:
                    q = r["runs"][k][rn]; o.append(f"- 판정(사전 등록 3, {k} {'보조 평점' if rn == 'aux' else '공격 평점'}): 지난 시즌 값 기준 −0.05 이내 {sum(q['accept_detail'])}/5 페이즈 → **{'통과' if q['accept_vs_given'] else '통과 못 함'}**(4개 이상 필요; 페이즈별 " + " ".join('O' if x else 'X' for x in q["accept_detail"]) + ").")
        o += ["", f"참고(사전 등록 밖): 포지션 무리(DF {r['n_group_prev']['DF']}명 · MF {r['n_group_prev']['MF']}명 · FW {r['n_group_prev']['FW']}명, 두 시즌 값이 모두 있는 선수) 안의 스피어만을 선수 수로 가중 평균한 값 — 무리 사이 차이(센터백 대 공격수)를 뺀 것", "", "| 자료 | " + " | ".join(NAME5) + " |", "|---|" + "---|" * 5, "| 기준: 지난 시즌 값 | " + " | ".join(g(x) for x in r["within_group_prev"]) + " |"]
        for k in names:
            for rn, nm_ in (("att", "공격 평점"), ("aux", "보조 평점")):
                if rn in r["runs"][k]: o.append(f"| {k} · {nm_} | " + " | ".join(g(x) for x in r["runs"][k][rn]["within_group"]) + " |")
        o += ["", "페이즈 쌍 상관(부호 있는 피어슨, 시험 시즌 값 있는 선수): 실제 시험 시즌 점수와 평점", "", "| 자료 | " + " | ".join(r["truth_pair_signed"]) + " |", "|---|" + "---|" * 10, "| 시험 시즌 실제 점수 | " + " | ".join(g(v) for v in r["truth_pair_signed"].values()) + " |"]
        for k in names:
            for rn, nm_ in (("att", "공격 평점"), ("aux", "보조 평점")):
                if rn in r["runs"][k]: o.append(f"| {k} · {nm_} | " + " | ".join(g(v) for v in r["runs"][k][rn]["pair_signed"].values()) + " |")
        o += ["", "참고(채택에 쓰지 않음): 페이즈별 상위 10명(고정 평점)과 고승범."]
        for k in names:
            rn = "aux" if "aux" in r["runs"][k] else "att"
            for ph in NAME5: o.append(f"- {k} {ph}: " + " · ".join(r["_top"].get(f"{k}/{rn}", {}).get(ph, [])[:10]))
        if r.get("_ko"):
            o += ["", f"고승범({KO}) 시즌 전 고정 평점: " + " · ".join(f"{k}: {[round(x, 2) for x in v]}" for k, v in r["_ko"].items())]
    o += ["", "## 남은 확인", "", "- 누수 시험(시험 정답을 섞은 재학습 비교, `leak_check.py`)과 데이터 점검 기록을 이 결과와 함께 낸다. 사전 등록 기준 밖의 값(같은 시즌 자료로 잰 상관, 시드 안정성, 상위 10명, 고승범)은 참고로만 적었다."]
    return "\n".join(o)


if __name__ == "__main__":
    main()
