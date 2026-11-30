"""Results of the defence-split experiment in two columns [current VAEP variant | defence variant] -> Markdown and JSON report (MD, JS)
(no training; reads saved predictions and checkpoints only)
  VAEP variant = points_v3_auxv (5 player auxiliary heads = attack), defence variant = points_v3_auxd (10 player auxiliary heads = 5 attack + 5 defence, train_points_def.py).
  λ = 0 = points_v3_aux/{A,B}_l0 (the same file)
  Test A = 2025 (trained on 2024), B = 2026 (trained on 2024–25). The test season was not used for any selection.
 1 team predictions: per-phase R², T, D, D for ≥ 5 new starters, per-seed D, paired differences (match-cluster bootstrap, 2,000 draws, seed 0)
 2 epochs, λ, learning rate, validation deviance  3 leakage test
 4 Spearman of the 10 player points (ratings frozen before the season = pre-season history, seed mean of the auxiliary-head outputs):
   attack 5 side by side with the VAEP variant (actual = S6), defence 5 with the last-season baseline
   (actual = defence targets d_*, per 90 minutes, players with ≥ 900 minutes in both seasons)
 5 DF/MF/FW among the top 50 by defence output (per phase, outfield players with ≥ 900 minutes)
 6 paired correlation of the attacking and defending ratings of the points head (10 slots) and the 'attack up, defence down' share
   (def_ratings method: frozen before the season, seed mean)  7 verdict on the pre-set pass criteria
python auxd_report.py   (CPU, a small check; CUDA_VISIBLE_DEVICES="" nice -n 19)"""
import repo_paths as RP
import inspect, json, os, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mcommon import OUT, PH5
import train_points as TPO, train_points_def as TPD, aux_report as AR, def_targets as DT, report_v3 as R3

PP = Path(f"{RP.DATA}/pipe/player_phase_points"); PLAN = Path(f"{RP.REPO}/plan"); JS, MD = PLAN / "results_auxd.json", PLAN / "results_auxd.md"
RUNS = {"VAEP판": OUT / "points_v3_auxv", "수비 판": OUT / "points_v3_auxd"}; L0 = OUT / "points_v3_aux"; LEAK = OUT / "points_v3_auxd_leak"; SE = {"A": "2025", "B": "2026"}; TE = {"A": 2025, "B": 2026}; PREV = {"A": 2024, "B": 2025}; TPM = {"VAEP판": TPO, "수비 판": TPD}
GR = {"CB": "DF", "LB": "DF", "RB": "DF", "LWB": "DF", "RWB": "DF", "CDM": "MF", "CM": "MF", "CAM": "MF", "LM": "MF", "RM": "MF", "CF": "FW", "LW": "FW", "RW": "FW", "LF": "FW", "RF": "FW"}
PHN, DN = ["빌드업", "창출", "마무리", "전환", "세트피스"], ["하이 블록", "미드 블록", "로우 블록", "전환 수비", "세트피스 수비"]; KS = ["VAEP판", "수비 판"]; SRC = inspect.getsource(AR.frozen_ratings); assert SRC.count("sc[:, :5]") == 1
m = lambda x: "–" if x is None or not np.isfinite(x) else f"{x:.3f}".replace("-", "−")                                                                                              # noqa: E731
sgn = lambda x: f"{x:+.3f}".replace("-", "−")                                                                                                                                        # noqa: E731


def r2_(y, p): y, p = np.asarray(y, float), np.asarray(p, float); return float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def team(run):
    """Saved predictions -> phase R² [5], T, D (two team-match rows), per-seed D, D for ≥ 5 new starters (and the sample size).
    The report_v3 function is used only for the number of new starters."""
    P = pd.read_parquet(run / "pred_test.parquet"); W = {c: P.pivot_table(index=["match_id", "team_id"], columns="ph", values=c) for c in ["y", "model_pre"] + [c for c in P if c.startswith("model_pre_s")]}; y, p = W["y"], W["model_pre"]
    def dif(T): s = T.groupby(level=0).transform("sum"); return T - (s - T)                                                                                                              # noqa: E704
    yT, pT = y.sum(1), p.sum(1); D, Dp = dif(yT), dif(pT); o = dict(phase=[r2_(y[c], p[c]) for c in y.columns], T=r2_(yT, pT), D=r2_(D, Dp), seeds=[r2_(D, dif(W[c].sum(1))) for c in W if c.startswith("model_pre_s")])
    root = Path((run / "root.txt").read_text().strip()) if (run / "root.txt").exists() else OUT / "points_v3" / "root"; k = np.nan_to_num(R3.changed_starters(root).reindex(y.index).to_numpy(), nan=-1) >= 5; o["new5"] = dict(D=r2_(D.to_numpy()[k], Dp.to_numpy()[k]), n=int(k.sum())); return o


def paired():
    """Defence variant − VAEP variant, and each − λ=0: D R² difference of the seed-mean predictions on the same test matches (match-cluster bootstrap)."""
    def get(te):
        R = {k: AR.load_run(d / f"{te}_aux") for k, d in RUNS.items()}; R["λ=0"] = AR.load_run(L0 / f"{te}_l0"); ref = R["λ=0"]
        for k, r in R.items(): assert (r["mid"] == ref["mid"]).all() and np.allclose(r["y"], ref["y"]), f"{te}: 표본이 다르다({k})"
        return dict(y=ref["y"].sum(1), p={k: r["pre"].sum(1) for k, r in R.items()}, n=len(ref["mid"]) // 2)
    out = {}
    for name, seasons in (("mean", ["A", "B"]), ("2025", ["A"]), ("2026", ["B"])):
        obs, boot = AR.paired_boot(seasons, get); out[name] = {"obs": obs}
        for a, b in (("수비 판", "VAEP판"), ("수비 판", "λ=0"), ("VAEP판", "λ=0")): d = boot[a] - boot[b]; out[name][f"{a} − {b}"] = dict(point=obs[a] - obs[b], lo=float(np.percentile(d, 2.5)), hi=float(np.percentile(d, 97.5)), p_worse=float((d < 0).mean()))
    return out


def train_row(d):
    r = json.load(open(d / "result.json")); n = r.get("aux_norm") or {}; return dict(lr=r["lr"], lam=r.get("aux_lam"), ep1=r["ep1"], ep2=r["ep2"], c_att=n.get("c"), c_def=n.get("c_def"), start=r["val_dev_start"], s1=r["val_dev_stage1"], s2=r["val_dev_stage2"], minutes=r["minutes"], test_pre=r["dev_test"]["model_pre"], test_post=r["dev_test"]["model_pitch"], pdev_att=r.get("aux_player_val_dev"), pdev_def=r.get("aux_player_val_dev_def"))


def frozen10(te, run, TPmod, stage0):
    ns = dict(AR.__dict__); ns["TP"] = TPmod; exec(compile(SRC.replace("sc[:, :5]", "sc[:, :10]"), "frozen10", "exec"), ns); return ns["frozen_ratings"](te, {"x": run}, stage0, "v")


def def_truth(te, ids, te_m):
    """Per-90 values of the defence targets: test season (test matches only) and last season. Missing below 900 minutes (counted over matches with DEFCON)."""
    def per90(season, keep):
        Q = pd.read_parquet(PP / "final_vaep_def" / te / f"{season}.parquet"); Q = Q[Q.has_def & ~Q.match_excluded.astype(bool)]; Q = Q[Q.match_id.isin(keep)] if keep is not None else Q; g = Q.groupby("player_id"); mn = g.minutes.sum(); v = g[DT.DCOL].sum().div(mn, axis=0) * 90.0; v[mn < 900] = np.nan; return v.reindex(ids)
    return per90(TE[te], set(te_m)).to_numpy(float), per90(PREV[te], None).to_numpy(float)


def eig_share(M):
    """First eigenvalue of the rank-correlation matrix between the columns (phases) ÷ number of columns (1 = the player ranking varies along a single axis)."""
    C = np.corrcoef(pd.DataFrame(np.asarray(M, float)).rank().to_numpy().T); return float(np.linalg.eigvalsh(C)[-1] / C.shape[0])


def pair_sp(M):
    M = np.asarray(M, float); n = M.shape[1]; v = [spearmanr(M[:, a], M[:, b]).statistic for a in range(n) for b in range(a + 1, n)]; return [float(min(v)), float(np.mean(v)), float(max(v))]


def sp(x, y, ok): return float(spearmanr(x[ok], y[ok]).statistic) if ok.sum() > 10 else float("nan")


def ratings():
    out = {}
    for te in ("A", "B"):
        F = {k: frozen10(te, RUNS[k] / f"{te}_aux", TPM[k], PP / "final_vaep_def" / te if k == "수비 판" else PP / "final_vaep") for k in KS}; ids = F["VAEP판"]["ids"]; assert (F["수비 판"]["ids"] == ids).all(); pos = F["VAEP판"]["pos"]; grp = np.array([GR.get(str(pos.get(int(i), "")), "?") for i in ids])
        Ta, Pa = F["VAEP판"]["truth"].to_numpy(float), F["VAEP판"]["prev"].to_numpy(float); oka = np.isfinite(Ta).all(1) & np.isfinite(Pa).all(1); Td, Pd = def_truth(te, ids, F["수비 판"]["te_m"]); okd = np.isfinite(Td).all(1) & np.isfinite(Pd).all(1); X = {k: F[k]["R"]["x"]["aux"].mean(0) for k in KS}; S = {k: F[k]["R"]["x"]["att"].mean(0) for k in KS}
        assert X["VAEP판"].shape[1] == 5 and X["수비 판"].shape[1] == 10 and all(s.shape[1] == 10 for s in S.values()); r = dict(n_ids=int(len(ids)), group=[int((grp == q).sum()) for q in ("DF", "MF", "FW")], n_att=int(oka.sum()), n_def=int(okd.sum()))
        r["attack"] = {"prev": [sp(Pa[:, k], Ta[:, k], oka) for k in range(5)], **{kk: [sp(X[kk][:, k], Ta[:, k], oka) for k in range(5)] for kk in KS}}; r["defence"] = {"prev": [sp(Pd[:, k], Td[:, k], okd) for k in range(5)], "수비 판": [sp(X["수비 판"][:, 5 + k], Td[:, k], okd) for k in range(5)]}
        # reference: defending ratings of the points head (last 5 of the 10 slots) vs. the defence targets (sign: a larger defending rating lowers the opponent's points = the stopping side)
        r["head_defence_vs_truth"] = {kk: [sp(S[kk][:, 5 + k], Td[:, k], okd) for k in range(5)] for kk in KS}
        top = {}
        for k in range(5): idx = np.argsort(-X["수비 판"][:, 5 + k])[:50]; top[DN[k]] = [int((grp[idx] == q).sum()) for q in ("DF", "MF", "FW")]
        r["top50_def_output"] = top; pair = {}
        for kk in KS:
            pr = []
            for k in range(5):
                a, d = S[kk][:, k], S[kk][:, 5 + k]; up, dn = a > np.median(a), d < np.median(d); q75, q25 = np.quantile(a, 0.75), np.quantile(d, 0.25); pr.append(dict(phase=PHN[k], spearman=sp(a, d, np.ones(len(a), bool)), pearson=float(np.corrcoef(a, d)[0, 1]), att_up_def_down_share=float((up & dn).mean()), att_up_def_up_share=float((up & ~dn).mean()), top_att_quarter_bottom_def_quarter_share=float(((a >= q75) & (d <= q25)).mean() / 0.25)))
            pair[kk] = pr
        r["pair"] = pair
        # collapse onto one axis: rank correlations and first-eigenvalue share among the 5 defence outputs, among the 5 attack outputs and among the actual targets;
        # overlap of the top-50 sets; positions of the actual top 50 (players with targets)
        okt = np.isfinite(Td).all(1); oat = np.isfinite(Ta).all(1); Dm = X["수비 판"][:, 5:]; tops = [set(np.argsort(-Dm[:, k])[:50]) for k in range(5)]
        r["skew"] = dict(def_output_pair_min_mean_max=pair_sp(Dm), def_truth_pair_min_mean_max=pair_sp(Td[okt]), def_output_eig=eig_share(Dm), def_truth_eig=eig_share(Td[okt]), att_output_eig={kk: eig_share(X[kk][:, :5]) for kk in KS}, att_truth_eig=eig_share(Ta[oat]), top50_overlap_with_high_block=[len(tops[0] & t) for t in tops], truth_top50={DN[k]: [int((grp[np.argsort(-np.where(okt, Td[:, k], -np.inf))[:50]] == q).sum()) for q in ("DF", "MF", "FW")] for k in range(5)}, n_truth=int(okt.sum()))
        out[te] = r; print(SE[te], "평점 완료", flush=True)
    return out


def main():
    O = {"team": {}, "train": {}, "leak": {}}
    for te in ("A", "B"): O["team"][SE[te]] = {**{k: team(d / f"{te}_aux") for k, d in RUNS.items()}, "λ=0": team(L0 / f"{te}_l0")}; O["train"][SE[te]] = {**{k: train_row(d / f"{te}_aux") for k, d in RUNS.items()}, "λ=0": train_row(L0 / f"{te}_l0")}; O["leak"][SE[te]] = {k: v for k, v in json.load(open(LEAK / te / "leak_check.json")).items()}
    O["paired"] = paired(); O["ratings"] = ratings(); t = O["team"]; avg = lambda k, f: float(np.mean([f(t[s][k]) for s in ("2025", "2026")]))                                              # noqa: E731
    o = ["# 수비 나누기 실험: 지금 VAEP판 | 수비 판", "", "- VAEP판 = `points_v3_auxv`(선수 보조 머리 5 = 공격). 수비 판 = `points_v3_auxd`(보조 머리 10 = 공격 5 + 수비 5, `train_points_def.py`). 수비 정답 = 막은 점수(페이즈 구간 평균 − 실제 점수, 0 이상) × DEFCON 막음(`final_vaep_def`). 나머지 설정(λ · 학습률 격자 · 시드 5 · 집합 블록 · 결정적)과 팀 정답 · 시험 경기는 같다.", "- 시험 시즌은 선택에 쓰지 않았다.", "", "## 1. 팀 예측", "", "| 값 | 시즌 | VAEP판 | 수비 판 | λ = 0(참고) |", "|---|---|---|---|---|"]
    for nm, f in [("D R²", lambda q: q["D"]), ("T R²", lambda q: q["T"])] + [(f"R² {p}", (lambda i: lambda q: q["phase"][i])(i)) for i, p in enumerate(PHN)] + [("새 선발 5명 이상 D R²", lambda q: q["new5"]["D"])]:
        for s in ("2025", "2026"): o.append(f"| {nm} | {s} | {m(f(t[s]['VAEP판']))} | {m(f(t[s]['수비 판']))} | {m(f(t[s]['λ=0']))} |")
        o.append(f"| {nm} | 두 시즌 평균 | **{m(avg('VAEP판', f))}** | **{m(avg('수비 판', f))}** | {m(avg('λ=0', f))} |")
    o += ["", f"새 선발 5명 이상 팀-경기 수: 2025 {t['2025']['수비 판']['new5']['n']} · 2026 {t['2026']['수비 판']['new5']['n']}", "", "### 짝지은 차이(D R², 같은 시험 경기, 경기 군집 부트스트랩 2,000회)", "", "| 차이 | 두 시즌 평균 | 2025 | 2026 |", "|---|---|---|---|"]
    for key in ("수비 판 − VAEP판", "수비 판 − λ=0", "VAEP판 − λ=0"): o.append(f"| {key} | " + " | ".join(f"{sgn(O['paired'][s][key]['point'])} [{sgn(O['paired'][s][key]['lo'])}, {sgn(O['paired'][s][key]['hi'])}]" for s in ("mean", "2025", "2026")) + " |")
    o += ["", "### 시드별 D R²(시드마다 따로 잰 값)", "", "| 시즌 | 판 | 시드 0–4 | 평균 | 수비 판 − VAEP판 시드별 차 |", "|---|---|---|---|---|"]
    for s in ("2025", "2026"):
        dv = np.array(t[s]["수비 판"]["seeds"]) - np.array(t[s]["VAEP판"]["seeds"])
        for k in KS: o.append(f"| {s} | {k} | " + " · ".join(m(x) for x in t[s][k]["seeds"]) + f" | {m(float(np.mean(t[s][k]['seeds'])))} | " + (" · ".join(sgn(x) for x in dv) + f"(양수 {int((dv > 0).sum())}/5, 평균 {sgn(float(dv.mean()))})" if k == "수비 판" else "") + " |")
    o += ["", "## 2. 학습 설정과 검증 이탈도(시드 0 선택)", "", "| 시즌 | 판 | λ | 학습률 | 1단계 에폭 | 2단계 에폭 | c 공격 | c 수비 | 검증 이탈도 시작 → 1단계 → 2단계 | 시험 이탈도(경기 전) | 시험 이탈도(사후) | 검증 선수 이탈도 공격 / 수비 |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for s in ("2025", "2026"):
        for k in ("λ=0", *KS): q = O["train"][s][k]; o.append(f"| {s} | {k} | {q['lam']} | {q['lr']:.0e} | {q['ep1']}{' (2 이하)' if q['ep1'] <= 2 else ''} | {q['ep2']} | {q['c_att'] if q['c_att'] is None else round(q['c_att'], 3)} | {q['c_def'] if q['c_def'] is None else round(q['c_def'], 3)} | {q['start']:.4f} → {q['s1']:.4f} → {q['s2']:.4f} | {q['test_pre']:.4f} | {q['test_post']:.4f} | {m(q['pdev_att'])} / {m(q['pdev_def'] if q['pdev_def'] is not None else np.nan)} |")
    o += ["", "## 3. 누수 시험(시험 시즌의 팀 점수 · 선수 공격 5 · 선수 수비 5를 섞고 다시 학습)", ""] + [f"- {s}: {'통과' if q['pass'] else '통과 못 함'}. 시험 정답 바뀐 칸 {q['y_changed']}/{q['n']}, 선수 정답 바뀐 행 공격 {q['stage0_rows_changed']['attack']} · 수비 {q['stage0_rows_changed']['defence']}, 예측 최대 차 {max(q['max_diff_pred'].values())}, 가중치 최대 차 {max(q['max_weight_diff'].values())}, 고정 평점 최대 차 헤드 {q.get('max_diff_rating_att')} · 보조 {q.get('max_diff_rating_aux')}, 선택 같음 {q['same_selection']}" for s, q in O["leak"].items()]
    o += ["", "## 4. 선수 점수 10개의 스피어만(시즌 시작 전 이력으로 고정한 보조 머리 출력, 시드 평균)", ""]
    for te in ("A", "B"):
        r = O["ratings"][te]; s = SE[te]; o += [f"### {s} 시즌(900분 이상 필드 선수 {r['n_ids']}명: DF {r['group'][0]} · MF {r['group'][1]} · FW {r['group'][2]}; 공격 표본 {r['n_att']}명 · 수비 표본 {r['n_def']}명 = 두 시즌 900분 이상)", "", "| 값 | " + " | ".join(PHN) + " |", "|---|" + "---|" * 5, "| 공격: 지난 시즌 값(S6) | " + " | ".join(m(x) for x in r["attack"]["prev"]) + " |"] + [f"| 공격: {k} 보조 출력, 실제 = S6 | " + " | ".join(m(x) for x in r["attack"][k]) + " |" for k in KS]
        o += ["", "| 값 | " + " | ".join(DN) + " |", "|---|" + "---|" * 5, "| 수비: 지난 시즌 값 | " + " | ".join(m(x) for x in r["defence"]["prev"]) + " |", "| 수비: 수비 판 보조 출력, 실제 = 수비 정답 | " + " | ".join(m(x) for x in r["defence"]["수비 판"]) + " |"] + [f"| 참고: 점수 헤드의 수비 평점 {k}, 실제 = 수비 정답 | " + " | ".join(m(x) for x in r["head_defence_vs_truth"][k]) + " |" for k in KS] + [""]
    o += ["## 5. 수비 출력 상위 50명의 포지션(DF / MF / FW), 수비 판 보조 출력", "", "| 시즌 | " + " | ".join(DN) + " |", "|---|" + "---|" * 5]
    for te in ("A", "B"): o.append(f"| {SE[te]} | " + " | ".join(" / ".join(str(x) for x in O["ratings"][te]["top50_def_output"][d]) for d in DN) + " |")
    o += ["", "### 참고: 다섯 수비 출력의 순위는 거의 같다(페이즈를 구분하지 못함)", "", "| 시즌 | 수비 출력 다섯 개끼리 스피어만(최소 · 평균 · 최대) | 실제 수비 정답끼리(최소 · 평균 · 최대) | 첫 고유값 비율 수비 출력 / 실제 수비 정답 | 공격 출력 VAEP판 / 수비 판 / 실제(S6) | 상위 50명이 하이 블록 상위 50명과 겹치는 수(하이·미드·로우·전환·세트) | 실제 상위 50명 DF/MF/FW(하이 · 미드 · 로우 · 전환 · 세트) |", "|---|---|---|---|---|---|---|"]
    for te in ("A", "B"):
        k_ = O["ratings"][te]["skew"]; o.append(f"| {SE[te]} | " + " · ".join(m(x) for x in k_["def_output_pair_min_mean_max"]) + " | " + " · ".join(m(x) for x in k_["def_truth_pair_min_mean_max"]) + f" | {m(k_['def_output_eig'])} / {m(k_['def_truth_eig'])} | {m(k_['att_output_eig']['VAEP판'])} / {m(k_['att_output_eig']['수비 판'])} / {m(k_['att_truth_eig'])} | " + " · ".join(str(x) for x in k_["top50_overlap_with_high_block"]) + " | " + " · ".join("/".join(str(x) for x in k_["truth_top50"][d]) for d in DN) + " |")
    o += ["", "그래서 '로우 블록 · 전환 수비 상위 50명 중 DF 30명 이상'은 통과하지만, 다섯 페이즈의 상위 50명이 모두 같은 구성(48/2/0)이라 페이즈마다 다른 수비수를 찾아내는지는 이 기준으로 알 수 없다.", "", "## 6. 점수 헤드의 공격 · 수비 평점(시즌 전 고정, 시드 평균, 900분 이상 필드 선수)", "", "짝 = 공격 평점 k와 수비 평점 k(빌드업–하이 블록, 창출–미드 블록, 마무리–로우 블록, 전환–전환 수비, 세트피스–세트피스 수비). '공격↑ 수비↓' = 공격 평점이 중앙값보다 높고 수비 평점이 중앙값보다 낮은 선수 비율(서로 무관하면 25%). 이 정의는 파일에 없어 제가 정한 것이고 두 판에 같이 적용했다.", "", "| 시즌 | 짝 | 스피어만 VAEP판 | 스피어만 수비 판 | 피어슨 VAEP판 | 피어슨 수비 판 | 공격↑ 수비↓ VAEP판 | 공격↑ 수비↓ 수비 판 |", "|---|---|---|---|---|---|---|---|"]
    for te in ("A", "B"):
        for k in range(5): v, d = (O["ratings"][te]["pair"][x][k] for x in KS); o.append(f"| {SE[te]} | {PHN[k]}–{DN[k]} | {m(v['spearman'])} | {m(d['spearman'])} | {m(v['pearson'])} | {m(d['pearson'])} | {v['att_up_def_down_share'] * 100:.0f}% | {d['att_up_def_down_share'] * 100:.0f}% |")
    d_avg = avg("수비 판", lambda q: q["D"]); c = dict(D_R2_ge_0197=dict(value=d_avg, passed=bool(d_avg >= 0.197)), top50={}); ok = c["D_R2_ge_0197"]["passed"]
    for te in ("A", "B"):
        for nm in ("로우 블록", "전환 수비"): n = O["ratings"][te]["top50_def_output"][nm][0]; c["top50"][f"{SE[te]} {nm}"] = dict(DF=n, passed=bool(n >= 30)); ok &= n >= 30
    c["all_passed"] = bool(ok); O["judgement"] = c; o += ["", "## 7. 미리 정한 통과 기준 판정", "", "| 기준 | 값 | 판정 |", "|---|---|---|", f"| 두 시즌 평균 D R² ≥ 0.197(수비 판) | {m(d_avg)} | {'통과' if c['D_R2_ge_0197']['passed'] else '통과 못 함'} |"] + [f"| {k} 상위 50명 중 DF ≥ 30명 | {v['DF']}명 | {'통과' if v['passed'] else '통과 못 함'} |" for k, v in c["top50"].items()] + ["", f"모두 통과: {'예' if c['all_passed'] else '아니오'}.", ""]
    JS.write_text(json.dumps(O, ensure_ascii=False, indent=1, default=float)); MD.write_text("\n".join(o) + "\n"); print("→", MD, JS)


if __name__ == "__main__":
    main()
