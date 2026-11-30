"""Summary of the phase-points results -> Markdown report (DOC).
Reads the run folders model/points/<tensor>_<A|B>[_shuffle]/pred_test.parquet and recomputes the metrics.
- R²: per phase (team-match), team total T = Σ_φ points (team-match), match points difference D = T_own − T_opp
  (two perspectives per match, the same form as in the earlier pipeline). The denominator is taken around the mean of the evaluation sample.
- Mean Poisson deviance and its reduction.
- Match-cluster bootstrap (1,000 draws) 95% intervals of the paired differences (model − baseline). Baselines B0, B0h, B1, B2.
- Team-matches with changed starters (≥ 3 and ≥ 5 starters changed vs. the previous match of the same season; subset_eval.changed_starters;
  team-matches without a previous match are dropped).
python report_points.py
"""
import repo_paths as RP
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mcommon import OUT, PH5, PIPE
from train_points import deviance, default_exclude
import labels
from subset_eval import changed_starters

D0 = OUT / "points"; DOC = Path(f"{RP.REPO}/plan/results_points.md"); B = 1000
BASES = ["B0", "B0h", "B1", "B2"]; MODELS = ["model_pre", "model_pitch", "stage1_pre"]


def r2(y, p): return float(1 - ((y - p) ** 2).sum() / max(((y - y.mean()) ** 2).sum(), 1e-12))


def wide(P, cols):
    """One row per team-match (home, then away for each match) × 5 phases. -> match_id array, targets [n, 5], {prediction: [n, 5]}."""
    P = P.sort_values(["match_id", "home", "ph"], ascending=[True, False, True])
    n = len(P) // 5; y = P.y.to_numpy().reshape(n, 5); mid = P.match_id.to_numpy()[::5]; tid = P.team_id.to_numpy()[::5]
    assert (P.ph.to_numpy().reshape(n, 5) == np.arange(5)).all() and (mid[0::2] == mid[1::2]).all()
    return mid, tid, y, {c: P[c].to_numpy().reshape(n, 5) for c in cols}


def scores(y, mu, rows):
    """rows = team-match row indices (chosen in whole-match pairs). -> 5 per-phase R², T R², D R², deviance."""
    Y, M = y[rows], mu[rows]; T, Tm = Y.sum(1), M.sum(1)
    D = T - T[np.arange(len(rows)) ^ 1]; Dm = Tm - Tm[np.arange(len(rows)) ^ 1]          # rows come in consecutive [home, away] pairs
    return np.array([r2(Y[:, k], M[:, k]) for k in range(5)] + [r2(T, Tm), r2(D, Dm), deviance(Y.ravel(), M.ravel())])


def boot(y, preds, a, b, sel_matches, rng):
    """Match-cluster bootstrap: 95% interval of scores(a) − scores(b) [8 metrics, 2]. For the deviance, the reduction (b − a) / b."""
    out = []
    for _ in range(B):
        ms = sel_matches[rng.integers(0, len(sel_matches), len(sel_matches))]; rows = np.stack([2 * ms, 2 * ms + 1], 1).ravel()
        sa, sb = scores(y, preds[a], rows), scores(y, preds[b], rows); d = sa - sb; d[7] = (sb[7] - sa[7]) / sb[7]; out.append(d)
    return np.percentile(np.array(out), [2.5, 97.5], 0).T


def table(tag, title):
    f = D0 / tag / "pred_test.parquet"
    if not f.exists(): return [f"## {title}", "", "대기 또는 실행 중.", ""]
    P = pd.read_parquet(f); R = json.load(open(D0 / tag / "result.json")); cols = [c for c in BASES + MODELS if c in P]
    rt = (D0 / tag / "root.txt").read_text().strip() if (D0 / tag / "root.txt").exists() else None          # run with a different label set (e.g. test B including the new 2026 matches)
    late = sorted(set(P.match_id) & labels.read_match_list(default_exclude(rt or PIPE)))                       # matches added to the exclusion list after training: dropped from scoring only, without retraining (same rows for baselines and models)
    if late: P = P[~P.match_id.isin(late)]
    mid, tid, y, preds = wide(P, cols); nm = len(mid) // 2; allm = np.arange(nm); rows_all = np.arange(2 * nm); rng = np.random.default_rng(0)
    S = {c: scores(y, preds[c], rows_all) for c in cols}
    o = [f"## {title}", "", f"- 시험 {nm}경기 = {2 * nm} 팀-경기 · 학습 {R['n_fit'] + R['n_val']}경기(적합 {R['n_fit']} · 검증 {R['n_val']}) · 텐서 `{R['tensor_dir']}`",
         *([f"- 학습 뒤 제외 목록에 더해진 경기 {', '.join(map(str, late))}를 채점에서 뺐다(재학습 없음, 기준선·모형 모두 같은 행)."] if late else []),
         f"- 학습률 선택(검증 경기 전 이탈도): 시작점({R.get('matched_baseline', 'B2')}) {R['val_dev_start']:.4f} → " + " · ".join(f"{c['lr']:g}: {c['val_dev']:.4f}(ep {c['ep1']})" for c in R["lr_grid"])
         + f" ⇒ {R['lr']:g} · 1·2단계 에폭 {R['ep1']} · {R['ep2']}" + (" · 집합 블록 쓰지 않음(검증 개선 없음)" if not R["set_block_used"] else f" · 2단계 뒤 {R['val_dev_stage2']:.4f}"), "",
         "| 예측 | " + " | ".join(f"R² {p}" for p in PH5) + " | R² 팀 총점 T | R² 점수 차 D | 이탈도 |", "|---|" + "---|" * 8]
    for c in cols: o.append(f"| {c} | " + " | ".join(f"{v:.3f}" for v in S[c][:7]) + f" | {S[c][7]:.4f} |")
    o += ["", "모형(경기 전) − 기준선, 경기 군집 부트스트랩 95% 구간(이탈도는 감소율)", "",
          "| 기준선 | " + " | ".join(f"ΔR² {p}" for p in PH5) + " | ΔR² T | ΔR² D | 이탈도 감소율 |", "|---|" + "---|" * 8]
    for bnm in [b for b in BASES if b in preds]:
        ci = boot(y, preds, "model_pre", bnm, allm, rng); d = S["model_pre"] - S[bnm]; d[7] = (S[bnm][7] - S["model_pre"][7]) / S[bnm][7]
        o.append(f"| {bnm} | " + " | ".join((f"{d[i] * 100:+.2f}% [{ci[i][0] * 100:+.2f}, {ci[i][1] * 100:+.2f}]" if i == 7 else f"{d[i]:+.3f} [{ci[i][0]:+.3f}, {ci[i][1]:+.3f}]") for i in range(8)) + " |")
    ch = changed_starters(rt) if rt else changed_starters(); cc = ch.reindex(pd.MultiIndex.from_arrays([mid, tid])).to_numpy()
    o += ["", "선발이 바뀐 팀-경기(같은 시즌 직전 경기 대비; T·D·이탈도는 그 팀-경기 행만, D는 그 팀 관점)", "",
          "| 부분집합 | 팀-경기 | 비교 기준선 | R² T 모형 · 기준선 | R² D 모형 · 기준선 | 이탈도 모형 · 기준선 | ΔR² T | ΔR² D | 이탈도 감소율 |", "|---|---|---|---|---|---|---|---|---|"]
    cmp = list(dict.fromkeys([R.get("matched_baseline", "B2"), "B2"]))
    for nm_, mask in [("직전 경기 있음", ~np.isnan(cc))] + [(f"바뀐 선발 ≥ {k}", np.nan_to_num(cc, nan=-1) >= k) for k in (3, 5)]:
        rs = np.flatnonzero(mask)
        if len(rs) < 10: continue
        def sub(c):
            Y, M = y[rs], preds[c][rs]; T_, Tm = y.sum(1), preds[c].sum(1); Dall, Dm = T_ - T_[rows_all ^ 1], Tm - Tm[rows_all ^ 1]
            return np.array([r2(Y.sum(1), M.sum(1)), r2(Dall[rs], Dm[rs]), deviance(Y.ravel(), M.ravel())])
        ms_ = np.unique(rs // 2); pos = {j: np.flatnonzero((rs // 2) == j) for j in ms_}      # match cluster: the team-match rows of that match that are in the subset
        for bn in cmp:
            sm, s2 = sub("model_pre"), sub(bn); bs = []
            for _ in range(B):
                pick = ms_[rng.integers(0, len(ms_), len(ms_))]; rsub = rs[np.concatenate([pos[j] for j in pick])]
                Y, M2, Mm = y[rsub], preds[bn][rsub], preds["model_pre"][rsub]; T_, Tm, T2 = y.sum(1), preds["model_pre"].sum(1), preds[bn].sum(1)
                Dall, Dm, D2 = T_ - T_[rows_all ^ 1], Tm - Tm[rows_all ^ 1], T2 - T2[rows_all ^ 1]
                a1 = r2(Y.sum(1), Mm.sum(1)) - r2(Y.sum(1), M2.sum(1)); a2 = r2(Dall[rsub], Dm[rsub]) - r2(Dall[rsub], D2[rsub])
                d2, dm = deviance(Y.ravel(), M2.ravel()), deviance(Y.ravel(), Mm.ravel()); bs.append([a1, a2, (d2 - dm) / d2])
            lo, hi = np.percentile(np.array(bs), [2.5, 97.5], 0)
            o.append(f"| {nm_} | {len(rs)} | {bn} | {sm[0]:.3f} · {s2[0]:.3f} | {sm[1]:.3f} · {s2[1]:.3f} | {sm[2]:.4f} · {s2[2]:.4f} | {sm[0] - s2[0]:+.3f} [{lo[0]:+.3f}, {hi[0]:+.3f}] | "
                     f"{sm[1] - s2[1]:+.3f} [{lo[1]:+.3f}, {hi[1]:+.3f}] | {(s2[2] - sm[2]) / s2[2] * 100:+.2f}% [{lo[2] * 100:+.2f}, {hi[2] * 100:+.2f}] |")
    o.append(""); return o


def diag_section(suffix="", head="## 페이즈 분리 진단", level="###"):
    """Phase-separation diagnostics (output of diag_points.py): spread of the player scores (side by side with the attempt model with probability targets),
    correlations between the phase scores, top and bottom 5 players per phase."""
    from mcommon import DEF5
    o = [head, "",
         "- 선수 점수 = 시험 시즌 경기마다 그 경기 전날까지 이력으로 낸 점수 헤드 출력을 시드 5개 평균한 뒤 선수마다 평균한 값이다(시도 모형과 같은 정의). 시험 시즌 900분 이상 선수만 쓴다.",
         "- 기본 실행(팀 항 있음)은 모형을 저장하지 않아, 기록된 학습률·에폭으로 마지막 시드 5개 학습만 다시 했다(diag_points.py). 다시 학습한 모형의 시험 예측과 저장된 예측의 차를 함께 적었다. '선수 + 홈만' 실행은 학습 때 저장한 모형을 그대로 쓴다.",
         "- 척도: 점수 정답은 log 기대 점수, 확률 정답(시도 모형)은 logit이다. 둘 다 선발 한 명이 더하는 몫이다.", ""]
    for te in ("A", "B"):
        d = D0 / f"tensor_{te}{suffix}" / "score_diag.json"
        if not d.exists(): o += [f"{level} 시험 {te}", "", "대기 또는 실행 중.", ""]; continue
        g = json.load(open(d)); prob = None
        for tag in (f"tensor_{te}_v2_clear", f"tensor_{te}_rec3_clear"):
            f_ = OUT / tag / "score_diag.json"
            if f_.exists(): prob = (tag, json.load(open(f_))); break
        o += [f"{level} 시험 {te} (선수 {g['n_players']}명, 이름 확인 {g['named'] * 100:.0f}%, 저장된 예측과 최대 차 {g['refit_max_gap']:.1e}점 · 상대 {g['refit_max_rel']:.1e})", "",
              "선수 점수 표준편차", "", "| 정답 | " + " | ".join(f"공격 {p}" for p in PH5) + " | 공격 평균 | " + " | ".join(f"수비 {p}" for p in DEF5) + " | 수비 평균 |", "|---|" + "---|" * 12,
              "| 페이즈 점수 | " + " | ".join(f"{v:.4f}" for v in g["sd_att"]) + f" | {np.mean(g['sd_att']):.4f} | " + " | ".join(f"{v:.4f}" for v in g["sd_def"]) + f" | {np.mean(g['sd_def']):.4f} |"]
        if prob: o.append(f"| 확률(시도 모형 `{prob[0]}`) | " + " | ".join(f"{v:.4f}" for v in prob[1]["sd_att"]) + f" | {np.mean(prob[1]['sd_att']):.4f} | " + " | ".join(f"{v:.4f}" for v in prob[1]["sd_def"]) + f" | {np.mean(prob[1]['sd_def']):.4f} |")
        AA, DD, AD = np.array(g["att_att"]), np.array(g["def_def"]), np.array(g["att_def"])
        o += ["", f"공격 점수끼리 상관(평균 {g['mean_att_att']:+.2f})", "", "| | " + " | ".join(PH5) + " |", "|---|" + "---|" * 5]
        o += [f"| {PH5[i]} | " + " | ".join(f"{AA[i, j]:+.2f}" for j in range(5)) + " |" for i in range(5)]
        o += ["", f"수비 점수끼리 상관(평균 {g['mean_def_def']:+.2f})", "", "| | " + " | ".join(DEF5) + " |", "|---|" + "---|" * 5]
        o += [f"| {DEF5[i]} | " + " | ".join(f"{DD[i, j]:+.2f}" for j in range(5)) + " |" for i in range(5)]
        o += ["", "짝 공격·수비 상관: " + " · ".join(f"{k} {v:+.2f}" for k, v in g["paired_att_def"].items()), "",
              "페이즈마다 상위·하위 5명(이름, 주 포지션, 점수)", "", "| 칸 | 상위 5 | 하위 5 |", "|---|---|---|"]
        for k, v in g["top_bottom"].items(): o.append(f"| {k} | " + "<br>".join(v["top"]) + " | " + "<br>".join(v["bottom"]) + " |")
        o.append("")
    return o


def main():
    o = ["# 페이즈 점수 결과", "",
         "- 정답 = `labels/points_clear.parquet`(팀-경기 × 공격 페이즈 5개의 점수 합, 정의는 labels.md). 입력 = tensor_v2.",
         "- 모형 = 시도 모형 구조 그대로(인코더·선수 벡터·점수 헤드·팀 항·양 팀 집합 블록), 출력만 log E[점수] (포아송 이탈도). 선수 합은 뛴 시간 / 경기 시간으로 가중하고, 경기 전 모드는 선발 11명 w = 1이다.",
         "- 팀 항(점수 기반 '통일' 항, 라벨 단계 team_terms_points_clear): 우리 지난 페이즈 점수 pp_φ, 상대가 짝 수비 페이즈에서 지난 경기에 내준 점수 pc_φ(둘 다 로그), Elo 차, 홈.",
         "- 기준선 = 페이즈별 포아송 회귀(벌점 없음): B0 상수, B0h [홈], B1 [Elo 차, 홈], B2 [log pp_φ, log pc_φ, Elo 차, 홈]. 표의 기준선은 모형 최종 학습과 같은 학습 경기로 적합했고, 라벨 단계 기준선 표(check/points_baselines.csv)와 R²가 셋째 자리까지 같다. 모형의 팀 항은 B2 적합값에서 시작한다.",
         "- 학습 규칙은 다른 실행과 같다: 학습률 격자 {1e-4, 3e-4, 1e-3}, 날짜순 뒤 20% 검증(경기 전 모드 이탈도), 조기 종료, 2단계, 시드 5개, 앞 80% 표준화, 시즌 더미 없음, 제외 경기 7개.", ""]
    notes = D0 / "notes.md"
    if notes.exists(): o += [notes.read_text(encoding="utf-8").rstrip(), ""]
    for tag, title in (("tensor_A", "시험 A (2024 학습 → 2025 시험)"), ("tensor_B", "시험 B (2024–25 학습 → 2026 시험)"), ("tensor_A_shuffle", "라벨 섞기 검사 (시험 A, 학습 구간 점수를 페이즈마다 섞음)")):
        o += table(tag, title)
    o += diag_section()
    o += ["## 선수 + 홈만 (ORIG처럼)", "",
          "- 식: log E[P_{A,φ}] = 기본값_φ + 홈 계수_φ·홈 + Σ_A w_p·공격_φ − Σ_B w_p·수비_짝φ + 상호작용_φ. 팀 항(pp, pc)과 Elo 차를 뺐다. 나머지는 위 실행과 같다.",
          "- 초기값과 짝 기준선은 B0h(페이즈별 기본값 + 홈)다. B0h 대비가 선수가 더한 몫이고, B2 대비가 팀 기록 기준선과의 차이다(`train_points.py --team-cols home`).", ""]
    for tag, title in (("tensor_A_home", "### 선수 + 홈만 · 시험 A"), ("tensor_B_home", "### 선수 + 홈만 · 시험 B")):
        t_ = table(tag, title); t_[0] = title; o += t_
    o += diag_section("_home", "### 선수 + 홈만 · 페이즈 분리 진단", "####")
    if (D0 / "tensor_B26").exists() or (D0 / "tensor_B26_home").exists():                # test B again, with the label set and tensor that include the new 2026 matches
        o += ["## 시험 B 다시 (2026 두 리그 새 경기 포함 라벨 묶음·텐서)", ""]
        nb = D0 / "notes_B26.md"
        if nb.exists(): o += [nb.read_text(encoding="utf-8").rstrip(), ""]
        for tag, title in (("tensor_B26", "### 본 모델(팀 항 있음) · 시험 B 다시"), ("tensor_B26_home", "### 선수 + 홈만 · 시험 B 다시")):
            t_ = table(tag, title); t_[0] = title; o += t_
    DOC.write_text("\n".join(o) + "\n", encoding="utf-8"); print(DOC)


if __name__ == "__main__":
    main()
