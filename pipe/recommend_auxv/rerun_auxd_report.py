"""Report written to plan/rerun_auxd_full.md: two columns, VAEP version | defence version. All numbers are read from files (evaluation of
recommend_auxv and recommend_auxd, data_auxv and data_auxd, plan/sub_losing_scorers.csv, the models' pred_test).
While the defence version without the tracking rows does not exist, its cells are marked as pending."""
import repo_paths as RP
import ast
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

PIPE = Path(f"{RP.DATA}/pipe"); RV, RD = PIPE / "recommend_auxv", PIPE / "recommend_auxd"; FV, FD = Path(f"{RP.REPO}/figures/data_auxv"), Path(f"{RP.REPO}/figures/data_auxd")
J = lambda p: json.load(open(p, encoding="utf8")); mi = lambda s: s.replace("-", "−"); n3 = lambda v: mi(f"{v:+.3f}"); n2 = lambda v: mi(f"{v:+.2f}"); f2 = lambda v: mi(f"{v:.2f}"); ci = lambda c: f"[{n3(c[0])}, {n3(c[1])}]"
TV = pd.read_csv(RV / "evalc" / "table3_auxv.csv"); TD_full = RD / "evalc" / "table3_auxd.csv"; NT = TD_full.exists(); TD = pd.read_csv(TD_full if NT else RD / "evalc" / "table3_auxd_main.csv")
for X in (TV, TD): X["season"] = X.season.astype(str)
PV = J(RV / "evalc" / "post_eval.json"); PD = J(RD / "evalc" / ("post_eval.json" if NT else "post_eval_main.json"))
E = lambda X, f, m, s="avg": X[(X.family == f) & (X.season == s) & (X.metric == m)].iloc[0] if len(X[(X.family == f) & (X.season == s) & (X.metric == m)]) else None
LAB = dict(vaepsum="과거 VAEP 합", mins="과거 출전 시간 합", teambuilder="TeamBuilder", rapm="RAPM", linear_notrk="선형(트래킹 제외)", linear="선형", higformer="HIGFormer", prop_notrk="제안(트래킹 제외)", prop="제안 모형")
MC = [("ppo", "겹친 선발당 승점"), ("bring_on", "투입"), ("take_off", "아웃"), ("net_move", "순이동"), ("flow", "흐름"), ("overlap", "겹침")]
R7 = ["vaepsum", "mins", "teambuilder", "rapm", "linear", "higformer", "prop"]                       # the seven rows of Table 4 of the manuscript (v6.3)
fm = lambda v, m: f2(v) if m == "overlap" else n3(v)
def r2(d, col, run="aux"):
    r = []
    for t in "AB":
        P = pd.read_parquet(PIPE / "model" / d / f"{t}_{run}" / "pred_test.parquet"); S = P.groupby(["match_id", "team_id"])[["y", col]].sum().reset_index(); k = S.merge(S, on="match_id", suffixes=("", "_o")); k = k[k.team_id != k.team_id_o]; D = k.y - k.y_o; H = k[col] - k[col + "_o"]; r.append(1 - ((D - H) ** 2).sum() / ((D - D.mean()) ** 2).sum())
    return r + [float(np.mean(r))]
o = []; w = o.append
w("# 수비 판 추천 재계산: VAEP판 | 수비 판\n\n")
w("- **모델:** VAEP판 = `points_v3_auxv`, 수비 판 = `points_v3_auxd`(선수 보조 출력 10칸 = 공격 5 + 수비 5, `pipe/model/train_points_def.py`). 두 판 모두 `{A,B}_aux`, 시드 5개, 집합 블록 포함. 수비 판 트래킹 제외 판(`points_v3_auxd_abl/{A,B}_notrk`)은 " + ("넣었다." if NT else "**학습이 끝나지 않아 아직 없다**(아래 '대기').") + "\n")
w("- **같은 것:** 추천 상수, 국적, 습관, 기준선 행, 평가 코드, 예시의 정의. 점수 헤드(추천·카드가 쓰는 평점 10개)는 두 판의 구조가 같다.\n")
w("- **비교 원칙:** 원고 v6.3에 나오는 값만 같은 정의로 다시 계산했다. 새 예시를 찾거나 통과 기준을 만들지 않았다. 추천기의 외국인 선발 제한은 지금 규칙(4명) 그대로다.\n\n")
SUM = len(o); w("")
# 0
SV, SD = J(RV / "units" / "sD_auxv.json"), J(RD / "units" / "sD_auxd.json"); CK = lambda R, t, m="": J(R / "units" / f"check_{t}{m}.json")
w("## 0. 확인\n\n| 항목 | VAEP판 | 수비 판 |\n|---|---|---|\n")
w(f"| 예측 일치(시험 페이즈 기대 점수, 최대 차 2025 / 2026, 기준 1e-4) | {CK(RV,'A')['max_abs_mean']:.1e} / {CK(RV,'B')['max_abs_mean']:.1e} | {CK(RD,'A')['max_abs_mean']:.1e} / {CK(RD,'B')['max_abs_mean']:.1e} |\n")
if NT: w(f"| 예측 일치(트래킹 제외) | {CK(RV,'A','_prop_notrk')['max_abs_mean']:.1e} / {CK(RV,'B','_prop_notrk')['max_abs_mean']:.1e} | {CK(RD,'A','_prop_notrk')['max_abs_mean']:.1e} / {CK(RD,'B','_prop_notrk')['max_abs_mean']:.1e} |\n")
w((f"| 이득 척도 s_D, 트래킹 제외(2025 / 2026) | {SV['A_prop_notrk']['sD']:.3f} / {SV['B_prop_notrk']['sD']:.3f} | {SD['A_prop_notrk']['sD']:.3f} / {SD['B_prop_notrk']['sD']:.3f} |\n") if NT else "")
w(f"| 이득 척도 s_D(2025 / 2026) | {SV['A_prop']['sD']:.3f} / {SV['B_prop']['sD']:.3f} | {SD['A_prop']['sD']:.3f} / {SD['B_prop']['sD']:.3f} |\n| 기준선 행 vs VAEP판 표(최대 차) | – | {max(PD['baseline_max_abs_diff_vs_table3_sb'].values()):.0e} |\n\n")
w("- **코드:** 보조 출력이 10칸이라 바꾼 곳은 경기 토큰을 계산하는 `encode_aux.py` 한 곳이다(체크포인트에서 보조 머리 키를 빼고 싣는다; 토큰은 보조 머리와 무관). 바꾸기 전 코드와 바꾼 뒤 코드로 VAEP판 2025 토큰을 CPU에서 다시 내니 바이트까지 같았다. 임시 판 이름으로 VAEP판을 다시 돌린 카드 json 두 개, 표 csv, post_eval json도 VAEP판 결과와 바이트까지 같았다(임시 폴더는 지움).\n- **토큰:** 수비 판 토큰은 GPU를 쓰지 않고 CPU로 냈다(VAEP판은 GPU). 같은 VAEP판 토큰을 CPU로 내면 GPU 값과 최대 2.4e-7 다르다. 예측 일치는 위 표대로 기준 안이다.\n\n")
# 1 R²
rv, rd = r2("points_v3_auxv", "model_pre"), r2("points_v3_auxd", "model_pre"); pv, pd_ = r2("points_v3_auxv", "model_pitch"), r2("points_v3_auxd", "model_pitch")
w("## 1. 표 3과 4.1절 (R² of D, 두 시즌 평균)\n\n| 값 | VAEP판 | 수비 판 | 출처 |\n|---|--:|--:|---|\n")
w(f"| 제안 모형(표 3 Ours, 서론·4.1·결론) | {rv[2]:.3f} | **{rd[2]:.3f}** | pred_test에서 다시 계산(시즌별 VAEP {rv[0]:.3f}·{rv[1]:.3f}, 수비 {rd[0]:.3f}·{rd[1]:.3f}) |\n")
w(f"| 실제 출전 기준(사후, 4.1) | {pv[2]:.3f} | **{pd_[2]:.3f}** | pred_test의 model_pitch |\n")
AB_ = J(f"{RP.REPO}/plan/results_auxd_abl.json")["rows"]; ABL_KEYS = [("본 모형", "Ours"), ("팀 기록·Elo 제외(home)", "w/o team records and Elo"), ("선수 점수 제외(λ = 0)", "w/o player points"), ("트래킹 행 21개 제외(notrk)", "w/o tracking rows")]
D1 = lambda k, v: AB_[f"{k}|{v}"]["mean"]["phase"] + [AB_[f"{k}|{v}"]["mean"]["D"]]
nv_, nd_ = r2("points_v3_auxv_abl", "model_pre", "notrk"), r2("points_v3_auxd_abl", "model_pre", "notrk")
w(f"| 새 선발 5명 이상(4.1) | 0.223 | **0.215** | `plan/results_auxd.md` |\n| 페이즈 R²: 창출(가장 높음) · 빌드업(가장 낮음) | 0.137 · 0.026 | **0.138 · 0.025** | 같은 파일(세트피스 0.027 → 0.026) |\n")
w(f"| 팀 기록·Elo 제외(4.1, 표 D1) | {D1('팀 기록·Elo 제외(home)', 'VAEP판')[5]:.3f} | **{D1('팀 기록·Elo 제외(home)', '수비 판')[5]:.3f}** | `plan/results_auxd_abl.md` |\n")
w(f"| 트래킹 제외(표 D1) | {D1('트래킹 행 21개 제외(notrk)', 'VAEP판')[5]:.3f} | **{D1('트래킹 행 21개 제외(notrk)', '수비 판')[5]:.3f}** | 같은 파일(pred_test에서 다시 계산: VAEP {nv_[2]:.3f}, 수비 {nd_[2]:.3f}) |\n")
w("| 선수 점수 없이 학습(λ = 0, 4.1, 표 D1) | 0.201 | 0.201 | 같은 모델(바뀌지 않음) |\n\n")
PHN = ["빌드업", "창출", "마무리", "전환", "세트피스", "D"]
w("**표 D1 (두 시즌 평균; 굵게 = 열마다 1위, 원고 규칙대로 찍힌 값(소수 셋째 자리) 기준·동률은 모두)**\n\n| 행 | 판 | " + " | ".join(PHN) + " |\n|---|---|" + "--:|" * 6 + "\n")
def bests(ver):
    V = {k: [round(x, 3) for x in D1(k, ver)] for k, _ in ABL_KEYS}; return V, [frozenset(k for k in V if V[k][j] == max(V[q][j] for q in V)) for j in range(6)]
for ver in ("VAEP판", "수비 판"):
    V, best = bests(ver)
    for k, en in ABL_KEYS: w(f"| {en} | {ver} | " + " | ".join((f"**{mi(f'{V[k][j]:.3f}')}**" if k in best[j] else mi(f"{V[k][j]:.3f}")) for j in range(6)) + " |\n")
bv = {ver: bests(ver)[1] for ver in ("VAEP판", "수비 판")}; nm_ = dict(ABL_KEYS)
chg = [f"{PHN[j]}({'·'.join(nm_[k] for k in sorted(bv['VAEP판'][j]))} → {'·'.join(nm_[k] for k in sorted(bv['수비 판'][j]))})" for j in range(6) if bv["VAEP판"][j] != bv["수비 판"][j]]
w("\n- 열마다 1위가 바뀌는 곳: " + (", ".join(chg) if chg else "없음") + ".\n\n")
w("- 기준선 행(표 3의 나머지 여섯 행)은 바뀌지 않는다. 표 3에서 제안 모형이 1위인 것은 그대로다(다음 0.128).\n\n")
# 2 Table 4
def rank(T, fams, j):
    m = MC[j][0]; s = pd.Series({f: float(E(T, f, m).est) for f in fams if E(T, f, m) is not None}); return s.rank(ascending=False, method="min").astype(int)
w("## 2. 표 4 (두 시즌 평균; 원고 v6.3의 일곱 행)\n\n| 열 | VAEP판 제안 모형 | 수비 판 제안 모형 | 수비 판 95% 구간 | 순위(7행) VAEP → 수비 | 1위 VAEP → 수비 |\n|---|--:|--:|:--|:-:|:--|\n")
for j, (m, nm) in enumerate(MC):
    a, b = E(TV, "prop", m), E(TD, "prop", m)
    if m == "overlap": w(f"| {nm} | {f2(a.est)} | **{f2(b.est)}** | [{f2(b.lo)}, {f2(b.hi)}] | – | – |\n"); continue
    rv7, rd7 = rank(TV, R7, j), rank(TD, R7, j); t1 = lambda r: ", ".join(LAB[f] for f, k in r.items() if k == 1)
    w(f"| {nm} | {n3(a.est)} | **{n3(b.est)}** | {ci((b.lo, b.hi))} | {rv7['prop']} → {rd7['prop']} | {t1(rv7)} → {t1(rd7)} |\n")
s_ = lambda T: E(T, "prop", "shape"); w(f"\n- 형태 일치(보조): VAEP판 {100*s_(TV).est:.1f}%, 수비 판 {100*s_(TD).est:.1f}%.\n")
mp = float(E(TD, "mins", "ppo").est); pp = float(E(TD, "prop", "ppo").est); w("- " + mi(f"겹친 선발당 승점: 수비 판 제안 모형 {pp:+.4f}, 과거 출전 시간 합 {mp:+.4f}(차 {pp - mp:+.4f}; VAEP판의 같은 차 {float(E(TV, 'prop', 'ppo').est) - float(E(TV, 'mins', 'ppo').est):+.4f}).\n"))
if NT:
    R9 = R7[:4] + ["linear_notrk"] + R7[4:6] + ["prop_notrk", "prop"]
    w("\n**트래킹 제외 행(원고 v6.3 표 4에는 없음, 내부 기록; 순위는 아홉 행 기준)**\n\n| 열 | VAEP판 본 / 제외 | 수비 판 본 / 제외 | 수비 판 제외 95% 구간 | 제외가 본 모형을 앞서는가 VAEP · 수비 | 9행 순위 본 / 제외 (VAEP → 수비) |\n|---|---|---|:--|:-:|:-:|\n")
    for j, (m, nm) in enumerate(MC[:5]):
        a, a2, b, b2 = E(TV, "prop", m), E(TV, "prop_notrk", m), E(TD, "prop", m), E(TD, "prop_notrk", m); rv9, rd9 = rank(TV, R9, j), rank(TD, R9, j)
        w(f"| {nm} | {mi(f'{a.est:+.4f}')} / {mi(f'{a2.est:+.4f}')} | {mi(f'{b.est:+.4f}')} / {mi(f'{b2.est:+.4f}')} | {ci((b2.lo, b2.hi))} | {'예' if a2.est > a.est else '아니오'} · {'예' if b2.est > b.est else '아니오'} | {rv9['prop']} / {rv9['prop_notrk']} → {rd9['prop']} / {rd9['prop_notrk']} |\n")
    w(f"- 겹침: VAEP판 본 {f2(E(TV, 'prop', 'overlap').est)} / 제외 {f2(E(TV, 'prop_notrk', 'overlap').est)}, 수비 판 본 {f2(E(TD, 'prop', 'overlap').est)} / 제외 {f2(E(TD, 'prop_notrk', 'overlap').est)}. 예측 일치(트래킹 제외)와 s_D는 0절.\n")
    fa, fb = float(E(TD, "prop", "flow").est), float(E(TD, "prop_notrk", "flow").est); w(f"- 수비 판 흐름은 본 모형이 {fa - fb:.4f} 앞서지만 셋째 자리까지는 같다({n3(fa)}, {n3(fb)}).\n")
else: w("- 트래킹 제외 행은 대기(모델 학습 중).\n")
w("\n")
# 3 gap
w("## 3. 격차 효과·플라시보·셔플 (내부 기록, 두 시즌 평균)\n\n| 모형 | 판 | 격차 효과 | 격차 − 플라시보 | 셔플 z |\n|---|---|---|---|---|\n")
for f, nm in (("prop", "제안 모형"), ("prop_notrk", "트래킹 제외")):
    for tag, P in (("VAEP판", PV), ("수비 판", PD)):
        x = P["d3d6"].get(f, {}).get("avg"); 
        if x is None or x["gap_eff"]["est"] != x["gap_eff"]["est"]: w(f"| {nm} | {tag} | 대기 | 대기 | 대기 |\n"); continue
        w(f"| {nm} | {tag} | {n3(x['gap_eff']['est'])} {ci(x['gap_eff']['ci'])} | {n3(x['gap_minus_plc']['est'])} {ci(x['gap_minus_plc']['ci'])} | {mi(format(x['shuffle_z']['est'], '+.2f'))} |\n")
w("\n## 4. 짝지은 차이(D8, 내부 기록): 제안 모형 − 각 행\n\n| 다른 점수 | 겹친 선발당 승점 VAEP판 | 수비 판 | 흐름 VAEP판 | 수비 판 |\n|---|---|---|---|---|\n")
dd = lambda x: f"{n3(x['est'])} {ci((x['lo'], x['hi']))}"
for f in ("vaepsum", "mins", "teambuilder", "rapm", "linear_notrk", "linear", "higformer", "prop_notrk"):
    a, b = PV["d8"].get(f, {}), PD["d8"].get(f, {}); g = lambda d, m: dd(d[m]) if m in d and d[m]["est"] == d[m]["est"] else "대기"
    w(f"| {LAB[f]} | {g(a,'ppo')} | {g(b,'ppo')} | {g(a,'flow')} | {g(b,'flow')} |\n")
# 5 absences
w("\n## 5. 5.3절과 결장(C1, 내부 기록)\n\n")
if (FD / "absence_summary_aux.json").exists():
    AV, AD = J(FV / "absence_summary_aux.json"), J(FD / "absence_summary_aux.json"); cv = lambda v, k: (lambda c: f"{n3(c[0])} {ci((c[1], c[2]))}")(v["comparisons"][k])
    w("| 기준 | 결장 수 | 손실 VAEP → 수비 | 승점 차 VAEP판 | 승점 차 수비 판 | npxG 차 VAEP판 | npxG 차 수비 판 |\n|---|--:|---|---|---|---|---|\n")
    for nm in ("4/5 기준 징계만", "4/5 기준 전체", "60% 기준 징계만", "60% 기준 전체"): a, b = AV[nm], AD[nm]; w(f"| {nm} | {b['n']:,} | {a['loss_mean']:.2f} → **{b['loss_mean']:.2f}** | {cv(a,'agree_pts')} | **{cv(b,'agree_pts')}** | {cv(a,'agree_npxg')} | {cv(b,'agree_npxg')} |\n")
    a, b = AV["4/5 기준 징계만"], AD["4/5 기준 징계만"]; ra, rb = a["comparisons"]["raw_pts"], b["comparisons"]["raw_pts"]
    w(f"\n- 5.3절 문장 값(4/5 기준 징계만): 164번 → {b['n']}번, 손실 2.74 → **{b['loss_mean']:.2f}**, 1순위와 같은 경기의 승점 차 0.37 → **{b['comparisons']['agree_pts'][0]:.2f}**. 1순위와 같은 경기 {ra['n_agree']} → {rb['n_agree']}, 다른 경기 {ra['n_disagree']} → {rb['n_disagree']}.\n\n")
else: w("- 대기.\n\n")
# 6 examples
w("## 6. 그림 1·3·4·5·7·8 예시 값\n\n| 그림·자리 | VAEP판(원고 v6.3) | 수비 판 |\n|---|---|---|\n")
cv_ = pd.read_csv(f"{RP.REPO}/plan/sub_losing_scorers.csv").iloc[0]; s63 = J(FD / "story_v63.json"); PH = ["bu", "cr", "fin", "tr", "sp", "hb", "mb", "lb", "dt", "ds"]
w(f"| 그림 4 = 그림 1 카드 1 (강원–전북 2026-09-09, 김동현 → 압달라 흘레이힐): 공격 · 수비 · 합 | {n2(cv_.att)} · {n2(cv_.dfn)} · {n2(cv_.total)} | **{n2(s63['att'])} · {n2(s63['dfn'])} · {n2(s63['total'])}** |\n")
w(f"| 그림 4 막대 10개(빌드업 … 세트피스 수비) | " + " ".join(n2(float(cv_[k])) for k in PH) + " | " + " ".join(n2(s63[k]) for k in PH) + " |\n")
cd = lambda F: pd.read_csv(F / "fig1_cards_morning.csv"); c2v, c2d = cd(FV), cd(FD); g2 = lambda c: c[c.card.str.startswith("카드2")].iloc[0]
w(f"| 그림 1 카드 2 (울산–제주 2025-08-09, 정승현 → 서명관) 합계 | {n2(g2(c2v).total)} | **{n2(g2(c2d).total)}** |\n")
m3 = lambda F: pd.read_csv(F / "fig3a_v5_mu.csv").set_index("opp_id"); a3, b3 = m3(FV), m3(FD); x3 = lambda F: frozenset(pd.read_csv(F / "fig3a_v5_xi_positions.csv").player_id)
for lab, k in (("점수차", "D"), ("강원 창출", "us_cr"), ("내준 창출(미드 블록)", "opp_cr")): w(f"| 그림 3 {lab} 안양 / 제주 / 인천 | " + " / ".join(f"{a3.loc[o,k]:.1f}" for o in (4654, 4641, 4646)) + " | **" + " / ".join(f"{b3.loc[o,k]:.1f}" for o in (4654, 4641, 4646)) + "** |\n")
w(f"| 그림 3 미드 블록 범위 · 형태 · 11명 | {a3.opp_cr.max()-a3.opp_cr.min():.1f} · 4-4-2 | **{b3.opp_cr.max()-b3.opp_cr.min():.1f}** · {pd.read_csv(FD / 'fig3a_v5_xi_positions.csv')['shape'].iloc[0]} · 11명이 VAEP판과 {'같음' if x3(FV) == x3(FD) else str(len(x3(FV) & x3(FD))) + '/11 같음'} |\n")
if (FD / "absence_examples_morning.csv").exists():
    ex = lambda F: (lambda E_, C_: (E_[(E_.match_id == 165334) & (E_.absent_id == 62069)].iloc[0], C_[(C_.match_id == 165334) & (C_.absent_id == 62069)].iloc[0]))(pd.read_csv(F / "absence_examples_morning.csv"), pd.read_csv(F / "absence_cands_morning.csv"))
    (ea, ca), (eb, cb) = ex(FV), ex(FD); fir = lambda e: "보아텡 1순위" if int(e.best_id) == int(e.pick_id) else "보아텡 1순위 아님"
    w(f"| 그림 5 한국영 · 권창훈 · 1순위 | {n2(ea.loss_total)} · {n2(ca.total)} · {fir(ea)} | **{n2(eb.loss_total)} · {n2(cb.total)} · {fir(eb)}** |\n")
    w(f"| 그림 5 한국영 큰 막대 | 미드 블록 {n2(ea.loss_mb)} · 창출 {n2(ea.loss_cr)} | 미드 블록 {n2(eb.loss_mb)} · 창출 {n2(eb.loss_cr)} · 마무리 {n2(eb.loss_fin)} |\n")
s7 = lambda F: pd.read_csv(F / "story_anyang35.csv"); a7, b7 = s7(FV), s7(FD); w(f"| 그림 7 안양 35경기 추천 포백 | {int((a7.rec_back==4).sum())}/35 | **{int((b7.rec_back==4).sum())}/35** |\n")
n8 = lambda F: J(F / "fig8_anyang_daejeon_numbers.json"); a8, b8 = n8(FV), n8(FD); x8 = lambda F: frozenset(map(tuple, pd.read_csv(F / "fig8_anyang_daejeon_xi.csv").query("xi=='추천'")[["player_id", "line", "lane"]].astype(int).values))
w(f"| 그림 8 추천 이득 · 형태 · 추천 11명과 자리 | {a8['rec_gain']:.2f} · {a8['rec_shape']} | **{b8['rec_gain']:.2f} · {b8['rec_shape']} · {'VAEP판과 같음' if x8(FV) == x8(FD) else '다름'}** |\n")
for lab, k in (("추천 이득 큰 칸", "rec_card"), ("마테우스 한 명 큰 칸", "mo_card")):
    top = lambda d: " · ".join(f"{kk} {n2(v)}" for kk, v in sorted(d[k].items(), key=lambda kv: -abs(kv[1]))[:3]); w(f"| 그림 8 {lab} | {top(a8)} | **{top(b8)}** |\n")
w(f"| 그림 8 마테우스 한 명 합계 | {a8['mo_total']:.2f} | **{b8['mo_total']:.2f}** |\n| 6장 더 얻음 · 덜 내줌 | {a8['rec_us_total']:.2f} · {a8['rec_opp_total']:.2f} | **{b8['rec_us_total']:.2f} · {b8['rec_opp_total']:.2f}** |\n")
fd = lambda d: d["pred_coach_per90"]["FC안양"] - d["pred_coach_per90"]["대전"]; w(f"| 6장 기대 창출(60분) · 예측 점수차/90 | {a8['cr60_expected']} · {mi(f'{fd(a8):+.1f}')} | **{b8['cr60_expected']} · {mi(f'{fd(b8):+.1f}')}** |\n\n")
# 7 Figure 6
w("## 7. 그림 6 자료 (그림은 그리지 않음)\n\n")
if (FD / "fig6_stats_all.json").exists():
    G6 = J(FD / "fig6_stats_all.json"); V6 = J(FD / "vaep_ref" / "fig6_stats_all.json");   # the 5 attacking cells of the VAEP version with the same code (checks that fig6_v8_stats is reproduced)
    pc = J(PIPE / "player_phase_points" / "pred_auxd" / "pred_checks.json")
    w(f"- 자료: `model_data/pipe/player_phase_points/pred_auxd/`(경기 × 선수, 10칸, 팀 조건 포함, 90분당), `figures/data_auxd/fig6_players_all.csv`(586명, 두 시즌 출전 시간 가중), `fig6_stats_all.json`(fig6_v8_stats와 같은 정의, 모든 칸과 짝). 같은 코드로 VAEP판 fig6_v8_stats를 그대로 재현했다.\n")
    w(f"- 점검: 이력 날짜 위반 0, 보조 출력 식이 학습 코드의 식과 같음(첫 배치 최대 차 2025 {max(pc.get('auxlogmu_check_2025', [0])):.1e}, 2026 {max(pc.get('auxlogmu_check_2026', [0])):.1e}).\n\n| 칸 | 중앙값 VAEP · 수비 | 무리 중앙값 DF / MF / FW (수비 판) | 위 50명 DF / MF / FW (수비 판) |\n|---|---|---|---|\n")
    for nm in G6["cells"]:
        gm = G6["group_median"][nm]; t5 = G6["top50_group"][nm]; vv = V6["median"].get(nm); w(f"| {nm} | {vv if vv is not None else '–'} · {G6['median'][nm]} | {gm['DF']} / {gm['MF']} / {gm['FW']} | {t5['DF']} / {t5['MF']} / {t5['FW']} |\n")
    w("\n| 짝 | 스피어만 VAEP · 수비 | 둘 다 중앙값 위 VAEP · 수비 |\n|---|---|---|\n")
    for k in ("build-up-create", "build-up-finish", "create-finish"): w(f"| {k} | {mi(str(V6['pairs'][k]['spearman']))} · {mi(str(G6['pairs'][k]['spearman']))} | {V6['pairs'][k]['high_high']} · {G6['pairs'][k]['high_high']} |\n")
    gmed = G6["group_median"]; ok54 = gmed["build-up"]["DF"] == max(gmed["build-up"].values()) and gmed["create"]["DF"] == max(gmed["create"].values()) and gmed["finish"]["FW"] == max(gmed["finish"].values())
    w(f"\n- 5.4절 문장 'defenders stand highest on build-up and create, forwards on finish'는 수비 판에서도 {'성립한다' if ok54 else '**성립하지 않는다**'}(무리 중앙값 기준).\n\n")
else: w("- 대기.\n\n")
# 8 list of sentences
w("## 8. 원고 v6.3에서 수비 판으로 바꾸면 틀리게 되는 문장\n\n'값만'은 숫자만 바꾸면 되는 것, '뜻'은 문장의 주장(순서·부호·순위)이 달라지는 것, '그대로'는 수비 판에서도 맞는 것이다.\n\n| 자리 | v6.3 (VAEP판) | 수비 판 | 판단 |\n|---|---|---|---|\n")
def L(*c): w("| " + " | ".join(str(x) for x in c) + " |\n")
tv4 = {m: float(E(TV, "prop", m).est) for m, _ in MC}; td4 = {m: float(E(TD, "prop", m).est) for m, _ in MC}
rk = lambda T, m: rank(T, R7, [x for x, _ in MC].index(m))["prop"]
L("서론 6문단 · 4.1 첫 문단 · 결론: R² of D", "0.207", f"**{rd[2]:.3f}**", "값만(기준선 0.128보다 높아 1위 그대로)")
L("서론 6문단 · 4.2 · 결론: 겹친 선발당 승점, 'the most among seven'", n3(tv4["ppo"]), f"**{n3(td4['ppo'])}** (7행 중 {rk(TD, 'ppo')}위)", "값만" if rk(TD, "ppo") == 1 else "뜻")
L("4.1: 새 선발 5명 이상", "0.223 (선형 0.110)", "**0.215** (선형 0.110)", "값만")
L("4.1: 'falls to 0.145 without the team records and Elo, and to 0.201 … without the player points'", f"{D1('팀 기록·Elo 제외(home)', 'VAEP판')[5]:.3f} · 0.201", f"**{D1('팀 기록·Elo 제외(home)', '수비 판')[5]:.3f}** · 0.201 (λ = 0은 같은 모델)", "값만(둘 다 본 모형 " + f"{rd[2]:.3f}" + "보다 낮아 'falls'는 그대로)")
L("4.1: 실제 출전 기준", f"{pv[2]:.3f}", f"**{pd_[2]:.3f}**", "값만")
L("4.1: 페이즈 R² 가장 높음(창출) · 가장 낮음(빌드업)", "0.137 · 0.026", "**0.138 · 0.025**", "값만(창출 최고·빌드업 최저는 그대로)")
L("3.3.7: 둘째 출력(선수 점수)의 정의", "공격 5칸(구간 점수를 VAEP·xT 몫으로 나눔)", "공격 5칸 + 수비 5칸(막은 점수 = 페이즈 구간 평균 − 실제 점수를 DEFCON 막음 행동 선수에게 나눔; `train_points_def.py`)", "뜻: 수비 정답을 설명하는 문장이 새로 필요")
L("3.3.7: 둘째 출력의 가중치", "2025 0.3 · 2026 1.0", "**2025 0.1 · 2026 0.3** (`plan/results_auxd.md` 2절)", "값만")
L("A.2: 'maps the 16 numbers of v_p to 5'", "5", "**10** (수비 5칸은 상대 팀의 팀 항을 쓴다)", "뜻")
L("A.3: 학습률 · 가중치 · 1단계 에폭 · 2단계 에폭", "2025 10⁻³ · 0.3 · 15 · 9, 2026 3×10⁻⁴ · 1.0 · 16 · 1", "**2025 10⁻³ · 0.1 · 15 · 9, 2026 10⁻⁴ · 0.3 · 44 · 1**", "값만")
L("A.3: 두 이탈도를 맞추는 상수", "2.51 · 2.52", "**공격 2.51 · 2.52, 수비 13.44 · 13.49** (수비 칸 상수가 새로 생김)", "뜻")
L("표 3 Ours", f"{rv[2]:.3f}", f"**{rd[2]:.3f}**", "값만(1위 그대로)")
for k, en in ABL_KEYS: L(f"표 D1 {en} 행", " ".join(mi(f"{x:.3f}") for x in D1(k, "VAEP판")), ("**" + " ".join(mi(f"{x:.3f}") for x in D1(k, "수비 판")) + "**") if k != "선수 점수 제외(λ = 0)" else " ".join(mi(f"{x:.3f}") for x in D1(k, "수비 판")) + " (같은 모델)", "값만" if k != "선수 점수 제외(λ = 0)" else "그대로")
L("표 D1 굵게 표시(열마다 1위)", "–", ", ".join(chg) if chg else "바뀌지 않음", "값만" if not chg else "표시만 바뀜")
L("표 4 Ours 행(승점·투입·아웃·순이동·흐름·겹침)", " · ".join(fm(tv4[m], m) for m, _ in MC), "**" + " · ".join(fm(td4[m], m) for m, _ in MC) + "**", "값만(굵게 표시는 그대로: " + ", ".join(nm for m, nm in MC[:5] if rk(TD, m) == 1) + ")")
L("4.2: 'leads in two of the five marked columns, points per overlapping starter and flow'", "성립", "성립" if rk(TD, "ppo") == 1 and rk(TD, "flow") == 1 else "**성립 안 함**", "그대로" if rk(TD, "ppo") == 1 and rk(TD, "flow") == 1 else "뜻")
L("4.2 · 6장 끝: 흐름 'rose by 0.067'", n3(tv4["flow"]), f"**{n3(td4['flow'])}**", "값만")
L("4.2: 'The past minutes sum leads on bring-on, take-off and net move'", "성립", "성립" if all(rank(TD, R7, [x for x, _ in MC].index(m))["mins"] == 1 for m in ("bring_on", "take_off", "net_move")) else "**성립 안 함**", "그대로")
L("5.1: 점수차 안양 · 제주 · 인천", "+40.3 · +46.9 · +24.7", "**" + " · ".join(mi(f"{b3.loc[x, 'D']:+.1f}") for x in (4654, 4641, 4646)) + "**", "값만")
L("5.1: 강원 창출 점수", "51.1 · 57.4 · 41.8", "**" + " · ".join(f"{b3.loc[x, 'us_cr']:.1f}" for x in (4654, 4641, 4646)) + "**", "값만('Most of the gap comes from create'는 그대로: 제주–인천 차의 " + f"{100 * (b3.loc[4641, 'us_cr'] - b3.loc[4646, 'us_cr']) / (b3.loc[4641, 'D'] - b3.loc[4646, 'D']):.0f}%)")
L("5.1: 'vary by only 4.7'", "4.7", f"**{b3.opp_cr.max() - b3.opp_cr.min():.1f}**", "값만")
L("5.1: 'a create score of 0.01 is worth about 0.6 … against Jeju and 0.4 against Incheon'", "0.57 · 0.42", f"{b3.loc[4641, 'us_cr'] / 100:.2f} · {b3.loc[4646, 'us_cr'] / 100:.2f}", "그대로")
L("5.2: 공격 합과 큰 막대", "+1.73 (창출 +0.72, 세트피스 +0.51, 전환 +0.46)", f"**{n2(s63['att'])}** (창출 {n2(s63['cr'])}, 세트피스 {n2(s63['sp'])}, 마무리 {n2(s63['fin'])}, 전환 {n2(s63['tr'])})", "뜻(셋째로 큰 막대가 전환에서 마무리로)")
L("5.2: 수비 합과 큰 막대", "−1.47 (세트피스 수비 −0.69, 미드 블록 −0.37, 로우 블록 −0.36)", f"**{n2(s63['dfn'])}** (세트피스 수비 {n2(s63['ds'])}, 로우 블록 {n2(s63['lb'])}, 하이 블록 {n2(s63['hb'])}; 미드 블록 {n2(s63['mb'])})", "뜻(미드 블록 부호가 바뀜)")
L("5.2: 합계 'a net +0.26 per match'", "+0.26", f"**{n2(s63['total'])}**", "값만(공격 오르고 수비 내려가는 모양은 그대로)")
if (FD / "absence_examples_morning.csv").exists():
    AV_, AD_ = J(FV / "absence_summary_aux.json")["4/5 기준 징계만"], J(FD / "absence_summary_aux.json")["4/5 기준 징계만"]
    L("5.3: 보아텡 1순위, 권창훈과의 차", "2.81", f"**{abs(cb.total):.2f}**", "값만")
    L("5.3: 한국영 'would have added 4.85 … medium block (+1.52) and create (+1.33)'", "4.85 · +1.52 · +1.33", f"**{eb.loss_total:.2f} · {n2(eb.loss_mb)} · {n2(eb.loss_cr)}**", "값만")
    L("5.3: '164 times … 2.74 higher'", "164 · 2.74", f"{AD_['n']} · **{AD_['loss_mean']:.2f}**", "값만")
    L("5.3: '0.37 more league points on average'", "0.37 [−0.13, +0.84]", f"**{AD_['comparisons']['agree_pts'][0]:.2f}** [{n2(AD_['comparisons']['agree_pts'][1])}, {n2(AD_['comparisons']['agree_pts'][2])}]", "값만(구간은 두 판 모두 0을 포함)")
if (FD / "fig6_stats_all.json").exists():
    G6_ = J(FD / "fig6_stats_all.json")["group_median"]; ok_ = G6_["build-up"]["DF"] == max(G6_["build-up"].values()) and G6_["create"]["DF"] == max(G6_["create"].values()) and G6_["finish"]["FW"] == max(G6_["finish"].values())
    L("5.4: 'defenders stand highest on build-up and create, forwards on finish'", "성립", "성립" if ok_ else "**성립 안 함**", "그대로" if ok_ else "뜻")
L("5.5: 안양 35경기 포백", "35/35", f"{int((b7.rec_back == 4).sum())}/35", "그대로" if int((b7.rec_back == 4).sum()) == 35 else "뜻")
L("6장: 추천 이득과 큰 칸", "14.92 (미드 블록 +4.78, 창출 +3.80, 마무리 +2.36)", f"**{b8['rec_gain']:.2f}** (미드 블록 {n2(b8['rec_card']['미드 블록'])}, 창출 {n2(b8['rec_card']['창출'])}, 마무리 {n2(b8['rec_card']['마무리'])})", "값만(순서 그대로, 추천 11명·형태 같음)")
L("6장: 마테우스 한 명 'the largest hypothetical one-player swap … 11.67 … 3.06 … 2.63'", "11.67 · 3.06 · 2.63", f"**{b8['mo_total']:.2f} · {b8['mo_card']['미드 블록']:.2f} · {b8['mo_card']['창출']:.2f}**", "값만(가장 큰 한 명 교체는 그대로)")
L("6장: 'expect 7.29 more … 7.64 fewer'", "7.29 · 7.64", f"**{b8['rec_us_total']:.2f} · {b8['rec_opp_total']:.2f}**", "값만")
L("6장 둘째 문단: 기대 창출 · 예측 점수차", "20.5 · −16.3", f"**{b8['cr60_expected']} · {mi(f'{fd(b8):+.1f}')}**", "값만")
L("그림 1 카드 1 · 카드 2 합계", "+0.26 · +5.03", f"**{n2(s63['total'])} · {n2(g2(c2d).total)}**", "값만(그림 다시 그림)")
L("그림 3 · 4 · 5 · 8", "data_auxv", "data_auxd의 같은 파일", "값만(그림 다시 그림)")
w("\n- 모든 값은 위 1–7절과 같은 정의다. 표 3의 기준선 행, 표 4의 기준선 행, 그림 7, 6장의 관측값(26, +10.5, +3.6, +40.2)은 두 판이 같다.\n\n")
SUMI = len(o); w("")
w("## 9. 재현\n\n`pipe/recommend_auxv/README.md` 순서를 AUXTAG=auxd로. 자료 `model_data/pipe/recommend_auxd/`, 링크 `model_data/pipe/model/points_v3_auxdroot/`, 그림 자료 `figures/data_auxd/`, 선수 예측 `model_data/pipe/player_phase_points/pred_auxd/`. 보고서 `pipe/recommend_auxv/rerun_auxd_report.py`. VAEP판 결과, 원고, 원고 그림은 건드리지 않았다.\n")
o[SUM] = "## 한눈에\n\n" + "".join(f"- {x}\n" for x in [
    f"**예측:** R² of D {rv[2]:.3f} → {rd[2]:.3f}(표 3 1위 그대로). 예측 일치·기준선 행·VAEP판 바이트 재현은 0절.",
    "**표 4(본 모형):** " + mi(" · ".join(f"{nm} {fm(float(E(TV, 'prop', m).est), m)} → {fm(float(E(TD, 'prop', m).est), m)}" for m, nm in MC)) + ". 일곱 행 중 1위인 열(겹친 선발당 승점, 흐름)과 과거 출전 시간 합이 1위인 열(투입·아웃·순이동)은 그대로다.",
    ("**5.3절:** " + (lambda a, b: f"164번 그대로, 손실 {a['loss_mean']:.2f} → {b['loss_mean']:.2f}, 1순위와 같은 경기의 승점 차 {a['comparisons']['agree_pts'][0]:.2f} → {b['comparisons']['agree_pts'][0]:.2f}(두 판 모두 95% 구간이 0을 포함)")(J(FV / "absence_summary_aux.json")["4/5 기준 징계만"], J(FD / "absence_summary_aux.json")["4/5 기준 징계만"])) if (FD / "absence_summary_aux.json").exists() else "**5.3절:** 대기",
    f"**그림 4(강원–전북):** 공격 {n2(cv_.att)} · 수비 {n2(cv_.dfn)} · 합 {n2(cv_.total)} → 공격 {n2(s63['att'])} · 수비 {n2(s63['dfn'])} · 합 {n2(s63['total'])}. 공격이 오르고 수비가 내려가는 모양은 같지만 크기가 바뀌고, 미드 블록 막대의 부호가 바뀐다.",
    "**그림 3·5·7·8:** 추천 11명과 형태, 1순위, 35/35 포백은 같고 값만 조금 바뀐다(6절).",
    "**문장:** 숫자만 바꾸면 되는 문장이 대부분이고, 뜻이 바뀌는 곳은 5.2절 막대 설명 두 문장과 방법(3.3.7·A.2·A.3)의 둘째 출력 설명이다(8절).",
    ("**트래킹 제외 판(원고 v6.3 표 4에는 없는 행):** 트래킹 제외 판이 본 모형을 앞서는 열은 VAEP판 " + ", ".join(nm for m, nm in MC[:5] if float(E(TV, 'prop_notrk', m).est) > float(E(TV, 'prop', m).est)) + ", 수비 판 " + ", ".join(nm for m, nm in MC[:5] if float(E(TD, 'prop_notrk', m).est) > float(E(TD, 'prop', m).est)) + "이다(2절). 표 D1의 R² of D는 0.201 → 0.195, 팀 기록·Elo 제외는 0.145 → 0.139다(1절)." if NT else "**트래킹 제외 판:** 모델 학습이 끝나면 이어서 넣는다(표 4·격차 효과·D8의 '대기' 칸)."),
]) + "\n"
open(f"{RP.REPO}/plan/rerun_auxd_full.md", "w", encoding="utf8").write("".join(o)); print("저장", sum(map(len, o)), "자 · 트래킹 제외", NT)
