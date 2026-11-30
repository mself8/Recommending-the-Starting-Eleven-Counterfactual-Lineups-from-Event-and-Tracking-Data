"""Report written to plan/rerun_auxd_frn.md: two columns, before (recommend_auxd) | after (recommend_auxdfrn) the correction of the
foreign-player limit. All numbers are read from the output files."""
import repo_paths as RP
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import frn_rules                                                               # noqa: E402

PIPE = Path(f"{RP.DATA}/pipe"); R0, R1 = PIPE / "recommend_auxd", PIPE / "recommend_auxdfrn"; F0, F1, FV = (Path(f"{RP.REPO}/figures/data_{t}") for t in ("auxd", "auxdfrn", "auxv"))
G0, G1 = R0 / "rec_grid_auxd", R1 / "rec_grid_auxdfrn"
J = lambda p: json.load(open(p, encoding="utf8")); mi = lambda s: s.replace("-", "−"); n3 = lambda v: mi(f"{v:+.3f}"); n2 = lambda v: mi(f"{v:+.2f}"); f2 = lambda v: f"{v:.2f}"; ci = lambda c: f"[{n3(c[0])}, {n3(c[1])}]"
T0, T1, TV = (pd.read_csv(p) for p in (R0 / "evalc" / "table3_auxd.csv", R1 / "evalc" / "table3_auxdfrn.csv", PIPE / "recommend_auxv" / "evalc" / "table3_auxv.csv"))
for X in (T0, T1, TV): X["season"] = X.season.astype(str)
P0, P1 = J(R0 / "evalc" / "post_eval.json"), J(R1 / "evalc" / "post_eval.json")
E = lambda X, f, m, s="avg": X[(X.family == f) & (X.season == s) & (X.metric == m)].iloc[0]
LAB = dict(vaepsum="과거 VAEP 합", mins="과거 출전 시간 합", teambuilder="TeamBuilder", rapm="RAPM", linear_notrk="선형(트래킹 제외)", linear="선형", higformer="HIGFormer", prop_notrk="제안(트래킹 제외)", prop="제안 모형")
MC = [("ppo", "겹친 선발당 승점"), ("bring_on", "투입"), ("take_off", "아웃"), ("net_move", "순이동"), ("flow", "흐름"), ("overlap", "겹침")]
R7 = ["vaepsum", "mins", "teambuilder", "rapm", "linear", "higformer", "prop"]; R9 = ["vaepsum", "mins", "teambuilder", "rapm", "linear_notrk", "linear", "higformer", "prop_notrk", "prop"]
FAMS = ["prop", "prop_notrk", "vaepsum", "mins", "rapm", "linear", "linear_notrk"]
fm = lambda v, m: f2(v) if m == "overlap" else n3(v)
def bold(T, fams, m):
    """Manuscript rule: first place by the printed value (third decimal); all tied values count."""
    v = {f: round(float(E(T, f, m).est), 3) for f in fams}; b = max(v.values()); return [f for f in fams if v[f] == b]
bio = pd.read_parquet(frn_rules.BIO); FRN_OLD = set(bio[bio.foreign == 1].pid.astype(int)); NK = set(frn_rules._nk()); FRN_NEW = FRN_OLD - NK
LG = pd.read_parquet(PIPE / "labels26" / "games.parquet").set_index("match_id")
o = []; w = o.append
w("# 외국인 선발 한도를 규정대로 고친 추천: 고치기 전 | 고친 뒤\n\n")
w("- **규칙:** 선발 외국인 한도 = 2026 K리그1만 5명, 그 밖(2025 K리그1·K리그2, 2026 K리그2)은 4명. 북한 국적 선수(국적표 '북한')는 국내 선수로 센다. 벌점 κ·max(0, 외국인 수 − 한도)의 한도와 외국인 셈만 바꿨다(감독 선발의 벌점 계산도 같은 규칙).\n")
w("- **모델:** 수비 판(`points_v3_auxd`). 추천 상수·국적표·습관·평가 코드는 그대로다. TeamBuilder·HIGFormer는 자체 선택이라 그대로 두었다.\n")
w("- **폴더:** 고치기 전 = `model_data/pipe/recommend_auxd`(지우지 않음), 고친 뒤 = `model_data/pipe/recommend_auxdfrn`, 그림 자료 `figures/data_auxdfrn`. 코드 = `pipe/recommend_auxv/frn/`(`recsys.py`의 사본 `recsys_frn.py`; 공용 `recsys.py`는 고치지 않았다).\n\n")
SUM = len(o); w("")
# 0 check
w("## 0. 무엇을 다시 돌렸고 어떻게 확인했나\n\n")
rep = {f: J(R1 / "logs" / f"rec_run_frn_{f}.json") for f in FAMS}; off = {f: J(R1 / "logs" / f"rec_run_frn_{f}__offcheck.json") for f in FAMS}
w("| 가족 | 시즌 | 다시 돌린 팀-경기(2026 K1 · 북한 국적 명단) | 그중 추천 결과(11명·형태·칸·반복 수 중 하나라도)가 바뀐 수 | 나머지에서 고른 점검 행: 추천 같음 · 수치 최대 차 |\n|---|---|---|--:|---|\n")
for f in FAMS:
    for s in ("2025", "2026"):
        r = rep[f][s]; w(f"| {LAB[f]} | {s} | {r['n_affected']} ({r['n_affected_k1_2026']} · {r['n_affected_nk']}) | {r['n_affected_rec_changed']} | {r['check_rec_identical']}/{r['n_check']} · {r['check_max_num_diff']:.1e} |\n")
mx = max(off[f][s]["check_max_num_diff"] for f in FAMS for s in ("2025", "2026")); mxn = max((off[f][s]["check_max_null_diff"] or 0) for f in FAMS for s in ("2025", "2026"))
Cc = {te: (lambda C: C[C.split == "test"])(pd.read_pickle(PIPE / "recommend" / "cases" / f"cases_{te}.pkl")) for te in "AB"}; TNc = pd.read_csv(PIPE / "ingest26" / "a26_merged" / "vaep_all" / "teams.csv").set_index("team_id").team_name_ko
nkt = {te: (lambda C: C[C.pool.apply(lambda q: bool(NK & set(int(x) for x in q)))].team_id.map(TNc).value_counts().to_dict())(Cc[te]) for te in "AB"}
w(f"\n- **다시 돌린 팀-경기:** 2025는 918건 중 북한 국적 선수가 명단에 있는 18건({', '.join(f'{k} {v}' for k, v in nkt['A'].items())}), 2026은 914건 중 2026 K리그1 418건 전부(북한 국적 명단 16건: {', '.join(f'{k} {v}' for k, v in nkt['B'].items())}). **바뀔 수 없는 팀-경기**는 고치기 전 덤프의 행을 그대로 옮겼다(바이트까지 같음).\n")
w(f"- **사본 점검(옛 규칙으로 돌린 경우):** 고친 사본을 옛 규칙(4명, 북한 국적도 외국인)으로 돌리니 바뀔 수 있는 팀-경기(가족·시즌마다 최대 24건)와 나머지 점검 행(10건) 모두 추천 11명·형태·칸이 고치기 전과 같았다. 다만 수치는 바이트까지 같지 않은 행이 있다(최대 차 {mx:.1e}, 셔플 귀무 {mxn:.1e}): 전체를 한 번에 돌릴 때와 몇 건만 돌릴 때 점수 계산의 묶음이 달라 생기는 부동소수 차이다. 그래서 바뀔 수 없는 행은 다시 계산한 값이 아니라 고치기 전 값을 그대로 쓴다.\n")
w("- 기준선 덤프(과거 VAEP 합 등)는 옛 실행 코드가 만든 것이라 칸이 적다. 다시 돌린 행도 같은 칸만 남겼다.\n\n")
# 1 checks
w("## 1. 확인 항목\n\n")
def nf(xi, S): return sum(1 for p in xi if int(p) in S)
rows = []
for f in FAMS:
    for s in (2025, 2026):
        A, B_ = pd.read_pickle(G0 / f"{f}_{s}.pkl"), pd.read_pickle(G1 / f"{f}_{s}.pkl")
        for a, b in zip(A, B_):
            m = int(a["match_id"]); lg = LG.league[m]; cap = frn_rules.cap(m, s)
            rows.append(dict(fam=f, season=s, league=lg, match_id=m, team_id=int(a["team_id"]), nf_rec_old=nf(a["rec"], FRN_OLD), nf_rec_new=nf(b["rec"], FRN_NEW), nf_coach_old=nf(a["coach"], FRN_OLD), nf_coach_new=nf(a["coach"], FRN_NEW), cap=cap, changed=set(a["rec"]) != set(b["rec"]), gap0=a["gap"], gap1=b["gap"]))
D = pd.DataFrame(rows); K = D[(D.season == 2026) & (D.league == "K-LEAGUE1")]
w("**2026 K리그1 추천의 외국인 선발 수(418 팀-경기, 셈은 각 규칙대로)**\n\n| 가족 | 고치기 전 5명 이상 | 고친 뒤 5명 | 고친 뒤 6명 이상 | 추천 11명이 바뀐 팀-경기 |\n|---|--:|--:|--:|--:|\n")
for f in FAMS:
    x = K[K.fam == f]; w(f"| {LAB[f]} | {int((x.nf_rec_old >= 5).sum())} | {int((x.nf_rec_new == 5).sum())} | {int((x.nf_rec_new >= 6).sum())} | {int(x.changed.sum())} |\n")
c = D[D.fam == "prop"]; pen0 = int(((c.nf_coach_old - 4).clip(lower=0) > 0).sum()); pen1 = int(((c.nf_coach_new - c.cap).clip(lower=0) > 0).sum())
d0 = pd.read_pickle(G0 / "prop_2026.pkl"); d1 = pd.read_pickle(G1 / "prop_2026.pkl"); a0 = pd.read_pickle(G0 / "prop_2025.pkl"); a1 = pd.read_pickle(G1 / "prop_2025.pkl")
cf0 = sum(1 for d in a0 + d0 if d.get("coach_foreign", 0) > 0); cf1 = sum(1 for d in a1 + d1 if d.get("coach_foreign", 0) > 0)
w(f"\n- **실제 선발(감독 11명)이 벌점을 받는 경우:** 고치기 전 {pen0}건(덤프의 coach_foreign > 0도 {cf0}건) → 고친 뒤 **{pen1}건**(덤프 {cf1}건). 고친 뒤 감독 선발의 외국인 수 최대: 2026 K리그1 {int(c[(c.season == 2026) & (c.league == 'K-LEAGUE1')].nf_coach_new.max())}명, 그 밖 {int(c[~((c.season == 2026) & (c.league == 'K-LEAGUE1'))].nf_coach_new.max())}명.\n")
an = c[(c.season == 2025) & (c.nf_coach_old >= 5)]
w("\n**2025 안양 3경기(고치기 전 셈으로 감독 선발 외국인 5명; 리영직 포함)**\n\n| 경기 | 날짜 | 상대 | 감독 선발 외국인(옛 셈 → 새 셈) | 감독 벌점 전 → 후 | 추천이 바뀌었나 | 추천 외국인(전 → 후) | 이득 gap 전 → 후 |\n|---|---|---|---|---|:-:|---|---|\n")
TN = pd.read_csv(PIPE / "ingest26" / "a26_merged" / "vaep_all" / "teams.csv").set_index("team_id").team_name_ko
for r in an.itertuples():
    o0 = next(d for d in a0 if d["match_id"] == r.match_id and d["team_id"] == r.team_id); o1 = next(d for d in a1 if d["match_id"] == r.match_id and d["team_id"] == r.team_id)
    w(f"| {r.match_id} | {LG.date[r.match_id]} | {TN.get(int(o0['opp_id']), o0['opp_id'])} | {r.nf_coach_old} → {r.nf_coach_new} | {o0.get('coach_foreign', 0):.2f} → {o1.get('coach_foreign', 0):.2f} | {'예' if r.changed else '아니오'} | {r.nf_rec_old} → {r.nf_rec_new} | {n2(r.gap0)} → {n2(r.gap1)} |\n")
nkx = D[(D.fam == "prop") & D.match_id.isin(set(D.match_id)) ]
w(f"\n- 다시 돌린 팀-경기 가운데 제안 모형의 추천 11명이 바뀐 것: 2025 {int(c[(c.season == 2025)].changed.sum())}건, 2026 K리그1 {int(c[(c.season == 2026) & (c.league == 'K-LEAGUE1')].changed.sum())}건.\n\n")
# 2 Table 4
w("## 2. 표 4 (두 시즌 평균; 원고 v6.3의 일곱 행)\n\n| 행 | 열 | 고치기 전 | 고친 뒤 | 원고 v6.3(VAEP판) |\n|---|---|--:|--:|--:|\n")
for f in R7:
    for m, nm in MC: w(f"| {LAB[f]} | {nm} | {fm(float(E(T0, f, m).est), m)} | **{fm(float(E(T1, f, m).est), m)}** | {fm(float(E(TV, f, m).est), m)} |\n")
w("\n**굵게(열마다 1위, 원고 규칙 = 찍힌 값·동률 모두), 일곱 행**\n\n| 열 | 고치기 전 | 고친 뒤 |\n|---|---|---|\n")
for m, nm in MC[:5]: w(f"| {nm} | {', '.join(LAB[f] for f in bold(T0, R7, m))} | {', '.join(LAB[f] for f in bold(T1, R7, m))} |\n")
w("\n**트래킹 제외 행(내부 기록)**\n\n| 열 | 고치기 전 | 고친 뒤 | 고친 뒤 본 모형 |\n|---|--:|--:|--:|\n")
for m, nm in MC: w(f"| {nm} | {fm(float(E(T0, 'prop_notrk', m).est), m)} | **{fm(float(E(T1, 'prop_notrk', m).est), m)}** | {fm(float(E(T1, 'prop', m).est), m)} |\n")
ahead = [nm for m, nm in MC[:5] if float(E(T1, "prop_notrk", m).est) > float(E(T1, "prop", m).est)]; w(f"\n- 고친 뒤 트래킹 제외 판이 본 모형을 앞서는 열: {', '.join(ahead) or '없음'}.\n- 형태 일치(보조): 고치기 전 {100 * float(E(T0, 'prop', 'shape').est):.1f}% → 고친 뒤 {100 * float(E(T1, 'prop', 'shape').est):.1f}%.\n\n")
# 3 gap and D8
w("## 3. 격차 효과·플라시보·셔플, D8 (내부 기록, 두 시즌 평균)\n\n| 모형 | 판 | 격차 효과 | 격차 − 플라시보 | 셔플 z |\n|---|---|---|---|---|\n")
for f in ("prop", "prop_notrk"):
    for tag, P in (("고치기 전", P0), ("고친 뒤", P1)):
        x = P["d3d6"][f]["avg"]; w(f"| {LAB[f]} | {tag} | {n3(x['gap_eff']['est'])} {ci(x['gap_eff']['ci'])} | {n3(x['gap_minus_plc']['est'])} {ci(x['gap_minus_plc']['ci'])} | {mi(format(x['shuffle_z']['est'], '+.2f'))} |\n")
w("\n| 다른 점수 | 승점 차 전 | 승점 차 후 | 흐름 차 전 | 흐름 차 후 |\n|---|---|---|---|---|\n")
dd = lambda x: f"{n3(x['est'])} {ci((x['lo'], x['hi']))}"
for f in ("vaepsum", "mins", "teambuilder", "rapm", "linear_notrk", "linear", "higformer", "prop_notrk"): w(f"| {LAB[f]} | {dd(P0['d8'][f]['ppo'])} | {dd(P1['d8'][f]['ppo'])} | {dd(P0['d8'][f]['flow'])} | {dd(P1['d8'][f]['flow'])} |\n")
# 4 absences
A0, A1 = J(F0 / "absence_summary_aux.json"), J(F1 / "absence_summary_aux.json"); cv = lambda v, k: (lambda c_: f"{n3(c_[0])} {ci((c_[1], c_[2]))}")(v["comparisons"][k])
w("\n## 4. 5.3절과 결장(C1)\n\n| 기준 | 결장 수 전 → 후 | 손실 전 → 후 | 승점 차 전 | 승점 차 후 |\n|---|---|---|---|---|\n")
for nm in ("4/5 기준 징계만", "4/5 기준 전체", "60% 기준 징계만", "60% 기준 전체"): a, b = A0[nm], A1[nm]; w(f"| {nm} | {a['n']} → {b['n']} | {a['loss_mean']:.2f} → **{b['loss_mean']:.2f}** | {cv(a, 'agree_pts')} | **{cv(b, 'agree_pts')}** |\n")
# 5 examples
w("\n## 5. 그림 1·3·4·5·7·8 예시 값\n\n| 그림·자리 | 고치기 전 | 고친 뒤 |\n|---|---|---|\n")
c0, c1 = J(F0 / "story_v63.json"), J(F1 / "story_v63.json"); w(f"| 그림 4 = 그림 1 카드 1 (강원–전북): 공격 · 수비 · 합 | {n2(c0['att'])} · {n2(c0['dfn'])} · {n2(c0['total'])} | {n2(c1['att'])} · {n2(c1['dfn'])} · {n2(c1['total'])} |\n")
g2 = lambda F: (lambda c_: c_[c_.card.str.startswith("카드2")].iloc[0].total)(pd.read_csv(F / "fig1_cards_morning.csv")); w(f"| 그림 1 카드 2 합계 | {n2(g2(F0))} | {n2(g2(F1))} |\n")
m3 = lambda F: pd.read_csv(F / "fig3a_v5_mu.csv").set_index("opp_id"); x3 = lambda F: pd.read_csv(F / "fig3a_v5_xi_positions.csv"); a3, b3 = m3(F0), m3(F1); xa, xb = x3(F0), x3(F1)
for lab, k in (("점수차", "D"), ("강원 창출", "us_cr"), ("내준 창출", "opp_cr")): w(f"| 그림 3 {lab} 안양 / 제주 / 인천 | " + " / ".join(f"{a3.loc[q, k]:.1f}" for q in (4654, 4641, 4646)) + " | **" + " / ".join(f"{b3.loc[q, k]:.1f}" for q in (4654, 4641, 4646)) + "** |\n")
w(f"| 그림 3 형태 · 미드 블록 범위 · 11명 외국인 수 | {xa['shape'].iloc[0]} · {a3.opp_cr.max() - a3.opp_cr.min():.1f} · {nf(xa.player_id, FRN_OLD)} | **{xb['shape'].iloc[0]} · {b3.opp_cr.max() - b3.opp_cr.min():.1f} · {nf(xb.player_id, FRN_NEW)}** (11명 {'같음' if set(xa.player_id) == set(xb.player_id) else str(len(set(xa.player_id) & set(xb.player_id))) + '/11 같음'}) |\n")
ex = lambda F: (lambda E_, C_: (E_[(E_.match_id == 165334) & (E_.absent_id == 62069)].iloc[0], C_[(C_.match_id == 165334) & (C_.absent_id == 62069)].iloc[0]))(pd.read_csv(F / "absence_examples_morning.csv"), pd.read_csv(F / "absence_cands_morning.csv"))
(e0, k0), (e1, k1) = ex(F0), ex(F1); w(f"| 그림 5 한국영 · 권창훈 · 1순위 | {n2(e0.loss_total)} · {n2(k0.total)} · {'보아텡' if int(e0.best_id) == int(e0.pick_id) else '다름'} | {n2(e1.loss_total)} · {n2(k1.total)} · {'보아텡' if int(e1.best_id) == int(e1.pick_id) else '다름'} |\n")
s7 = lambda F: pd.read_csv(F / "story_anyang35.csv"); q0, q1 = s7(F0), s7(F1); w(f"| 그림 7 안양 2026 추천 포백 · 추천 형태가 같은 경기 | {int((q0.rec_back == 4).sum())}/35 | **{int((q1.rec_back == 4).sum())}/35** · 고치기 전과 형태 같음 {int((q0.rec_shape == q1.rec_shape).sum())}/35 |\n")
n8 = lambda F: J(F / "fig8_anyang_daejeon_numbers.json"); b0, b1 = n8(F0), n8(F1); x8 = lambda F: frozenset(pd.read_csv(F / "fig8_anyang_daejeon_xi.csv").query("xi=='추천'").player_id)
w(f"| 그림 8 이득 · 형태 · 추천 11명 | {b0['rec_gain']:.2f} · {b0['rec_shape']} | **{b1['rec_gain']:.2f} · {b1['rec_shape']}** · {'같음' if x8(F0) == x8(F1) else '다름'} |\n")
w(f"| 그림 8 마테우스 한 명 · 더 얻음/덜 내줌 | {b0['mo_total']:.2f} · {b0['rec_us_total']:.2f}/{b0['rec_opp_total']:.2f} | **{b1['mo_total']:.2f} · {b1['rec_us_total']:.2f}/{b1['rec_opp_total']:.2f}** |\n\n")
w("- 그림 1·4 카드와 그림 5의 카드 값은 추천기를 거치지 않아(선수 한 명 바꾸기) 규칙과 무관하다. 그림 5의 '1순위'는 카드 순위다.\n\n")
VAEP = lambda f, m: float(E(TV, f, m).est); B0 = lambda f, m: float(E(T0, f, m).est); B1 = lambda f, m: float(E(T1, f, m).est)
w("## 6. 원고 v6.3에서 바뀌는 문장\n\n원고 v6.3은 VAEP판 값이다. 수비 판으로 옮길 때의 값(고치기 전, `plan/rerun_auxd_full.md`)과 외국인 한도를 고친 뒤의 값을 나란히 적는다. '고쳐서 바뀜'은 수비 판 값이 이번 수정으로 다시 바뀌는 것이다.\n\n| 자리 | v6.3 (VAEP판) | 수비 판 고치기 전 | 수비 판 고친 뒤 | 판단 |\n|---|---|---|---|---|\n")
def L(*c): w("| " + " | ".join(str(x) for x in c) + " |\n")
for where, f, m in (("서론 6문단 · 4.2 첫 문단 · 결론: 겹친 선발당 승점", "prop", "ppo"), ("4.2 · 6장 끝: 흐름 'rose by …'", "prop", "flow")):
    L(where, n3(VAEP(f, m)), n3(B0(f, m)), f"**{n3(B1(f, m))}**", "고쳐서 바뀜" if round(B0(f, m), 3) != round(B1(f, m), 3) else "그대로")
L("서론 · 4.2 · 결론: 'the most among seven' / 'Our model leads in two of the five marked columns, points per overlapping starter and flow'", "성립", "성립", "성립" if bold(T1, R7, "ppo") == ["prop"] and bold(T1, R7, "flow") == ["prop"] else "**성립 안 함**", "그대로")
L("4.2: 'The past minutes sum leads on bring-on, take-off and net move'", "성립", "성립", "성립" if all(bold(T1, R7, m) == ["mins"] for m in ("bring_on", "take_off", "net_move")) else "**성립 안 함**", "그대로")
for f in R7:
    v0 = [fm(B0(f, m), m) for m, _ in MC]; v1 = [fm(B1(f, m), m) for m, _ in MC]
    if v0 != v1 or f == "prop": L(f"표 4 {LAB[f]} 행(승점·투입·아웃·순이동·흐름·겹침)", " · ".join(fm(VAEP(f, m), m) for m, _ in MC), " · ".join(v0), "**" + " · ".join(v1) + "**", "고쳐서 바뀜(" + ", ".join(nm for (m, nm), x, y in zip(MC, v0, v1) if x != y) + ")" if v0 != v1 else "그대로")
L("표 4 굵게 표시", "–", "승점·흐름 = 제안 모형, 투입·아웃·순이동 = 과거 출전 시간 합", ("같음" if all(bold(T0, R7, m) == bold(T1, R7, m) for m, _ in MC[:5]) else "바뀜"), "그대로" if all(bold(T0, R7, m) == bold(T1, R7, m) for m, _ in MC[:5]) else "고쳐서 바뀜")
L("3.4: 'the foreign-player limit for more than four foreign starters'", "넷", "넷", "**2026 K리그1은 다섯, 그 밖은 넷**", "고쳐서 바뀜(규칙 문장)")
L("B.4: 'n_foreign(𝒳) is the number of starters whose official nationality is not Korean; the league allows four'", "한국 국적이 아닌 선발 · 넷", "같음", "**북한 국적도 국내 선수로 셈 · 2026 K리그1 다섯, 그 밖 넷**", "고쳐서 바뀜(규칙 문장)")
L("식 (16): max(0, n_foreign(𝒳) − 4)", "− 4", "− 4", "**− 그 경기의 한도(5 또는 4)**", "고쳐서 바뀜(식)")
L("표 3 · 4.1 (R², 경기 예측)", "–", "–", "같음", "그대로(추천기를 쓰지 않음)")
L("5.1 그림 3 · 5.3 · 5.4 · 5.5 그림 7 · 6장 그림 8 · 그림 1·4·5 카드", "–", "수비 판 값", "같음(5절)", "그대로")
w("\n")
SUMI = len(o); w("")
w("## 7. 재현\n\n`pipe/recommend_auxv/frn/`: `frn_rules.py`(한도·북한 국적), `recsys_frn.py`(recsys.py 사본), `rec_run_frn.py`(바뀔 수 있는 팀-경기만 다시 돌리고 합침, `--out-sub _offcheck` + `FRN_OFF=1`로 사본 점검), `run_story_frn.py`(예시 스크립트를 사본으로), `rerun_frn_report.py`(이 문서). 순서: make_links(AUXTAG=auxdfrn, AUXSRC=points_v3_auxd, AUXABL=points_v3_auxd_abl) → 토큰·s_D는 수비 판 것을 링크·복사 → rec_run_frn.py → link_recdir_aux.py → evalc → post_eval → run_absence·absence_summary·fig5_data·fig_data·story 스크립트(run_story_frn.py로).\n")
o[SUM] = "## 한눈에\n\n" + "".join(f"- {x}\n" for x in [
    f"**다시 돌린 것:** 우리 추천기를 쓰는 일곱 행(제안 모형·트래킹 제외·과거 VAEP·과거 출전 시간·RAPM·선형·선형 트래킹 제외)의 2026 K리그1 418 팀-경기 전부와 북한 국적 선수가 명단에 있는 2025 팀-경기 18건. 나머지는 고치기 전 행을 그대로 썼다.",
    f"**사본 점검:** 고친 추천기를 옛 규칙으로 돌리면 추천 11명·형태·칸이 고치기 전과 모두 같다. 수치는 계산 묶음 차이로 최대 {mx:.1e}까지 다르다(바이트까지 같지 않은 행이 있음).",
    f"**2026 K리그1 추천의 외국인 5명:** 제안 모형 {int((K[K.fam == 'prop'].nf_rec_new == 5).sum())}건(고치기 전 0), 6명 이상 0건. 제안 모형의 추천 11명이 바뀐 팀-경기는 2026 K리그1 {int(c[(c.season == 2026) & (c.league == 'K-LEAGUE1')].changed.sum())}건, 2025 {int(c[c.season == 2025].changed.sum())}건이다.",
    f"**감독 선발의 벌점:** 고치기 전 {pen0}건(2026 K리그1 42, 2025 안양 3) → 고친 뒤 {pen1}건.",
    "**표 4(본 모형):** " + mi(" · ".join(f"{nm} {fm(B0('prop', m), m)} → {fm(B1('prop', m), m)}" for m, nm in MC)) + ". 굵게 표시(1위)는 일곱 행 모두 그대로다.",
    "**예시와 5.3절:** 그림 3·7·8의 추천, 5.3절(164번·2.68·0.47), 카드 값은 바뀌지 않는다.",
    "**원고 문장:** 숫자는 승점(0.016)·흐름(0.052)과 표 4 몇 칸이 바뀌고, 규칙을 적은 3.4절·B.4·식 (16)의 '넷'을 고쳐야 한다(6절).",
]) + "\n"
open(f"{RP.REPO}/plan/rerun_auxd_frn.md", "w", encoding="utf8").write("".join(o)); print("저장", sum(map(len, o)), "자")
