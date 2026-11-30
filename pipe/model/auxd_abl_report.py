"""Ablation results of the defence variant: the same values as table D1 (5 per-phase R² and D R², T for reference), VAEP-variant rows and defence-variant rows
side by side -> Markdown and JSON report (MD, JS) (no training, saved predictions only).
Rows: main model · without team record and Elo (home) · without tracking rows (notrk) · without interaction (stage-1 prediction stage1_pre of the main model)
· without player points (λ = 0, the same file for both variants). No pass/fail criteria.
The VAEP-variant values are checked against ABL and PHASE in main_model_numbers_auxv.json (the differences are printed).
python auxd_abl_report.py"""
import repo_paths as RP
import json, os, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mcommon import OUT
import auxd_report as AD

PLAN = Path(f"{RP.REPO}/plan"); JS, MD = PLAN / "results_auxd_abl.json", PLAN / "results_auxd_abl.md"; SE = {"A": "2025", "B": "2026"}
RUN = {"VAEP판": dict(full=OUT / "points_v3_auxv", abl=OUT / "points_v3_auxv_abl"), "수비 판": dict(full=OUT / "points_v3_auxd", abl=OUT / "points_v3_auxd_abl")}
ROWS = [("본 모형", "full", "model_pre"), ("팀 기록·Elo 제외(home)", "home", "model_pre"), ("트래킹 행 21개 제외(notrk)", "notrk", "model_pre"), ("경기 조건 제외(nomc: 홈·Elo 차)", "nomc", "model_pre"), ("팀 기록 제외(notr: P̄⁺·P̄⁻)", "notr", "model_pre"), ("상호작용 제외(1단계)", "full", "stage1_pre"), ("선수 점수 제외(λ = 0)", "l0", "model_pre")]
m = AD.m


def path(k, te, r): return OUT / "points_v3_aux" / f"{te}_l0" if r == "l0" else (RUN[k]["full"] / f"{te}_aux" if r == "full" else RUN[k]["abl"] / f"{te}_{r}")


def scores(run, col):
    P = pd.read_parquet(run / "pred_test.parquet"); y = P.pivot_table(index=["match_id", "team_id"], columns="ph", values="y"); p = P.pivot_table(index=["match_id", "team_id"], columns="ph", values=col)
    def dif(T): s = T.groupby(level=0).transform("sum"); return T - (s - T)                                                                                                              # noqa: E704
    return dict(phase=[AD.r2_(y[c], p[c]) for c in y.columns], T=AD.r2_(y.sum(1), p.sum(1)), D=AD.r2_(dif(y.sum(1)), dif(p.sum(1))))


def main():
    O = {"rows": {}, "train": {}}; o = ["# 수비 판 절제: 표 D1과 같은 값, VAEP판과 나란히", "", "- 값 = 시험 시즌 R²(빌드업 · 창출 · 마무리 · 전환 · 세트피스 · D), 괄호 안 T(팀 총점, 참고). 두 시즌 평균은 시즌 값의 단순 평균.", "- 수비 판 절제는 VAEP판 절제와 같은 설정(λ · 학습률 격자, 시드 5, 집합 블록 포함, 결정적)에 선수 보조 머리 10개(공격 5 + 수비 5). 트래킹 제외는 입력의 T01–T21 21행만 0(수비 정답은 그대로). λ = 0 행은 두 판이 같은 파일.", "- 통과·실패 기준은 두지 않는다.", "", "| 행 | 판 | 2025 | 2026 | 두 시즌 평균 |", "|---|---|---|---|---|"]
    ONLY_D = ("nomc", "notr")                                                                                                     # ablations trained for the defence variant only
    for nm, r, col in ROWS:
        for k in (("수비 판",) if r in ONLY_D else ("VAEP판", "수비 판")):
            ok = all((path(k, te, r) / "pred_test.parquet").exists() for te in ("A", "B"))
            if not ok: o.append(f"| {nm} | {k} | 대기 | 대기 | 대기 |"); continue
            S = {SE[te]: scores(path(k, te, r), col) for te in ("A", "B")}; mean = dict(phase=list(np.mean([S[s]["phase"] for s in S], 0)), T=float(np.mean([S[s]["T"] for s in S])), D=float(np.mean([S[s]["D"] for s in S]))); S["mean"] = mean; O["rows"][f"{nm}|{k}"] = S
            cell = lambda q: " · ".join(m(x) for x in q["phase"]) + f" · **{m(q['D'])}** ({m(q['T'])})"                                                                         # noqa: E731
            o.append(f"| {nm} | {k} | {cell(S['2025'])} | {cell(S['2026'])} | {cell(S['mean'])} |")
    o += ["", "## 각 실행의 선택(시드 0, 검증 팀 이탈도)", "", "| 실행 | 판 | 시즌 | λ | 학습률 | 1단계 에폭 | 2단계 에폭 | 검증 이탈도 시작 → 1단계 → 2단계 | 학습 분 |", "|---|---|---|---|---|---|---|---|---|"]
    for nm, r, _ in ROWS:
        if r == "full" and nm.startswith("상호작용"): continue
        for k in (("VAEP판",) if r == "l0" else ("수비 판",) if r in ONLY_D else ("VAEP판", "수비 판")):
            for te in ("A", "B"):
                d = path(k, te, r)
                if not (d / "result.json").exists(): o.append(f"| {nm} | {k if r != 'l0' else '공통'} | {SE[te]} | 대기 | | | | | |"); continue
                q = AD.train_row(d); O["train"][f"{nm}|{k}|{SE[te]}"] = q; o.append(f"| {nm} | {k if r != 'l0' else '공통'} | {SE[te]} | {q['lam']} | {q['lr']:.0e} | {q['ep1']}{' (2 이하)' if q['ep1'] <= 2 else ''} | {q['ep2']} | {q['start']:.4f} → {q['s1']:.4f} → {q['s2']:.4f} | {q['minutes']} |")
    # check the VAEP-variant values (against the existing main_model_numbers_auxv.json)
    V = json.load(open(PLAN / "main_model_numbers_auxv.json")); chk = {}
    for nm, key in (("본 모형", "제안 모형(경기 조건 + 팀 기록 + 선수)"), ("팀 기록·Elo 제외(home)", "팀 기록·Elo 제외(홈 + 선수)"), ("상호작용 제외(1단계)", "상호작용 제외(집합 블록 없음 = 1단계 모형)"), ("트래킹 행 21개 제외(notrk)", "트래킹 행 21개 제외(페이즈 구분은 유지)")):
        a = O["rows"].get(f"{nm}|VAEP판"); b = V["ABL"].get(key)
        if a and b: chk[nm] = max(abs(x - y) for s in ("2025", "2026") for x, y in zip(a[s]["phase"] + [a[s]["D"]], b[s][:5] + [b[s][5]]))
    O["check_vs_main_model_numbers_auxv"] = chk; o += ["", "VAEP판 행을 이미 낸 숫자(`main_model_numbers_auxv.json`)와 대조한 최대 차: " + " · ".join(f"{k} {v:.1e}" for k, v in chk.items()), ""]
    JS.write_text(json.dumps(O, ensure_ascii=False, indent=1, default=float)); MD.write_text("\n".join(o) + "\n"); print("→", MD, JS)


if __name__ == "__main__":
    main()
