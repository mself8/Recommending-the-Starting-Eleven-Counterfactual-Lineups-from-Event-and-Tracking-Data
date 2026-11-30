"""evalc/table3.csv → Markdown tables in the layout of Table 3 and Table D3. Row order and grouping are as in Table 3 of the paper.
python table3_md.py [csv path] > output.md
"""
import sys

import numpy as np
import pandas as pd

from rcommon import OUT

ROWS = [("학습 없음", "vaepsum", "과거 VAEP 합"), ("", "mins", "과거 출전 시간 합"), ("", "teambuilder", "TeamBuilder"),
        ("팀 결과로 학습", "rapm", "RAPM"), ("", "linear_notrk", "선형 모형(트래킹 행 제외)"), ("", "linear", "선형 모형"), ("", "higformer", "HIGFormer"),
        ("제안 모형", "prop_notrk", "제안 모형(트래킹 행 제외)"), ("", "prop", "제안 모형")]
OURS = {"vaepsum", "mins", "rapm", "linear_notrk", "linear", "prop_notrk", "prop"}


def cell(T, fam, s, m, nd=3, pct=False, ci=True):
    r = T[(T.family == fam) & (T.season.astype(str) == s) & (T.metric == m)]
    if r.empty or pd.isna(r.est.iloc[0]): return "–"
    e, lo, hi = r.est.iloc[0], r.lo.iloc[0], r.hi.iloc[0]
    f = (lambda x: f"{100 * x:.1f}%") if pct else (lambda x: f"{x:+.{nd}f}" if nd and m not in ("overlap",) else f"{x:.{nd}f}")
    if m == "overlap": f = lambda x: f"{x:.2f}"
    return f(e) + (f" [{f(lo)}, {f(hi)}]" if ci and not pd.isna(lo) else "")


def gate(T, fam, s):
    r = T[(T.family == fam) & (T.season.astype(str) == s) & (T.metric == "gate")]
    if r.empty or pd.isna(r.est.iloc[0]): return "–"
    return "통과" if float(r.est.iloc[0]) > 0.5 else "실패"


def main():
    T = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else OUT / "evalc" / "table3.csv")
    for s, nm in (("2025", "2025 시즌"), ("2026", "2026 시즌"), ("avg", "두 시즌 평균")):
        print(f"\n**표 3 — {nm}** (점추정 [팀-시즌 부트스트랩 95% 구간])\n")
        print("|  | 평가 모형 | 겹친 선발당 승점 | 투입 | 아웃 | 순이동 | 흐름 | 겹침 |")
        print("|:--|:--|:-:|:-:|:-:|:-:|:-:|:-:|")
        for g, fam, lab in ROWS:
            print(f"| {g} | {lab} | " + " | ".join(cell(T, fam, s, m) for m in ("ppo", "bring_on", "take_off", "net_move", "flow", "overlap")) + " |")
        print(f"\n**표 D3 꼴 — {nm}** (격차 효과·플라시보·격차 − 플라시보는 npxG 차, 격차 1 표준편차당)\n")
        print("|  | 평가 모형 | 격차 효과 | 셔플 z | 플라시보 | 격차 − 플라시보 | 게이트 | 겹친 선발당 승점 플라시보 | 형태 일치 |")
        print("|:--|:--|:-:|:-:|:-:|:-:|:-:|:-:|:-:|")
        for g, fam, lab in ROWS:
            sz = cell(T, fam, s, "shuffle_z", nd=2, ci=False)
            print(f"| {g} | {lab} | {cell(T, fam, s, 'gap_eff')} | {sz} | {cell(T, fam, s, 'gap_plc')} | {cell(T, fam, s, 'gap_minus_plc')} | {gate(T, fam, s)} | {cell(T, fam, s, 'ppo_plc')} | "
                  + (cell(T, fam, s, "shape", pct=True) if fam in OURS or fam == "teambuilder" else "n/a") + " |")


if __name__ == "__main__":
    main()
