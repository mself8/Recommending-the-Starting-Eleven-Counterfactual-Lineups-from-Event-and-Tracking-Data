"""Numbers of Table C1 and Section 5.3: two absence definitions x suspensions only / all absences (new model), compared with the manuscript numbers (set-block version). Output: figures/data_aux/absence_summary_aux.json"""
import repo_paths as RP
import auxfc                                                                   # noqa: F401
import json
import sys
import pandas as pd
import fc
sys.path.insert(0, f"{RP.REPO}/pipe/recommend/figcand")
from absence_summary import summarize

A = fc.FIGD; R, M = pd.read_csv(A / "absence_cases_recent.csv"), pd.read_csv(A / "absence_cases_morning.csv"); OR, OM = pd.read_csv(f"{RP.REPO}/figures/data/absence_cases_recent.csv"), pd.read_csv(f"{RP.REPO}/figures/data/absence_cases_morning.csv")
sus = lambda X: X.reason.str.startswith("징계"); S = {}
for nm, X, thr in (("4/5 기준 전체", R, 0.0), ("4/5 기준 징계만", R[sus(R)], 0.0), ("60% 기준 전체", M, 0.6), ("60% 기준 징계만", M[sus(M)], 0.6)):
    S[nm], _ = summarize(X.assign(absent_rate=1.0) if thr == 0.0 and "absent_rate" not in X else X, thr)
for nm, X, thr in (("4/5 기준 전체(원고 모델)", OR, 0.0), ("4/5 기준 징계만(원고 모델)", OR[sus(OR)], 0.0), ("60% 기준 전체(원고 모델)", OM, 0.6), ("60% 기준 징계만(원고 모델)", OM[sus(OM)], 0.6)):
    S[nm], _ = summarize(X, thr)
for s in (2025, 2026):
    for nm, X, thr in ((f"4/5 기준 징계만 {s}", R[sus(R) & (R.season == s)], 0.0), (f"60% 기준 전체 {s}", M[M.season == s], 0.6)): S[nm], _ = summarize(X, thr)
json.dump(S, open(A / "absence_summary_aux.json", "w"), ensure_ascii=False, indent=1, default=float)
for k, v in S.items():
    c = v["comparisons"]; a, p = c["agree_npxg"], c["agree_pts"]; print(f"[{k}] n={v['n']} 사유={v['by_reason']} 시즌={v['by_season']} 손실평균={v['loss_mean']} 일치={v['slot_agree_share']} 팀경기={v['teammatch_n']} | npxG {a[0]:+.3f} [{a[1]:+.3f}, {a[2]:+.3f}] 승점 {p[0]:+.3f} [{p[1]:+.3f}, {p[2]:+.3f}]")
# ---- reproduce Table C1 of the manuscript (set-block version: 2025 = data_sb, 2026 = data) and check that the numbers match the manuscript text
D, SB = f"{RP.REPO}/figures/data/", f"{RP.REPO}/figures/data_sb/"
def mix(nm): n_, o_ = pd.read_csv(SB + nm), pd.read_csv(D + nm); return pd.concat([n_[n_.season == 2025], o_[o_.season == 2026]], ignore_index=True)
Rm, Mm = mix("absence_cases_recent.csv"), mix("absence_cases_morning.csv"); C = {}
for nm, X, thr in (("4/5 기준 전체", Rm, 0.0), ("4/5 기준 징계만", Rm[sus(Rm)], 0.0), ("60% 기준 전체", Mm, 0.6), ("60% 기준 징계만", Mm[sus(Mm)], 0.6)): C[nm], _ = summarize(X, thr)
for k, v in C.items(): a, p = v["comparisons"]["agree_npxg"], v["comparisons"]["agree_pts"]; print(f"(재현: 원고 C1) [{k}] n={v['n']} 손실 {v['loss_mean']} npxG {a[0]:+.3f} [{a[1]:+.3f}, {a[2]:+.3f}] 승점 {p[0]:+.3f} [{p[1]:+.3f}, {p[2]:+.3f}]")
json.dump({f"원고(집합 블록 판) {k}": v for k, v in C.items()}, open(A / "absence_summary_manuscript_check.json", "w"), ensure_ascii=False, indent=1, default=float)
