"""Selects a setting of the constant grid: on the two-season average, rank the 9 rows in each of the five columns of Table 3 (points per overlapping starter, bring on, take off, net move, flow)
(larger is better; equal values share a rank), and pick the setting in which the proposed model ranks first in the most columns. Ties go to the larger points per overlapping starter (mean) of the proposed model.
python grid_select.py [output folder name, default grid]
Output: <OUT>/<folder>/select.json, grid/B1_prop.csv (values and ranks of the proposed model per setting, for appendix Table B1), grid/ranks_all.csv (ranks per setting × row × column), grid/B1_prop.md
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from rcommon import OUT
from table3_md import ROWS

COLS = [("ppo", "겹친 선발당 승점"), ("bring_on", "투입"), ("take_off", "아웃"), ("net_move", "순이동"), ("flow", "흐름")]
EXTRA = [("gap_eff", "격차 효과"), ("gap_minus_plc", "격차 − 플라시보"), ("overlap", "겹침"), ("shape", "형태 일치")]
FAMS = [f for _, f, _ in ROWS]; LAB = {f: l for _, f, l in ROWS}


def main():
    G = OUT / (sys.argv[1] if len(sys.argv) > 1 else "grid"); ev = G / "eval"; rows, rk = [], []
    for f in sorted(ev.glob("*.csv")):
        k = f.stem; T = pd.read_csv(f); A = T[T.season.astype(str) == "avg"]
        val = lambda fam, m: (A[(A.family == fam) & (A.metric == m)].est.astype(float).tolist() or [np.nan])[0]
        assert set(FAMS) <= set(A.family), f"{k}: 행이 모자람 {set(FAMS) - set(A.family)}"
        n1, rec = 0, dict(setting=k)
        for m, nm in COLS:
            v = pd.Series({fam: val(fam, m) for fam in FAMS}); r = v.rank(ascending=False, method="min")
            for fam in FAMS: rk.append(dict(setting=k, family=fam, metric=m, est=v[fam], rank=int(r[fam]) if np.isfinite(v[fam]) else None))
            rec[f"{m}"] = v["prop"]; rec[f"{m}_rank"] = int(r["prop"]); n1 += int(r["prop"] == 1)
        for m, nm in EXTRA: rec[m] = val("prop", m)
        rec["n_first"] = n1; rows.append(rec)
    D = pd.DataFrame(rows).sort_values(["n_first", "ppo"], ascending=[False, False]).reset_index(drop=True)
    R = pd.DataFrame(rk); D.to_csv(G / "B1_prop.csv", index=False); R.to_csv(G / "ranks_all.csv", index=False)
    best = D.iloc[0].setting; ties = D[(D.n_first == D.n_first.iloc[0])]
    json.dump(dict(best=best, n_first=int(D.n_first.iloc[0]), ppo=float(D.ppo.iloc[0]), n_settings=len(D), ties_on_n_first=ties.setting.tolist(),
                   rule="두 시즌 평균, 다섯 열(ppo·투입·아웃·순이동·흐름)에서 제안 모형 1위 열 수 최대, 같으면 제안 모형 ppo 평균 최대"), open(G / "select.json", "w"), ensure_ascii=False, indent=1)
    # Markdown for appendix Table B1
    L = ["| 설정(m·b·θ) | " + " | ".join(nm for _, nm in COLS) + " | 1위 열 수 | 격차 효과 | 겹침 | 형태 일치 |", "|:--|" + ":-:|" * (len(COLS) + 4)]
    for r in D.itertuples(index=False):
        cells = [f"{getattr(r, m):+.3f} ({getattr(r, m + '_rank')})" for m, _ in COLS]
        L.append(f"| {r.setting}{' ◀' if r.setting == best else ''} | " + " | ".join(cells) + f" | {r.n_first} | {r.gap_eff:+.3f} | {r.overlap:.2f} | {100 * r.shape:.1f}% |")
    open(G / "B1_prop.md", "w").write("\n".join(L) + "\n")
    print(f"설정 {len(D)}개 · 고른 설정 {best}(제안 모형 1위 열 {int(D.n_first.iloc[0])}개, ppo {D.ppo.iloc[0]:+.3f}) · 1위 열 수가 같은 설정 {len(ties)}개")
    print(D.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
