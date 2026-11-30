"""Team-season R² of the points difference D for the seven rows of table 3 (no new training). Same method as the team-season row of table D1:
 per season and team, average the pre-match predictions D̂ and the actual D over that season's test matches -> R² across the team-season means
 (1 − Σ(D − D̂)² / Σ(D − mean D)²) -> mean of the two seasons.
Predictions: table-2 baselines = points_v3/table2/{A,B}_pred.parquet (home intercept only = column home, past VAEP sum = vaepsum, past minutes sum = mins,
 RAPM = rapm, linear model = linear), HIGFormer = recommend/higformer/{A,B}_higformer.parquet,
 main model = points_v3_auxd/{A,B}_aux/pred_test.parquet (team difference of the phase sums). Samples and targets are aligned to the main model's team-matches
 (checks that the targets D are equal). The per-match R² (two team-match rows) is also recomputed from the same files.
-> Markdown report (OUT)"""
import repo_paths as RP
import sys
from pathlib import Path
import numpy as np, pandas as pd
M = Path(f"{RP.DATA}/pipe/model"); T2 = M / "points_v3" / "table2"; HIG = Path(f"{RP.DATA}/pipe/recommend/higformer"); MAIN = M / "points_v3_auxd"; OUT = Path(f"{RP.REPO}/plan/results_table3_teamseason.md")
SE = {"A": "2025", "B": "2026"}; ROWS = [("홈 절편만", "t2", "home"), ("과거 VAEP 합", "t2", "vaepsum"), ("과거 출전 시간 합", "t2", "mins"), ("RAPM", "t2", "rapm"), ("선형 모형", "t2", "linear"), ("HIGFormer", "hig", "higformer"), ("본 모형", "main", None)]
def r2(y, p): y, p = np.asarray(y, float), np.asarray(p, float); return float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())   # noqa: E704


def season(te):
    P = pd.read_parquet(MAIN / f"{te}_aux" / "pred_test.parquet"); y = P.pivot_table(index=["match_id", "team_id"], columns="ph", values="y").sum(1); p = P.pivot_table(index=["match_id", "team_id"], columns="ph", values="model_pre").sum(1)
    dif = lambda s: s - (s.groupby(level=0).transform("sum") - s); D, Dm = dif(y), dif(p); assert (D.groupby(level=0).size() == 2).all()                               # noqa: E731
    t2 = pd.read_parquet(T2 / f"{te}_pred.parquet").set_index(["match_id", "team_id"]).reindex(D.index); h = pd.read_parquet(HIG / f"{te}_higformer.parquet").set_index(["match_id", "team_id"]).reindex(D.index)
    for x, nm in ((t2, "표 2"), (h, "HIGFormer")): assert not x.isna().any().any() and np.allclose(x.y.to_numpy(float), D.to_numpy()), f"{te}: {nm} 표본·정답이 본 모형과 다르다"
    pred = {nm: (t2[c] if src == "t2" else h[c] if src == "hig" else Dm).to_numpy(float) for nm, src, c in ROWS}; return D, pred


def main():
    res, info = {}, {}
    for te in ("A", "B"):
        D, pred = season(te); team = D.index.get_level_values(1).to_numpy(); n_team = len(np.unique(team)); info[SE[te]] = dict(n_team_matches=len(D), n_matches=len(D) // 2, n_teams=n_team)
        for nm, _, _ in ROWS:
            g = pd.DataFrame(dict(team=team, y=D.to_numpy(), p=pred[nm])).groupby("team")[["y", "p"]].mean(); res.setdefault(nm, {})[SE[te]] = dict(match=r2(D.to_numpy(), pred[nm]), team_season=r2(g.y, g.p))
    for nm in res: res[nm]["mean"] = {k: float(np.mean([res[nm][s][k] for s in ("2025", "2026")])) for k in ("match", "team_season")}
    f = lambda x: f"{x:.3f}".replace("-", "−")                                                                                                                           # noqa: E731
    o = ["# 표 3 일곱 행의 점수 차 D 팀-시즌 R²", "", "- 방법(표 D1 팀-시즌 행과 같음): 시즌마다 팀마다 그 시즌 시험 경기의 경기 전 예측 D̂와 실제 D를 각각 평균하고, 팀-시즌 평균들 사이에서 R²(분모는 실제 팀 평균의 편차 제곱합)를 잰 뒤 두 시즌을 평균했다. 새 학습은 없다.",
         f"- 팀-시즌 수: 2025 {info['2025']['n_teams']}개({info['2025']['n_matches']}경기), 2026 {info['2026']['n_teams']}개({info['2026']['n_matches']}경기). 경기별 R²는 팀-경기 두 줄 기준(표 3과 같은 방식).",
         "- 예측 파일: 표 2 기준선 `model_data/pipe/model/points_v3/table2/{A,B}_pred.parquet`(홈 절편만 = home 열 · 과거 VAEP 합 = vaepsum · 과거 출전 시간 합 = mins · RAPM = rapm · 선형 모형 = linear), HIGFormer `model_data/pipe/recommend/higformer/{A,B}_higformer.parquet`, 본 모형 `points_v3_auxd/{A,B}_aux/pred_test.parquet`. 표본과 정답 D가 본 모형과 같은 것을 확인했다.", "- 통과·실패 기준은 두지 않는다.", "",
         "| 행 | 팀-시즌 R² 2025 | 2026 | 평균 | 경기별 R² 2025 | 2026 | 평균 |", "|---|---|---|---|---|---|---|"]
    for nm, _, _ in ROWS: r = res[nm]; o.append(f"| {nm} | {f(r['2025']['team_season'])} | {f(r['2026']['team_season'])} | **{f(r['mean']['team_season'])}** | {f(r['2025']['match'])} | {f(r['2026']['match'])} | {f(r['mean']['match'])} |")
    OUT.write_text("\n".join(o) + "\n"); print("\n".join(o)); return res


if __name__ == "__main__":
    main()
