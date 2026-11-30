"""Separate evaluation of the team-matches with changed starters.

- Per team-match, 'number of changed starters' = number of current starters who were not starters in the same team's previous match of the same season.
  The previous match is found in kickoff order among all matches of the label step's lineups and games (including matches without tracking).
- Team-matches without a previous match in the same season (e.g. the first match of a season) are dropped from the subsets, and their number is reported.
- Subsets: number of changed starters of the attacking team ≥ k (k = 3, 5). All attempts of those team-matches are scored with the pre-match-mode predictions as they are.
- Metrics, per run from the columns of pred_test.parquet: log loss, the model's reduction vs. B0, B1, B2 (+ the matched baseline) with match-bootstrap 95% intervals,
  and the reduction of B2 vs. B0.
python subset_eval.py A   -> <DATA_ROOT>/pipe/model/results_A_subset.md (+ subset_eval.json in each run folder)
"""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mcommon import PIPE, OUT
import evaluate

KS = (3, 5)
RUNS = {"A": [("tensor_A_v2_clear", "v2 기본식"), ("tensor_A_v2_clear_noself", "v2 팀 항 noself"),
              ("tensor_A_rec3_clear", "기본식"), ("tensor_A_rec3_clear_noself", "팀 항 noself"), ("tensor_A_rec3_clear_elohome", "팀 항 elo_home"),
              ("tensor_A_rec3_smooth", "기본식 _smooth"), ("tensor_A_rec3_clear_esteam", "기대 비율 team"), ("tensor_A_rec3_clear_esteamplayer", "기대 비율 team+player"),
              ("orig_A_clear", "ORIG 입력판")],
        "B": [("tensor_B_rec3_clear", "기본식"), ("tensor_B_rec3_clear_noself", "팀 항 noself"), ("tensor_B_rec3_clear_elohome", "팀 항 elo_home")]}


def changed_starters(root=PIPE):
    """(match_id, team_id) -> number of changed starters vs. the previous match of the same season (NaN if there is no previous match)."""
    L = pd.read_parquet(Path(root) / "labels/lineups.parquet", columns=["match_id", "team_id", "player_id", "started"])
    G = pd.read_parquet(Path(root) / "labels/games.parquet", columns=["match_id", "season", "date", "kickoff"])
    xi = L[L.started.astype(bool)].groupby(["match_id", "team_id"]).player_id.apply(frozenset).rename("xi").reset_index()
    xi = xi.merge(G, on="match_id", how="left"); xi["when"] = pd.to_datetime(xi.kickoff.fillna(xi.date.astype(str)))
    xi = xi.sort_values(["team_id", "season", "when", "match_id"]); xi["prev"] = xi.groupby(["team_id", "season"]).xi.shift(1)
    xi["changed"] = [len(a - b) if isinstance(b, frozenset) else np.nan for a, b in zip(xi.xi, xi.prev)]
    return xi.set_index(["match_id", "team_id"]).changed


def evaluate_run(d, ch, B=1000):
    P = pd.read_parquet(d / "pred_test.parquet"); m = json.load(open(d / "metrics.json")); mb = m.get("matched_baseline", "B2")
    P["changed"] = ch.reindex(pd.MultiIndex.from_arrays([P.match_id, P.team_id])).to_numpy()
    tm = P.drop_duplicates(["match_id", "team_id"])
    out = {"matched_baseline": mb, "team_matches_test": int(len(tm)), "no_previous_team_matches": int(tm.changed.isna().sum()), "subsets": {}}
    bases = ["B0", "B1", "B2"] + ([mb] if mb not in ("B0", "B1", "B2") else [])
    for nm, mask in [("직전 경기 있음(전체)", P.changed.notna())] + [(f"바뀐 선발 ≥ {k}", P.changed >= k) for k in KS]:
        R = P[mask.to_numpy()]
        e = {"team_matches": int(R.drop_duplicates(["match_id", "team_id"]).shape[0]), "matches": int(R.match_id.nunique()), "attempts": int(len(R))}
        if len(R):
            for c in bases + ["model_pre", "model_pitch"]:
                if c in R: e[f"LL_{c}"] = evaluate.ll(R.y.to_numpy(), R[c].to_numpy())
            for b in bases:
                e[f"red_vs_{b}"] = evaluate.reduction(e[f"LL_{b}"], e["LL_model_pre"]); e[f"ci_vs_{b}"] = evaluate.boot_reduction(R, b, "model_pre", B)
            e["B2_red_vs_B0"] = evaluate.reduction(e["LL_B0"], e["LL_B2"]); e["B2_ci_vs_B0"] = evaluate.boot_reduction(R, "B0", "B2", B)
        out["subsets"][nm] = e
    json.dump(out, open(d / "subset_eval.json", "w"), ensure_ascii=False, indent=1)
    return out


def main():
    test = sys.argv[1] if len(sys.argv) > 1 else "A"; ch = changed_starters()
    pc = lambda x: f"{x * 100:+.2f}%"; cic = lambda v: f"[{v[0] * 100:+.2f}, {v[1] * 100:+.2f}]"
    o = [f"## 선발이 바뀐 팀-경기만 평가 (시험 {test}, 경기 전 모드)", "",
         "- 바뀐 선발 수 = 공격하는 팀의 이번 선발 가운데 같은 시즌 직전 경기 선발에 없던 선수 수. 직전 경기는 트래킹 없는 경기까지 포함한 모든 경기에서 찾는다.",
         "- 같은 시즌 직전 경기가 없는 팀-경기(시즌 첫 경기 등)는 뺐다. 감소율은 그 실행의 경기 전 모형(model_pre) 기준이고, 대괄호는 경기 단위 부트스트랩 95% 구간이다.", ""]
    first = True
    for tag, name in RUNS[test]:
        d = OUT / tag
        if not (d / "pred_test.parquet").exists(): continue
        r = evaluate_run(d, ch)
        if first:
            s = r["subsets"]; o.append(f"- 시험 팀-경기 {r['team_matches_test']}개 중 직전 경기 없음 {r['no_previous_team_matches']}개. 남은 팀-경기 {s['직전 경기 있음(전체)']['team_matches']}개 중 "
                                       + " · ".join(f"바뀐 선발 ≥ {k}: {s[f'바뀐 선발 ≥ {k}']['team_matches']}개(시도 {s[f'바뀐 선발 ≥ {k}']['attempts']:,})" for k in KS)); o.append(""); first = False
            o += ["| 실행 | 부분집합 | B2 대비 | B1 대비 | B0 대비 | 짝 선형 기준선 대비 | B2의 B0 대비 |", "|---|---|---|---|---|---|---|"]
        mb = r["matched_baseline"]
        for nm, e in r["subsets"].items():
            if not e["attempts"]: continue
            mt = "—" if mb in ("B0", "B1", "B2") and mb == "B2" else (f"{mb} {pc(e[f'red_vs_{mb}'])} {cic(e[f'ci_vs_{mb}'])}")
            o.append(f"| {name} | {nm} | {pc(e['red_vs_B2'])} {cic(e['ci_vs_B2'])} | {pc(e['red_vs_B1'])} {cic(e['ci_vs_B1'])} | {pc(e['red_vs_B0'])} {cic(e['ci_vs_B0'])} | {mt} | {pc(e['B2_red_vs_B0'])} {cic(e['B2_ci_vs_B0'])} |")
    f = OUT / f"results_{test}_subset.md"; f.write_text("\n".join(o) + "\n", encoding="utf-8"); print(f)


if __name__ == "__main__":
    main()
