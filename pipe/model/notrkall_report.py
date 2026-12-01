"""Out-of-sample R² of our model (Table E1) and of the model without tracking data (notrkall), with the other versions of Table 4.
Per team-match: R² of each attacking phase's points and of the points difference D over the test team-matches (as Table E1,
auxd_abl_report.py). Per team-season (as tableD1_teamseason.py): forecasts and observed values are averaged over each team's test
matches of a season and R² is taken across the team-season means, with the phase points grouped two ways, by the team that
earned them (attacking side: build-up, create, finish, transition, set play) and by the team that conceded them (defending
side: high, medium and low block, defending transition, defending set play), and for D. Means of the 2025 and 2026 seasons.
Input: pred_test.parquet (columns match_id, team_id, ph, y, model_pre) of points_v3_auxd/{A,B}_aux and points_v3_auxd_abl/{A,B}_<run>.
The model without tracking data may have been trained on the GPU ({A,B}_notrkall) or on the CPU ({A,B}_notrkall_cpu): the folder
with a finished run (result.json) is used and the device is reported.
Output: printed tables and plan/notrkall_result.{md,json}. No training.
python notrkall_report.py"""
import repo_paths as RP
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from table3_teamseason import M, MAIN, SE, r2                                    # noqa: E402
import auxd_report as AD                                                         # noqa: E402  (train_row: the choices of a run)

ABL = M / "points_v3_auxd_abl"; PLAN = Path(f"{RP.REPO}/plan")
RUNS = [("Ours", None), ("w/o tracking and phase split, w/o team records (notrkall)", "notrkall"),
        ("w/o tracking (notrk)", "notrk"), ("w/o team records (notr)", "notr"), ("w/o match conditions (nomc)", "nomc")]
ATT = ["build-up", "create", "finish", "transition", "set play"]
DEF = ["high block", "medium block", "low block", "defending transition", "defending set play"]


def season(run_dir, col="model_pre"):
    P = pd.read_parquet(run_dir / "pred_test.parquet")
    y = P.pivot_table(index=["match_id", "team_id"], columns="ph", values="y"); p = P.pivot_table(index=["match_id", "team_id"], columns="ph", values=col)
    team = pd.Series(y.index.get_level_values(1), index=y.index)
    assert (team.groupby(level=0).size() == 2).all(), "every test match needs its two team rows"
    opp = team.groupby(level=0).transform("sum") - team                       # the other team of the match = the side that conceded
    dif = lambda s: s - (s.groupby(level=0).transform("sum") - s)              # noqa: E731  points difference D of each team-match row
    D, Dm = dif(y.sum(1)), dif(p.sum(1))

    def ts(by, yy, pp):
        g = pd.DataFrame(dict(k=by.to_numpy(), y=np.asarray(yy, float), p=np.asarray(pp, float))).groupby("k")[["y", "p"]].mean(); return r2(g.y, g.p)
    return dict(team_match=[r2(y[c], p[c]) for c in y.columns] + [r2(D, Dm)],
                team_season_attack=[ts(team, y[c], p[c]) for c in y.columns], team_season_defence=[ts(opp, y[c], p[c]) for c in y.columns],
                team_season_D=ts(team, D, Dm), n_team_seasons=int(team.nunique()))


def device(d):
    """Device of a run: variant.json of the no-tracking runs; else the GPU (all other runs were trained on GPUs)."""
    v = d / "variant.json"
    return json.load(open(v)).get("device", "cuda") if v.exists() else "cuda"


def main():
    out = {}
    for name, tag in RUNS:
        dirs = {te: (MAIN / f"{te}_aux" if tag is None else ABL / f"{te}_{tag}") for te in ("A", "B")}
        if tag == "notrkall":                                                    # the GPU or the CPU run, whichever finished
            dirs = {te: next((d for d in (ABL / f"{te}_notrkall", ABL / f"{te}_notrkall_cpu") if (d / "result.json").exists()), d) for te, d in dirs.items()}
        if not all((d / "pred_test.parquet").exists() for d in dirs.values()): print(f"{name}: not trained yet"); continue
        S = {SE[te]: season(d) for te, d in dirs.items()}
        mean = {k: (list(np.mean([S[s][k] for s in S], 0)) if isinstance(S["2025"][k], list) else float(np.mean([S[s][k] for s in S])))
                for k in ("team_match", "team_season_attack", "team_season_defence", "team_season_D")}
        out[name] = dict(run=tag or "main", seasons=S, mean=mean, train={SE[te]: AD.train_row(d) for te, d in dirs.items()},
                         folders={SE[te]: d.name for te, d in dirs.items()}, device={SE[te]: device(d) for te, d in dirs.items()})
    f = lambda v: f"{v:.3f}".replace("-", "−")                           # noqa: E731
    md = ["# Model without tracking data (notrkall): out-of-sample R², mean of the 2025 and 2026 seasons", "",
          "Setup: train_points_def_notrkall.py via auxd_abl3.sh = the ablation script train_points_def_abl.py with --zero-family T (no tracking rows), "
          "--team-cols notr (no team records) and the ten phase slots of the 51 event and goalkeeper rows merged into one; targets, player auxiliary "
          "targets, home and Elo terms, grid (lambda 0.1/0.3/1.0 x learning rate 1e-4/3e-4/1e-3, seed 0), 5 seeds, splits and excluded matches as in "
          "the ablations of Table D1. A folder {A,B}_notrkall_cpu without result.json is a CPU run that was stopped because the GPU run finished first.", "",
          "| Model | Team-match: " + " · ".join(ATT) + " · D | Team-season, attacking side: " + " · ".join(ATT) + " | Team-season, defending side: " + " · ".join(DEF) + " | Team-season D |",
          "|---|---|---|---|---|"]
    for name, r in out.items():
        m = r["mean"]
        md.append(f"| {name} | {' · '.join(map(f, m['team_match']))} | {' · '.join(map(f, m['team_season_attack']))} | {' · '.join(map(f, m['team_season_defence']))} | {f(m['team_season_D'])} |")
    md += ["", "Per season (2025 / 2026), team-match:"] + [f"- {n}: " + " / ".join(" · ".join(map(f, r['seasons'][s]['team_match'])) for s in ('2025', '2026')) for n, r in out.items()]
    o, n = out.get("Ours"), out.get(RUNS[1][0])
    if o and n:
        lo = lambda a_, b_: sum(x < y for x, y in zip(a_, b_))                    # noqa: E731
        md += ["", f"Lower than our model (two-season means): team-match {lo(n['mean']['team_match'][:5], o['mean']['team_match'][:5])} of 5 phases, D "
               f"{'yes' if n['mean']['team_match'][5] < o['mean']['team_match'][5] else 'no'}; team-season attacking side {lo(n['mean']['team_season_attack'], o['mean']['team_season_attack'])} of 5, "
               f"defending side {lo(n['mean']['team_season_defence'], o['mean']['team_season_defence'])} of 5, D {'yes' if n['mean']['team_season_D'] < o['mean']['team_season_D'] else 'no'}. "
               f"Device of the no-tracking runs: " + ", ".join(f"{s_} {v} ({n['folders'][s_]})" for s_, v in n["device"].items()) + "."]
    md += ["", "Choices of each run (seed 0, validation team deviance): lambda, learning rate, stage-1 and stage-2 epochs"] + [
        f"- {n}: " + " / ".join(f"{s} {t['lam']} · {t['lr']:.0e} · {t['ep1']} · {t['ep2']}" for s, t in r["train"].items()) for n, r in out.items()]
    PLAN.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(PLAN / "notrkall_result.json", "w"), indent=1); (PLAN / "notrkall_result.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
