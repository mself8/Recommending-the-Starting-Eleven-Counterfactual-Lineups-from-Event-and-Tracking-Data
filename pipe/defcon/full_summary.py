"""Summary of the full run. Output: full/summary.json + stdout.
Features (per season: successes, failures, removed actions), training (fit x model validation metrics), scores (matches per season), retention, block/allow/removed shares, contacts,
team-match correlation (opponent npxG), unit and cell checks, per-season value distributions (leakage check)."""
import repo_paths as RP
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

F = Path(f"{RP.DATA}/pipe/defcon/full")
SP = json.load(open(f"{RP.DATA}/pipe/defcon/splits/full_splits_v2.json"))
TR = {"f2024_1": 11, "f2024_2": 12, "f2024_3": 13, "f2024_4": 14, "f2024_5": 15, "s2025": 25, "s2026": 26}
TASKS = ["action_intent", "pass_intent", "pass_success", "shot_blocking", "outcome_scoring", "outcome_conceding", "failure_receiver"]
out = {}

# features
feat = {}
for s in (2024, 2025, 2026, "new2026"):
    p = F / "logs" / f"features_{s}.jsonl"
    if not p.exists():
        continue
    L = {}
    for q in [p] + sorted((F / "logs").glob(f"features_retry{s}*.jsonl"), key=lambda x: x.stat().st_mtime):   # records of reruns after fixes come last
        for line in open(q):
            r = json.loads(line)
            L[r["match_id"]] = r
    ok = [r for r in L.values() if r.get("status") in ("ok",)]
    feat[str(s)] = dict(ok=len(ok), skip_existing=[r["match_id"] for r in L.values() if r.get("status") == "skip"],
                        error={r["match_id"]: str(r.get("error", ""))[:80] for r in L.values() if r.get("status") == "error"},
                        actions_excluded_share=round(sum(r["n_bad"] for r in ok) / max(sum(r["n_labels_raw"] for r in ok), 1), 4))
out["features"] = feat

# training
tr = {}
for fit, T in TR.items():
    row = {}
    for t in TASKS:
        f = F / "run" / "logs" / f"{t}_{T:02d}.log"
        if not f.exists():
            continue
        txt = f.read_text()
        v = re.findall(r"Valid:\s+(.*)", txt)
        times = [float(x) for x in re.findall(r"Time:\s+([\d.]+)s", txt)]
        if not v:
            row[t] = "no epochs"
            continue
        V = [{k.strip(): float(x) for k, x in (kv.split(": ") for kv in re.sub(r"\s+", " ", s_).strip().split(" | "))} for s_ in v]
        b = min(range(len(V)), key=lambda i: V[i]["ce_loss"])
        extra = {k: round(V[b][k], 4) for k in ("accuracy", "roc_auc", "brier") if k in V[b]}
        row[t] = dict(best_epoch=b + 1, epochs=len(V), valid_ce=round(V[b]["ce_loss"], 4), sec_per_epoch=round(float(np.mean(times)), 1), **extra)
    tr[fit] = row
out["training"] = tr

# scores and the two rows
cr_files = sorted(F.glob("scores/*_credits.parquet"))
inv = pd.concat([pd.read_csv(f"{RP.DATA}/pipe/defcon/splits/inventory_{s}.csv") for s in (2024, 2025, 2026)])
season_of = dict(zip(inv.match_id, inv.season))
qa = {}
if (F / "units_qa.jsonl").exists():
    for line in open(F / "units_qa.jsonl"):
        r = json.loads(line)
        qa[r["match_id"]] = r
Q = pd.DataFrame([r for r in qa.values() if r.get("status") != "error"])
out["scored_matches"] = {str(s): int(sum(season_of.get(int(p.name.split("_")[0])) == s for p in cr_files)) for s in (2024, 2025, 2026)}
out["units_errors"] = [m for m, r in qa.items() if r.get("status") == "error"]
if len(Q):
    Q["season"] = Q.match_id.map(season_of)
    parts = ["T20", "T21", "rm_onball", "rm_foul", "rm_gk", "rm_contact", "rm_other"]
    by = Q.groupby("season")
    out["partition_by_season"] = {str(s): {k: round(float(g[k].sum()), 2) for k in parts + ["sum_credit"]} for s, g in by}
    out["per_match_by_season"] = {str(s): dict(T20=round(float(g.T20.mean()), 3), T21=round(float(g.T21.mean()), 3),
                                               actions_in_contact=round(float((g.n_actions_in_contact / g.n_actions).mean()), 3),
                                               contact_src=float(g.contact_src.mean()),
                                               defensive_phase_share=round(float(g.defensive_phase_share.mean()), 4),
                                               cells_vs_units_T20=round(float(g.cells_T20.sum() / g.units_T20.sum()), 4),
                                               cells_vs_units_T21=round(float(g.cells_T21.sum() / g.units_T21.sum()), 4),
                                               units_no_player=int(g.units_no_player.sum()), phase_unknown_units=int(g.phase_unknown.sum()))
                                  for s, g in by}
# team-match correlation and value distributions: from the unit tables
U = []
for p in sorted(F.glob("units/*/*.parquet")):
    u = pd.read_parquet(p, columns=["match_id", "season", "key", "player_id", "team_id", "count", "val_direct"])
    U.append(u)
if U:
    U = pd.concat(U, ignore_index=True)
    xgp = Path(f"{RP.DATA}/pipe/ingest26/a26_merged/ssac27_xg/shot_xg.parquet")   # superset that includes the new 2026 matches (same rule as the converter)
    xg = pd.read_parquet(xgp if xgp.exists() else f"{RP.DATA}/xg/shot_xg.parquet")
    xg = xg[xg.pen == 0].groupby(["game_id", "team_id"]).xg.sum()
    T = U.pivot_table(index=["season", "match_id", "team_id"], columns="key", values="val_direct", aggfunc="sum", fill_value=0).reset_index()
    T["t2021"] = T.get("offball_block", 0) + T.get("offball_allow", 0)
    teams = T.groupby("match_id").team_id.apply(list).to_dict()
    T["opp"] = [[t for t in teams[m] if t != tm][0] if len(teams[m]) == 2 else np.nan for m, tm in zip(T.match_id, T.team_id)]
    T["opp_npxg"] = [xg.get((m, o), 0.0) if o == o else np.nan for m, o in zip(T.match_id, T.opp)]
    corr = {}
    for s, g in T.dropna(subset=["opp_npxg"]).groupby("season"):
        corr[str(s)] = dict(n=len(g), r_t2021=round(float(g.t2021.corr(g.opp_npxg)), 3), r_t20=round(float(g.offball_block.corr(g.opp_npxg)), 3),
                            r_t21=round(float(g.offball_allow.corr(g.opp_npxg)), 3), rho_t2021=round(float(g.t2021.corr(g.opp_npxg, method="spearman")), 3))
    out["team_corr_by_season"] = corr
    pm = U.groupby(["season", "match_id", "player_id", "key"]).agg(v=("val_direct", "sum"), n=("count", "sum")).reset_index()
    dist = {}
    for (s, k), g in pm.groupby(["season", "key"]):
        dist[f"{s}_{'T20' if k == 'offball_block' else 'T21'}"] = dict(player_matches=len(g), mean=round(float(g.v.mean()), 4),
                                                                         p10=round(float(g.v.quantile(0.1)), 4), p50=round(float(g.v.median()), 4),
                                                                         p90=round(float(g.v.quantile(0.9)), 4), count_mean=round(float(g.n.mean()), 2),
                                                                         value_per_count=round(float(g.v.sum() / g.n.sum()), 5))
    out["value_dist_player_match"] = dist
json.dump(out, open(F / "summary.json", "w"), ensure_ascii=False, indent=1, default=str)
print(json.dumps(out, ensure_ascii=False, indent=1, default=str)[:12000])
