"""Numbers of Section 3 and Appendices A, B and E that no other script writes (rows of paper/numbers.csv, checked by
paper/check_numbers.py). Each value is computed from the code or the saved outputs that the paper used:
  kappa        shrinkage of the team records (Appendix A.1): kappa() of the label step that wrote the team records,
               pipe/ingest26/labels_main/points_eval.py, = 20 / attempts of the phase per team-match in 2024
  splits       fit and validation matches of the final model per test season (result.json of points_v3_auxd)
  tensor       Table 2 and Section 3.3.1: rows of the input tensor by group, row families, zones, phases, lanes per band
               (pipe/tensor/config.py and zones.py), and the kinds of action counted in a second row (Appendix E)
  model_sizes  widths of the trained final model, read from its saved weights (seed 0; the two test seasons agree)
  fig2         Figure 2: date and segment points of the possession shown (figures/data/fig2_possessions.csv)
  seasons      first and last season of the match table; excluded = totals of the matches left out (Appendix E)
  arithmetic   the worked numbers of Sections 3.3.3 and 3.3.4
python paper/numbers_C.py   (output: printed and <REPO_ROOT>/plan/numbers_C.json)"""
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import repo_paths as RP

PIPE = Path(f"{RP.DATA}/pipe"); LAB = PIPE / "labels26"; RUN = PIPE / "model" / "points_v3_auxd"; ROOT = PIPE / "model" / "points_v3" / "root"
GROUPS = [("passes", "E01", "E12"), ("crosses_restarts", "E13", "E22"), ("receptions_carries_takeons_badtouches", "E23", "E27"),
          ("shots", "E28", "E30"), ("defensive_actions", "E31", "E46"), ("goalkeeper", "G01", "G05"), ("runs", "T01", "T08"),
          ("passing_options", "T09", "T10"), ("pressing", "T11", "T19"), ("offball_defending", "T20", "T21")]


def kappa():
    sys.path.insert(0, os.path.join(RP.REPO, "pipe", "ingest26", "labels_main"))
    import points_eval                                                           # noqa: E402  the copy that wrote labels26/team_terms_points_clear
    k, n = points_eval.kappa()
    return dict(kappa=k, attempts_per_team_match_2024=n)


def splits():
    out = {}
    for te, s in (("A", "2025"), ("B", "2026")):
        r = json.load(open(RUN / f"{te}_aux" / "result.json")); n = r["n_fit"] + r["n_val"]
        out[s] = dict(n_fit=r["n_fit"], n_val=r["n_val"], fit_share=r["n_fit"] / n, val_share=r["n_val"] / n)
    return out


def tensor():
    sys.path.insert(0, os.path.join(RP.REPO, "pipe", "tensor"))
    import config as CFG                                                         # noqa: E402
    import zones                                                                 # noqa: E402
    ids = [r["id"] for r in CFG.ROWS]
    groups = {g: ids.index(b) - ids.index(a) + 1 for g, a, b in GROUPS}
    assert sum(groups.values()) == len(ids), "the groups must cover every row once"
    fams = sorted({i[0] for i in ids})
    L, W = 105.0, 68.0; y = np.linspace(0.01, W - 0.01, 4001)
    lanes = [len(np.unique(zones.zone12(np.full_like(y, (q + 0.5) * L / 4), y))) for q in range(4)]
    twice = int(CFG.RECOVERY_WITH_ACTION == "count") + 2 * int(CFG.DUEL_BLOCK_WITH_ACTION == "count")   # recoveries; duels and blocks
    return dict(rows=len(ids), groups=groups, families=len(fams), family_letters=fams, zones=int(CFG.NZ), phases=len(CFG.PHASES),
                bands=len(lanes), lanes_by_band=lanes, kinds_counted_twice=twice)


def model_sizes():
    sh = {}
    for te in ("A", "B"):
        sd = torch.load(RUN / f"{te}_aux" / "seed0.pt", map_location="cpu", weights_only=False)
        sh[te] = {k: list(v.shape) for k, v in sd.items() if hasattr(v, "shape")}
    assert sh["A"] == sh["B"], "the two test seasons have different widths"
    s = sh["A"]
    return dict(
        tensor_index=s["enc.menc.tidx"], scalars=s["enc.menc.sidx"][0],
        zone_map_in=s["enc.menc.percat.weight"][1], zone_map_out=s["enc.menc.percat.weight"][0],
        families=sum(1 for k in s if k.startswith("enc.menc.famlin.") and k.endswith(".weight")), family_width=s["enc.menc.famlin.0.weight"][0],
        merge_in=s["enc.menc.mix.weight"][1], merge_out=s["enc.menc.mix.weight"][0], phase_gain=s["enc.menc.phg"],
        scalar_map_in=s["enc.menc.slin.weight"][1], scalar_map_out=s["enc.menc.slin.weight"][0],
        output_map_in=s["enc.menc.out.1.weight"][1], output_map_out=s["enc.menc.out.1.weight"][0],
        attention_vector=s["enc.att.1.weight"][1], day_gap_embedding=s["enc.dt.weight"][0],
        head_in=s["head.weight"][1], head_out=s["head.weight"][0], side_vectors=s["side.weight"][0], side_width=s["side.weight"][1],
        set_attention_blocks=len({k.split(".")[1] for k in s if k.startswith("sabs.")}), set_width=s["sabs.0.n1.weight"][0],
        set_feed_forward=s["sabs.0.ff.0.weight"][0], pma_queries=s["pma.seed"][1],
        mlp=[s["g.1.weight"][1], s["g.1.weight"][0], s["g.3.weight"][0]],
        player_points_head_in=s["ax_w"][1], player_points_head_out=s["ax_w"][0], player_points_team_coefs=s["ax_g"][1])


def fig2():
    D = pd.read_csv(Path(f"{RP.REPO}/figures/data/fig2_possessions.csv")); d = D[D.possession == 2]
    seg = d.groupby("segment").segment_pts.agg(["min", "max"]); assert (seg["min"] == seg["max"]).all()
    return dict(match_id=int(d.match_id.iloc[0]), date=str(d.date.iloc[0]), segment_points=[int(v) for v in seg["min"]])


def data_counts():
    G = pd.read_parquet(LAB / "games.parquet", columns=["match_id", "season"]); P = pd.read_parquet(LAB / "points_clear.parquet", columns=["match_id"])
    E = pd.read_csv(LAB / "exclude_lineup.csv"); X = pd.read_csv(ROOT / "exclude_v3.csv"); tracked = set(P.match_id)
    tr = [m for m in X.match_id if m not in set(E.match_id) and m in tracked]          # as in paper/data_numbers.py
    return dict(seasons=dict(first=int(G.season.min()), last=int(G.season.max())), excluded=dict(lineup_total=int(len(E)), tracking_total=int(len(tr))))


def arithmetic():
    return dict(recency_six_weeks_vs_last_week=2 ** (-(42 - 7) / 45), exp_0_1=math.exp(0.1), attack_score_0_1_gain=math.exp(0.1) - 1,
                defence_score_0_1_cut=1 - math.exp(-0.1))


def main():
    out = dict(**kappa(), splits=splits(), tensor=tensor(), model_sizes=model_sizes(), fig2=fig2(), **data_counts(), arithmetic=arithmetic())
    print(json.dumps(out, indent=1))
    d = Path(f"{RP.REPO}/plan"); d.mkdir(parents=True, exist_ok=True); json.dump(out, open(d / "numbers_C.json", "w"), indent=1)


if __name__ == "__main__":
    main()
