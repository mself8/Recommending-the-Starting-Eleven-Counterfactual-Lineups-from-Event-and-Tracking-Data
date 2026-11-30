"""For checks: number of 5-class phases and of team possessions per team-match on the SkillCorner-aligned matches (2024: 168, 2025: 139, 2026: 22).
Instance = one SkillCorner phase_index (per class after grouping into the 5 classes); merged count = consecutive instances of the same team and the same class count as one.
Number of team possessions: SkillCorner = number of player possessions with first_player_possession_in_team_possession true; ours = number of team possession numbers (tpid) (same frame definition).
python check_sc_counts.py → <DATA_ROOT>/pipe/labels/check/sc_counts_2024.csv (2024 only, old name kept), sc_counts_aligned.csv (all)
"""
import repo_paths as RP
import sys; sys.path.insert(0, f"{RP.REPO}/pipe/labels")
import os
import numpy as np, pandas as pd
from multiprocessing import Pool
import lablib as LB
L = LB.L
SEAS = {**{g: 2024 for g in L.G24}, **{g: 2025 for g in L.G25}, **{g: 2026 for g in L.G26}}


def sc_counts(g):
    F0, P0, S0 = L.pe.load_game(g)
    S = S0[S0.ph.isin(list(L.MAP5))].copy(); S["c"] = S.ph.map(L.MAP5)
    inst = S.groupby(["team", "c"]).phase_index.nunique().unstack(fill_value=0).reindex(columns=range(5), fill_value=0)
    Q = S0.drop_duplicates("phase_index").sort_values("phase_index"); Q = Q[Q.ph != "disruption"].copy(); Q["c"] = Q.ph.map(L.MAP5)
    ch = (Q.team != Q.team.shift()) | (Q.c != Q.c.shift()) | (Q.po != Q.po.shift())
    mer = Q[ch].groupby(["team", "c"]).size().unstack(fill_value=0).reindex(columns=range(5), fill_value=0)
    sc_tp = S0.first_pp.fillna(False).astype(bool).groupby(S0.team).sum()
    X = pd.read_parquet(f"{L.l4.CACHE}/{g}_feat.parquet", columns=["team", "tpid"]); X = X[X.team > 0]
    our_tp = X.groupby("team").tpid.nunique()
    out = []
    for t in inst.index:
        out.append(dict(match_id=g, season=SEAS[g], team_id=int(t), **{f"inst_{k}": int(inst.loc[t, k]) for k in range(5)},
                        **{f"merged_{k}": int(mer.loc[t, k]) if t in mer.index else 0 for k in range(5)}, sc_poss=int(sc_tp.get(t, 0)), our_poss=int(our_tp.get(t, 0))))
    return out


if __name__ == "__main__":
    os.makedirs(f"{LB.OUT}/check", exist_ok=True)
    with Pool(4) as p: R = p.map(sc_counts, sorted(SEAS), chunksize=2)
    D = pd.DataFrame([r for rr in R for r in rr]); D.to_csv(f"{LB.OUT}/check/sc_counts_aligned.csv", index=False)
    D[D.season == 2024].drop(columns=["season", "sc_poss", "our_poss"]).to_csv(f"{LB.OUT}/check/sc_counts_2024.csv", index=False)
    for s, d in D.groupby("season"):
        print(s, "경기", d.match_id.nunique(), "· 인스턴스 평균", {L.KO5[k]: round(d[f"inst_{k}"].mean(), 1) for k in range(5)},
              "· 팀 소유 스킬코너", round(d.sc_poss.mean(), 1), "우리", round(d.our_poss.mean(), 1))
