"""Data of Figure 5 and Table D7 (player auxiliary model): picks the manuscript's example rows from the absence case file (absence_cases_morning.csv,
data_aux) and writes the new values of Table D7. The columns are those of the manuscript version (figures/data/absence_examples_morning.csv, tableD7_v6.csv).
Output: figures/data_aux/absence_examples_morning.csv, tableD7_aux.csv"""
import auxfc                                                                   # noqa: F401
import numpy as np
import pandas as pd
import fc

A, O = fc.FIGD, auxfc.FIGD_OLD; g = fc.games(); pl = fc.squads().copy(); pl["date"] = pl.game_id.map(g.date).astype(str).str[:10]; pl["season"] = pl.game_id.map(g.season)
last = pl.groupby(["season", "team_id", "player_id"]).date.max().to_dict(); C = pd.read_csv(A / "absence_cases_morning.csv"); C["returns_same_team"] = [last.get((s, t, p), "0") > d for s, t, p, d in zip(C.season, C.team_id, C.absent_id, C.date)]
EXO = pd.read_csv(O / "absence_examples_morning.csv"); key = list(zip(EXO.season, EXO.match_id, EXO.team_id, EXO.absent_id)); C_ = C.set_index(["season", "match_id", "team_id", "absent_id"]); EX = pd.DataFrame([C_.loc[k].to_dict() | dict(season=k[0], match_id=k[1], team_id=k[2], absent_id=k[3]) for k in key if k in C_.index])[EXO.columns]
EX.to_csv(A / "absence_examples_morning.csv", index=False); print("예시 행", len(EX), "/", len(EXO))
# Figure 5 example: Han Kook-young absent (165334, 4640, 62069)
ex = EX[(EX.match_id == 165334) & (EX.team_id == 4640) & (EX.absent_id == 62069)].iloc[0]; CA = pd.read_csv(A / "absence_cands_morning.csv"); CA = CA[(CA.match_id == 165334) & (CA.team_id == 4640) & (CA.absent_id == 62069)]; pick = int(ex.pick_id)
print("그림 5:", dict(pick=pick, best_id=int(ex.best_id), slot_agree=bool(ex.slot_agree), n_bench=int(ex.n_bench), loss=round(float(ex.loss_total), 2), cands=[(int(r.cand_id), round(float(r.total), 2)) for r in CA.itertuples()]))
TD = pd.read_csv(O / "tableD7_v6.csv"); kn = {62069: "Han Kook-young", pick: "Bismark Adjei-Boateng"}
rows = []
def row(pid, name, role, v, order, rank):
    return dict(rank=rank, player_id=pid, player=name, pos=TD.pos.iloc[0], role=role, our_bu=v["bu"], our_cr=v["cr"], our_fin=v["fin"], our_tr=v["tr"], our_sp=v["sp"], opp_bu=v["hb"], opp_cr=v["mb"], opp_fin=v["lb"], opp_tr=v["dt"], opp_sp=v["ds"], dD=v["total"], order=order)
L = {"bu": float(ex.loss_bu), "cr": float(ex.loss_cr), "fin": float(ex.loss_fin), "tr": float(ex.loss_tr), "sp": float(ex.loss_sp), "hb": -float(ex.loss_hb), "mb": -float(ex.loss_mb), "lb": -float(ex.loss_lb), "dt": -float(ex.loss_dt), "ds": -float(ex.loss_ds), "total": float(ex.loss_total)}
rows.append(row(62069, "Han Kook-young", "absent starter (in the coach's pick's place)", {k: round(v, 2) for k, v in L.items()}, 1, ""))
rows.append(row(pick, "Bismark Adjei-Boateng", "coach's pick", {k: 0.0 for k in L}, 2, 1))
for r in CA.itertuples():
    c = {k: float(getattr(r, k)) for k in ("bu", "cr", "fin", "tr", "sp")}; c.update(hb=-float(r.hb), mb=-float(r.mb), lb=-float(r.lb), dt=-float(r.dt), ds=-float(r.ds), total=float(r.total)); rows.append(row(int(r.cand_id), str(fc.roman(int(r.cand_id), 165334)), "bench candidate", {k: round(v, 2) for k, v in c.items()}, len(rows) + 1, 2))
pd.DataFrame(rows).to_csv(A / "tableD7_aux.csv", index=False); print(pd.DataFrame(rows)[["player", "role", "our_bu", "our_cr", "our_fin", "our_tr", "our_sp", "opp_bu", "opp_cr", "opp_fin", "opp_tr", "opp_sp", "dD"]].to_string(index=False)); print("원고판:"); print(TD.to_string(index=False))
