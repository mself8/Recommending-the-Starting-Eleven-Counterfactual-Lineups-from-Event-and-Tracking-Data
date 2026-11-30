import repo_paths as RP
import sys; sys.path.insert(0, f"{RP.REPO}/pipe/recommend_auxv")
import auxfc  # noqa
import numpy as np, pandas as pd, torch
import fc, opp_swap as OS, opp_analyze as OA
torch.set_num_threads(4)
M, T = 219079, 4643; OPPS = {4654: "Anyang", 4641: "Jeju", 4646: "Incheon"}
cr = fc.crow("B")[(M, T)]; r = dict(match_id=M, team_id=T, opp_id=int(cr.opp_id), date=str(cr.date)[:10], pool=list(cr.pool))
B = OS.build("B"); sD = fc.sD("B"); PM = B["PM"]
R_ = {(int(x["match_id"]), int(x["team_id"])): x for x in pd.read_pickle(f"{RP.DATA}/pipe/recommend_auxdfrn/rec_grid_auxdfrn/prop_2026.pkl")}
xi = [int(p) for p in R_[(M, T)]["rec"]]
print("xi", xi)
PH = ["bu", "cr", "fin", "tr", "sp"]; FEAT = ["own record", "opp conceded record", "Elo diff", "home"]
rows = []
for o, nm in OPPS.items():
    cs = OA.scorer_for(B, r, o, sD)
    mA, mB = cs.mu(np.asarray([[cs.idx[p] for p in xi]])); muA = mA.mean(0)[0].numpy(); muB = mB.mean(0)[0].numpy()
    FA, FB, lm = OS.team_rows(B, M, T, int(cr.opp_id), o, r["date"])
    Fz = torch.as_tensor(B["sc"](FA[None])[0][:, PM.tc], dtype=torch.float32)
    contrib = torch.stack([Fz * tl.tw for tl in PM.tails]).mean(0).detach().numpy()      # [5 phases, 4 features]
    zA = (cs.zA.mean(0) if cs.zA.dim() > 1 else cs.zA).detach().numpy()
    for k, ph in enumerate(PH):
        rows.append(dict(opp=nm, phase=ph, mu=float(muA[k]), logmu=float(np.log(muA[k])), z=float(zA[k]), rest=float(np.log(muA[k]) - zA[k]), raw_conceded=float(FA[k, 1]), **{FEAT[j]: float(contrib[k, j]) for j in range(4)}))
D = pd.DataFrame(rows)
pd.set_option("display.width", 220)
print(D[D.phase == "cr"].round(3).to_string(index=False))
c = D[D.phase == "cr"].set_index("opp").drop(columns=["phase"])
for a, b in (("Jeju", "Anyang"), ("Anyang", "Incheon"), ("Jeju", "Incheon")):
    d = c.loc[a] - c.loc[b]
    print(f"{a}-{b}: log mu diff {d.logmu:+.3f} (x{np.exp(d.logmu):.2f}) = opp conceded record {d['opp conceded record']:+.3f} + Elo {d['Elo diff']:+.3f} + own/home {d['own record'] + d['home']:+.3f} + players&set block {d.rest:+.3f} (z diff {d.z:+.3f})")
D.to_csv(f"{RP.SCRATCH}/fig3_decomp.csv", index=False)
