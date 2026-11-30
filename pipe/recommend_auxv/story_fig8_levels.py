import repo_paths as RP
import sys; sys.path.insert(0, f"{RP.REPO}/pipe/recommend_auxv")
import auxfc  # noqa
import numpy as np, torch
import fc
torch.set_num_threads(4)
M, T, HGR, MO = 165460, 4654, 500836, 500848
r = fc.crow("A")[(M, T)]; coach = [int(p) for p in r.coach]; sw = [MO if p == HGR else p for p in coach]
a0, b0, _ = fc.mu("A", M, T, coach); a1, b1, _ = fc.mu("A", M, T, sw)
a0, b0, a1, b1 = (np.asarray(x, float).ravel()[:5] for x in (a0, b0, a1, b1))
PH = ["build-up", "create", "finish", "transition", "set play"]
for k in range(5): print(f"{PH[k]:10s} Anyang {a0[k]:6.2f} {a1[k]-a0[k]:+5.2f} ({100*(a1[k]/a0[k]-1):+4.1f}%) | Daejeon {b0[k]:6.2f} {-(b1[k]-b0[k]):+5.2f} ({100*(b1[k]/b0[k]-1):+4.1f}%)")
print("totals Anyang", round(float(a0.sum()),1), "Daejeon", round(float(b0.sum()),1), "| swap D change", round(float((a1-a0).sum()-(b1-b0).sum()),2))
