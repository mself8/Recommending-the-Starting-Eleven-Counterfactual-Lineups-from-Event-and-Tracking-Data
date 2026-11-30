import repo_paths as RP
import sys; sys.path.insert(0, f"{RP.REPO}/pipe/recommend_auxv")
import auxfc  # noqa
import numpy as np, torch
import fc
torch.set_num_threads(4)
M, T, OUT_, IN_ = 219228, 4643, 187253, 692380
r = fc.crow("B")[(M, T)]
coach = [int(p) for p in r.coach]; sw = [IN_ if p == OUT_ else p for p in coach]
a0, b0, d0 = fc.mu("B", M, T, coach); a1, b1, d1 = fc.mu("B", M, T, sw)
a0, b0, a1, b1 = (np.asarray(x, float).ravel()[:5] for x in (a0, b0, a1, b1))
PH = ["build-up", "create", "finish", "transition", "set play"]; DP = ["high block", "medium block", "low block", "def. transition", "def. set play"]
print("phase | Gangwon mu (coach XI) | change | % || Jeonbuk mu | change (bar = minus) | %")
for k in range(5):
    print(f"{PH[k]:10s} {a0[k]:6.2f} {a1[k]-a0[k]:+6.2f} {100*(a1[k]/a0[k]-1):+5.1f}% || {DP[k]:15s} {b0[k]:6.2f} {-(b1[k]-b0[k]):+6.2f} {100*(b1[k]/b0[k]-1):+5.1f}%")
print("totals: attack", round(float((a1-a0).sum()),2), "defence", round(float(-(b1-b0).sum()),2), "D change", round(float((a1-a0).sum()-(b1-b0).sum()),2))
