# v12: fig6_v10 with the top row kept and the bottom row changed to low block x high block (points prevented) and transition x finish; solid median lines per position group in lighter position colours instead of one grey pair.
# v10: copy of fig6_v10_preview.py with the data switched to figures/data_auxd (fig6_players_all.csv, model only) and the final file name; svg, pdf and png are kept.
"""Preview: Figure 6 in two columns (2 x 2), attack-and-defence player points model; was: three rows, all outfield players, position groups in colour (shape kept). PNG only. Data and values as fig6_v8."""
import repo_paths as RP
import json
import math
import os

import numpy as np
import pandas as pd

import style as S
from fig6_preview_place import place
from names_v6 import get as name

HERE = os.path.dirname(os.path.abspath(__file__))
FIN = f"{RP.DATA}/pipe/player_phase_points/final/fig6_players_{{}}.csv"
PRED = f"{RP.DATA}/pipe/player_phase_points/pred_vaep/season_{{}}.csv"

F = pd.read_csv(f"{RP.REPO}/figures/data_auxd/fig6_players_all.csv").set_index("player_id")   # attack-and-defence player points model, minutes-weighted over 2025-26
assert len(F) == 586 and F.grp.isin(["FW", "MF", "DF"]).all()
NICE = {"bu": 1.0, "cr": 2.0, "fin": 1.0, "tr": 1.0, "sp": 1.0, "mb": 1.0, "hb": 0.5, "lb": 0.5}
NM = {"bu": "build-up", "cr": "create", "fin": "finish", "tr": "transition", "sp": "set play", "mb": "medium-block", "hb": "high-block", "lb": "low-block"}
DEFK = {"hb", "mb", "lb"}                                    # defending values are "prevented" (v6.4)
def axis_label(k): return f"Expected {NM[k]} points prevented per 90" if k in DEFK else f"Expected {NM[k]} points per 90"
PAIRS = [("bu", "cr"), ("cr", "fin"), ("lb", "hb"), ("tr", "fin")]
LAB = ["고승범", "이동경", "린가드", "오베르단", "세징야", "안데르손", "주민규", "김영권", "야잔", "김진수"]
import style_u as U
PC = {g: U.POS[g] for g in ("DF", "MF", "FW")}          # position colours: validated (CVD, contrast); shapes kept as a second cue
def nice(lo, hi, step):
    return max(0.0, math.floor((lo - 0.06 * (hi - lo)) / step) * step), math.ceil((hi + 0.04 * (hi - lo)) / step) * step
W_IN = 6.5
fig = S.Fig(W_IN, 14)
X0, GAPY, T0, HP, RIGHT, GAPX = 40.0, 44.0, 26.0, 150.0, 6.0, 40.0
PW = (fig.w - X0 - RIGHT - GAPX) / 2
M_MAX = float(F.minutes.max()); R_MAX = 3.6
def rad(m): return R_MAX * math.sqrt(m / M_MAX)
kx = fig.w - RIGHT - 220.0
for i, g in enumerate(["DF", "MF", "FW"]):
    S.marker(fig, g, kx + i * 34, 10.0, 3.6, PC[g], S.WHITE, 0.3); fig.text(kx + i * 34 + 7, 10.0, g, S.SIZE_L, "start", S.INK, vcenter=True)
for i, m in enumerate([1000, 5000]):
    cx = kx + 112 + i * 52; fig.circle(cx, 10.0, rad(m), "none", S.INK2, 0.6); fig.text(cx + rad(m) + 3, 10.0, f"{m:,} min", S.SIZE_S, "start", S.INK, vcenter=True)
KO_ID = {}
for pid, r in F.iterrows(): KO_ID.setdefault(r.name_ko, []).append(pid)
for j, (a, b) in enumerate(PAIRS):
    D = F.copy(); D["x"], D["y"] = D["m_" + a], D["m_" + b]
    L = X0 + (j % 2) * (PW + GAPX); R = L + PW; T = T0 + (j // 2) * (HP + GAPY); B = T + HP
    xa, xb = nice(D.x.min(), D.x.max(), NICE[a]); ya, yb = nice(D.y.min(), D.y.max(), NICE[b])
    X, Y = S.linear(xa, xb, L, R), S.linear(ya, yb, B, T)
    xt = [xa + i * NICE[a] / (2 if (xb - xa) / NICE[a] <= 3 else 1) for i in range(int(round((xb - xa) / (NICE[a] / (2 if (xb - xa) / NICE[a] <= 3 else 1)))) + 1)]
    yt = [ya + i * NICE[b] for i in range(int(round((yb - ya) / NICE[b])) + 1)]
    qx, qy = float(D.x.median()), float(D.y.median())
    for v in xt: fig.line(X(v), T, X(v), B, S.GRID, 0.4)
    for v in yt: fig.line(L, Y(v), R, Y(v), S.GRID, 0.4)
    fig.line(L, B, R, B, S.AXIS, 0.5); fig.line(L, T, L, B, S.AXIS, 0.5)
    for v in xt: fig.line(X(v), B, X(v), B + 2.5, S.AXIS, 0.5); fig.text(X(v), B + 4.5 + S.CAP_H * S.SIZE_S, S.num(v, 0 if abs(v - round(v)) < 1e-9 else 1), S.SIZE_S, "middle", S.INK2)
    for v in yt: fig.line(L - 2.5, Y(v), L, Y(v), S.AXIS, 0.5); fig.text(L - 4.5, Y(v), S.num(v, 0 if abs(v - round(v)) < 1e-9 and NICE[b] >= 1 else 1), S.SIZE_S, "end", S.INK2, vcenter=True)
    labs = [int(KO_ID[n][0]) for n in LAB]
    for r in D[~D.index.isin(labs)].sort_values("minutes", ascending=False).itertuples(): S.marker(fig, r.grp, X(r.x), Y(r.y), rad(r.minutes), S.tint(PC[r.grp], 0.45), PC[r.grp], 0.35)
    MC = {g: S.tint(PC[g], 0.35) for g in PC}                   # v12: solid, less saturated
    for g in ("DF", "MF", "FW"):                                # v12: one pair of median lines per position group, over the dots
        mx, my = float(D[D.grp == g].x.median()), float(D[D.grp == g].y.median())
        fig.line(X(mx), T, X(mx), B, MC[g], 1.0); fig.line(L, Y(my), R, Y(my), MC[g], 1.0)
    P = place(D, labs, X, Y, rad, name, (L, T, R, B), X(qx), Y(qy))
    for pid in labs:
        q = P[pid]
        if q["seg"] is not None: fig.line(*q["seg"], S.INK2, 0.4)
    for pid in labs:
        q, r = P[pid], D.loc[pid]; S.marker(fig, r.grp, X(r.x), Y(r.y), rad(r.minutes) + 0.5, PC[r.grp], S.INK, 0.7); fig.text(q["lx"], q["ly"], name(pid), S.SIZE_S, q["anc"], S.INK, vcenter=True, halo=True)
    fig.text((L + R) / 2, B + 25.0, axis_label(a), S.SIZE_L, "middle", S.INK)
    fig.text(L - 27.0, (T + B) / 2, axis_label(b), S.SIZE_L, "middle", S.INK, rotate=-90)   # v6.4: defending values are "prevented"
    print(a, b, "rho", round(float(D.x.corr(D.y, method="spearman")), 2))
fig.h = T0 + 2 * HP + 1 * GAPY + 34.0
fig.save("fig6_v12")
print("saved", fig.w, fig.h, round(fig.h / 72, 2), "in")
