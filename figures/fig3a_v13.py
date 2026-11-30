# v13: fig3a_v12 without the two group headers ("Gangwon FC", "Conceded by Gangwon FC"), for consistency with the other figures; a gap between the attacking and defending rows as in Figures 4 and 8.
# v12: fig3a_v11.py with grey dots (no position colours, no key); was a copy of fig3a_v10_preview.py with the data switched to figures/data_auxdfrn and the final file name; svg, pdf and png are kept.
"""Figure 3 v7 (from fig3a_v6): the same eleven, different opponents (full width), joint model (count version, B_aux).

Case: Gangwon FC at home to FC Anyang, 2026-03-15 (match 219079, 1-1). The eleven is the new model's recommendation against the
actual opponent FC Anyang (4-4-2); the recommendations against Jeju SK FC and Incheon United are the same eleven. Only the opponent
changes (figcand/opp_swap.py rule: the opponent's last starting eleven before that date and its team terms; the actual opponent goes
in by the same rule). Bars = expected phase points per team-match: Gangwon's five attacking phases and the opponent's five attacking
phases, drawn as the points Gangwon concedes in the paired defending phase. The band and the numbers are on two fixed rows, create and
the medium block (the same rule as in the paper). Bottom row = predicted points difference (numbers only).
Data: figures/data_auxdfrn/fig3a_v5_mu.csv, fig3a_v5_xi_positions.csv (pipe/recommend_auxv/fig_data_aux.py, run through frn/run_story_frn.py).
"""
import os

import pandas as pd

import figv5 as F
import style as S
from names_v6 import get as name
import style_u as U
U.apply()

HERE = os.path.dirname(os.path.abspath(__file__))
MU = pd.read_csv(os.path.join(HERE, "data_auxdfrn", "fig3a_v5_mu.csv"))
XI = pd.read_csv(os.path.join(HERE, "data_auxdfrn", "fig3a_v5_xi_positions.csv"))
ORDER = [4654, 4641, 4646]                       # actual first, then the two others by predicted points difference
MU = MU.set_index("opp_id").loc[ORDER]
EMPH = {"us_cr", "opp_cr"}                        # fixed: create and the medium block, the two rows discussed in Section 5.1

W_IN = 6.5
fig = S.Fig(W_IN, 10)
# ---------------- small pitch: the fixed eleven
PW = 84.0
x_p, top = 6.0, 34.0
fig.text(x_p + PW / 2, 10.5, "Gangwon FC", S.SIZE_L, "middle", S.INK)
fig.text(x_p + PW / 2, 22.0, XI["shape"].iloc[0], S.SIZE_S, "middle", S.INK2)
P, s, ph = F.formation(fig, x_p, top, PW, XI.to_dict("records"), set(), name)

# ---------------- bars: three opponents
lab_r = x_p + PW + 8.0 + S.text_width("Defending transition", S.SIZE_S)
col0, col_gap = lab_r + 8.0, 10.0
colw = (fig.w - 6.0 - col0 - 2 * col_gap) / 3
VMAX = 62.0
rows = [(S.ATT_LABEL[k], f"us_{k}", S.COLOR[k], k) for k in S.PHASES] + \
       [(S.DEF_LABEL[k], f"opp_{k}", S.TINT[k], k) for k in S.PHASES]
rp, bh = 11.6, 7.4
y = top + 2.0
ys = []
for lab, key, col, k in rows:
    if key == f"opp_{S.PHASES[0]}":                # a gap between the attacking and the defending rows (Figures 4 and 8)
        y += 4.0
    ys.append(y)
    y += rp
y_d = y + 6.0
for j, o in enumerate(ORDER):
    cx = col0 + j * (colw + col_gap)
    fig.text(cx, 10.5, f"v {MU.loc[o, 'opp_en']}", S.SIZE_L, "start", S.INK)
    fig.text(cx, 22.0, "actual" if bool(MU.loc[o, "actual"]) else "hypothetical", S.SIZE_S, "start", S.INK2)
X0 = [col0 + j * (colw + col_gap) for j in range(3)]
for (lab, key, col, k), yy in zip(rows, ys):
    if key is None:
        fig.text(lab_r, yy + bh / 2, lab, S.SIZE_S, "end", S.INK, "bold", vcenter=True)
        continue
    vals = [float(MU.loc[o, key]) for o in ORDER]
    emph = key in EMPH
    if emph:
        fig.rect(lab_r - 62.0, yy - 1.9, fig.w - 6.0 - (lab_r - 62.0), bh + 3.8, fill="#efefef")
    fig.text(lab_r, yy + bh / 2, lab, S.SIZE_S, "end", S.INK, "bold" if emph else "normal", vcenter=True)
    for j, v in enumerate(vals):
        X = S.linear(0.0, VMAX, X0[j], X0[j] + colw)
        fig.rect(X(0), yy, X(v) - X(0), bh, fill=col)
        if emph:
            fig.text(X(v) - 2.0, yy + bh / 2, S.num(v, 1), S.SIZE_S, "end", S.text_on(col), "bold", vcenter=True)
for j in range(3):
    fig.line(X0[j], ys[0] - 2.0, X0[j], ys[-1] + bh + 2.0, S.AXIS, 0.7)
fig.text(lab_r, y_d + 4.0, "Points difference", S.SIZE_S, "end", S.INK, vcenter=True)
for j, o in enumerate(ORDER):
    fig.text(X0[j], y_d + 4.0, S.signed(float(MU.loc[o, "D"])), S.SIZE_L, "start", S.INK, "bold", vcenter=True)
fig.h = max(top + ph, y_d + 12.0) + 6.0
fig.save("fig3a_v13")
print("fig3a_v13 saved", fig.w, round(fig.h, 1), [(MU.loc[o, "opp_en"], float(MU.loc[o, "D"])) for o in ORDER])
