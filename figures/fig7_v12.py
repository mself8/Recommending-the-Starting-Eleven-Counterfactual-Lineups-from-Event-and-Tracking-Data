# fig7_v12 = final Figure 7 of the paper (FC Anyang back line): fig7_v11.py with month-day date labels ("Mar 2", American style); svg, pdf and png are kept.
# Final for manuscript v6.4: copy of fig7_v12_preview.py with the data switched to figures/data_auxdfrn and the final file name; svg, pdf and png are kept.
"""Figure 7 v10: the season strip of fig7_v9 alone (no pitches, arrow or legend), redrawn larger; FC Anyang 2026 (K League 1).
Two rows of 35 league matches in order, recommended and coach: dark cell = back three, light cell = back four; under the coach row, a band per
period with the number of matches, league points per match and dates. No player names, no phase colours. Data: figures/data/
fig7_anyang2026_shapes.csv (checked: recommendation back four in 35 of 35; coach back three in the first six, then back four in 29).
"""
import os
from datetime import date

import pandas as pd

import style as S
import style_u as U

HERE = os.path.dirname(os.path.abspath(__file__))
SH = pd.read_csv(os.path.join(HERE, "data_auxdfrn", "fig7_anyang2026_shapes.csv"))
assert len(SH) == 35 and (SH.rec_back == 4).all() and (SH.coach_back.iloc[:6] == 3).all() and (SH.coach_back.iloc[6:] == 4).all()
P3, P4 = SH.points.iloc[:6].mean(), SH.points.iloc[6:].mean()
assert (f"{P3:.2f}", f"{P4:.2f}") == ("1.00", "1.38")


def nice(d):
    d = date.fromisoformat(str(d)[:10])
    return f"{d.strftime('%b')} {d.day}"


fig = S.Fig(6.5, 10)
lab_r, x_first, x_last = 74.0, 84.0, fig.w - 9.0
step = (x_last - x_first) / (len(SH) - 1)
cell = 10.6
y_rec, y_coach = 22.0, 41.0
fig.text(lab_r, y_rec, "Recommended", S.SIZE_L, "end", S.INK, vcenter=True)
fig.text(lab_r, y_coach, "Coach", S.SIZE_L, "end", S.INK, vcenter=True)
fig.text(x_last + cell / 2, 8.5, "a back four in all 35 matches", S.SIZE_S, "end", S.INK2)


def cell_at(i, yc, back):
    x = x_first + i * step
    if back == 3:
        fig.rect(x - cell / 2, yc - cell / 2, cell, cell, fill=U.POS["DF"])
        fig.text(x, yc, "3", S.SIZE_L, "middle", S.WHITE, "bold", vcenter=True)
    else:
        fig.rect(x - cell / 2 + 0.3, yc - cell / 2 + 0.3, cell - 0.6, cell - 0.6, fill="#e4e7f6", stroke="#a8b0e0", sw=0.5)
        fig.text(x, yc, "4", S.SIZE_L, "middle", "#2d3a8f", vcenter=True)


for i, r in SH.iterrows():
    cell_at(i, y_rec, int(r.rec_back))
    cell_at(i, y_coach, int(r.coach_back))
y_band = y_coach + cell / 2 + 5.0
for a, b, n, p, fill in ((0, 5, "6 matches", P3, "#b8bfea"), (6, 34, "29 matches", P4, "#e4e7f6")):
    xa, xb = x_first + a * step - cell / 2, x_first + b * step + cell / 2
    fig.rect(xa, y_band, xb - xa, 7.0, fill=fill)
    cx = (xa + xb) / 2
    y0 = y_band + 7.0 + 12.0
    fig.text(cx, y0, n, S.SIZE_L, "middle", S.INK, "bold")
    fig.text(cx, y0 + 12.0, f"{p:.2f} league points per match", S.SIZE_L, "middle", S.INK)
    fig.text(cx, y0 + 22.5, f"{nice(SH.date.iloc[a])} – {nice(SH.date.iloc[b])}", S.SIZE_S, "middle", S.INK2)
fig.h = y_band + 7.0 + 12.0 + 22.5 + 8.0
fig.save("fig7_v12")
print("fig7_v12 saved", fig.w, round(fig.h, 1), "| v9 height 387.8 -> ratio", round(fig.h / 387.8, 2))
