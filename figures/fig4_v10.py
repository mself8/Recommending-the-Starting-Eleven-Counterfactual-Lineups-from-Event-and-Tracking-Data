"""Figure 4 v10 (from fig4_v9.py): the same card with the final attack-and-defence player points model
(points_v3_auxd) and the league foreign-player rule: figures/data_auxdfrn/story_v63.json. Axis widened to fit attack +3.22 and total +2.31.
v9: phase card of a real substitution made while losing, in which the model raises attack and lowers defence,
and the substitute scored. Case: Gangwon FC 0-1 down to Jeonbuk Hyundai Motors at home, 2026-09-09 (match 219228), 55 minutes: Kim Dong-hyun (CM) off, Abdallah Hleihil (CF) on,
the only substitution at that stoppage (one earlier substitution is not in the card; the change is measured from the starting eleven); the substitute equalized at 58 minutes (1-1).
The case comes from the list of substitutions made while losing whose substitute scored (VAEP-share model points_v3_auxv). Attack and defence = sums of the five attacking and the five defending rows, in grey. Layout of fig4_v7.py."""
import os
import pandas as pd
import style as S
from names_v7 import get as name
HERE = os.path.dirname(os.path.abspath(__file__))
import json
C = json.load(open(os.path.join(HERE, "data_auxdfrn", "story_v63.json")))
K = pd.DataFrame([dict(C, out_id=187253, in_id=692380, rank_mag=0)])   # match 219228: Kim Dong-hyun off, Abdallah Hleihil on (story_v63.py)
DK = {"bu": "hb", "cr": "mb", "fin": "lb", "tr": "dt", "sp": "ds"}
def draw(rank, lo, hi, step, out):
    r = K[K.rank_mag == rank].iloc[0]
    rows = [(S.ATT_LABEL[k], float(r[k]), S.COLOR[k]) for k in S.PHASES] + [(S.DEF_LABEL[k], float(r[DK[k]]), S.TINT[k]) for k in S.PHASES]
    att, dfn, total = float(r.att), float(r.dfn), float(r.total); assert abs(sum(v for _, v, _ in rows) - total) < 1e-2, (sum(v for _, v, _ in rows), total)
    fig = S.Fig(6.5, 10); lab_r = 108.0; X = S.linear(lo, hi, 118.0, 446.0); n = int(round((hi - lo) / step)); ticks = [round(lo + i * step, 4) for i in range(n + 1)]
    pitch, bh = 12.0, 8.0; y = 24.0; mid = (X(lo) + X(hi)) / 2
    S.arrow_label(fig, mid, 11.0, name(int(r.out_id)), name(int(r.in_id)))
    top = y - 4; ys = []
    for i, _ in enumerate(rows):
        if i == 5: y += 5.0
        ys.append(y); y += pitch
    y_tot = y + 6.0; bottom = y_tot + 3 * pitch - 2
    for t in ticks:
        if t != 0: fig.line(X(t), top, X(t), bottom, S.GRID, 0.4)
    for (lab, v, col), yy in zip(rows, ys):
        fig.text(lab_r, yy + bh / 2, lab, S.SIZE_L, "end", S.INK, vcenter=True); S.hbar(fig, X, yy, bh, 0.0, v, col)
        fig.text(X(v) + (3.0 if v >= 0 else -3.0), yy + bh / 2, S.signed(v), S.SIZE_S, "start" if v >= 0 else "end", S.INK2, vcenter=True)
    for lab, v, yy, col in (("Attack", att, y_tot, "#8f8f8f"), ("Defence", dfn, y_tot + pitch, "#8f8f8f"), ("Total", total, y_tot + 2 * pitch, S.TOTAL)):
        fig.text(lab_r, yy + bh / 2, lab, S.SIZE_L, "end", S.INK, vcenter=True)
        S.hbar(fig, X, yy, bh, 0.0, v, col); fig.text(X(v) + (3.0 if v >= 0 else -3.0), yy + bh / 2, S.signed(v), S.SIZE_S, "start" if v >= 0 else "end", S.INK, vcenter=True)
    fig.line(X(0), top, X(0), bottom, S.AXIS, 0.8)
    S.x_axis(fig, X, bottom + 2, ticks, fmt=lambda v: S.signed(v, 0 if abs(v - round(v)) < 1e-9 else 1) if abs(v) > 1e-9 else "0", label="Change in points difference")
    fig.h = bottom + 2 + 2.5 + 2 + S.CAP_H * S.SIZE_S + 4 + S.CAP_H * S.SIZE_L + 2 + 5; fig.save(out)
    print(out, name(int(r.out_id)), "->", name(int(r.in_id)), round(att, 2), round(dfn, 2), round(total, 2))
draw(0, -1.5, 3.5, 0.5, "fig4_v10")
