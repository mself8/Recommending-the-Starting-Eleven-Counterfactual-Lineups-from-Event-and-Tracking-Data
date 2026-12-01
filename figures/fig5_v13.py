# fig5_v13 = final Figure 6 of the paper (page layout "text, figure, text"; target height 155 pt, v12 184 pt): fig5_v12 drawn shorter, nothing squeezed,
#   type sizes unchanged. Photos 27 pt (v12: 32; not below 26), rows 29 pt apart (photo + 2; v12: 34), bars 12 pt (v12: 14, same share of the row), the colour key
#   2.5 pt nearer the top edge and the rows 14 pt nearer the key. Name, photo and bar still share each row's centre; legend, symbols and totals as v12. svg, pdf and png are kept.
# fig5_v12: a copy of fig5_v12_preview.py with the final file name; svg, pdf and png are kept.
# v12 preview (larger player photos): fig5_v11_preview with the head-and-shoulders photos twice as high (32 pt), rows 34 pt apart (photo + 2 pt) and
#   bars 14 pt thick (v11: 16 pt photos, 17 pt rows, 10 pt bars); name, photo and bar share the row centre. The wider photo column pushes the bar block's left end
#   right; its right end stays where v11 had it (5 pt before the widest total), so the scale is 6% shorter. Legend, symbols and totals as v11. PNG only.
# v11 preview (a cut-out player photo right of each name, head and shoulders fitted to the row; the bars move right; legend and symbols unchanged): fig5_v10 with the 2025 Jeonbuk
#   portal photos (figures/photos/) cut to head and shoulders (the same pixel box for the three, from 8 px above the top of the hair), 16 pt high in a 17 pt row, in one column
#   after the longest name; the bar block (grid, bars, axis and its label) moves right by the same amount so it starts 4 pt after the photos. Legend, symbols, totals as v10.
#   PNG only; the Table D7 values are not written (fig5_v10.py writes them).
"""Figure 5 v10 (final for manuscript v6.4; from fig5_v9.py): data from figures/data_auxdfrn (adopted attack-and-defence model,
league foreign-player rule), Table D7 values to data_auxdfrn/tableD7_v10.csv, Bismark Adjei Boateng without the hyphen (league English name).
v8 (from fig5_v7): replacing an absent starter, joint model (count version, A_aux); also writes the Table D7 values
(data_auxv/tableD7_v9.csv). Layout, star and diamond as in v7.

Case: Jeonbuk Hyundai Motors at FC Anyang, 2025-03-30 (match 165334, FC Anyang at home, 0-1). Han Kook-young (CM, started all five of
Jeonbuk's matches before it) was sent off against Pohang Steelers on 2025-03-16 and was not in the squad. The coach's pick, the starter
of his position group with the lowest start rate before the match, is Bismark Adjei-Boateng; the only other candidate of the group on
the bench is Kwon Chang-hoon. Values relative to the coach's pick against the opponent's expected eleven (its previous starting eleven),
as in Section 5.3: figures/data_auxv/absence_cands_morning.csv (candidates; bu..ds are changes in our points difference) and
absence_examples_morning.csv (loss_*: Han Kook-young in the pick's place). Reference row (open bars): Han Kook-young.
"""
import base64
import io
import math
import os

import numpy as np
import pandas as pd
from PIL import Image

import style as S
from names_v6 import get as name

HERE = os.path.dirname(os.path.abspath(__file__))
MATCH, TEAM, ABSENT = 165334, 4640, 62069
EX = pd.read_csv(os.path.join(HERE, "data_auxdfrn", "absence_examples_morning.csv"))
EX = EX[(EX.match_id == MATCH) & (EX.team_id == TEAM) & (EX.absent_id == ABSENT)].iloc[0]
CA = pd.read_csv(os.path.join(HERE, "data_auxdfrn", "absence_cands_morning.csv"))
CA = CA[(CA.match_id == MATCH) & (CA.team_id == TEAM) & (CA.absent_id == ABSENT)]
PICK = int(EX.pick_id)
assert int(EX.best_id) == PICK and bool(EX.slot_agree) and int(EX.n_bench) == len(CA) == 1
ATT = ["bu", "cr", "fin", "tr", "sp"]
DEF = ["hb", "mb", "lb", "dt", "ds"]
def nm(pid):
    return "Bismark Adjei Boateng" if int(pid) == 411440 else name(pid)   # v6.4: league English name, no hyphen


def parts(r, pre=""):
    return [(float(r[f"{pre}{k}"]), S.COLOR[p]) for k, p in zip(ATT, S.PHASES)] + \
           [(float(r[f"{pre}{k}"]), S.TINT[p]) for k, p in zip(DEF, S.PHASES)]


BEST = int(EX.best_id)                                # the model's first choice for the place (here the coach's pick too)
rows = [dict(pid=PICK, coach=True, ref=False, p=[(0.0, S.COLOR[p]) for p in S.PHASES] + [(0.0, S.TINT[p]) for p in S.PHASES], tot=0.0)]
for _, r in CA.iterrows():
    p = parts(r)
    assert abs(sum(v for v, _ in p) - r.total) < 1e-3 and not bool(r.is_pick)
    rows.append(dict(pid=int(r.cand_id), coach=False, ref=False, p=p, tot=float(r.total)))
p = parts(EX, "loss_")
assert abs(sum(v for v, _ in p) - EX.loss_total) < 1e-3
rows.append(dict(pid=ABSENT, coach=False, ref=True, p=p, tot=float(EX.loss_total)))
rows.sort(key=lambda d: -d["tot"])

lo = min(sum(v for v, _ in d["p"] if v < 0) for d in rows)
hi = max(sum(v for v, _ in d["p"] if v > 0) for d in rows)
d0, d1 = 2 * math.floor(lo / 2), 2 * math.ceil(hi / 2)
ticks = list(range(d0, d1 + 1, 2))

PHOTO = {62069: "Han_Kook-young.png", 411440: "Bismark_Adjei_Boateng.png", 214970: "Kwon_Chang-hoon.png"}   # v11: 2025 Jeonbuk photos (K League portal)
# sources (raw bytes): https://d2tfp74nsbbrkr.cloudfront.net/v1/player/2025/K05/player_<K League id>.png, ids 20170283 (Han), 20230323 (Boateng), 20130108 (Kwon)
assert sorted(PHOTO) == sorted(d["pid"] for d in rows)
CROP_PAD, CROP_H = 8, 212          # head and shoulders: from 8 px above the top of the hair, 212 px down (256 x 341 photos), the same box for the three
PH_H = 27.0                        # v13 (v12: 32, twice v11); rows PH_H + 2 apart
H_TARGET = 155.0                   # v13: height for the page layout (v12: 184)
NAME_X, PH_GAP = 23.0, 4.0


def head_shoulders(pid):
    """Head-and-shoulders cut of the portal photo; returns (width at PH_H, base64 PNG)."""
    im = Image.open(os.path.join(HERE, "photos", PHOTO[pid])).convert("RGBA")
    top = int(np.nonzero((np.asarray(im)[:, :, 3] > 128).any(1))[0].min()) - CROP_PAD
    im = im.crop((0, top, im.width, top + CROP_H))
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return PH_H * im.width / im.height, base64.b64encode(buf.getvalue()).decode()


PH = {d["pid"]: head_shoulders(d["pid"]) for d in rows}
PH_X = NAME_X + max(S.text_width(nm(d["pid"]), S.SIZE_L) for d in rows) + PH_GAP   # one photo column after the longest name
X_L = PH_X + max(w for w, _ in PH.values()) + PH_GAP                                # the bar block starts 4 pt after the photos (v10: 117)
X_R = 468.0 - 6.0 - max(S.text_width(S.signed(d["tot"]), S.SIZE_S) for d in rows) - 5.0   # v12: right end 5 pt before the widest total, as v11 (v10: 418)

W_IN = 6.5
fig = S.Fig(W_IN, 10)
X = S.linear(d0, d1, X_L, X_R)

# legend: attacking phases (row 1) over their paired defending phases (row 2)
lx, colw, sq = 8.0, 84.0, 7.5
for j, k in enumerate(S.PHASES):
    for i, (lab, col) in enumerate(((S.ATT_LABEL[k], S.COLOR[k]), (S.DEF_LABEL[k], S.TINT[k]))):
        x, y = lx + j * colw, 6.5 + i * 11.5                          # v13: 2.5 pt higher (v12: 9.0)
        fig.rect(x, y - sq / 2, sq, sq, fill=col)
        fig.text(x + sq + 3.5, y, lab, S.SIZE_S, vcenter=True)

pitch, bh = PH_H + 2.0, 12.0                                                      # v13 (v12: 34, 14; v11: 17, 10)
top = 27.0                                                                         # v13 (v12: 41); the rows are pitch-tall bands below it
fig.text(fig.w - 6, top + 4.0, "Total", S.SIZE_S, "end", S.INK2)                  # v13: just above the first total, clear below the colour key (top - 4 would sit level with its second line)
ys = [top + pitch / 2 + i * pitch - bh / 2 for i in range(len(rows))]             # bar tops; bar, name and photo centred in the band
bottom = top + len(rows) * pitch
for t in ticks:
    if t:
        fig.line(X(t), top, X(t), bottom, S.GRID, 0.4)


def diamond(cx, cy, a=3.0):
    fig.polygon([(cx, cy - a), (cx + a, cy), (cx, cy + a), (cx - a, cy)], fill=S.INK)


def star(cx, cy, R=3.7, r=1.55):
    import math as m_
    pts = [(cx + (R if i % 2 == 0 else r) * m_.sin(i * m_.pi / 5), cy - (R if i % 2 == 0 else r) * m_.cos(i * m_.pi / 5)) for i in range(10)]
    fig.polygon(pts, fill=S.INK)


def open_seg(x0v, x1v, yy, col, gap):
    a, b = sorted([X(x0v), X(x1v)])
    if b - a <= 2 * gap + 0.8:
        return
    fig.rect(a + gap + 0.45, yy + 0.45, b - a - 2 * gap - 0.9, bh - 0.9, fill=S.WHITE, stroke=col, sw=0.9)


for d, yy in zip(rows, ys):
    yc = yy + bh / 2
    if d["coach"]:
        diamond(7.0, yc)
    if not d["ref"] and d["pid"] == BEST:
        star(16.0, yc)
    fig.text(NAME_X, yc, nm(d["pid"]), S.SIZE_L, "start", S.INK, vcenter=True)
    pw, b64 = PH[d["pid"]]                                                  # v11: head and shoulders, centred on the row
    fig.add(f'<image x="{PH_X:.2f}" y="{yc - PH_H / 2:.2f}" width="{pw:.2f}" height="{PH_H:.2f}" preserveAspectRatio="xMidYMid meet" '
            f'href="data:image/png;base64,{b64}"/>')
    pos = neg = 0.0
    for v, col in d["p"]:
        if v == 0:
            continue
        a0 = pos if v > 0 else neg
        if d["ref"]:
            open_seg(a0, a0 + v, yy, col, 0.5)
        else:
            S.hbar(fig, X, yy, bh, a0, a0 + v, col, gap=0.3)
        if v > 0:
            pos += v
        else:
            neg += v
    fig.text(fig.w - 6, yc, S.signed(d["tot"]), S.SIZE_S, "end", S.INK, vcenter=True)
fig.line(X(0), top, X(0), bottom, S.AXIS, 0.8)

S.x_axis(fig, X, bottom + 2, ticks, fmt=lambda v: S.signed(v, 0) if v else "0", label="Change in points difference")
ky = bottom + 2 + 2.5 + 2 + S.CAP_H * S.SIZE_S / 2 + 1
diamond(10.0, ky, 2.6)
fig.text(17.0, ky, "Coach’s pick", S.SIZE_S, "start", S.INK, vcenter=True)
ky1 = ky + 11.5
star(10.0, ky1, 3.2, 1.35)
fig.text(17.0, ky1, "Model’s first choice", S.SIZE_S, "start", S.INK, vcenter=True)
ky2 = ky1 + 11.5
fig.rect(6.0 + 0.45, ky2 - 3.0 + 0.45, 8.0 - 0.9, 6.0 - 0.9, fill=S.WHITE, stroke=S.TOTAL, sw=0.9)
fig.text(17.0, ky2, "Absent starter", S.SIZE_S, "start", S.INK, vcenter=True)
fig.h = max(bottom + 2 + 2.5 + 2 + S.CAP_H * S.SIZE_S + 4 + S.CAP_H * S.SIZE_L + 2 + 5, ky2 + 8)
assert abs(fig.h - H_TARGET) <= 1.0, fig.h
fig.save("fig5_v13")
print("fig5_v13 saved", fig.w, round(fig.h, 1), [(nm(d["pid"]), d["coach"], d["ref"], round(d["tot"], 2)) for d in rows], "domain", d0, d1,
      "| photo x", round(PH_X, 1), "w", [round(w, 1) for w, _ in PH.values()], "| bars X", round(X(d0), 1), round(X(d1), 1), "length", round(X(d1) - X(d0), 1),
      "| totals start", round(fig.w - 6 - max(S.text_width(S.signed(d["tot"]), S.SIZE_S) for d in rows), 1))

