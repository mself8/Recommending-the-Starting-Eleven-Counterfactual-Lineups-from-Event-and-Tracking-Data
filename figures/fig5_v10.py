"""Figure 5 v10 (from fig5_v9.py): data from figures/data_auxdfrn (final attack-and-defence model,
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
import math
import os

import pandas as pd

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

W_IN = 6.5
fig = S.Fig(W_IN, 10)
X = S.linear(d0, d1, 117.0, 418.0)

# legend: attacking phases (row 1) over their paired defending phases (row 2)
lx, colw, sq = 8.0, 84.0, 7.5
for j, k in enumerate(S.PHASES):
    for i, (lab, col) in enumerate(((S.ATT_LABEL[k], S.COLOR[k]), (S.DEF_LABEL[k], S.TINT[k]))):
        x, y = lx + j * colw, 9.0 + i * 11.5
        fig.rect(x, y - sq / 2, sq, sq, fill=col)
        fig.text(x + sq + 3.5, y, lab, S.SIZE_S, vcenter=True)

pitch, bh = 17.0, 10.0
y = 44.0
fig.text(fig.w - 6, y - 7.0, "Total", S.SIZE_S, "end", S.INK2)
top = y - 3
ys = [y + i * pitch for i in range(len(rows))]
bottom = ys[-1] + bh + 3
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
    fig.text(23.0, yc, nm(d["pid"]), S.SIZE_L, "start", S.INK, vcenter=True)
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
fig.save("fig5_v10")
print("fig5_v10 saved", fig.w, round(fig.h, 1), [(nm(d["pid"]), d["coach"], d["ref"], round(d["tot"], 2)) for d in rows], "domain", d0, d1)

# ---------------- Table D7 values (expected eleven of FC Anyang, relative to the coach's pick); opponent columns = raw change
T = []
for rank, d in enumerate([x for x in rows if not x["ref"]], 1):
    vals = dict(zip(ATT + DEF, [v for v, _ in d["p"]]))
    T.append(dict(rank=rank, player_id=d["pid"], player=nm(d["pid"]), pos="CM", role="coach's pick" if d["coach"] else "candidate",
                  **{f"our_{k}": round(vals[k], 2) + 0.0 for k in ATT}, **{f"opp_{k}": round(-vals[dk], 2) + 0.0 for k, dk in zip(ATT, DEF)},
                  dD=round(d["tot"], 2) + 0.0))
vals = dict(zip(ATT + DEF, [v for v, _ in [x for x in rows if x["ref"]][0]["p"]]))
T.append(dict(rank="", player_id=ABSENT, player=nm(ABSENT), pos="CM", role="absent starter (in the coach's pick's place)",
              **{f"our_{k}": round(vals[k], 2) + 0.0 for k in ATT}, **{f"opp_{k}": round(-vals[dk], 2) + 0.0 for k, dk in zip(ATT, DEF)},
              dD=round(float(EX.loss_total), 2)))
Tb = pd.DataFrame(T)
Tb["order"] = Tb.dD.rank(ascending=False).astype(int)
Tb = Tb.sort_values("order")
Tb.to_csv(os.path.join(HERE, "data_auxdfrn", "tableD7_v10.csv"), index=False)
print(Tb.to_string(index=False))
