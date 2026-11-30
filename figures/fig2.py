"""Figure 2: one possession earning phase points (full width).

Case: possession 2 of figures/data/fig2_possessions.csv, Ulsan HD FC vs Jeju SK FC, 2025-03-09 (match 165320),
second half 24:56-25:17 (69:55-70:17 match clock). Goal kick -> long ball -> regain -> wing -> cross -> goal.
Ulsan is the home team, so the provider frame already attacks left to right.
The grey dotted line follows the ball while the opponent touched it (Jeju tackle and failed pass, SPADL actions of
match 165320 at 1503.9 s and 1506.0 s); the opponent never controlled it, so the possession continues.
"""
import math
import os

import pandas as pd

import style as S

HERE = os.path.dirname(os.path.abspath(__file__))
D = pd.read_csv(os.path.join(HERE, "data", "fig2_possessions.csv"))
A = D[D.possession == 2].sort_values("t").reset_index(drop=True)
CONTESTED = [(41.79, 57.36), (47.65, 56.73), (39.32, 42.38)]   # long-ball end -> opponent's failed pass -> regain
PASS_TYPES = {"pass", "cross", "goalkick", "throw_in", "freekick_short", "freekick_crossed", "corner_short", "corner_crossed", "shot"}

W_IN = 6.5
s = 3.6                                   # pt per metre
x0, y0 = 9.0, 7.0
fig = S.Fig(W_IN, y0 + 68 * s + 7.0)
P = S.draw_pitch(fig, x0, y0, s)

# contested ball (grey, dotted)
pts = [P(x, y) for x, y in CONTESTED]
fig.path("M" + " L".join(f"{x:.2f},{y:.2f}" for x, y in pts), stroke=S.AXIS, sw=0.8, dash="0.9 1.5")

# actions: passes = straight arrows, carries = dashed lines, coloured by phase
SW, DASH = 1.25, "2.6 1.7"
R_START, R_SHOT = 2.7, 2.9
sh = A[A.action == "shot"].iloc[0]
for r in A.itertuples():
    col = S.COLOR[S.KO2KEY[r.phase]]
    (xa, ya), (xb, yb) = P(r.start_x, r.start_y), P(r.end_x, r.end_y)
    if math.hypot(xb - xa, yb - ya) < 0.5:
        continue                                   # point actions (interception)
    at_shot = r.action != "shot" and math.hypot(r.end_x - sh.start_x, r.end_y - sh.start_y) < 0.5
    if r.action == "dribble":
        fig.line(xa, ya, xb, yb, col, SW, dash=DASH)
    elif r.action in PASS_TYPES:
        S.arrow(fig, xa, ya, xb, yb, col, SW, head=4.4, trim_end=R_SHOT + 1.0 if at_shot else 0.0)

# start and shot markers
st = A.iloc[0]
sx, sy = P(st.start_x, st.start_y)
fig.circle(sx, sy, R_START, S.WHITE, S.INK, 0.9)
hx, hy = P(sh.start_x, sh.start_y)
fig.circle(hx, hy, R_SHOT, S.INK, S.WHITE, 0.8)

# badges at each step up: points credited to the phase that made the step
seg = A.groupby("segment").agg(phase=("phase", "first"), pts=("segment_pts", "first")).reset_index()
first = A.groupby("segment").first()
OFFSET = {1: (-4.4, 0.0), 2: (0.0, -4.0), 3: (-5.8, 4.5)}      # metres from the anchor point, chosen per badge
for i, r in seg.iterrows():
    key = S.KO2KEY[r.phase]
    nxt = seg.iloc[i + 1] if i + 1 < len(seg) else None
    step = max(0, S.LEVEL[S.KO2KEY[nxt.phase]] - S.LEVEL[key]) if nxt is not None else 0
    shots = A[(A.segment == r.segment) & (A.action == "shot")]
    shot_pts = len(shots) * (S.SHOT_LEVEL - S.LEVEL[key])
    assert step + shot_pts == r.pts, (r.segment, step, shot_pts, r.pts)
    if step:
        ax, ay = first.loc[nxt.segment, ["start_x", "start_y"]]
        dx, dy = OFFSET[int(r.segment)]
        S.badge(fig, *P(ax + dx, ay + dy), f"+{step}", S.COLOR[key])
    for sr in shots.itertuples():
        dx, dy = OFFSET[int(r.segment)]
        S.badge(fig, *P(sr.start_x + dx, sr.start_y + dy), f"+{S.SHOT_LEVEL - S.LEVEL[key]}", S.COLOR[key])

# key: phases present, line styles, markers (labels only)
kx = x0 + 105 * s + 6 * 1.6 + 14
ky = y0 + 8
row = 12.5
sw_len = 15
used = [k for k in S.PHASES if k in set(A.phase.map(S.KO2KEY))]
for i, k in enumerate(used):
    y = ky + i * row
    fig.line(kx, y, kx + sw_len, y, S.COLOR[k], 2.2)
    fig.text(kx + sw_len + 4, y, S.ATT_LABEL[k], S.SIZE_S, vcenter=True)
y = ky + (len(used) + 0.6) * row
S.arrow(fig, kx, y, kx + sw_len, y, S.INK2, SW, head=4.4)
fig.text(kx + sw_len + 4, y, "Pass", S.SIZE_S, vcenter=True)
y += row
fig.line(kx, y, kx + sw_len, y, S.INK2, SW, dash=DASH)
fig.text(kx + sw_len + 4, y, "Carry", S.SIZE_S, vcenter=True)
y += row
fig.line(kx, y, kx + sw_len, y, S.AXIS, 0.8, dash="0.9 1.5")
fig.text(kx + sw_len + 4, y, "Contested", S.SIZE_S, vcenter=True)
y += row * 1.6
fig.circle(kx + sw_len / 2, y, 2.7, S.WHITE, S.INK, 0.9)
fig.text(kx + sw_len + 4, y, "Start", S.SIZE_S, vcenter=True)
y += row
fig.circle(kx + sw_len / 2, y, 2.9, S.INK, S.WHITE, 0.8)
fig.text(kx + sw_len + 4, y, "Shot", S.SIZE_S, vcenter=True)
assert kx + sw_len + 4 + S.text_width("Contested", S.SIZE_S) < fig.w - 2, "key overflows"

fig.save("fig2")
print("fig2 saved", fig.w, fig.h)
