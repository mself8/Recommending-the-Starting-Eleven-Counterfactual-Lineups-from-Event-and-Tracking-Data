# v13: fig8_v12 with every goal drawn as a classic football (FC Anyang black, Daejeon grey), Matheus Oliveira's two goals ringed in blue as his entry; caption "blue rings: his entry and goals".
# v12 (rings on the substitutions of players the model left out or put in, like the abstract figure): fig8_v11 with a ring and minute on every substitution tied to the recommendation (added and brought on, left out and taken off), and a ring entry in the legend; legend words Both / Coach only / Model only / Substituted toward the recommendation.
# v11 = final for manuscript v6.4: fig8_v9.py (v6.3 drawing: kept grey, left out red, added blue; Matheus Oliveira's marks blue) on figures/data_auxdfrn.
"""Figure 9 of the paper (case study), v8 (from fig8_v7; right panels show cumulative points instead of cumulative points per 90): one match, FC Anyang 3-2 Daejeon Hana Citizen, 2025-08-24 (match 165460, Anyang at home), full
width, joint model (count version, A_aux). Drawing as in v6.

Left: the coach's eleven (4-1-2-2-1) and the recommended eleven (4-4-2; the same eleven and places as with the earlier model): red = left
out by the recommendation, blue = added by it, grey = kept; ring and football minute on every player substituted during the match. Below:
the phase card for Matheus Oliveira in place of Han Ga-ram (one change from the coach's eleven, opponent = Daejeon's confirmed eleven).
Right: each team's phase points. Observed = points so far, a step at the end of every scoring segment; no forecast is
drawn (it is one total per match); the half-time line carries the one substitution of the card, Matheus Oliveira coming on. Dashed vertical line = half-time. Goals: filled = FC Anyang, open = Daejeon; Matheus Oliveira's two goals ringed.
Data: figures/data_auxdfrn/fig8_anyang_daejeon_{xi,card,segments,pred,events}.csv (pipe/recommend_auxv/story_fig8.py, run through frn/run_story_frn.py).
"""
import math
import os

import pandas as pd

import figv5 as F
import style as S
from names_v6 import get as name

HERE = os.path.dirname(os.path.abspath(__file__))
DD = os.path.join(HERE, "data_auxdfrn")
XI = pd.read_csv(os.path.join(DD, "fig8_anyang_daejeon_xi.csv"))
CARD = pd.read_csv(os.path.join(DD, "fig8_anyang_daejeon_card.csv"))
SEG = pd.read_csv(os.path.join(DD, "fig8_anyang_daejeon_segments.csv"))
PRED = pd.read_csv(os.path.join(DD, "fig8_anyang_daejeon_pred.csv"))
EV = pd.read_csv(os.path.join(DD, "fig8_anyang_daejeon_events.csv"))
T_MATCH = 101.0
MO, HGR, KJH = 500848, 500836, 145741
PAIR = {78400: 187331, 145741: 600644, 503218: 375700, 500848: 500836}     # in -> out (same place on the pitch)

W_IN = 6.5
fig = S.Fig(W_IN, 10)

# ======================= left: two elevens
PW, GAP = 124.0, 8.0
xL = 6.0
top_hdr, top = 10.5, 30.0
coach = XI[XI.xi == "감독"].copy()
rec = XI[XI.xi == "추천"].copy()
coach["k"] = range(len(coach))
order = dict(zip(coach.player_id, coach.k))
rec["k"] = [order.get(p, order.get(PAIR.get(p), 50)) for p in rec.player_id]
RED, BLUE, RING_KEPT = "#c2453c", "#1f6fb2", "#7d8784"     # colours of the abstract figure


def football_minute(clock):
    m = int(math.floor(clock + 1e-9)) + 1          # 45:00 of the second half is 46', 62:16 is 63'
    return f"{m}′" if m <= 90 else f"90+{m - 90}′"


ID = {r.name: int(r.player_id) for r in XI.itertuples()}
EVA = EV[EV.team == "FC안양"]
OFF = {ID[r.player]: "off " + football_minute(float(r.clock)) for r in EVA[EVA.kind == "교체 아웃"].itertuples() if r.player in ID}
ON = {ID[r.player]: "on " + football_minute(float(r.clock)) for r in EVA[EVA.kind == "투입"].itertuples() if r.player in ID}
CHANGED = {int(p) for p in XI[XI.changed].player_id}          # left out (coach pitch) or added (recommended pitch)
SHOWN = CHANGED                                                # v12: every substitution of a player the recommendation left out or added
OFF, ON = {k: v for k, v in OFF.items() if k in SHOWN}, {k: v for k, v in ON.items() if k in SHOWN}
print("subs on the two pitches:", {name(p): t for p, t in {**OFF, **ON}.items()})


def place_fixed(items, dots, bounds, size=S.SIZE_S, restarts=300, seed=7, force=None):
    """Labels with fixed lines: items [(key, x, y, r, [line1, line2?])]. Each label tries 16 places around its dot
    (figv5 candidates plus farther above/below and shifted sides); the total cost (label-label and label-dot overlap,
    leaving the pitch, preference) is minimised by coordinate descent from many random starts."""
    import random
    rnd = random.Random(seed)
    pad = 0.8
    dot_boxes = [(dx - dr - pad, dy - dr - pad, dx + dr + pad, dy + dr + pad) for dx, dy, dr in dots]
    opts = {}
    for k, x, y, r, ls in items:
        w = max(S.text_width(t, size, "bold") for t in ls)
        nl = len(ls)
        cands = list(F.candidates(x, y, r, size, nl))
        a = F.TXT_ASC * size
        for dy_, pen in ((5.0, 2.2), (10.0, 3.0)):
            cands += [("below+", x, y + r + 2.2 + a + dy_, "middle", pen), ("above+", x, y - r - 2.2 - F.TXT_DESC * size - (nl - 1) * F.LEAD * size - dy_, "middle", pen + 0.3)]
        mid = y + a / 2 - (nl - 1) * F.LEAD * size / 2
        for dy_ in (-6.0, 6.0):
            cands += [("right~", x + r + 2.2, mid + dy_, "start", 2.6), ("left~", x - r - 2.2, mid + dy_, "end", 2.6)]
        if force and k in force:                                   # a fixed place for this label (checked by eye)
            cands = [c_ for c_ in cands if c_[0] == force[k]]
        o = []
        near = [(dx - dr, dy - 14.0, dx + dr, dy + 14.0) for dx, dy, dr in dots if (dx, dy) != (x, y)]   # just above or below another player
        for nm_, tx, ty, anc, pref in cands:
            b = F._box(tx, ty, w, size, anc, nl)
            base = pref + sum(50 * F._ov(b, db) for db in dot_boxes) + sum(0.05 * F._ov(b, nb) for nb in near)
            base += 2000 * (max(0, bounds[0] - b[0]) + max(0, b[2] - bounds[2]) + max(0, bounds[1] - b[1]) + max(0, b[3] - bounds[3]))
            o.append(((tx, ty, anc, ls, b), base))
        opts[k] = o
    keys = [it[0] for it in items]

    def pair(b1, b2):
        return 300 * F._ov(b1, (b2[0] - 1.5, b2[1] - 1.0, b2[2] + 1.5, b2[3] + 1.0))

    best, best_c = None, float("inf")
    for rs in range(restarts):
        cur = {k: (rnd.randrange(len(opts[k])) if rs else 0) for k in keys}
        for _ in range(12):
            moved = False
            for k in keys:
                def c_of(j):
                    b = opts[k][j][0][4]
                    return opts[k][j][1] + sum(pair(b, opts[kk][cur[kk]][0][4]) for kk in keys if kk != k)
                jb = min(range(len(opts[k])), key=c_of)
                if jb != cur[k]:
                    cur[k] = jb; moved = True
            if not moved:
                break
        tot = sum(opts[k][cur[k]][1] for k in keys) + sum(pair(opts[a_][cur[a_]][0][4], opts[b_][cur[b_]][0][4]) for i_, a_ in enumerate(keys) for b_ in keys[i_ + 1:])
        if tot < best_c:
            best, best_c = dict(cur), tot
    print("  label cost", round(best_c, 1))
    return {k: opts[k][best[k]][0] for k in keys}


pitch_h = 0.0
for i, (d, lab, col) in enumerate(((coach, "Coach", RED), (rec, "Recommended", BLUE))):
    d = d.sort_values(["line", "lane", "k"])
    x0 = xL + i * (PW + GAP)
    fig.text(x0 + PW / 2, top_hdr, lab, S.SIZE_L, "middle", S.INK)
    fig.text(x0 + PW / 2, top_hdr + 11.5, d["shape"].iloc[0], S.SIZE_S, "middle", S.INK2)
    P, s_ = F.draw_pitch_v(fig, x0, top, PW)
    pitch_h = 105 * s_
    pos = F.positions(d.to_dict("records"))
    changed = {int(p) for p in d[d.changed].player_id}
    subs = {p: t for p, t in {**OFF, **ON}.items() if p in pos}
    dots, items = [], []
    for pid, (xm, ym) in pos.items():
        x, y = P(xm, ym)
        if pid in subs:
            fig.circle(x, y, F.RING_R, "none", col if pid in changed else RING_KEPT, 0.9)
        fig.circle(x, y, F.DOT_R, col if pid in changed else F.DOT_GREY)
        dots.append((x, y, F.RING_R if pid in subs else F.DOT_R))
        if pid in changed or (pid in subs and i == 0):          # names: every marked player on the coach pitch
            items.append((pid, x, y, F.RING_R if pid in subs else F.DOT_R, [name(pid)] + ([subs[pid]] if pid in subs else [])))
        elif pid in subs:                                         # recommended pitch: a kept player who was substituted, minute only
            items.append((pid, x, y, F.RING_R, [subs[pid]]))
    items.sort(key=lambda it: -max(S.text_width(t, S.SIZE_S, "bold") for t in it[4]))
    # recommended pitch: the four midfielders sit in one row, so their labels are fixed above / below by hand
    FORCE = {145741: "above", 503218: "below", 146169: "below-left", 354875: "below"} if i == 1 else None
    lab_ = place_fixed(items, dots, (x0 + 1.5, top + 1.5, x0 + PW - 1.5 + (10.0 if i == 1 else 0.0), top + pitch_h - 1.5), force=FORCE)   # the right margin is free
    for pid, (tx, ty, anc, ls, _b) in lab_.items():
        for j_, t in enumerate(ls):
            bold = j_ == 0 and not (t.startswith("off ") or t.startswith("on "))
            fig.text(tx, ty + j_ * F.LEAD * S.SIZE_S, t, S.SIZE_S, anc, S.INK, "bold" if bold else "normal", halo=True)
left_w = 2 * PW + GAP
lg_y = top + pitch_h + 11.0
LEG = [("dot", F.DOT_GREY, "Both"), ("dot", RED, "Coach only"), ("dot", BLUE, "Model only"),     # v12 legend words
       ("ring", RING_KEPT, "Substituted toward the recommendation")]
for n_, (kind, col, txt) in enumerate(LEG):
    lx = xL + 4.0 + (n_ % 3) * (left_w / 3) if n_ < 3 else xL + 4.0      # the three dots in one row, the ring below
    ly = lg_y + (0 if n_ < 3 else 10.5)
    if kind == "dot":
        fig.circle(lx, ly, F.DOT_R, col)
    else:
        fig.circle(lx, ly, F.RING_R, "none", col, 0.9)             # an open ring, as in the abstract figure
    fig.text(lx + 8.0, ly, txt, S.SIZE_S, "start", S.INK, vcenter=True)
    assert lx + 8.0 + S.text_width(txt, S.SIZE_S) <= xL + left_w + 2.0, txt
legend_bottom = lg_y + 10.5 + 4.0

# ---------------- phase card: Han Ga-ram -> Matheus Oliveira
c = CARD[CARD.card.str.contains("Matheus Oliveira")].iloc[0]
DK = {"bu": "hb", "cr": "mb", "fin": "lb", "tr": "dt", "sp": "ds"}
rows = [(S.ATT_LABEL[k], float(c[k]), S.COLOR[k]) for k in S.PHASES] + [(S.DEF_LABEL[k], float(c[DK[k]]), S.TINT[k]) for k in S.PHASES]
total = float(c.total)
assert abs(sum(v for _, v, _ in rows) - total) < 1e-3
y_card = legend_bottom + 14.0
S.arrow_label(fig, xL + left_w / 2, y_card + S.CAP_H * S.SIZE_L, name(HGR), name(MO), size=S.SIZE_L)
lab_r = xL + 70.0
Xc = S.linear(-2.2, 9.5, lab_r + 4.0, xL + left_w - 24.0)
rp, bh = 9.2, 6.0
y = y_card + 14.0
ys = []
for i in range(len(rows)):
    if i == 5:
        y += 3.0
    ys.append(y)
    y += rp
y_tot = y + 3.0
c_top, c_bot = ys[0] - 2.0, y_tot + bh + 2.0
for (lab, v, col), yy in zip(rows, ys):
    fig.text(lab_r, yy + bh / 2, lab, S.SIZE_S, "end", S.INK, vcenter=True)
    S.hbar(fig, Xc, yy, bh, 0.0, v, col)
    fig.text(Xc(v) + (2.5 if v >= 0 else -2.5), yy + bh / 2, S.signed(v), S.SIZE_S, "start" if v >= 0 else "end", S.INK2, vcenter=True)
fig.text(lab_r, y_tot + bh / 2, "Total", S.SIZE_S, "end", S.INK, vcenter=True)
S.hbar(fig, Xc, y_tot, bh, 0.0, total, S.TOTAL)
fig.text(Xc(total) + 2.5, y_tot + bh / 2, S.signed(total), S.SIZE_S, "start", S.INK, vcenter=True)
fig.line(Xc(0), c_top, Xc(0), c_bot, S.AXIS, 0.7)
left_bottom = c_bot

# ======================= right: phase points per 90 over the match
xr0 = xL + left_w + 44.0            # left edge of the plot area (y labels sit left of it)
xr1 = fig.w - 8.0
Xt = S.linear(0.0, T_MATCH, xr0, xr1)
Y_LO, Y_HI = 0.0, 165.0
yt = [0, 50, 100, 150]
strip_top = top - 4.0                                         # goal strip

import math as _m


def ball(fig, x, y, R, ink):
    """A classic football: white disc, a black pentagon in the middle, five black pentagons cut by the rim, seams between them."""
    fig.circle(x, y, R, S.WHITE, ink, 0.55)
    def pent(cx, cy, r, rot):
        return [(cx + r * _m.cos(_m.radians(rot + 72 * k)), cy + r * _m.sin(_m.radians(rot + 72 * k))) for k in range(5)]
    fig.polygon(pent(x, y, 0.34 * R, -90), fill=ink)
    for k in range(5):
        a = _m.radians(-90 + 72 * k); cx, cy = x + 0.98 * R * _m.cos(a), y + 0.98 * R * _m.sin(a)
        pts = []
        for (px, py) in pent(cx, cy, 0.36 * R, -90 + 72 * k + 36):
            dx, dy = px - x, py - y; L = (dx * dx + dy * dy) ** 0.5
            pts.append((px, py) if L <= 0.97 * R else (x + dx / L * 0.97 * R, y + dy / L * 0.97 * R))
        fig.polygon(pts, fill=ink)
        vx, vy = x + 0.34 * R * _m.cos(a), y + 0.34 * R * _m.sin(a)
        fig.line(vx, vy, x + 0.66 * R * _m.cos(a), y + 0.66 * R * _m.sin(a), ink, 0.4)

p1_top = strip_top + 30.0
ph, pgap = (left_bottom - p1_top - 8.0 - 26.0) / 2, 8.0      # two panels, then the time axis
panels = [("FC안양", 4654, "FC Anyang"), ("대전", 4657, "Daejeon Hana Citizen")]
P1 = 49.5                                                     # half-time (elapsed)
assert abs(float(EV[(EV.kind == "투입") & (EV.player == "Matheus Oliveira")].elapsed.iloc[0]) - P1) < 0.05


def clock_to_elapsed(m):
    return m if m <= 45 else m + (P1 - 45.0)


clip_n = 0
PHT = {}
for j, (team_ko, tid, team_en) in enumerate(panels):
    py0 = p1_top + j * (ph + pgap)
    py1 = py0 + ph
    Y = S.linear(Y_LO, Y_HI, py1, py0)
    fig.rect(Xt(P1), py0, xr1 - Xt(P1), py1 - py0, fill="#efefef")                # v8: the time Matheus Oliveira was on the pitch
    for v in yt:
        fig.line(xr0, Y(v), xr1, Y(v), S.GRID, 0.4)
        fig.line(xr0 - 2.5, Y(v), xr0, Y(v), S.AXIS, 0.5)
        fig.text(xr0 - 4.5, Y(v), f"{v}", S.SIZE_S, "end", S.INK2, vcenter=True)
    fig.line(xr0, py0, xr0, py1, S.AXIS, 0.5)
    fig.line(xr0, py1, xr1, py1, S.AXIS, 0.5)
    # predictions (horizontal)
    pc = float(PRED[(PRED.xi == "감독 11명") & (PRED.team == team_ko)].per90_total.iloc[0]) * T_MATCH / 90.0
    pr = float(PRED[(PRED.xi == "추천 11명") & (PRED.team == team_ko)].per90_total.iloc[0]) * T_MATCH / 90.0
    # observed: cumulative per 90 at each segment end, clipped to the panel
    g = SEG[SEG.team_id == tid].sort_values("elapsed")
    cum = g.pts.cumsum()
    pts, last = [(Xt(0.0), Y(0.0))], 0.0
    for e, c_ in zip(g.elapsed, cum):                         # step line: flat until the segment ends, then up by its points
        pts += [(Xt(e), Y(last)), (Xt(e), Y(c_))]; last = float(c_)
    pts.append((Xt(T_MATCH), Y(last)))
    clip_n += 1
    cid = f"clip{clip_n}"
    fig.add(f'<clipPath id="{cid}"><rect x="{xr0:.2f}" y="{py0:.2f}" width="{xr1 - xr0:.2f}" height="{py1 - py0:.2f}"/></clipPath>')
    d = "M" + " L".join(f"{x:.2f},{y:.2f}" for x, y in pts)
    for kph, code in enumerate(S.PHASES):                        # phase lines: cumulative points of the team in each attacking phase (they add up to the black line)
        gp, lastp = g[g.phase_code == kph], 0.0
        pp = [(Xt(0.0), Y(0.0))]
        for e, v_ in zip(gp.elapsed, gp.pts):
            pp += [(Xt(e), Y(lastp)), (Xt(e), Y(lastp + v_))]; lastp += float(v_)
        pp.append((Xt(T_MATCH), Y(lastp)))
        fig.add(f'<path d="{"M" + " L".join(f"{x:.2f},{y:.2f}" for x, y in pp)}" fill="none" stroke="{S.COLOR[code]}" stroke-width="1.0" stroke-linejoin="round" clip-path="url(#{cid})"/>')
        PHT.setdefault(team_ko, {})[code] = lastp
    fig.add(f'<path d="{d}" fill="none" stroke="{S.INK}" stroke-width="1.3" stroke-linejoin="round" clip-path="url(#{cid})"/>')
    # half-time line, then the team name over it
    fig.line(Xt(P1), py0, Xt(P1), py1, S.INK, 1.0)
    fig.text(xr0 + 4.0, py0 + 3.0 + S.CAP_H * S.SIZE_L, team_en, S.SIZE_L, "start", S.INK, halo=True)
    assert abs(sum(PHT[team_ko].values()) - last) < 1e-6, PHT
    print(f"  {team_en}: pred coach {pc:.1f}, rec {pr:.1f}; observed at 45' {float(cum[g.elapsed <= 45].iloc[-1]):.0f}, end {float(cum.iloc[-1]):.0f} (points)")
    if j == 0:   # the one substitution shown: a marker on the black line at the minute, the name left of the dashed line
        ysub = Y(float(cum[g.elapsed <= P1].iloc[-1]))
        fig.circle(Xt(P1), ysub, F.RING_R + 0.6, S.WHITE, BLUE, 1.2)          # the same ringed dot as on the recommended pitch
        fig.circle(Xt(P1), ysub, F.DOT_R + 0.4, BLUE)
        fig.text(Xt(P1) - 8.5, ysub - 14.5, name(MO), S.SIZE_S, "end", S.INK, "bold", halo=True)
        fig.text(Xt(P1) - 8.5, ysub - 5.5, ON[MO], S.SIZE_S, "end", S.INK, halo=True)
        for r in EV[(EV.kind == "골") & (EV.player == "Matheus Oliveira")].itertuples():
            xg, yg = Xt(float(r.elapsed)), Y(float(cum[g.elapsed <= float(r.elapsed) + 0.02].iloc[-1]))
            fig.circle(xg, yg, 5.4, S.WHITE, BLUE, 1.1); ball(fig, xg, yg, 3.6, S.INK)
            fig.text(xg - 6.0, yg - 3.0, "goal " + football_minute(float(r.clock)), S.SIZE_S, "end", S.INK, "bold", halo=True)
    else:        # phase key, upper left corner of the second panel
        for kph, code in enumerate(S.PHASES):
            yk = py0 + 3.0 + S.CAP_H * S.SIZE_L + 9.0 + kph * 8.6
            fig.line(xr0 + 5.0, yk, xr0 + 15.0, yk, S.COLOR[code], 1.3)
            fig.text(xr0 + 18.0, yk, S.ATT_LABEL[code], S.SIZE_S, "start", S.INK, vcenter=True, halo=True)
        yk = py0 + 3.0 + S.CAP_H * S.SIZE_L + 9.0 + 5 * 8.6
        fig.line(xr0 + 5.0, yk, xr0 + 15.0, yk, S.INK, 1.3)
        fig.text(xr0 + 18.0, yk, "Sum of the five", S.SIZE_S, "start", S.INK, vcenter=True, halo=True)
y_axis = p1_top + 2 * ph + pgap
# time axis: elapsed positions, match-clock labels
ticks = [0, 15, 30, 45, 60, 75, 90]
for m in ticks:
    x = Xt(clock_to_elapsed(m) if m > 45 else m)
    fig.line(x, y_axis, x, y_axis + 2.5, S.AXIS, 0.5)
    fig.text(x, y_axis + 4.5 + S.CAP_H * S.SIZE_S, f"{m}′", S.SIZE_S, "middle", S.INK2)
fig.text((xr0 + xr1) / 2, y_axis + 4.5 + S.CAP_H * S.SIZE_S + 5.0 + S.CAP_H * S.SIZE_S + 1.0, "Minute", S.SIZE_S, "middle", S.INK)
fig.text(xr0 - 26.0, p1_top + ph + pgap / 2, "Observed phase points", S.SIZE_S, "middle", S.INK, rotate=-90)

# goal strip: score after each goal above, the ball on a line, Matheus Oliveira's two goals ringed and named below
G = EV[EV.kind == "골"].sort_values("elapsed")
yb = strip_top + 14.0
fig.line(xr0, yb, xr1, yb, S.GRID, 0.6)
mo_x = []
for r in G.itertuples():
    x = Xt(float(r.elapsed))
    home = r.team == "FC안양"
    mine = r.player == "Matheus Oliveira"                       # his two goals: the blue ringed dot of the recommended pitch, larger, with a bold score
    if mine:
        fig.circle(x, yb, 5.4, S.WHITE, BLUE, 1.1)
        mo_x.append(x)
    ball(fig, x, yb, 3.6, S.INK if home else "#9a9a9a")
    a, b = r.score.split("-")
    fig.text(x, yb - 8.0, f"{a}–{b}", S.SIZE_S, "middle", S.INK, "bold" if mine else "normal")
if mo_x:
    w_mo = S.text_width(name(MO), S.SIZE_S, "bold")
    fig.text(min(sum(mo_x) / len(mo_x) + w_mo / 2, xr1), yb + 7.0 + S.CAP_H * S.SIZE_S, name(MO), S.SIZE_S, "end", S.INK, "bold")

fig.h = max(left_bottom, y_axis + 4.5 + 2 * S.CAP_H * S.SIZE_S + 6.0) + 6.0
fig.save("fig8_v13")
print("fig8_v12 saved", fig.w, round(fig.h, 1), "card total", round(total, 2))
