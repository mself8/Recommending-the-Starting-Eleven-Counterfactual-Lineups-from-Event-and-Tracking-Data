# fig8_v18 = final Figure 9 of the paper: a copy of fig9_card_preview8.py, a Total line at the natural size (400 pt); svg, pdf and png are kept.
"""Figure 9 preview 8 (the card total as a text line in Figures 5 and 9 as well, so that every phase card has the same design):
fig8_v16 (Figure 9 of manuscript v6.46 = preview 7) with the Total bar back to the line "Total +10.94" (preview 6) and the phase bars back on
preview 6's scale (-0.3 to 3.3). Photos (41.1 x 52.8 pt), the bent line, the pitches and the tightened gaps of preview 7 unchanged.
PNG only (preview; svg and pdf removed). Preview 7 note follows.
Figure 9 preview 7 (from fig8_v15 = preview 6: the total as a bar, the face photos back at their earlier size, a line from the player to the phase card):
fig8_v15 with
  - the card's total as a bar, as the Total bar of Figure 5's card (dark grey S.TOTAL, its value inside in white, the phase bars' scale; no attack or
    defense bars), so the phase bars get shorter;
  - the photos back at preview 5's size (41.1 x 52.8 pt) within fig8_v15's height (401.5 pt, Figure 9 must stay on page 17): the gaps tightened instead
    (top 2 -> 1.5, photo to names 2.5 -> 2, names to card 6 -> 4.5, card padding 5 -> 4 and its gaps 5 / 6 -> 4 / 5, card to "Coach" 10 -> 6.5,
    title to pitch 19.5 -> 17.5, pitch to legend 11 -> 9, under the legend 4 -> 3, bottom margin 6 -> 5); the pitches stay at preview 6's 86.8 pt;
  - a bent line from Matheus Oliveira's dot to the card (grey, 0.5 pt, as the lines of Figures 4 and 5): level to the right from his ring, out past the
    recommended pitch's touchline, then straight up to the card's lower edge; drawn only if both legs keep 3 pt clear of every label, title and dot.
Everything else as fig8_v15. Data: figures/data_auxdfrn/fig8_anyang_daejeon_* (as v13).
Photos (K League portal photo server, transparent PNG, figures/photos/):
  Han_Ga-ram_2025.png        <- https://d2tfp74nsbbrkr.cloudfront.net/v1/player/2025/K27/player_20240080.png
  Matheus_Oliveira_2025.png  <- https://d2tfp74nsbbrkr.cloudfront.net/v1/player/2025/K27/player_20240078.png
PNG only (preview; svg and pdf removed)."""
import base64
import io
import math
import os

import pandas as pd
from PIL import Image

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

# ======================= layout (v13's columns: left 6-262 pt, plot area from 306 pt)
LEFT_W = 256.0                      # v13's left column (2 x 124 + 8)
PW, GAP = 124.0 * 0.7, 12.0         # pitches 70 % of v13 (preview 5: 80 %), 12 pt apart (preview 5: 8)
PH_H_FIX = 52.8                     # photo height of preview 5 (preview 6: 39.0)
H_MAX = 401.5                       # height of fig8_v15: Figure 9 has to stay on page 17 (gaps tightened below to keep it)
xL = 6.0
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
        if force and k in force:                                   # a fixed place for this label (checked by eye); the first candidate of that name ("below+" = 5 pt down)
            cands = [c_ for c_ in cands if c_[0] == force[k]][:1]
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




# ======================= left, top: photos, names, v13's bar list
PHOTO_DIR = os.path.join(HERE, "photos")


def photos_b64(files, max_h=640):
    """As fig5_card_preview2: the transparent rows above the higher head cut at the same height in both photos (one scale), scaled down to max_h pixels;
    returns [(base64 PNG, width / height)]."""
    ims = [Image.open(os.path.join(PHOTO_DIR, f)).convert("RGBA") for f in files]
    top_ = max(0.0, min(im.getchannel("A").getbbox()[1] / im.size[1] for im in ims) - 0.01)
    out = []
    for im in ims:
        im = im.crop((0, round(top_ * im.size[1]), im.size[0], im.size[1]))
        if im.size[1] > max_h:
            im = im.resize((round(im.size[0] * max_h / im.size[1]), max_h), Image.LANCZOS)
        buf = io.BytesIO(); im.save(buf, "PNG")
        out.append((base64.b64encode(buf.getvalue()).decode(), im.size[0] / im.size[1]))
    return out


c = CARD[CARD.card.str.contains("Matheus Oliveira")].iloc[0]
DK = {"bu": "hb", "cr": "mb", "fin": "lb", "tr": "dt", "sp": "ds"}
rows = [(S.ATT_LABEL[k], float(c[k]), S.COLOR[k]) for k in S.PHASES] + [(S.DEF_LABEL[k], float(c[DK[k]]), S.TINT[k]) for k in S.PHASES]
total = float(c.total)
assert abs(sum(v for _, v, _ in rows) - total) < 1e-3
pitch_h = 105.0 * PW / 68.0
HI = {"cr", "fin", "mb"}                                         # rows named in Section 6
rowsk = [(k, S.ATT_LABEL[k], float(c[k]), S.COLOR[k]) for k in S.PHASES] + [(DK[k], S.DEF_LABEL[k], float(c[DK[k]]), S.TINT[k]) for k in S.PHASES]
pad, rh, bh, gap, y_sum_gap = 4.0, 11.4, 7.0, 4.0, 12.0         # rows 11.4, bars 7; the total as one line 12 pt under the last row (preview 6)
card_h = pad + 10 * rh + gap + y_sum_gap + 4.0 + pad
CARD_GAP = 4.5                                                   # names' baseline to the card (preview 4: 6)
HDR_GAP = 6.5                                                    # card to the cap top of "Coach" (preview 6: 10)
y_ph = 1.5
PH_H = PH_H_FIX
PHOTOS = photos_b64(["Han_Ga-ram_2025.png", "Matheus_Oliveira_2025.png"])
y_card = y_ph + PH_H + 2.0                                     # cap top of the names (preview 6: 2.5 under the photos)
size = S.SIZE_L
wl_, wr_ = S.text_width(name(HGR), size), S.text_width(name(MO), size)
x_lab = xL + LEFT_W / 2 - (wl_ + 4.0 + 1.5 * size + 4.0 + wr_) / 2   # as S.arrow_label
for (b64, ar), cx_ in zip(PHOTOS, (x_lab + wl_ / 2, x_lab + wl_ + 8.0 + 1.5 * size + wr_ / 2)):   # one photo over each name
    pw = PH_H * ar
    fig.add(f'<image x="{cx_ - pw / 2:.2f}" y="{y_ph:.2f}" width="{pw:.2f}" height="{PH_H:.2f}" preserveAspectRatio="xMidYMax meet" href="data:image/png;base64,{b64}"/>')
S.arrow_label(fig, xL + LEFT_W / 2, y_card + S.CAP_H * S.SIZE_L, name(HGR), name(MO), size=S.SIZE_L)
# card (preview 4 form), as wide as the column
bx, CW = xL + 2.0, LEFT_W - 6.0
by = y_card + S.CAP_H * S.SIZE_L + CARD_GAP
LABW = max(S.text_width(lab, S.SIZE_S, "bold") for _, lab, _, _ in rowsk) + 6.0
X = S.linear(-0.3, 3.3, bx + pad + LABW, bx + CW - pad - 2.0)    # phase values only, as preview 6 (preview 7: -0.3 to 11.2 for the total bar)
assert all(-0.3 <= v <= 3.3 for _, _, v, _ in rowsk)
xz = X(0.0)
fig.rect(bx, by, CW, card_h, fill=S.WHITE, stroke="#9a9a9a", sw=0.5, rx=2.0)
ys = []
for i, (key, lab, v, col) in enumerate(rowsk):
    yy = by + pad + i * rh + (gap if i >= 5 else 0.0)
    ys.append(yy)
    hit = key in HI
    yc = yy + rh / 2
    if hit:
        fig.rect(bx + 1.0, yy + 0.3, CW - 2.0, rh - 0.6, fill="#efefef")
    fig.text(bx + pad + LABW - 4.0, yc, lab, S.SIZE_S, "end", S.INK if hit else S.INK2, "bold" if hit else "normal", vcenter=True)
    fig.rect(min(X(v), xz), yc - bh / 2, abs(X(v) - xz), bh, fill=col)
    if hit:
        txt = S.signed(v, 2); tw = S.text_width(txt, S.SIZE_S, "bold"); inside = tw + 3.0 <= abs(X(v) - xz)
        assert v >= 0
        fig.text(X(v) - 1.5 if inside else X(v) + 2.0, yc, txt, S.SIZE_S, "end" if inside else "start", S.text_on(col) if inside else S.INK, "bold", vcenter=True)
fig.line(xz, ys[0] + 0.5, xz, ys[-1] + rh - 0.5, S.AXIS, 0.5)
# total as one line: grey label, bold value (preview 6, Figure 4's card)
yt = ys[-1] + rh + y_sum_gap
fig.text(bx + pad + 2.0, yt, "Total", S.SIZE_S, "start", S.INK2, vcenter=True)
fig.text(bx + pad + 2.0 + S.text_width("Total", S.SIZE_S) + 3.0, yt, S.signed(total, 2), S.SIZE_S, "start", S.INK, "bold", vcenter=True)
c_bot = by + card_h
left_right = bx + CW

# ======================= left, bottom: two elevens (v13 rules) and the legend
top_hdr = c_bot + HDR_GAP + S.CAP_H * S.SIZE_L
top = top_hdr + 17.5                                          # v13: 19.5 from the title to the pitch
xP = xL + (LEFT_W - (2 * PW + GAP) - 10.0) / 2                 # the two pitches centred in the column (10 pt for labels right of the second)
obst, mo_dot = [], None                                      # titles, labels and dots the card line must keep clear of
pitch_h = 0.0
for i, (d, lab, col) in enumerate(((coach, "Coach", RED), (rec, "Recommended", BLUE))):
    d = d.sort_values(["line", "lane", "k"])
    x0 = xP + i * (PW + GAP)
    fig.text(x0 + PW / 2, top_hdr, lab, S.SIZE_L, "middle", S.INK)
    fig.text(x0 + PW / 2, top_hdr + 11.5, d["shape"].iloc[0], S.SIZE_S, "middle", S.INK2)
    for t_, sz_, yb_ in ((lab, S.SIZE_L, top_hdr), (d["shape"].iloc[0], S.SIZE_S, top_hdr + 11.5)):
        w_ = S.text_width(t_, sz_); obst.append((t_, (x0 + PW / 2 - w_ / 2, yb_ - S.CAP_H * sz_, x0 + PW / 2 + w_ / 2, yb_ + 0.24 * sz_)))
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
        if i == 1 and pid == MO:
            mo_dot = (x, y)
        else:
            r_ = F.RING_R if pid in subs else F.DOT_R
            obst.append(("dot", (x - r_, y - r_, x + r_, y + r_)))
        if pid in changed or (pid in subs and i == 0):          # names: every marked player on the coach pitch
            items.append((pid, x, y, F.RING_R if pid in subs else F.DOT_R, [name(pid)] + ([subs[pid]] if pid in subs else [])))
        elif pid in subs:                                         # recommended pitch: a kept player who was substituted, minute only
            items.append((pid, x, y, F.RING_R, [subs[pid]]))
    items.sort(key=lambda it: -max(S.text_width(t, S.SIZE_S, "bold") for t in it[4]))
    # recommended pitch: the four midfielders sit in one row, so their labels are fixed above / below by hand
    # v13's places where they still fit on the smaller pitch (Yago Cesar left, Han Ga-ram right, Kim Young-chan and Lee Chang-yong below, Kim Jeong-hyeon
    # above); changed: Thomas Oude Kotte above (below he would meet Han Ga-ram's label), Matheus Oliveira above (below he would meet Kim Jeong-hyeon's),
    # Chae Hyeon-u 5 pt lower (clear of Kim Jeong-hyeon's ring)
    FORCE = ({375700: "left~", 600644: "above", 500836: "right", 187331: "below"} if i == 0 else   # Yago Cesar 6 pt higher (preview 4) on the smaller pitch
             {145741: "above", 503218: "below+", 146169: "below-left", 354875: "below", MO: "above", 78400: "below"})
    lab_ = place_fixed(items, dots, (x0 + 1.5, top + 1.5, x0 + PW - 1.5 + (10.0 if i == 1 else 0.0), top + pitch_h - 1.5), force=FORCE)   # the right margin is free
    for pid, (tx, ty, anc, ls, _b) in lab_.items():
        left_right = max(left_right, _b[2])
        obst.append((ls[0], _b))
        for j_, t in enumerate(ls):
            bold = j_ == 0 and not (t.startswith("off ") or t.startswith("on "))
            fig.text(tx, ty + j_ * F.LEAD * S.SIZE_S, t, S.SIZE_S, anc, S.INK, "bold" if bold else "normal", halo=True)
left_w = 2 * PW + GAP
lg_y = top + pitch_h + 9.0                                    # v13: 11
LEG = [("dot", F.DOT_GREY, "Both"), ("dot", RED, "Coach only"), ("dot", BLUE, "Model only"),     # v12 legend words
       ("ring", RING_KEPT, "Substituted toward the recommendation")]
for n_, (kind, col, txt) in enumerate(LEG):
    lx = xP + 4.0 + (n_ % 3) * (left_w / 3) if n_ < 3 else xP + 4.0      # the three dots in one row, the ring below
    ly = lg_y + (0 if n_ < 3 else 10.5)
    if kind == "dot":
        fig.circle(lx, ly, F.DOT_R, col)
    else:
        fig.circle(lx, ly, F.RING_R, "none", col, 0.9)             # an open ring, as in the abstract figure
    fig.text(lx + 8.0, ly, txt, S.SIZE_S, "start", S.INK, vcenter=True)
    assert lx + 8.0 + S.text_width(txt, S.SIZE_S) <= xP + left_w + 2.0, txt
legend_bottom = lg_y + 10.5 + 3.0                             # v13: + 4
left_bottom = legend_bottom
# bent line from Matheus Oliveira's dot to the card: level to the right out of his ring, past the recommended pitch's touchline, then up to the card
sx, sy = mo_dot
x_rec_right = xP + 2 * PW + GAP                                  # right touchline of the recommended pitch


def poly_clear(pts):
    """Smallest distance (pt) from a polyline to the titles, labels and dots of both pitches, and the nearest one."""
    best, who = 1e9, None
    for (x1, y1), (x2, y2) in zip(pts, pts[1:]):
        n = max(2, int(math.hypot(x2 - x1, y2 - y1)))
        for t in [k / n for k in range(n + 1)]:
            px, py = x1 + t * (x2 - x1), y1 + t * (y2 - y1)
            for nm_, b_ in obst:
                dd = math.hypot(max(b_[0] - px, 0.0, px - b_[2]), max(b_[1] - py, 0.0, py - b_[3]))
                if dd < best:
                    best, who = dd, nm_
    return best, who


line_pts, line_clear = None, (0.0, None)
for x_turn in [x_rec_right + 6.0 + 2.0 * k for k in range(int((bx + CW - 6.0 - x_rec_right - 6.0) / 2.0) + 1)]:   # the turn as close to the pitch as it can be
    pts_ = [(sx + F.RING_R + 0.6, sy), (x_turn, sy), (x_turn, c_bot)]
    cl_ = poly_clear(pts_)
    if cl_[0] >= 3.0:
        line_pts, line_clear = pts_, cl_
        break
LINE_DRAWN = line_pts is not None
if LINE_DRAWN:
    fig.path("M" + " L".join(f"{x:.2f},{y:.2f}" for x, y in line_pts), stroke=S.INK2, sw=0.5)
print("  card line:", "drawn" if LINE_DRAWN else "left out", "| turn at x", round(line_pts[1][0], 1) if LINE_DRAWN else None,
      "| clearance", round(line_clear[0], 1), "pt, nearest:", line_clear[1])

# ======================= right: phase points per 90 over the match
xr0 = xL + LEFT_W + 44.0            # left edge of the plot area (y labels sit left of it), as v13
xr1 = fig.w - 8.0
Xt = S.linear(0.0, T_MATCH, xr0, xr1)
Y_LO, Y_HI = 0.0, 165.0
yt = [0, 50, 100, 150]
strip_top = 26.0                                              # goal strip, at v13's height (v13: top - 4 with top = 30)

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

# dashed line halfway between the columns (Figures 3 and 4 style), clear of the rotated "Observed phase points"
ylab_left = xr0 - 26.0 - S.CAP_H * S.SIZE_S                    # left edge of the rotated y label
x_sep = (left_right + ylab_left) / 2
assert left_right + 3.0 <= x_sep <= ylab_left - 3.0, (left_right, ylab_left)
fig.h = max(left_bottom, y_axis + 4.5 + 2 * S.CAP_H * S.SIZE_S + 6.0) + 5.0                  # v13: + 6
assert fig.h <= H_MAX + 1e-6, fig.h
fig.line(x_sep, 6.0, x_sep, fig.h - 6.0, S.AXIS, 0.5, dash="2.5,2")
fig.save("fig8_v18")
print("saved", fig.w, round(fig.h, 1), "| photos", round(PH_H * min(ar for _, ar in PHOTOS), 1), "x", round(PH_H, 1), "| pitch", round(PW, 1), "(v13 124)", "| panels", round(ph, 1),
      "| left content to", round(left_right, 1), "separator", round(x_sep, 1), "y label from", round(ylab_left, 1), "| card", round(card_h, 1), "| total", round(total, 2))
