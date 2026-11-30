"""Shared helpers for the v5 figures: portrait formation pitch, players from the recommender grid, label placement.

Grid (recommender, Appendix B): line 0 = back line ... 4 = front line, lane 0/1/2 = left/centre/right, goalkeeper line -1.
Pitch: portrait, attacking upward, 68 x 105 m (same markings as style.draw_pitch). A player's depth is fixed by its
line (DEPTH, metres from the own goal line); lane 0 and 2 sit 10 m inside the touchlines, and the players of lane 1
are spread 12 m apart around the centre in the order given. Only highlighted players carry a name.
"""
import math

import style as S

DEPTH = {-1: 5.5, 0: 21.0, 1: 35.0, 2: 50.0, 3: 66.0, 4: 83.0}
LANE_X = {0: 10.0, 2: 58.0}
C_SPACING = 12.0
DOT_R = 3.1            # player dot radius (pt)
RING_R = 5.3           # ring around a highlighted player
DOT_GREY = "#a3a3a3"


def draw_pitch_v(fig, x0, y0, w, line=S.PITCH_LINE, fill=S.PITCH_FILL, sw=0.5):
    """Portrait pitch, own goal at the bottom. Returns P(xm, ym) (xm across from the team's left touchline, ym from the
    own goal line) and the scale in pt per metre."""
    s = w / 68.0

    def P(xm, ym):
        return x0 + xm * s, y0 + (105.0 - ym) * s

    fig.rect(x0, y0, w, 105.0 * s, fill=fill, stroke=line, sw=sw)
    fig.line(*P(0, 52.5), *P(68, 52.5), line, sw)
    cx, cy = P(34, 52.5)
    fig.circle(cx, cy, 9.15 * s, "none", line, sw)
    fig.circle(cx, cy, 0.5, line)
    phi0 = math.asin((16.5 - 11.0) / 9.15)
    for end in (0, 1):
        def Y(y):
            return y if end == 0 else 105.0 - y
        for depth, half in ((16.5, 20.16), (5.5, 9.16)):
            xa, ya = P(34 - half, max(Y(0), Y(depth)))
            fig.rect(xa, ya, 2 * half * s, depth * s, "none", line, sw)
        px, py = P(34, Y(11))
        fig.circle(px, py, 0.5, line)
        sgn = 1 if end == 0 else -1
        pts = [P(34 + 9.15 * math.cos(a), Y(11) + sgn * 9.15 * math.sin(a))
               for a in [phi0 + (math.pi - 2 * phi0) * i / 24 for i in range(25)]]
        fig.path("M" + " L".join(f"{x:.2f},{y:.2f}" for x, y in pts), stroke=line, sw=sw)
        gx0, gx1 = P(30.34, 0)[0], P(37.66, 0)[0]
        gy = P(0, Y(0))[1]
        d = 1.6 * s * (1 if end == 0 else -1)
        fig.path(f"M{gx0:.2f},{gy:.2f} L{gx0:.2f},{gy + d:.2f} L{gx1:.2f},{gy + d:.2f} L{gx1:.2f},{gy:.2f}", stroke=line, sw=sw)
    return P, s


def positions(players):
    """players: list of dicts with line, lane (in the order to spread lane 1). Returns {player_id: (xm, ym)}."""
    out, groups = {}, {}
    for p in players:
        groups.setdefault((int(p["line"]), int(p["lane"])), []).append(p)
    for (line, lane), ps in groups.items():
        ym = DEPTH[line]
        if line == -1:
            xs = [34.0]
        elif lane in LANE_X:
            n = len(ps)
            xs = [LANE_X[lane] + (i - (n - 1) / 2) * C_SPACING for i in range(n)]
        else:
            n = len(ps)
            xs = [34.0 + (i - (n - 1) / 2) * C_SPACING for i in range(n)]
        for p, xm in zip(ps, xs):
            out[int(p["player_id"])] = (xm, ym)
    return out


def draw_players(fig, P, pos, highlight):
    """Grey dots, highlighted players as dark dots with a ring. Returns the dot list [(x, y, r)] for label placement."""
    dots = []
    for pid, (xm, ym) in pos.items():
        x, y = P(xm, ym)
        if pid in highlight:
            fig.circle(x, y, RING_R, "none", S.INK, 0.7)
            fig.circle(x, y, DOT_R, S.INK)
            dots.append((x, y, RING_R))
        else:
            fig.circle(x, y, DOT_R, DOT_GREY)
            dots.append((x, y, DOT_R))
    return dots


# ---------------------------------------------------------------- label placement
TXT_ASC, TXT_DESC = S.CAP_H, 0.24       # box above / below the baseline, in em
LEAD = 1.12                             # line spacing of a two-line label, in em


def split2(t):
    """Two lines split at the space that balances the widths best (None for one-word names)."""
    toks = t.split()
    if len(toks) < 2:
        return None
    best = min(range(1, len(toks)), key=lambda i: abs(S.text_width(" ".join(toks[:i]), 7.5) - S.text_width(" ".join(toks[i:]), 7.5)))
    return [" ".join(toks[:best]), " ".join(toks[best:])]


def _box(x, y, w, size, anchor, nl=1):
    a, d = TXT_ASC * size, TXT_DESC * size + (nl - 1) * LEAD * size
    if anchor == "middle":
        return (x - w / 2, y - a, x + w / 2, y + d)
    if anchor == "start":
        return (x, y - a, x + w, y + d)
    return (x - w, y - a, x, y + d)


def _ov(a, b):
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))


def candidates(x, y, r, size, nl):
    """(name, x_text, y_first_baseline, anchor, preference cost) for a label of nl lines."""
    a = TXT_ASC * size
    g = 2.2
    up = y - r - g - TXT_DESC * size - (nl - 1) * LEAD * size          # first baseline when the block sits above
    mid = y + a / 2 - (nl - 1) * LEAD * size / 2
    return [("below", x, y + r + g + a, "middle", 0.0),
            ("above", x, up, "middle", 0.5),
            ("right", x + r + g, mid, "start", 1.0),
            ("left", x - r - g, mid, "end", 1.0),
            ("below-right", x - r, y + r + g + a, "start", 1.5),
            ("below-left", x + r, y + r + g + a, "end", 1.5),
            ("above-right", x - r, up, "start", 1.8),
            ("above-left", x + r, up, "end", 1.8)]


def place_labels(items, dots, bounds, size=S.SIZE_S, weight="bold", fixed_boxes=()):
    """items: [(key, x, y, r, text)]. dots: [(x, y, r)] every marker on the panel. bounds: (x0, y0, x1, y1) the labels
    must stay inside. Each label may take one line or two (split2). Greedy in the given order, then two passes of
    improvement. Returns {key: (x, y_first_baseline, anchor, lines, box)}."""
    pad = 0.8
    dot_boxes = [(dx - dr - pad, dy - dr - pad, dx + dr + pad, dy + dr + pad) for dx, dy, dr in dots]
    forms = {}
    for k, *_r, t in items:
        f = [([t], 0.0)]
        two = split2(t)
        if two:
            f.append((two, 2.5))
        forms[k] = [(ls, max(S.text_width(x, size, weight) for x in ls), pen) for ls, pen in f]
    where = {k: (x, y, r) for k, x, y, r, t in items}

    def options(k):
        x, y, r = where[k]
        for ls, w, pen in forms[k]:
            for nm, tx, ty, anc, pref in candidates(x, y, r, size, len(ls)):
                yield (tx, ty, anc, ls, _box(tx, ty, w, size, anc, len(ls))), pref + pen

    def cost(opt, pref, others):
        b = opt[4]
        c = pref
        for db in dot_boxes:
            c += 50 * _ov(b, db)
        for ob in list(others) + list(fixed_boxes):
            c += 80 * _ov(b, (ob[0] - 1.5, ob[1] - 1.0, ob[2] + 1.5, ob[3] + 1.0))
        out = max(0, bounds[0] - b[0]) + max(0, b[2] - bounds[2]) + max(0, bounds[1] - b[1]) + max(0, b[3] - bounds[3])
        return c + 2000 * out

    place = {}
    for it in range(3):
        for k, *_r in items:
            others = [v[4] for kk, v in place.items() if kk != k]
            place[k] = min(options(k), key=lambda o: cost(o[0], o[1], others))[0]
    return place


def draw_label(fig, opt, size=S.SIZE_S, fill=S.INK, weight="bold"):
    tx, ty, anc, ls, _b = opt
    for i, t in enumerate(ls):
        fig.text(tx, ty + i * LEAD * size, t, size, anc, fill, weight, halo=True)


def formation(fig, x0, y0, w, players, highlight, name, size=S.SIZE_S):
    """Pitch + eleven + names of the highlighted players. players: list of dicts (player_id, line, lane).
    Returns (P, s, height)."""
    P, s = draw_pitch_v(fig, x0, y0, w)
    pos = positions(players)
    dots = draw_players(fig, P, pos, highlight)
    items = []
    for pid in sorted(highlight, key=lambda p: -S.text_width(name(p), size, "bold")):
        if pid in pos:
            x, y = P(*pos[pid])
            items.append((pid, x, y, RING_R, name(pid)))
    lab = place_labels(items, dots, (x0 + 1.5, y0 + 1.5, x0 + w - 1.5, y0 + 105 * s - 1.5), size)
    for pid, opt in lab.items():
        draw_label(fig, opt, size)
    return P, s, 105 * s
