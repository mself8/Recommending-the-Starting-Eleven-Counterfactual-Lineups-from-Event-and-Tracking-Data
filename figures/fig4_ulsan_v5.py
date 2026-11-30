"""Figure 4 v5 (the pitch made smaller so that each card sits outside it, as the recommended eleven and phase cards of Figure 1):
per match a smaller pitch with the recommended eleven (blue = only in this eleven) and, to its right as in Figure 1, the striker's phase card joined by a line
to his dot. The card compares him with the strikers of the other two matches who were in that match's squad (mean; Suwon: Erick, Heo; Gimcheon: Lee, Heo;
Jeju: Lee, Erick not in the squad). Card rows: attack then defence, one common scale; the row in the text has a grey band and its value, the total is a number
(as the points difference of Figure 3). Below: the opponent versus the league mean (defence negated, negative = weaker), as in v4. Final version for the paper: svg, pdf and png."""
import repo_paths as RP
import json
import os

import figv5 as F
import style as S

D = json.load(open(f"{RP.DATA}/pipe/recommend_auxdfrn/opp_examples/triple_2025_2354_165326_165386_206638.json", encoding="utf-8"))
BLUE = "#1f6fb2"
LANE = {"왼": 0, "가": 1, "오": 2}
MONTH = {3: "March", 5: "May", 11: "November"}
PH = ["bu", "cr", "fin", "tr", "sp"]
STORY = {0: ("Lee Hui-gyun", ("def", 1), 1), 1: ("Erick Samuel Farias", ("att", 3), 8), 2: ("Heo Yool", ("def", 2), 2)}   # player, opponent row, card row
CMP = {0: ("Erick Samuel Farias", "Heo Yool"), 1: ("Lee Hui-gyun", "Heo Yool"), 2: ("Lee Hui-gyun", "Erick Samuel Farias")}


def en(name):
    return name.split(" (")[0]


fig = S.Fig(6.5, 10)
GAP = 14.0
PW = (fig.w - 12.0 - 2 * GAP) / 3
PPW = 62.0                                    # pitch width
y_pitch = 36.0
pph = 105.0 * PPW / 68.0
CW = PW - PPW - 9.0                           # card width
CXL, CXR = -0.5, 2.5                          # one scale for the three cards (phase bars)
R = 2.5                                       # dot radius on the small pitch
cards = []
for j, r in enumerate(D["rounds"]):
    card = None; n = 0
    for p in r["per"]:
        if en(p["name"]) == STORY[j][0]:
            for pr in p["pairs"]:
                if en(pr["name"]) in CMP[j] and pr["in_pools"][j]:
                    card = list(pr["card"]) if card is None else [u + w for u, w in zip(card, pr["card"])]; n += 1
    cards.append([u / n for u in card])
assert all(CXL <= v <= CXR for c in cards for v in c)
for j, r in enumerate(D["rounds"]):
    x0 = 6.0 + j * (PW + GAP)
    d = r["date"]; mo, da = int(d[5:7]), int(d[8:10])
    fig.text(x0 + PW / 2, 10.5, f"v {r['opp_en']}", S.SIZE_L, "middle", S.INK, "bold")
    fig.text(x0 + PW / 2, 21.5, f"{da} {MONTH[mo]} 2025, {'home' if r['home'] else 'away'} · {r['shape']}", S.SIZE_S, "middle", S.INK2)
    P, _ = F.draw_pitch_v(fig, x0, y_pitch, PPW)
    recs = []
    for p in r["rec"]:
        if p["cell"] == "GK":
            line, lane = -1, 1
        else:
            ln, la = p["cell"].split("줄·"); line, lane = int(ln), LANE[la]
        recs.append(dict(player_id=p["pid"], line=line, lane=lane, name=en(p["name"]), only=p["only"]))
    pos = F.positions(recs)
    star = None
    for q in recs:
        x, y = P(*pos[q["player_id"]])
        if q["name"] == STORY[j][0]:
            star = (x, y)
        else:
            fig.circle(x, y, R, BLUE if q["only"] else F.DOT_GREY)
    # card to the right of the pitch, as the phase cards of Figure 1
    c = cards[j]; bx = x0 + PPW + 9.0; by = y_pitch + 8.0
    rh = 5.2; bh = 4 + 10 * rh + 2.5 + 3.0 + 9.0
    fig.text(bx + CW / 2, by - 3.0, STORY[j][0], S.SIZE_S, "middle", S.INK, "bold")
    sx, sy = star
    fig.line(sx + R + 1.0, sy, bx, by + 10.0, S.INK2, 0.5)
    fig.rect(bx, by, CW, bh, fill=S.WHITE, stroke="#9a9a9a", sw=0.5, rx=2.0)
    X = S.linear(CXL, CXR, bx + 4.0, bx + CW - 4.0); xz = X(0.0)
    ys = []
    for i, v in enumerate(c):
        yy = by + 4.0 + i * rh + (2.5 if i >= 5 else 0.0); ys.append(yy)
        k = PH[i % 5]; col = S.COLOR[k] if i < 5 else S.TINT[k]
        if i == STORY[j][2]:
            fig.rect(bx + 1.0, yy - 0.9, CW - 2.0, rh + 0.2, fill="#efefef")
        fig.rect(min(X(v), xz), yy, abs(X(v) - xz), rh - 1.6, fill=col)
        if i == STORY[j][2]:
            txt = S.signed(v, 2); fs = S.SIZE_S * 0.8; tw = S.text_width(txt, fs, "bold"); L = abs(X(v) - xz)
            if tw + 3.0 <= L:
                fig.text(X(v) - 1.2, yy + (rh - 1.6) / 2, txt, fs, "end", S.text_on(col), "bold", vcenter=True)
            else:
                fig.text(X(v) + 1.5, yy + (rh - 1.6) / 2, txt, fs, "start", S.INK, "bold", vcenter=True)
    fig.line(xz, by + 3.0, xz, ys[-1] + rh, S.AXIS, 0.4)
    fig.text(bx + 4.0, by + bh - 5.0, "Total", S.SIZE_S * 0.8, "start", S.INK2, vcenter=True)
    fig.text(bx + CW - 4.0, by + bh - 5.0, S.signed(sum(c), 2), S.SIZE_S * 0.9, "end", S.INK, "bold", vcenter=True)
    fig.circle(sx, sy, R + 1.0, BLUE, S.INK, 0.7)
    # opponent versus the league mean (as v4)
    yb = y_pitch + pph + 2.0 + 12.0
    prof = r["prof"]; LABW = 66.0
    bx0, bx1 = x0 + LABW + 2.0, x0 + PW - 2.0
    Xo = S.linear(-0.5, 0.5, bx0, bx1); xo = Xo(0.0)
    yrow = yb + 9.0
    for key, off, names in (("att", 5, [S.ATT_LABEL[k] for k in PH]), ("def", 0, [S.DEF_LABEL[k] for k in PH])):
        for k, ph_ in enumerate(PH):
            v = prof[off + k] * (-1.0 if key == "def" else 1.0); yy = yrow + k * 8.2
            base = S.TINT[ph_] if key == "def" else S.COLOR[ph_]
            hit = (key, k) == STORY[j][1]
            if hit:
                fig.rect(x0, yy - 1.4, PW, 6.0 + 2.8, fill="#efefef")
            fig.text(x0 + LABW - 3.0, yy + 3.0, names[k], S.SIZE_S * 0.86, "end", S.INK if hit else S.INK2, "bold" if hit else "normal", vcenter=True)
            fig.rect(min(Xo(v), xo), yy, abs(Xo(v) - xo), 6.0, fill=base)
            if hit:
                txt = S.signed(100 * v, 0) + "%"; fs = S.SIZE_S * 0.86
                assert S.text_width(txt, fs, "bold") + 3.0 <= abs(Xo(v) - xo), txt
                fig.text(Xo(v) + (-1.5 if v >= 0 else 1.5), yy + 3.0, txt, fs, "end" if v >= 0 else "start", S.text_on(base), "bold", vcenter=True)
        fig.line(xo, yrow - 1.5, xo, yrow + 5 * 8.2, S.AXIS, 0.5)
        yrow += 5 * 8.2 + 5.0
lx, ly = 6.0 + 4.0, y_pitch + pph + 11.0
for col, txt in ((F.DOT_GREY, "Also in another eleven"), (BLUE, "Only in this eleven")):
    fig.circle(lx, ly, F.DOT_R, col); fig.text(lx + 8.0, ly, txt, S.SIZE_S, "start", S.INK, vcenter=True)
    lx += 8.0 + S.text_width(txt, S.SIZE_S) + 16.0
fig.h = yrow + 2.0
fig.save("fig4_ulsan_v5")
print("saved", fig.w, round(fig.h, 1), [round(sum(c), 2) for c in cards])
