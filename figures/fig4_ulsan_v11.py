# fig4_ulsan_v11 = final Figure 4 of the paper: a copy of fig4_ulsan_v10_preview.py, "Total +x.xx" cards at the natural size (268 pt); svg, pdf and png are kept.
# fig4_ulsan_v10 preview (card totals written as in Figures 5 and 9, "Total +4.83"): fig4_ulsan_v9 with each card's total written right after
#   "Total" (grey label, bold value, the sizes of v9) instead of at the card's right edge. Everything else as v9. PNG only (preview; svg and pdf removed).
# American style: "vs." and month-day dates ("March 16, 2025, away · 4-2-3-1").
# fig4_ulsan_v9: a copy of fig4_ulsan_v9_preview.py with the final file name and the titles "vs Suwon FC"; svg, pdf and png are kept.
# v9 preview (the Shared legend right under the first pitch, This eleven only under it, so the opponent bars move up): fig4_ulsan_v8_preview with
#   the legend in two lines (Shared, then This eleven only) in the empty space under the first pitch, left of the card; the legend row under the cards is gone and the
#   opponent bars of the three panels start 8 pt under the cards. Photo (66 pt), titles, cards, dots and dashed lines as v8. PNG only.
# v8 preview (titles aligned with the pitch, the cards a little lower, a cut-out photo of the card's player above his name, as large as in the player map): fig4_ulsan_v7 with
#   the two title lines left-aligned at the pitch's left edge; the 2025 Ulsan HD portal photo of the card's player (figures/photos/, 66 pt high as in the player map, whole photo)
#   centred over the card, its top set so the head starts 5 pt below the second title line; the name and the card follow below it, and the legend and the bottom bars move down by the same
#   amount the card now reaches below the pitch. Dots, the line to the card, the bars, the dashed lines and the legend are drawn as in v7. PNG only.
# v7: fig4_ulsan_v6 with dashed lines between the three matches. svg, pdf and png are kept.
# v6: fig4_ulsan_v5 with the legend in the style of Figure 9 ("Shared", "This eleven only"); svg, pdf and png are kept.
"""Figure 4 v5 (the pitch made smaller so that each card sits outside it, as the recommended eleven and phase cards of Figure 1):
per match a smaller pitch with the recommended eleven (blue = only in this eleven) and, to its right as in Figure 1, the striker's phase card joined by a line
to his dot. The card compares him with the strikers of the other two matches who were in that match's squad (mean; Suwon: Erick, Heo; Gimcheon: Lee, Heo;
Jeju: Lee, Erick not in the squad). Card rows: attack then defence, one common scale; the row in the text has a grey band and its value, the total is a number
(as the points difference of Figure 3). Below: the opponent versus the league mean (defence negated, negative = weaker), as in v4. Final version for the paper: svg, pdf and png."""
import repo_paths as RP
import base64
import json
import os

import numpy as np
from PIL import Image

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


HERE = os.path.dirname(os.path.abspath(__file__))
PHOTO = {"Lee Hui-gyun": (77414, "Lee_Hui-gyun.png"), "Erick Samuel Farias": (614430, "Erick_Samuel_Farias.png"),
         "Heo Yool": (145703, "Heo_Yool.png")}      # v8: 2025 Ulsan HD photos from the K League portal (figures/photos/), player id checked below
# sources (raw bytes): https://d2tfp74nsbbrkr.cloudfront.net/v1/player/2025/K01/player_<K League id>.png, ids 20190171 (Lee), 20250292 (Erick), 20200099 (Heo)
PH_H = 66.0                                         # as Figure 7 (fig6_v24.py)
PH_W = PH_H * 256 / 341
HEAD_GAP = 5.0                                      # head top this far below the second title line's baseline (the photo spans that line's x range)


def photo(fn):
    """(base64 PNG, first opaque row as a fraction of the height)."""
    p = os.path.join(HERE, "photos", fn)
    a = np.asarray(Image.open(p).convert("RGBA"))[:, :, 3]
    with open(p, "rb") as f:
        return base64.b64encode(f.read()).decode(), np.nonzero((a > 128).any(1))[0].min() / a.shape[0]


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
PHOTOS = [photo(PHOTO[STORY[j][0]][1]) for j in range(3)]
ph_y = max(21.5 + HEAD_GAP - fr * PH_H for _, fr in PHOTOS)        # v8: one photo top for the three panels; the highest head sets it
BY = ph_y + PH_H + 5.0 + S.CAP_H * S.SIZE_S / 2 + 3.0               # name centred 5 pt under the photo (as Figure 7), card 3 pt under the name's baseline (as v7)
BH = 4 + 10 * 5.2 + 2.5 + 3.0 + 9.0                                 # card height (as v7)
LG_X, LG_Y0, LG_DY = 6.0 + 4.0, y_pitch + pph + 8.0, 11.0          # v9: legend under the first pitch, one entry per line (dot centres)
LG = ((F.DOT_GREY, "Shared"), (BLUE, "This eleven only"))
assert LG_X + 8.0 + max(S.text_width(t, S.SIZE_S) for _, t in LG) + 4.0 <= 6.0 + PPW + 9.0   # clear of the first card
Y_UP = max(BY + BH, LG_Y0 + (len(LG) - 1) * LG_DY + F.DOT_R)       # v9: bottom of the card or the legend, whichever is lower; the bars hang from it
for j, r in enumerate(D["rounds"]):
    x0 = 6.0 + j * (PW + GAP)
    d = r["date"]; mo, da = int(d[5:7]), int(d[8:10])
    fig.text(x0, 10.5, f"vs. {r['opp_en']}", S.SIZE_L, "start", S.INK, "bold")      # v8: left-aligned at the pitch's left edge
    fig.text(x0, 21.5, f"{MONTH[mo]} {da}, 2025, {'home' if r['home'] else 'away'} · {r['shape']}", S.SIZE_S, "start", S.INK2)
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
    c = cards[j]; bx = x0 + PPW + 9.0; by = BY                         # v8: lowered under the photo and the name (v7: y_pitch + 8)
    rh = 5.2; bh = 4 + 10 * rh + 2.5 + 3.0 + 9.0
    assert bh == BH and [q["player_id"] for q in recs if q["name"] == STORY[j][0]] == [PHOTO[STORY[j][0]][0]]
    b64, _ = PHOTOS[j]
    fig.add(f'<image x="{bx + CW / 2 - PH_W / 2:.2f}" y="{ph_y:.2f}" width="{PH_W:.2f}" height="{PH_H:.2f}" preserveAspectRatio="xMidYMax meet" '
            f'href="data:image/png;base64,{b64}"/>')                   # v8: photo centred over the card, as Figure 7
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
    fig.text(bx + 4.0 + S.text_width("Total", S.SIZE_S * 0.8) + 2.5, by + bh - 5.0, S.signed(sum(c), 2), S.SIZE_S * 0.9, "start", S.INK, "bold", vcenter=True)   # v10: right after "Total" (Figures 5 and 9)
    fig.circle(sx, sy, R + 1.0, BLUE, S.INK, 0.7)
    # opponent versus the league mean (as v4)
    yb = Y_UP - 1.0                                                     # v9: first bar row 8 pt under the card (v8: Y_UP + 14, with the legend row between)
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
for i, (col, txt) in enumerate(LG):                                        # v6 words (Figure 9's legend); v9: stacked under the first pitch
    ly = LG_Y0 + i * LG_DY
    fig.circle(LG_X, ly, F.DOT_R, col); fig.text(LG_X + 8.0, ly, txt, S.SIZE_S, "start", S.INK, vcenter=True)
fig.h = yrow + 2.0
for j in range(2):                                                        # v7: dashed lines between the three matches
    xs_ = 6.0 + j * (PW + GAP) + PW + GAP / 2
    fig.line(xs_, 4.0, xs_, fig.h - 4.0, S.AXIS, 0.5, dash="2.5,2")
fig.save("fig4_ulsan_v11")
print("saved", fig.w, round(fig.h, 1), [round(sum(c), 2) for c in cards], "photo top", round(ph_y, 1), "card top", round(BY, 1),
      "card bottom", round(BY + BH, 1), "pitch bottom", round(y_pitch + pph, 1), "legend", LG_Y0, LG_Y0 + LG_DY, "first bar row", round(Y_UP + 8.0, 1))
