# fig4_v13 = final Figure 5 of the paper: a copy of fig5_card_preview4.py, Attack and Defense bars and a Total line at the natural size (250 pt); svg, pdf and png are kept.
"""Figure 5 preview 4 (the Total bar becomes a line; the Attack and Defense bars stay): fig4_v11 (an earlier Figure 5) with the
Attack (+3.22) and Defense (-0.90) bars kept and the Total bar replaced by the line "Total +2.31" (grey label, bold value right after it, as preview 3
and the cards of Figures 4 and 9), 12 pt under the Defense bar as under the last row of those cards. Scale as fig4_v11 (-1.0 to 3.4, for the attack bar).
Photos, pitch, line from Kim Dong-hyun's place and the four values in the text unchanged. PNG only (preview; svg and pdf removed). Preview 2 note follows.
Figure 5 preview 2 (from fig5_card_preview: grey bars for attack, defence and total as in fig4_v10; phase values only on the rows in the text,
as before; no title over the pitch; cut-out 2026 Gangwon FC photos over the two names of the card head, as the photos of the player map, fig6_v24).
Same data and eleven as fig5_card_preview.py:
  who = model_data/pipe/labels26/lineups.parquet (on the pitch at the change: the starters, with Marko Tuci in for Kang Jun-hyuk at 30′),
  where = the kick-off formation of raw-data-2026 formation.json (changed_time 0) on the recommender's 5 x 3 grid = cases_B.pkl coach_cell, 4-1-2-2-1;
  card = figures/data_auxdfrn/story_v63.json (as fig4_v10).
Card: ten phase rows, the four rows named in Section 5.2 with a grey band and their value; below them Attack, Defence (grey) and Total (dark grey) bars on
the same scale with their values, as the grey bars of fig4_v10.
Photos (K League portal photo server, transparent PNG, saved in figures/photos/):
  Kim_Dong-hyun_2026.png    <- https://d2tfp74nsbbrkr.cloudfront.net/v1/player/2026/K21/player_20180235.png (portal playerId 20180235)
  Abdallah_Hleihil_2026.png <- https://d2tfp74nsbbrkr.cloudfront.net/v1/player/2026/K21/player_20260043.png (portal playerId 20260043)
PNG only (preview; svg and pdf removed)."""
import repo_paths as RP
import base64
import io
import json
import os

import pandas as pd
from PIL import Image

import figv5 as F
import style as S
from names_v7 import get as name

HERE = os.path.dirname(os.path.abspath(__file__))
M, T, OUT_, IN_ = 219228, 4643, 187253, 692380                 # Kim Dong-hyun off, Abdallah Hleihil on (fig4_v10.py)
C = json.load(open(os.path.join(HERE, "data_auxdfrn", "story_v63.json")))
DK = {"bu": "hb", "cr": "mb", "fin": "lb", "tr": "dt", "sp": "ds"}
HI = {"cr", "sp", "lb", "ds"}                                    # rows named in Section 5.2
BLUE = "#1f6fb2"                                                 # the outlined dot of Figure 4

# ---------------------------------------------------------------- the eleven at the substitution
L = pd.read_parquet(f"{RP.DATA}/pipe/labels26/lineups.parquet")
L = L[(L.match_id == M) & (L.team_id == T)]
k_out = L[L.player_id == OUT_].iloc[0]
SUB = (int(k_out.off_period), float(k_out.off_t))               # second half, 629.3 s
on_pitch = [(int(a), float(b)) < SUB <= (int(c), float(d)) for a, b, c, d in zip(L.on_period, L.on_t, L.off_period, L.off_t)]
XI = L[on_pitch]
assert len(XI) == 11 and OUT_ in set(XI.player_id) and IN_ not in set(XI.player_id)
REPL = {}                                                        # substitute -> the starter he replaced (same stoppage)
for r in XI[~XI.started].itertuples():
    o = L[L.started & (L.off_period == r.on_period) & ((L.off_t - r.on_t).abs() < 1e-3)]
    assert len(o) == 1
    REPL[int(r.player_id)] = int(o.player_id.iloc[0])
assert REPL == {408792: 375694}, REPL                            # Marko Tuci for Kang Jun-hyuk, 30′

FORM = f"{RP.DATA}/pipe/ingest26/a26_merged/raw-data-2026/KLEAGUE1/2026/match/219228/formation.json"
snap = [t for t in json.load(open(FORM))["result"] if t["team_id"] == T]
assert len(snap) == 1 and snap[0]["changed_time"] == 0
XY = {int(e["player_id"]): (e["position"]["x"], e["position"]["y"]) for e in snap[0]["formation"]}   # x across (0 = left), y depth
LEVELS = [0.247, 0.416, 0.581, 0.747, 0.916]                     # context.py LEVELS, GK_MAX_LVL 0.15, LANE_LO / LANE_HI


def cell(x, y):
    if y <= 0.15:
        return -1, 1
    return min(range(5), key=lambda i: abs(LEVELS[i] - y)), (0 if x < 0.35 else 2 if x > 0.65 else 1)


CASES = pd.read_pickle(f"{RP.DATA}/pipe/recommend_auxdfrn/cases/cases_B.pkl")
cc = dict(CASES[(CASES.match_id == M) & (CASES.team_id == T)].iloc[0].coach_cell)
assert all(cell(*XY[p]) == tuple(kl) for p, kl in cc.items()), "grid differs from the recommender's coach_cell"
players = []
for p in XI.player_id.astype(int):
    x, y = XY[REPL.get(p, p)]
    line, lane = cell(x, y)
    players.append(dict(player_id=p, line=line, lane=lane, x=x))
players.sort(key=lambda d: d["x"])                               # left to right inside a lane (F.positions spreads in this order)
assert sorted(d["line"] for d in players).count(0) == 4

# ---------------------------------------------------------------- photos
PHOTO_DIR = os.path.join(HERE, "photos")


def photos_b64(files, max_h=640):
    """Cut-out portal photos of one card head: the transparent rows above the higher head are cut at the same height in every photo (one scale for the
    pair), each photo is scaled down to max_h pixels; returns [(base64 PNG, width / height)]."""
    ims = [Image.open(os.path.join(PHOTO_DIR, f)).convert("RGBA") for f in files]
    top = max(0.0, min(im.getchannel("A").getbbox()[1] / im.size[1] for im in ims) - 0.01)
    out = []
    for im in ims:
        im = im.crop((0, round(top * im.size[1]), im.size[0], im.size[1]))
        if im.size[1] > max_h:
            im = im.resize((round(im.size[0] * max_h / im.size[1]), max_h), Image.LANCZOS)
        buf = io.BytesIO(); im.save(buf, "PNG")
        out.append((base64.b64encode(buf.getvalue()).decode(), im.size[0] / im.size[1]))
    return out


PH = photos_b64(["Kim_Dong-hyun_2026.png", "Abdallah_Hleihil_2026.png"])

# ---------------------------------------------------------------- layout
fig = S.Fig(6.5, 10)
PPW = 96.0                                                       # pitch width
pph = 105.0 * PPW / 68.0
CW, GAP = 290.0, 44.0                                            # card width, pitch-to-card gap; the group is centred on the page width
x_p = (fig.w - (PPW + GAP + CW)) / 2
bx = x_p + PPW + GAP
PH_H = 50.0                                                      # photo height (Figure 7: 66 pt)
y_ph = 4.0
hs = S.SIZE_L
hy = y_ph + PH_H + 3.0 + S.CAP_H * hs                            # baseline of the names, under the photos
by = hy + 7.0                                                    # card top
y_p = by + 14.0                                                  # pitch top: Kim Dong-hyun's dot sits low enough for the line to rise over the right winger
P, _ = F.draw_pitch_v(fig, x_p, y_p, PPW)
pos = F.positions(players)
R = 2.8
star = None
for d in players:
    x, y = P(*pos[d["player_id"]])
    if d["player_id"] == OUT_:
        star = (x, y)
    else:
        fig.circle(x, y, R, F.DOT_GREY)

# card: ten phase rows, then attack, defence and total (grey bars of fig4_v10) on the same scale
rows = [(k, S.ATT_LABEL[k], float(C[k]), S.COLOR[k]) for k in S.PHASES] + [(DK[k], S.DEF_LABEL[k], float(C[DK[k]]), S.TINT[k]) for k in S.PHASES]
att, dfn, total = float(C["att"]), float(C["dfn"]), float(C["total"])
assert abs(sum(v for _, _, v, _ in rows) - total) < 1e-2 and abs(att + dfn - total) < 1e-2
sums = [("att", "Attack", att, "#8f8f8f"), ("dfn", "Defense", dfn, "#8f8f8f")]   # fig4_v10 colours; the total is a line below them
pad, rh, bh, gap, gap2, y_sum_gap = 5.0, 11.4, 7.0, 5.0, 6.0, 12.0
LABW = max(S.text_width(lab, S.SIZE_S, "bold") for _, lab, _, _ in rows) + 6.0
LO, HI_ = -1.0, 3.4
X = S.linear(LO, HI_, bx + pad + LABW, bx + CW - pad - 2.0)
assert all(LO <= v <= HI_ for _, _, v, _ in rows + sums) and LO <= total <= HI_
xz = X(0.0)
card_h = pad + 10 * rh + gap + gap2 + 2 * rh + y_sum_gap + 4.0 + pad
# head: a photo over each name, the names with a drawn arrow, as fig5_card_preview
left, right = name(OUT_), name(IN_)
wl, wr = S.text_width(left, hs, "bold"), S.text_width(right, hs, "bold")
alen, agap = 1.5 * hs, 4.0
hx = bx + CW / 2 - (wl + agap + alen + agap + wr) / 2
for (b64, ar), cx_ in zip(PH, (hx + wl / 2, hx + wl + 2 * agap + alen + wr / 2)):
    pw = PH_H * ar
    fig.add(f'<image x="{cx_ - pw / 2:.2f}" y="{y_ph:.2f}" width="{pw:.2f}" height="{PH_H:.2f}" preserveAspectRatio="xMidYMax meet" href="data:image/png;base64,{b64}"/>')
fig.text(hx, hy, left, hs, "start", S.INK, "bold")
S.arrow(fig, hx + wl + agap, hy - S.CAP_H * hs / 2, hx + wl + agap + alen, hy - S.CAP_H * hs / 2, S.INK, sw=0.7, head=3.4)
fig.text(hx + wl + 2 * agap + alen, hy, right, hs, "start", S.INK, "bold")
fig.rect(bx, by, CW, card_h, fill=S.WHITE, stroke="#9a9a9a", sw=0.5, rx=2.0)


def value(v, yc, col):
    """Value at the end of its bar: inside when it fits (Figure 4 card), else just outside."""
    txt = S.signed(v, 2); tw = S.text_width(txt, S.SIZE_S, "bold"); inside = tw + 3.0 <= abs(X(v) - xz)
    if v >= 0:
        fig.text(X(v) - 1.5 if inside else X(v) + 2.0, yc, txt, S.SIZE_S, "end" if inside else "start", S.text_on(col) if inside else S.INK, "bold", vcenter=True)
    else:
        fig.text(X(v) + 1.5 if inside else X(v) - 2.0, yc, txt, S.SIZE_S, "start" if inside else "end", S.text_on(col) if inside else S.INK, "bold", vcenter=True)


ys = []
for i, (key, lab, v, col) in enumerate(rows + sums):
    yy = by + pad + i * rh + (gap if i >= 5 else 0.0) + (gap2 if i >= 10 else 0.0)
    ys.append(yy)
    hit = key in HI
    yc = yy + rh / 2
    if hit:
        fig.rect(bx + 1.0, yy + 0.3, CW - 2.0, rh - 0.6, fill="#efefef")
    tot = i >= 10
    fig.text(bx + pad + LABW - 4.0, yc, lab, S.SIZE_S, "end", S.INK if (hit or tot) else S.INK2, "bold" if hit else "normal", vcenter=True)
    fig.rect(min(X(v), xz), yc - bh / 2, abs(X(v) - xz), bh, fill=col)
    if hit or tot:
        value(v, yc, col)
fig.line(xz, ys[0] + 0.5, xz, ys[-1] + rh - 0.5, S.AXIS, 0.5)
# total as one line under the attack and defense bars: grey label, bold value (preview 3, Figures 4 and 9)
yt = ys[-1] + rh + y_sum_gap
fig.text(bx + pad + 2.0, yt, "Total", S.SIZE_S, "start", S.INK2, vcenter=True)
fig.text(bx + pad + 2.0 + S.text_width("Total", S.SIZE_S) + 3.0, yt, S.signed(total, 2), S.SIZE_S, "start", S.INK, "bold", vcenter=True)
# line from Kim Dong-hyun's place to the card, then his outlined dot on top
sx, sy = star
ax, ay = bx, by + 8.0
ln = ((ax - sx) ** 2 + (ay - sy) ** 2) ** 0.5
fig.line(sx + (R + 1.0) * (ax - sx) / ln, sy + (R + 1.0) * (ay - sy) / ln, ax, ay, S.INK2, 0.5)
for d in players:                                                # the line keeps clear of the other dots
    if d["player_id"] == OUT_:
        continue
    qx, qy = P(*pos[d["player_id"]])
    t = max(0.0, min(1.0, ((qx - sx) * (ax - sx) + (qy - sy) * (ay - sy)) / ((ax - sx) ** 2 + (ay - sy) ** 2)))
    dist = ((qx - sx - t * (ax - sx)) ** 2 + (qy - sy - t * (ay - sy)) ** 2) ** 0.5
    assert dist > R + 5.0, (d["player_id"], round(dist, 1))
fig.circle(sx, sy, R + 1.0, BLUE, S.INK, 0.7)
fig.h = max(y_p + pph, by + card_h) + 6.0
fig.save("fig4_v13")
print("saved", fig.w, round(fig.h, 1), "| eleven at the change:", [(d["player_id"], d["line"], d["lane"]) for d in players])
print("card:", {k: round(v, 2) for k, _, v, _ in rows}, "attack", round(att, 2), "defence", round(dfn, 2), "total", round(total, 2))
