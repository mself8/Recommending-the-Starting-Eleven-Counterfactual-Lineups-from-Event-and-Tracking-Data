# fig3a_v20 = final Figure 3 of the paper: fig3a_v18 with only the create row emphasized (the text reads only that row); the medium-block row is drawn like the others. Same size as v18.
# fig3a_v18: the final file name of the v18 preview; svg, pdf and png are kept.
# v18 preview: fig3a_v17 with larger emblems, 17.5 pt high (was 12; 18 would push "vs. [emblem] Incheon United" 1 pt past its column), the title row 3 pt lower and the subtitles and the pitch 4.5 pt lower so the larger emblems clear the top edge and the subtitles; PNG only.
# fig3a_v17: "vs" in place of "v" before the emblem; svg, pdf and png are kept.
VS = "vs."   # American style
# v17 preview: fig3a_v16_preview with the opponent titles as "v [emblem] FC Anyang" (the emblem between "v" and the club name, so that the emblem reads as the opponent's); "v" starts where the v16 emblem started (5 pt right of the dashed line). "[emblem] Gangwon FC" as v16. PNG only.
# v16 preview: fig3a_v15 with small club emblems (about 1.5 x the letter height, clear of the dashed lines; figures/logos/, transparent padding trimmed) left of each team title; the opponent titles move right by the emblem width and a gap, so each emblem starts at the column's left edge, clear of the dashed line. Everything else as v15. PNG only.
# v15: fig3a_v14 with a dashed line before each opponent column, the first one between the row labels and "v FC Anyang", which moves 6pt right. svg, pdf and png are kept.
# v14: fig3a_v13 with the defending rows drawn negative (points conceded), a zero line per column and signed labels; svg, pdf and png are kept.
# v13 preview (same look as the other figures): fig3a_v12 without the two group headers ("Gangwon FC", "Conceded by Gangwon FC"), a gap between the attacking and defending rows as in Figures 4 and 8.
# v12: fig3a_v11.py with grey dots (no position colours, no key); was a copy of fig3a_v10_preview.py with the data switched to figures/data_auxdfrn and the final file name; svg, pdf and png are kept.
"""Figure 3 v7 (from fig3a_v6): the same eleven, different opponents (full width), joint model (count version, B_aux).

Case: Gangwon FC at home to FC Anyang, 2026-03-15 (match 219079, 1-1). The eleven is the new model's recommendation against the
actual opponent FC Anyang (4-4-2); the recommendations against Jeju SK FC and Incheon United are the same eleven. Only the opponent
changes (figcand/opp_swap.py rule: the opponent's last starting eleven before that date and its team terms; the actual opponent goes
in by the same rule). Bars = expected phase points per team-match: Gangwon's five attacking phases and the opponent's five attacking
phases, drawn as the points Gangwon concedes in the paired defending phase. The band and the numbers are on two fixed rows, create and
the medium block (same rule as the text; v20 keeps create only). Bottom row = predicted points difference (numbers only).
Data: figures/data_auxv/fig3a_v5_mu.csv, fig3a_v5_xi_positions.csv (pipe/recommend_aux/fig_data_auxv.py).
"""
import base64
import io
import os

import pandas as pd
from PIL import Image

import figv5 as F
import style as S
from names_v6 import get as name
import style_u as U
U.apply()

HERE = os.path.dirname(os.path.abspath(__file__))
MU = pd.read_csv(os.path.join(HERE, "data_auxdfrn", "fig3a_v5_mu.csv"))
XI = pd.read_csv(os.path.join(HERE, "data_auxdfrn", "fig3a_v5_xi_positions.csv"))
ORDER = [4654, 4641, 4646]                       # actual first, then the two others by predicted points difference
MU = MU.set_index("opp_id").loc[ORDER]
EMPH = {"us_cr"}                                  # v20: create only; no text reads the medium-block row (earlier: create and the medium block)

LOGO = os.path.join(HERE, "logos", "{}.png")      # v16: 2026 K League portal emblems, file = English club name
# sources (raw bytes): https://www.kleague.com/assets/images/emblem/emblem_<code>@3x.png, K21 Gangwon, K27 Anyang, K04 Jeju (180 px), K18 Incheon (others 540 px)
EMB_H, EMB_GAP = 17.5, 3.0                       # emblem height (pt): about 1.5 x the title's letters (9 pt type: capitals 6 pt, with descenders 8 pt); gap to the text
Y_T = 13.5                                        # title baseline (as v15)


def emblem(club):
    """Emblem trimmed to its visible pixels (alpha > 16); returns (width at EMB_H, base64 PNG)."""
    im = Image.open(LOGO.format(club.replace(" ", "_"))).convert("RGBA")
    im = im.crop(im.getchannel("A").point(lambda v: 255 if v > 16 else 0).getbbox())
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return EMB_H * im.width / im.height, base64.b64encode(buf.getvalue()).decode()


def put_emblem(x, club):
    """Emblem with its left edge at x, centred on the title's cap height; returns its width."""
    w, b64 = emblem(club)
    yc = Y_T - S.CAP_H * S.SIZE_L / 2
    fig.add(f'<image x="{x:.2f}" y="{yc - EMB_H / 2:.2f}" width="{w:.2f}" height="{EMB_H:.2f}" preserveAspectRatio="xMidYMid meet" '
            f'href="data:image/png;base64,{b64}"/>')
    return w


W_IN = 6.5
fig = S.Fig(W_IN, 10)
# ---------------- small pitch: the fixed eleven
PW = 84.0
x_p, top = 6.0, 38.5
_w = emblem("Gangwon FC")[0] + EMB_GAP + S.text_width("Gangwon FC", S.SIZE_L)   # v16: emblem and name centred together over the pitch
_x = x_p + PW / 2 - _w / 2
_x += put_emblem(_x, "Gangwon FC") + EMB_GAP
fig.text(_x, Y_T, "Gangwon FC", S.SIZE_L, "start", S.INK)
fig.text(x_p + PW / 2, 26.5, XI["shape"].iloc[0], S.SIZE_S, "middle", S.INK2)
P, s, ph = F.formation(fig, x_p, top, PW, XI.to_dict("records"), set(), name)

# ---------------- bars: three opponents
lab_r = x_p + PW + 8.0 + S.text_width("Defending transition", S.SIZE_S)
col0, col_gap = lab_r + 14.0, 10.0   # v15: 6pt more room for the dashed line before the first opponent
colw = (fig.w - 6.0 - col0 - 2 * col_gap) / 3
VMAX = 62.0
VNEG = 36.0                                   # v14: room for the conceded points, drawn negative
rows = [(S.ATT_LABEL[k], f"us_{k}", S.COLOR[k], k) for k in S.PHASES] + \
       [(S.DEF_LABEL[k], f"opp_{k}", S.TINT[k], k) for k in S.PHASES]
rp, bh = 11.6, 7.4
y = top + 2.0
ys = []
for lab, key, col, k in rows:
    if key == f"opp_{S.PHASES[0]}":                # a gap between the attacking and the defending rows (Figures 4 and 8)
        y += 4.0
    ys.append(y)
    y += rp
y_d = y + 6.0
for j, o in enumerate(ORDER):
    cx = col0 + j * (colw + col_gap)
    fig.text(cx, Y_T, VS, S.SIZE_L, "start", S.INK)                         # v17: "v [emblem] FC Anyang"; "v" at the column's left edge (5 pt right of the dashed line)
    _xe = cx + S.text_width(VS, S.SIZE_L) + EMB_GAP
    _we = put_emblem(_xe, MU.loc[o, "opp_en"])
    fig.text(_xe + _we + EMB_GAP, Y_T, MU.loc[o, "opp_en"], S.SIZE_L, "start", S.INK)
    assert _xe + _we + EMB_GAP + S.text_width(MU.loc[o, "opp_en"], S.SIZE_L) < cx + colw   # the title stays inside its column
    fig.text(cx, 26.5, "actual" if bool(MU.loc[o, "actual"]) else "hypothetical", S.SIZE_S, "start", S.INK2)
X0 = [col0 + j * (colw + col_gap) for j in range(3)]
for (lab, key, col, k), yy in zip(rows, ys):
    if key is None:
        fig.text(lab_r, yy + bh / 2, lab, S.SIZE_S, "end", S.INK, "bold", vcenter=True)
        continue
    vals = [float(MU.loc[o, key]) for o in ORDER]
    emph = key in EMPH
    if emph:
        fig.rect(lab_r - 62.0, yy - 1.9, fig.w - 6.0 - (lab_r - 62.0), bh + 3.8, fill="#efefef")
    fig.text(lab_r, yy + bh / 2, lab, S.SIZE_S, "end", S.INK, "bold" if emph else "normal", vcenter=True)
    if key.startswith("opp_"):
        vals = [-v for v in vals]                                   # v14: points conceded drawn negative, so the bars add up to the points difference
    for j, v in enumerate(vals):
        X = S.linear(-VNEG, VMAX, X0[j], X0[j] + colw)
        fig.rect(min(X(0), X(v)), yy, abs(X(v) - X(0)), bh, fill=col)
        if emph:
            txt = S.signed(v, 1)
            if v >= 0:
                fig.text(X(v) - 2.0, yy + bh / 2, txt, S.SIZE_S, "end", S.text_on(col), "bold", vcenter=True)
            else:
                fig.text(X(v) + 2.0, yy + bh / 2, txt, S.SIZE_S, "start", S.text_on(col), "bold", vcenter=True)
for j in range(3):
    Xz = S.linear(-VNEG, VMAX, X0[j], X0[j] + colw)(0.0)
    fig.line(Xz, ys[0] - 2.0, Xz, ys[-1] + bh + 2.0, S.AXIS, 0.7)
fig.text(lab_r, y_d + 4.0, "Points difference", S.SIZE_S, "end", S.INK, vcenter=True)
for j, o in enumerate(ORDER):
    fig.text(X0[j], y_d + 4.0, S.signed(float(MU.loc[o, "D"])), S.SIZE_L, "start", S.INK, "bold", vcenter=True)
fig.h = max(top + ph, y_d + 12.0) + 6.0
for j in range(3):                                                        # v15: a dashed line before each opponent column
    xs_ = X0[j] - col_gap / 2
    fig.line(xs_, 2.0, xs_, y_d + 8.0, S.AXIS, 0.5, dash="2.5,2")
fig.save("fig3a_v20")
print("fig3a_v20 saved", fig.w, round(fig.h, 1), "emblem h", round(EMB_H, 1),
      [(MU.loc[o, "opp_en"], float(MU.loc[o, "D"])) for o in ORDER])
