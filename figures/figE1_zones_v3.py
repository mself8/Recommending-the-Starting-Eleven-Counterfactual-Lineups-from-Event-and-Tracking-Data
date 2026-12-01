"""Figure B1 v3 (12-02): v2 with a 185 pt pitch (was 230), so Figure B1 fits on the page of Appendix B.1 in Word as well; font sizes unchanged.
Figure B1: the 12 zones of the player record (full-width canvas, pitch centred).
Zones follow pipe/tensor/zones.py: length in quarters; lanes 3 | 1 | 3 | 5, the five lanes split at 34 ± 9.16 m and 34 ± 20.16 m.
Usage: python figE1_zones_v3.py [outdir]   (outdir = folder for the output files; default: figures/)"""
import os, sys
import style as S

W_IN = 6.5
PW = 185.0                                  # pitch width in points
s = PW / 105.0
x0, y0 = (W_IN * 72 - PW) / 2, 6.0
fig = S.Fig(W_IN, y0 + 68 * s + 27.0)
P = S.draw_pitch(fig, x0, y0, s)
ZL, ZW = "#6b6b6b", 0.9                     # zone boundaries
dash = "3,2"
for xq in (26.25, 52.5, 78.75):            # quarter boundaries
    fig.line(*P(xq, 0), *P(xq, 68), ZL, ZW, dash=dash)
for xa, xb in ((0, 26.25), (52.5, 78.75)): # three equal lanes
    for yl in (68 / 3, 2 * 68 / 3):
        fig.line(*P(xa, yl), *P(xb, yl), ZL, ZW, dash=dash)
for yl in (34 - 20.16, 34 - 9.16, 34 + 9.16, 34 + 20.16):   # five lanes of the final quarter
    fig.line(*P(78.75, yl), *P(105, yl), ZL, ZW, dash=dash)
xc = (78.75 + 105) / 2
for (ya, yb), lab in zip(((54.16, 68), (43.16, 54.16), (24.84, 43.16), (13.84, 24.84), (0, 13.84)),
                         ("Wing", "Half-space", "Center", "Half-space", "Wing")):
    cx, cy = P(xc, (ya + yb) / 2)
    fig.text(cx, cy, lab, size=S.SIZE_S, anchor="middle", vcenter=True, halo=True)
yb_ = P(0, 0)[1] + 13
xa_, xb_ = P(30, 0)[0], P(75, 0)[0]
S.arrow(fig, xa_, yb_, xb_, yb_, S.INK, sw=0.8)
fig.text((xa_ + xb_) / 2, yb_ + 11, "Attacking direction", size=S.SIZE_S, anchor="middle")
out = sys.argv[1] if len(sys.argv) > 1 else S.HERE
fig.save("figE1_zones_v3", outdir=out)
