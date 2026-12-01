# v25 = final Figure 8 of the paper (player map): v24 removed the last full dash and the cut piece after it; v25 removes only the one dash nearest the player. svg, pdf and png are kept.
# v24: fig6_v23 with the last dash at the photo end dropped (a line touching the player looked crowded). svg, pdf and png are kept.
# v23: fig6_v22 with each dashed line ending on the player's outline in the photo (first opaque pixel on the way from the point to the outline's centre), not on the corner of a box. svg, pdf and png are kept.
# v22: fig6_v21 with some labels and the Park Jin-seop photo moved (boxes checked clear of every point), and each dashed line drawn from the point outward so its first dash touches the ring. svg, pdf and png are kept.
# v21 preview: fig6_v20 with some labels moved and, in panel 4, Yazan, Kim Young-gwon and Park Jin-seop set by hand next to their points; the photo lines stay dashed but thicker and darker. Every other label as placed before (cached). PNG only.
# v20: fig6_v19 with only the photographed player of each panel drawn dark with a thick ring, so he stands out; the other labelled players are drawn like every other point. Labels and photos unchanged. svg, pdf and png are kept.
# v19 preview: v18 with the labels kept off the dashed line and a margin around each photo and its name.
# v18 preview: fig6_v17 with larger photos, moved to open space, the photographed player's name under his photo instead of a separate label in that panel (other labels unchanged), and a tighter blocked area around each photo. PNG only.
# v17 preview: v16 with each photo set by hand in an empty corner of its panel (no points under it) and the dashed line drawn from the edge of the photo to the point, so it never runs behind the photo.
# v16 preview: fig6_v13 with every name label kept (plus Park Jin-seop and Pablo Sabbag, now in the text) and, in each panel, the cut-out 2025 K League portal photo (no background) of the player discussed for that panel, set in open space above the points with a dashed line to his point. PNG only.
# v13 preview (less cluttered: a single median pair as before, positions told apart by colour only): fig6_v12 with one grey median pair and circles for every position.
# v12 (top row unchanged): fig6_v10 with the bottom row low block x high block (points prevented) and transition x finish; solid median lines per position group in lighter position colours instead of one grey pair.
# v10 = final for manuscript v6.4: copy of fig6_v10_preview.py with the data switched to figures/data_auxd (fig6_players_all.csv, model only) and the final file name; svg, pdf and png are kept.
"""Preview: the player map in two columns (2 x 2), attack-and-defence player points model; was: three rows, all outfield players, position groups in colour (shape kept). PNG only. Data and values as fig6_v8."""
import repo_paths as RP
import json
import math
import os

import numpy as np
import pandas as pd

import style as S
from fig6_preview_place import place
from names_v6 import get as name

HERE = os.path.dirname(os.path.abspath(__file__))
FIN = f"{RP.DATA}/pipe/player_phase_points/final/fig6_players_{{}}.csv"
PRED = f"{RP.DATA}/pipe/player_phase_points/pred_vaep/season_{{}}.csv"

F = pd.read_csv(f"{RP.REPO}/figures/data_auxd/fig6_players_all.csv").set_index("player_id")   # attack-and-defence player points model, minutes-weighted over 2025-26
assert len(F) == 586 and F.grp.isin(["FW", "MF", "DF"]).all()
NICE = {"bu": 1.0, "cr": 2.0, "fin": 1.0, "tr": 1.0, "sp": 1.0, "mb": 1.0, "hb": 0.5, "lb": 0.5}
NM = {"bu": "build-up", "cr": "create", "fin": "finish", "tr": "transition", "sp": "set play", "mb": "medium-block", "hb": "high-block", "lb": "low-block"}
DEFK = {"hb", "mb", "lb"}                                    # defending values are "prevented" (v6.4)
def axis_label(k): return f"Expected {NM[k]} points prevented per 90" if k in DEFK else f"Expected {NM[k]} points per 90"
PAIRS = [("bu", "cr"), ("cr", "fin"), ("lb", "hb"), ("tr", "fin")]
LAB = ["고승범", "이동경", "린가드", "오베르단", "세징야", "안데르손", "주민규", "김영권", "야잔", "김진수", "박진섭", "싸박"]
import base64
PHOTO = f"{RP.REPO}/figures/photos/{{}}"
HL = {("bu", "cr"): ("야잔", "Yazan_Al-Arab_2025.png"), ("cr", "fin"): ("린가드", "Jesse_Lingard.png"), ("lb", "hb"): ("박진섭", "Park_Jin-seob.png"), ("tr", "fin"): ("싸박", "Pablo_Sabbag.png")}
PH_H = 66.0; NAME_H = 10.0
import math, pickle
CACHE = f"{RP.SCRATCH}/fig7_place_{{}}_{{}}.pkl"
OVR = {("cr", "fin"): {"주민규": (1.70, 1.95, "end"), "세징야": (1.60, 2.25, "end"), "안데르손": (2.495, 3.84, "end"), "싸박": (1.846, 3.58, "end")},       # label anchor (x, y in data units) and text side; boxes checked clear of every point
       ("lb", "hb"): {"고승범": (1.58, 0.66, "start"), "김진수": (1.62, 0.52, "start"), "김영권": (2.47, 1.42, "end"), "야잔": (1.45, 1.30, "start")},
       ("tr", "fin"): {"세징야": (3.95, 3.72, "start"), "박진섭": (1.25, 0.80, "start"), "김영권": (1.0, 0.52, "start"), "야잔": (1.0, 0.30, "start")}}   # panel 4: a long line from Yazan's label was confusing
PHOTO_AT = {("bu", "cr"): (3.42, 2.45), ("cr", "fin"): (5.65, 3.12), ("lb", "hb"): (0.52, 1.25), ("tr", "fin"): (3.7, 1.25)}; PH_W = PH_H * 256 / 341
def b64(fn):
    with open(PHOTO.format(fn), "rb") as f: return base64.b64encode(f.read()).decode()
import style_u as U
PC = {g: U.POS[g] for g in ("DF", "MF", "FW")}          # position colours: validated (CVD, contrast); shapes kept as a second cue
def nice(lo, hi, step):
    return max(0.0, math.floor((lo - 0.06 * (hi - lo)) / step) * step), math.ceil((hi + 0.04 * (hi - lo)) / step) * step
W_IN = 6.5
fig = S.Fig(W_IN, 14)
X0, GAPY, T0, HP, RIGHT, GAPX = 40.0, 44.0, 26.0, 150.0, 6.0, 40.0
PW = (fig.w - X0 - RIGHT - GAPX) / 2
M_MAX = float(F.minutes.max()); R_MAX = 3.6
def rad(m): return R_MAX * math.sqrt(m / M_MAX)
kx = fig.w - RIGHT - 220.0
for i, g in enumerate(["DF", "MF", "FW"]):
    S.marker(fig, "DF", kx + i * 34, 10.0, 3.6, PC[g], S.WHITE, 0.3); fig.text(kx + i * 34 + 7, 10.0, g, S.SIZE_L, "start", S.INK, vcenter=True)
for i, m in enumerate([1000, 5000]):
    cx = kx + 112 + i * 52; fig.circle(cx, 10.0, rad(m), "none", S.INK2, 0.6); fig.text(cx + rad(m) + 3, 10.0, f"{m:,} min", S.SIZE_S, "start", S.INK, vcenter=True)
KO_ID = {}
for pid, r in F.iterrows(): KO_ID.setdefault(r.name_ko, []).append(pid)
for j, (a, b) in enumerate(PAIRS):
    D = F.copy(); D["x"], D["y"] = D["m_" + a], D["m_" + b]
    L = X0 + (j % 2) * (PW + GAPX); R = L + PW; T = T0 + (j // 2) * (HP + GAPY); B = T + HP
    xa, xb = nice(D.x.min(), D.x.max(), NICE[a]); ya, yb = nice(D.y.min(), D.y.max(), NICE[b])
    X, Y = S.linear(xa, xb, L, R), S.linear(ya, yb, B, T)
    xt = [xa + i * NICE[a] / (2 if (xb - xa) / NICE[a] <= 3 else 1) for i in range(int(round((xb - xa) / (NICE[a] / (2 if (xb - xa) / NICE[a] <= 3 else 1)))) + 1)]
    yt = [ya + i * NICE[b] for i in range(int(round((yb - ya) / NICE[b])) + 1)]
    qx, qy = float(D.x.median()), float(D.y.median())
    for v in xt: fig.line(X(v), T, X(v), B, S.GRID, 0.4)
    for v in yt: fig.line(L, Y(v), R, Y(v), S.GRID, 0.4)
    fig.line(X(qx), T, X(qx), B, S.AXIS, 0.7); fig.line(L, Y(qy), R, Y(qy), S.AXIS, 0.7); fig.line(L, B, R, B, S.AXIS, 0.5); fig.line(L, T, L, B, S.AXIS, 0.5)
    for v in xt: fig.line(X(v), B, X(v), B + 2.5, S.AXIS, 0.5); fig.text(X(v), B + 4.5 + S.CAP_H * S.SIZE_S, S.num(v, 0 if abs(v - round(v)) < 1e-9 else 1), S.SIZE_S, "middle", S.INK2)
    for v in yt: fig.line(L - 2.5, Y(v), L, Y(v), S.AXIS, 0.5); fig.text(L - 4.5, Y(v), S.num(v, 0 if abs(v - round(v)) < 1e-9 and NICE[b] >= 1 else 1), S.SIZE_S, "end", S.INK2, vcenter=True)
    labs_all = [int(KO_ID[n][0]) for n in LAB]
    for r in D[~D.index.isin(labs_all)].sort_values("minutes", ascending=False).itertuples(): S.marker(fig, "DF", X(r.x), Y(r.y), rad(r.minutes), S.tint(PC[r.grp], 0.45), PC[r.grp], 0.35)
    hp = int(KO_ID[HL[(a, b)][0]][0]); hr = D.loc[hp]; hx, hy = X(hr.x), Y(hr.y)
    labs = [p_ for p_ in labs_all if p_ != hp]                                  # his name goes under his photo instead
    cx_, cy_ = PHOTO_AT[(a, b)]; ph_x, ph_y = X(cx_) - PH_W / 2, Y(cy_) - PH_H / 2   # photo centre fixed by hand in an empty corner (data units)
    ph_y = min(ph_y, B - PH_H - NAME_H - 1.0); ph_y = max(ph_y, T + 1.0 - {("lb", "hb"): 9.0}.get((a, b), 0.0))   # v22: Park's photo may rise 8pt above the panel; ph_x = min(max(ph_x, L + 1.0), R - PH_W - 1.0)
    n_under = sum(1 for r in D.itertuples() if ph_x + 0.15 * PH_W <= X(r.x) <= ph_x + 0.85 * PH_W and ph_y <= Y(r.y) <= ph_y + PH_H + NAME_H)
    sx0, sy0, sx1, sy1 = ph_x + 0.18 * PH_W, ph_y + 0.06 * PH_H, ph_x + 0.82 * PH_W, ph_y + PH_H   # the player's outline inside the photo
    ex_, ey_ = min(max(hx, sx0), sx1), min(max(hy, sy0), sy1)                # (label obstacles keep the v22 path)
    from PIL import Image as _Im
    _al = np.asarray(_Im.open(PHOTO.format(HL[(a, b)][1])).convert("RGBA"))[:, :, 3]; _hh, _ww = _al.shape
    _vv, _uu = np.nonzero(_al > 128); _cu, _cv = _uu.mean(), _vv.min() + 0.45 * (_vv.max() - _vv.min())   # aim at the outline: centre column, upper chest
    _tx, _ty = ph_x + _cu / _ww * PH_W, ph_y + _cv / _hh * PH_H
    _L = ((_tx - hx) ** 2 + (_ty - hy) ** 2) ** 0.5; _end = (_tx, _ty)
    for _t in np.arange(0.0, 1.0, 0.25 / _L):                                  # walk from the point towards the photo until the first opaque pixel
        _px, _py = hx + _t * (_tx - hx), hy + _t * (_ty - hy)
        _u, _v = int((_px - ph_x) / PH_W * _ww), int((_py - ph_y) / PH_H * _hh)
        if 0 <= _u < _ww and 0 <= _v < _hh and _al[_v, _u] > 128: _end = (_px, _py); break
    LINE_END = _end
    vx_, vy_ = hx - ex_, hy - ey_; vl_ = max((vx_ * vx_ + vy_ * vy_) ** 0.5, 1e-6); rr_ = rad(hr.minutes) + 1.2
    inv = lambda gx, gy: (xa + (gx - L) / (R - L) * (xb - xa), ya + (B - gy) / (B - T) * (yb - ya))
    box_pts = [inv(gx, gy) for gx in np.arange(ph_x + 0.08 * PH_W, ph_x + 0.92 * PH_W, 5.0) for gy in np.arange(ph_y + 2.0, ph_y + PH_H + NAME_H + 7.0, 5.0)]   # photo and name, with a margin below
    line_pts = [inv(ex_ + t * vx_, ey_ + t * vy_) for t in np.arange(0.0, max(0.0, 1.0 - (rr_ + 4.0) / vl_), 4.0 / vl_)]   # the dashed line
    D2 = pd.concat([D, pd.DataFrame({"x": [p_[0] for p_ in box_pts], "y": [p_[1] for p_ in box_pts], "minutes": M_MAX * 0.8, "grp": "DF"}, index=[-(k + 1) for k in range(len(box_pts))]),
                    pd.DataFrame({"x": [p_[0] for p_ in line_pts], "y": [p_[1] for p_ in line_pts], "minutes": M_MAX * 0.3, "grp": "DF"}, index=[-(10000 + k) for k in range(len(line_pts))])])   # obstacles for the labels
    cf = CACHE.format(a, b)
    if os.path.exists(cf): P = pickle.load(open(cf, "rb"))
    else: P = place(D2, labs, X, Y, rad, name, (L, T, R, B), X(qx), Y(qy)); pickle.dump(P, open(cf, "wb"))
    for ko_, (xd_, yd_, anc_) in OVR.get((a, b), {}).items():                  # labels moved by hand (v21)
        pid_ = int(KO_ID[ko_][0]); r_ = D.loc[pid_]; px_, py_ = X(r_.x), Y(r_.y); lx_, ly_ = X(xd_), Y(yd_)
        tx_ = lx_ - 1.0 if anc_ == "start" else lx_ + 1.0; ang_ = math.atan2(ly_ - py_, tx_ - px_); rr2_ = rad(r_.minutes) + 0.8
        P[pid_] = dict(lx=lx_, ly=ly_, anc=anc_, seg=(px_ + rr2_ * math.cos(ang_), py_ + rr2_ * math.sin(ang_), tx_, ly_))
    for pid in labs:
        q = P[pid]
        if q["seg"] is not None: fig.line(*q["seg"], S.INK2, 0.4)
    for pid in labs:                                                          # labelled players: drawn like every other point (v20)
        r = D.loc[pid]; S.marker(fig, "DF", X(r.x), Y(r.y), rad(r.minutes), S.tint(PC[r.grp], 0.45), PC[r.grp], 0.35)
    S.marker(fig, "DF", hx, hy, rad(hr.minutes) + 0.8, PC[hr.grp], S.INK, 1.0)   # the photographed player: dark, thick ring
    _dx, _dy = LINE_END[0] - hx, LINE_END[1] - hy; _dl = max((_dx * _dx + _dy * _dy) ** 0.5, 1e-6); rr_ = rad(hr.minutes) + 1.4
    _sx, _sy = hx + _dx / _dl * rr_, hy + _dy / _dl * rr_; _L0 = _dl - rr_; _k = int((_L0 - 2.4) // 4.0)   # dashes of 2.4pt every 4.0pt from the ring
    _part = min(max(_L0 - (_k + 1) * 4.0, 0.0), 2.4)                          # length of the cut dash the v23 line ended with (0 if it ended in a gap)
    _Ln = _k * 4.0 + 2.4 if _part > 0.4 else ((_k - 1) * 4.0 + 2.4 if _k >= 1 else _L0)   # v25: drop exactly the one dash nearest the player
    print("   dashes", HL[(a, b)][0], "full", _k + 1, "cut piece %.1fpt" % _part, "-> keep", int(round((_Ln - 2.4) / 4.0)) + 1, flush=True)
    fig.line(_sx, _sy, _sx + _dx / _dl * _Ln, _sy + _dy / _dl * _Ln, S.INK, 0.9, dash="2.4,1.6")   # v22: drawn from the point outward, so the first dash touches the ring   # v21: dashed kept (labels and medians are solid), thicker and darker
    fig.add(f'<image x="{ph_x:.2f}" y="{ph_y:.2f}" width="{PH_W:.2f}" height="{PH_H:.2f}" preserveAspectRatio="xMidYMax meet" href="data:image/png;base64,{b64(HL[(a, b)][1])}"/>')
    fig.text(ph_x + PH_W / 2, ph_y + PH_H + NAME_H / 2, name(hp), S.SIZE_S, "middle", S.INK, "bold", vcenter=True, halo=True)   # v21: name in bold under the photo
    print("  ", HL[(a, b)][0], "photo", round(ph_x, 1), round(ph_y, 1), "points under", n_under, "panel top", round(T, 1), flush=True)
    for pid in labs:
        q = P[pid]; fig.text(q["lx"], q["ly"], name(pid), S.SIZE_S, q["anc"], S.INK, vcenter=True, halo=True)
    fig.text((L + R) / 2, B + 25.0, axis_label(a), S.SIZE_L, "middle", S.INK)
    fig.text(L - 27.0, (T + B) / 2, axis_label(b), S.SIZE_L, "middle", S.INK, rotate=-90)   # v6.4: defending values are "prevented"
    print(a, b, "rho", round(float(D.x.corr(D.y, method="spearman")), 2))
fig.h = T0 + 2 * HP + 1 * GAPY + 34.0
fig.save("fig6_v25")
print("saved", fig.w, fig.h, round(fig.h / 72, 2), "in")
