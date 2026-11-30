"""Shared style for the SSAC 2027 paper figures (Figures 1-8).

Phase colours (colour means phase, nothing else). A defending phase uses the tint of its paired attacking phase.
    build-up    #1874ed   tint #74acf4   (high block)
    create      #2ac3bc   tint #7fdbd7   (medium block)
    finish      #bc4c31   tint #d79483   (low block)
    transition  #65418a   tint #a38db9   (defending transition)
    set play    #db9a0d   tint #e9c26e   (defending set play)
Tint = 40% mix with white in sRGB. Checked with the dataviz validator (Machado 2009, severity 1.0, OKLab x100) on a
white surface: the five base colours, all pairs, worst CVD dE 16.4 (protan/deutan), tritan 15.6, normal vision 19.5.
All ten colours together: worst CVD dE 6.5 (create vs defending transition), so never place those two side by side
without a label. Teal and gold sit below 3:1 contrast on white, so every coloured mark carries a text label or a key.
Greys carry structure only: pitch lines, axes, grid and text.

Font: Caladea (metric-compatible with Cambria, the SSAC template's body font), two sizes: SIZE_L 9 pt, SIZE_S 7.5 pt.
SVG user unit = 1 pt (72 per inch). Output: <name>.svg, <name>.pdf (vector), <name>.png (600 dpi).
"""
import os
import subprocess
from xml.sax.saxutils import escape

from fontTools.ttLib import TTFont

HERE = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------- colour
PHASES = ["bu", "cr", "fin", "tr", "sp"]
COLOR = {"bu": "#1874ed", "cr": "#2ac3bc", "fin": "#bc4c31", "tr": "#65418a", "sp": "#db9a0d"}
TINT_W = 0.40


def tint(hex_, w=TINT_W):
    h = hex_.lstrip("#")
    rgb = [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    return "#" + "".join(f"{round((c * (1 - w) + w) * 255):02x}" for c in rgb)


TINT = {k: tint(v) for k, v in COLOR.items()}
ATT_LABEL = {"bu": "Build-up", "cr": "Create", "fin": "Finish", "tr": "Transition", "sp": "Set play"}
DEF_LABEL = {"bu": "High block", "cr": "Medium block", "fin": "Low block", "tr": "Defending transition", "sp": "Defending set play"}
KO2KEY = {"빌드업": "bu", "창출": "cr", "마무리": "fin", "전환": "tr", "세트피스": "sp"}
LEVEL = {"bu": 0, "cr": 1, "fin": 3, "tr": 0, "sp": 0}   # phase levels; a non-penalty shot sits at level 6
SHOT_LEVEL = 6

# greys (structure and text)
INK = "#1a1a1a"        # primary text
INK2 = "#555555"       # secondary text, tick labels
AXIS = "#7f7f7f"       # axis lines, zero lines
GRID = "#e2e2e2"       # grid lines
PITCH_LINE = "#a9a9a9"
PITCH_FILL = "#f6f6f6"
TOTAL = "#4a4a4a"      # total bars
WHITE = "#ffffff"


def _lum(hex_):
    h = hex_.lstrip("#")
    c = [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    c = [v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4 for v in c]
    return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]


def contrast(a, b):
    la, lb = sorted([_lum(a), _lum(b)], reverse=True)
    return (la + 0.05) / (lb + 0.05)


def text_on(fill):
    """Text colour for a label sitting on a coloured fill: white if it reads at 4:1 (blue, finish, transition),
    else ink (create, set play and every tint)."""
    return WHITE if contrast(fill, WHITE) >= 4.0 else INK


# ---------------------------------------------------------------- font
FONT_FAMILY = "Caladea"
FONT_FILE = {"normal": "/usr/share/fonts/truetype/crosextra/Caladea-Regular.ttf",
             "bold": "/usr/share/fonts/truetype/crosextra/Caladea-Bold.ttf"}
SIZE_L, SIZE_S = 9.0, 7.5
CAP_H = 0.667          # cap height / em (Caladea OS/2)
_metrics = {}


def _font(weight):
    if weight not in _metrics:
        f = TTFont(FONT_FILE[weight])
        _metrics[weight] = (f.getBestCmap(), f["hmtx"].metrics, f["head"].unitsPerEm)
    return _metrics[weight]


def text_width(s, size, weight="normal"):
    cmap, hmtx, upm = _font(weight)
    return sum(hmtx[cmap.get(ord(ch), "space")][0] for ch in s) * size / upm


def signed(v, nd=2):
    """'+1.89', '−0.29' with a true minus sign; exact zero prints as '0.00'."""
    s = f"{v:+.{nd}f}"
    if float(s) == 0:
        return f"{0:.{nd}f}"
    return s.replace("-", "−")


def num(v, nd=2):
    return f"{v:.{nd}f}".replace("-", "−")


# ---------------------------------------------------------------- names
_FAMILY = {"김": ["kim", "gim"], "이": ["lee", "yi", "rhee", "i"], "박": ["park", "bak", "bag", "pak"],
           "최": ["choi", "choe", "coe"], "정": ["jeong", "jung", "chung"], "강": ["kang", "gang"],
           "조": ["cho", "jo", "joe"], "윤": ["yoon", "yun"], "장": ["jang", "chang"], "임": ["lim", "im", "rim"],
           "한": ["han"], "오": ["oh", "o"], "서": ["seo", "suh"], "신": ["shin", "sin"], "권": ["kwon", "gwon"],
           "황": ["hwang"], "안": ["ahn", "an"], "송": ["song"], "전": ["jeon", "jun", "chun"], "홍": ["hong"],
           "유": ["yu", "yoo", "ryu"], "고": ["ko", "go"], "문": ["moon", "mun"], "양": ["yang"], "손": ["son", "sohn"],
           "배": ["bae"], "백": ["baek", "baeg", "paik"], "허": ["heo", "huh"], "남": ["nam"], "심": ["shim", "sim"],
           "노": ["noh", "no", "roh"], "하": ["ha"], "곽": ["kwak", "gwak"], "성": ["sung", "seong"], "차": ["cha"],
           "주": ["joo", "ju", "chu"], "우": ["woo", "u"], "구": ["koo", "gu", "ku"], "민": ["min"], "류": ["ryu", "yoo", "yu"],
           "나": ["na", "ra"], "진": ["jin"], "지": ["ji"], "엄": ["um", "eom"], "채": ["chae", "cae"], "원": ["won", "weon"],
           "천": ["cheon", "chun"], "방": ["bang"], "공": ["kong", "gong"], "현": ["hyun", "hyeon"], "함": ["ham"],
           "변": ["byun", "byeon"], "염": ["yeom"], "여": ["yeo"], "추": ["choo", "chu"], "도": ["do"], "석": ["seok"],
           "설": ["seol"], "마": ["ma"], "길": ["gil"], "연": ["yeon"], "위": ["wi"], "표": ["pyo"], "명": ["myung"],
           "기": ["ki", "gi"], "반": ["ban"], "왕": ["wang"], "금": ["geum", "keum"], "옥": ["ok"], "육": ["yook", "yuk"],
           "인": ["in"], "맹": ["maeng"], "제": ["je"], "모": ["mo"], "탁": ["tak"], "어": ["eo"], "은": ["eun"],
           "용": ["yong"], "예": ["ye"], "봉": ["bong"], "편": ["pyeon"], "국": ["kook", "guk"], "선": ["sun", "seon"]}
_ON = ["g", "kk", "n", "d", "tt", "r", "m", "b", "pp", "s", "ss", "", "j", "jj", "ch", "k", "t", "p", "h"]
_NU = ["a", "ae", "ya", "yae", "eo", "e", "yeo", "ye", "o", "wa", "wae", "oe", "yo", "u", "wo", "we", "wi", "yu", "eu", "ui", "i"]
_CO = ["", "k", "k", "k", "n", "n", "n", "t", "l", "l", "l", "l", "l", "l", "l", "l", "m", "p", "p", "t", "t", "ng", "t", "t", "k", "t", "p", "t"]
_PARTICLES = {"da", "de", "do", "dos", "das", "di", "du", "van", "der", "von", "la", "le", "del"}


def _rr(syl):
    c = ord(syl) - 0xAC00
    if not 0 <= c < 11172:
        return syl
    return _ON[c // 588] + _NU[(c % 588) // 28] + _CO[c % 28]


def _lev(a, b):
    p = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        q = [i]
        for j, cb in enumerate(b, 1):
            q.append(min(p[j] + 1, q[j - 1] + 1, p[j - 1] + (ca != cb)))
        p = q
    return p[-1]


def _hyphenate(given, given_ko):
    """Split a romanized given name at the Hangul syllable boundary: 'Seungwoo' + the two-syllable Hangul given name (seung, woo) -> 'Seung-woo'."""
    g = given.replace("-", "").lower()
    if len(given_ko) != 2 or len(g) < 3:
        return g.capitalize()
    r1, r2 = _rr(given_ko[0]), _rr(given_ko[1])
    best = min(range(1, len(g)), key=lambda i: (_lev(g[:i], r1) + _lev(g[i:], r2), abs(i - len(r1))))
    return g[:best].capitalize() + "-" + g[best:]


def _case(tok):
    if tok.isupper() and len(tok) > 1:
        return tok.capitalize()
    if tok.islower() and tok not in _PARTICLES:
        return tok[0].upper() + tok[1:]
    return tok


def display_name(official, name_ko=None):
    """One format for every figure.
    Korean players: family name first, then the given name with a hyphen between its two syllables, each part
    capitalized ('Seungwoo Lee' -> 'Lee Seung-woo'), spelled as in the league provider's English name.
    Other players: the provider's spelling, with all-capital or all-lower-case words given a capital first letter."""
    toks = official.split()
    ko = (name_ko or "").strip()
    is_ko = len(ko) in (2, 3, 4) and all(0xAC00 <= ord(ch) < 0xAC00 + 11172 for ch in ko) and len(toks) == 2
    if is_ko:
        fam_ko, given_ko = ko[0], ko[1:]
        variants = _FAMILY.get(fam_ko, [_rr(fam_ko)])
        hits = [i for i, t in enumerate(toks) if t.lower() in variants]
        if len(hits) == 1 or (len(hits) == 2 and any(t.isupper() for t in toks)):
            fi = hits[0] if len(hits) == 1 else next(i for i, t in enumerate(toks) if t.isupper())
            fam, given = toks[fi], toks[1 - fi]
            return fam.capitalize() + " " + _hyphenate(given, given_ko)
    return " ".join(_case(t) for t in toks)


# ---------------------------------------------------------------- SVG builder
class Fig:
    """Collects SVG elements in pt units; width in inches (6.5 full width, 3.1 half width)."""

    def __init__(self, width_in, height_pt):
        self.w = width_in * 72.0
        self.h = height_pt
        self.width_in = width_in
        self.el = []

    def add(self, s):
        self.el.append(s)

    def text(self, x, y, s, size=SIZE_S, anchor="start", fill=INK, weight="normal", vcenter=False, rotate=0, halo=False):
        """y is the baseline, or the vertical centre of the cap height when vcenter=True.
        rotate = degrees about (x, y); halo = white outline under the text so it reads over marks."""
        if vcenter:
            y = y + CAP_H * size / 2
        w = ' font-weight="bold"' if weight == "bold" else ""
        t = f' transform="rotate({rotate} {x:.2f} {y:.2f})"' if rotate else ""
        base = (f'x="{x:.2f}" y="{y:.2f}" font-family="{FONT_FAMILY}" font-size="{size}"{w} '
                f'text-anchor="{anchor}"{t}')
        if halo:
            self.add(f'<text {base} fill="{WHITE}" stroke="{WHITE}" stroke-width="2.2" '
                     f'stroke-linejoin="round">{escape(s)}</text>')
        self.add(f'<text {base} fill="{fill}">{escape(s)}</text>')

    def line(self, x1, y1, x2, y2, stroke=AXIS, sw=0.6, dash=None, cap="butt", op=None):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        o = f' stroke-opacity="{op}"' if op is not None else ""
        self.add(f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" stroke="{stroke}" '
                 f'stroke-width="{sw}" stroke-linecap="{cap}"{d}{o}/>')

    def rect(self, x, y, w, h, fill="none", stroke=None, sw=0.0, rx=0.0):
        if w < 0:
            x, w = x + w, -w
        s = f' stroke="{stroke}" stroke-width="{sw}"' if stroke else ""
        r = f' rx="{rx}"' if rx else ""
        self.add(f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" fill="{fill}"{s}{r}/>')

    def circle(self, cx, cy, r, fill="none", stroke=None, sw=0.0, op=None):
        s = f' stroke="{stroke}" stroke-width="{sw}"' if stroke else ""
        o = f' fill-opacity="{op}"' if op is not None else ""
        self.add(f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="{r:.2f}" fill="{fill}"{s}{o}/>')

    def polygon(self, pts, fill="none", stroke=None, sw=0.0, op=None):
        s = f' stroke="{stroke}" stroke-width="{sw}" stroke-linejoin="round"' if stroke else ""
        o = f' fill-opacity="{op}"' if op is not None else ""
        self.add(f'<polygon points="{" ".join(f"{x:.2f},{y:.2f}" for x, y in pts)}" fill="{fill}"{s}{o}/>')

    def path(self, d, fill="none", stroke=None, sw=0.0, dash=None):
        s = f' stroke="{stroke}" stroke-width="{sw}"' if stroke else ""
        ds = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(f'<path d="{d}" fill="{fill}"{s}{ds}/>')

    def svg(self):
        head = (f'<?xml version="1.0" encoding="UTF-8"?>\n'
                f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.width_in}in" height="{self.h / 72:.4f}in" '
                f'viewBox="0 0 {self.w:.2f} {self.h:.2f}">\n'
                f'<rect x="0" y="0" width="{self.w:.2f}" height="{self.h:.2f}" fill="{WHITE}"/>\n')
        return head + "\n".join(self.el) + "\n</svg>\n"

    def save(self, name, outdir=HERE):
        """Write <name>.svg, then <name>.pdf (vector) and <name>.png (600 dpi) with rsvg-convert."""
        svg_path = os.path.join(outdir, f"{name}.svg")
        with open(svg_path, "w", encoding="utf-8") as f:
            f.write(self.svg())
        render(svg_path)
        return svg_path


def render(svg_path, dpi=600):
    base = svg_path[:-4]
    subprocess.run(["rsvg-convert", "-f", "pdf", "-o", base + ".pdf", svg_path], check=True)
    subprocess.run(["rsvg-convert", "-f", "png", "-d", str(dpi), "-p", str(dpi), "-o", base + ".png", svg_path], check=True)
    try:   # record the resolution so Word places the PNG at its true width
        from PIL import Image
        im = Image.open(base + ".png")
        im.load()
        im.save(base + ".png", dpi=(dpi, dpi))
    except ImportError:
        pass


# ---------------------------------------------------------------- marks
def arrow(fig, x1, y1, x2, y2, color, sw=1.2, head=4.2, dash=None, trim_end=0.0):
    """Straight arrow; the shaft stops at the base of the head so the tip stays sharp.
    trim_end pulls the tip back (pt), e.g. to stop at the edge of a marker drawn at the end point."""
    import math
    L = math.hypot(x2 - x1, y2 - y1)
    if L < 1e-6:
        return
    ux, uy = (x2 - x1) / L, (y2 - y1) / L
    if trim_end:
        x2, y2, L = x2 - ux * trim_end, y2 - uy * trim_end, L - trim_end
    hl = min(head, 0.6 * L)
    hw = hl * 0.42
    bx, by = x2 - ux * hl, y2 - uy * hl
    fig.line(x1, y1, bx + ux * 0.3, by + uy * 0.3, color, sw, dash=dash)
    fig.polygon([(x2, y2), (bx - uy * hw, by + ux * hw), (bx + uy * hw, by - ux * hw)], fill=color)


def arrow_label(fig, cx, y, left, right, size=SIZE_L, fill=INK, gap=4.0, length=None):
    """'Player A -> Player B' centred at cx with a drawn arrow (the font's arrow glyph is small); y = baseline."""
    length = length or 1.5 * size
    wl, wr = text_width(left, size), text_width(right, size)
    x = cx - (wl + gap + length + gap + wr) / 2
    fig.text(x, y, left, size, "start", fill)
    ya = y - CAP_H * size / 2
    arrow(fig, x + wl + gap, ya, x + wl + gap + length, ya, fill, sw=0.7, head=3.4)
    fig.text(x + wl + gap + length + gap, y, right, size, "start", fill)


def badge(fig, cx, cy, label, fill, size=SIZE_S, pad_x=2.6, h=None):
    """Small rounded badge with a short label, e.g. '+2', in the earning phase's colour."""
    w = text_width(label, size, "bold") + 2 * pad_x
    h = h or size * 1.32
    fig.rect(cx - w / 2, cy - h / 2, w, h, fill=fill, stroke=WHITE, sw=0.8, rx=h / 2)
    fig.text(cx, cy, label, size, "middle", text_on(fill), "bold", vcenter=True)
    return w, h


def marker(fig, kind, cx, cy, r, fill="none", stroke=INK, sw=0.6):
    """Position-group shapes of equal area: 'DF' circle, 'MF' square, 'FW' triangle."""
    import math
    if kind == "DF":
        fig.circle(cx, cy, r, fill, stroke, sw)
    elif kind == "MF":
        a = r * math.sqrt(math.pi) / 2
        fig.polygon([(cx - a, cy - a), (cx + a, cy - a), (cx + a, cy + a), (cx - a, cy + a)], fill, stroke, sw)
    else:
        s = r * math.sqrt(4 * math.pi / math.sqrt(3))       # equilateral triangle with the circle's area
        hgt = s * math.sqrt(3) / 2
        cyc = cy + hgt / 6                                    # centroid at (cx, cy)
        fig.polygon([(cx, cyc - 2 * hgt / 3), (cx + s / 2, cyc + hgt / 3), (cx - s / 2, cyc + hgt / 3)], fill, stroke, sw)


# ---------------------------------------------------------------- pitch
PITCH_L, PITCH_W = 105.0, 68.0


def draw_pitch(fig, x0, y0, s, line=PITCH_LINE, fill=PITCH_FILL, sw=0.6):
    """105 x 68 pitch, attacking left to right; returns P(x, y) mapping metres to figure points (y up)."""
    import math

    def P(x, y):
        return x0 + x * s, y0 + (PITCH_W - y) * s

    fig.rect(x0, y0, PITCH_L * s, PITCH_W * s, fill=fill, stroke=line, sw=sw)
    fig.line(*P(52.5, 0), *P(52.5, 68), line, sw)
    cx, cy = P(52.5, 34)
    fig.circle(cx, cy, 9.15 * s, "none", line, sw)
    fig.circle(cx, cy, 0.35 * s, line)
    for side in (0, 1):
        def X(x):
            return x if side == 0 else PITCH_L - x
        for depth, half in ((16.5, 20.16), (5.5, 9.16)):
            xa, ya = P(min(X(0), X(depth)), 34 + half)
            fig.rect(xa, ya, depth * s, 2 * half * s, "none", line, sw)
        px, py = P(X(11), 34)
        fig.circle(px, py, 0.35 * s, line)
        th = math.degrees(math.acos((16.5 - 11) / 9.15))
        r = 9.15 * s
        a0, a1 = (-th, th) if side == 0 else (180 - th, 180 + th)
        sx, sy = px + r * math.cos(math.radians(a0)), py - r * math.sin(math.radians(a0))
        ex, ey = px + r * math.cos(math.radians(a1)), py - r * math.sin(math.radians(a1))
        fig.path(f"M{sx:.2f},{sy:.2f} A{r:.2f},{r:.2f} 0 0 0 {ex:.2f},{ey:.2f}", stroke=line, sw=sw)
        gx = P(X(0), 0)[0]
        gy0, gy1 = P(0, 37.66)[1], P(0, 30.34)[1]
        d = 1.6 * s * (-1 if side == 0 else 1)
        fig.path(f"M{gx:.2f},{gy0:.2f} L{gx + d:.2f},{gy0:.2f} L{gx + d:.2f},{gy1:.2f} L{gx:.2f},{gy1:.2f}", stroke=line, sw=sw)
    return P


# ---------------------------------------------------------------- bars and axes
def x_axis(fig, X, y, ticks, fmt=lambda v: num(v, 0), label=None, size=SIZE_S, grid_top=None, tick_len=2.5):
    """Horizontal value axis at y: tick marks and labels; optional light grid up to grid_top."""
    fig.line(X(ticks[0]), y, X(ticks[-1]), y, AXIS, 0.5)
    for v in ticks:
        x = X(v)
        if grid_top is not None:
            fig.line(x, grid_top, x, y, GRID, 0.4)
        fig.line(x, y, x, y + tick_len, AXIS, 0.5)
        fig.text(x, y + tick_len + 2 + CAP_H * size, fmt(v), size, "middle", INK2)
    if label:
        fig.text((X(ticks[0]) + X(ticks[-1])) / 2, y + tick_len + 2 + CAP_H * size + 4 + CAP_H * SIZE_L + 2, label, SIZE_L, "middle", INK)


def hbar(fig, X, y, h, v0, v1, fill, gap=0.0):
    """Horizontal bar segment between values v0 and v1 at row top y, height h."""
    a, b = sorted([X(v0), X(v1)])
    if b - a <= 2 * gap:
        return
    fig.rect(a + gap, y, b - a - 2 * gap, h, fill=fill)


def linear(d0, d1, r0, r1):
    return lambda v: r0 + (v - d0) * (r1 - r0) / (d1 - d0)
