"""Unified design of the paper's figures: one rule for player colours and pitches everywhere.
 position colours: GK / DF / MF / FW (validated with the dataviz checks: colour-blind separation, contrast); shape kept in scatter plots.
 pitch: style.py grey (no green fill).
 changed players on a pitch: added = dark ring around the dot; left out = hollow dot in the position colour."""
import style as S
import figv5 as F
POS = {"GK": "#4a4f57", "DF": "#4150b8", "MF": "#3f8f2f", "FW": "#c63c86"}   # DF blue, MF green, FW pink (the colour validator passes)
PITCH_FILL, PITCH_LINE = S.PITCH_FILL, S.PITCH_LINE                          # no colour on pitches (style.py grey)


def pos_of_line(line):
    """Grid line of the recommender (Appendix B): -1 goalkeeper, 0 back line, 1-3 midfield lines, 4 front line."""
    line = int(line)
    return "GK" if line == -1 else "DF" if line == 0 else "FW" if line == 4 else "MF"


def apply():
    """Pitches drawn from here on use the pale green colours (only defaults change, nothing is written to style.py)."""
    S.PITCH_FILL, S.PITCH_LINE = PITCH_FILL, PITCH_LINE
    F.draw_pitch_v.__defaults__ = (PITCH_LINE, PITCH_FILL, 0.5)
    S.draw_pitch.__defaults__ = (PITCH_LINE, PITCH_FILL, 0.6)


def key(fig, x, y, groups=("GK", "DF", "MF", "FW"), r=3.1, gap=30.0, size=S.SIZE_S):
    for i, g in enumerate(groups):
        fig.circle(x + i * gap, y, r, POS[g]); fig.text(x + i * gap + r + 2.5, y, g, size, "start", S.INK, vcenter=True)
