"""Score the 5-class phase classifier (run in a fresh process: the worker processes use LightGBM for the 'current method' scoring, so the parent does not use LightGBM).
Scoring frames are the same as in eval_v4: 0.1 s frames inside the SkillCorner player-possession segments (lag-corrected); a different team in possession counts as wrong.
Comparison: (a) 5 classes trained directly, (b) the 8-class results of method 2 merged into 5 classes, (c) the current method (4-class training of the earlier pipeline + rules) merged into 5 classes.
Correlation of team-match phase shares: on the same frames, compute the 5 class shares per team-match (ours vs SkillCorner) and correlate them across team-matches.
python eval5.py -> <DATA_ROOT>/phase5/compare5.csv
"""
import repo_paths as RP
import json, sys
import numpy as np, pandas as pd
from multiprocessing import Pool
import p5lib as L

CL9 = ["build_up", "create", "finish", "transition", "quick_break", "direct", "chaotic", "set_play", "disruption"]
M2 = f"{RP.DATA}/phase_sp/m2"; B9 = np.asarray(json.load(open(f"{M2}/bias.json"))["bias"], np.float32)
Y24B = json.load(open(f"{L.ROOT}/y24/bias.json"))["bias"]; Y2425B = json.load(open(f"{L.ROOT}/y2425/bias.json"))["bias"]
_LB = {}


def our_labels(kind, g, F, P):
    if kind.startswith("direct"):
        d, b = {"direct24cv": (f"{L.ROOT}/y24/cv", Y24B), "direct24": (f"{L.ROOT}/y24/test", Y24B), "direct2425": (f"{L.ROOT}/y2425/test", Y2425B)}[kind]
        _, team, _, _ = L.r3.labels(F, P, L.PRM); o = np.argmax(L.lp_game(np.load(f"{d}/{g}.npy"), b, P, team), 1).astype(np.int8)
    elif kind.startswith("m2"):
        d = f"{M2}/cv" if kind == "m2cv" else f"{M2}/test"
        _, team, _, _ = L.r3.labels(F, P, L.PRM); k = np.argmax(L.lp_game(np.load(f"{d}/{g}.npy"), B9, P, team), 1)
        o = np.array([L.MAP5.get(CL9[i], -1) for i in range(9)], np.int8)[k]
    else:   # current method (earlier pipeline): 4-class training + rules for chaotic, direct and set play + quick-break rule
        import label_v4 as lv
        if "lb" not in _LB: _LB["lb"] = lv.Labeler(L.WMD)
        r = _LB["lb"].label(F, P, pd.read_parquet(f"{L.ssac_env.OUT}/tracking/phase_v4/cache/{g}_org.parquet"))
        team = r["team"]; o = np.array([L.MAP5.get(s, -1) for s in r["lab_raw"]], np.int8)
    o[team <= 0] = -1
    return o, team


def game(args):
    kind, g = args
    F, P, S = L.pe.load_game(g); o, team = our_labels(kind, g, F, P); ys, os_, tms = [], [], []
    for fr, ph, tm in L.sc_frames(F, S):
        ys.append(np.full(len(fr), L.MAP5.get(ph, -1), np.int8)); os_.append(np.where(team[fr] == tm, o[fr], -1).astype(np.int8)); tms.append(np.full(len(fr), tm))
    return g, np.concatenate(ys), np.concatenate(os_), np.concatenate(tms)


def score(name, kind, gids):
    with Pool(20) as p: R = p.map(game, [(kind, g) for g in gids], chunksize=2)
    y = np.concatenate([r[1] for r in R]); o = np.concatenate([r[2] for r in R])
    f = {}
    for c, nm in enumerate(L.KO5):
        tp = np.sum((y == c) & (o == c)); fp = np.sum((y != c) & (o == c)); fn = np.sum((y == c) & (o != c)); f[nm] = round(2 * tp / max(2 * tp + fp + fn, 1), 3)
    rows = []                         # team-match shares
    for g, yy, oo, tt in R:
        for tm in np.unique(tt):
            m = tt == tm; ny = np.bincount(yy[m][yy[m] >= 0], minlength=5); no = np.bincount(oo[m][oo[m] >= 0], minlength=5)
            if ny.sum() >= 300 and no.sum() >= 300: rows.append(np.r_[ny / ny.sum(), no / no.sum()])
    A = np.array(rows); cor = {f"상관_{nm}": round(float(np.corrcoef(A[:, c], A[:, 5 + c])[0, 1]), 2) for c, nm in enumerate(L.KO5)}
    out = dict(평가=name, 경기=len(gids), **f, 평균=round(float(np.mean(list(f.values()))), 3), **cor); print(out, flush=True); return out


if __name__ == "__main__":
    T = [("가 5종 직접 · 2024 (5폴드)", "direct24cv", L.G24), ("가 5종 직접 · 2025 (2024 모델)", "direct24", L.G25),
         ("가 5종 직접 · 2026 (2024 모델)", "direct24", L.G26), ("가 5종 직접 · 2026 (2024+2025 모델)", "direct2425", L.G26),
         ("나 8종 방법 2 → 5종 · 2024 (4폴드)", "m2cv", L.G24), ("나 8종 방법 2 → 5종 · 2025", "m2", L.G25), ("나 8종 방법 2 → 5종 · 2026", "m2", L.G26),
         ("다 지금 방식 → 5종 · 2025", "orig", L.G25), ("다 지금 방식 → 5종 · 2026", "orig", L.G26)]
    D = pd.DataFrame([score(*t) for t in T]); D.to_csv(f"{L.ROOT}/compare5.csv", index=False)
    pd.set_option("display.width", 250); print(D.to_string(index=False))
