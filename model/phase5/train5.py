"""Train the 5-class classifier: python train5.py y24|y2425
y24  : train on the 168 labelled matches of 2024 -> cv/ (5-fold predictions for the 2024 labelled matches), test/ (labelled matches of 2025 and 2026, full model)
y2425: train on the 307 labelled matches of 2024+2025 -> cv/ (5-fold predictions, used to choose the bias), test/ (labelled matches of 2026, full model)
Bias: maximise the 5-class macro F1 on the 5-fold predictions (create fixed at 0 among build-up to set play, grid −1.5 to 1.5 in steps of 0.1, three passes)
"""
import os, sys, json, time
import numpy as np
from multiprocessing import Pool
import p5lib as L

SPLIT = sys.argv[1]
TR = L.G24 if SPLIT == "y24" else L.G24 + L.G25
TE = (L.G25 + L.G26) if SPLIT == "y24" else L.G26
OUT = f"{L.ROOT}/{SPLIT}"; os.makedirs(f"{OUT}/cv", exist_ok=True); os.makedirs(f"{OUT}/test", exist_ok=True)


def _fold(args):
    k, tr, te = args; t0 = time.time(); m = L.fit(tr, 4)
    for g in te: L.predict(m, g, f"{OUT}/cv", 4)
    return k, len(tr), len(te), round(time.time() - t0)


def _bias_game(g):
    F, P, S = L.pe.load_game(g); _, team, _, _ = L.r3.labels(F, P, L.PRM)
    lp = L.lp_game(np.load(f"{OUT}/cv/{g}.npy"), np.zeros(5), P, team); ys, ls, ok = [], [], []
    for fr, ph, tm in L.sc_frames(F, S):
        c = L.MAP5.get(ph, -1)
        if c < 0: continue
        ys.append(np.full(len(fr), c, np.int8)); ls.append(lp[fr]); ok.append((team[fr] == tm) & (team[fr] > 0))
    return np.concatenate(ys), np.concatenate(ls).astype(np.float32), np.concatenate(ok)


if __name__ == "__main__":
    t0 = time.time(); FO = L.folds(TR, 5)
    print(SPLIT, "학습", len(TR), "· 폴드", [len(f) for f in FO], "· 시험", len(TE), "· 특징", len(L.FEATS), flush=True)
    with Pool(5) as p: print("교차 적합", p.map(_fold, [(k, [g for j, f in enumerate(FO) if j != k for g in f], FO[k]) for k in range(5)]), flush=True)
    with Pool(20) as p: R = p.map(_bias_game, TR)
    y = np.concatenate([r[0] for r in R]); lp = np.concatenate([r[1] for r in R]); ok = np.concatenate([r[2] for r in R])
    b = np.zeros(5); best = L.macro5(y, lp, ok, b)
    for _ in range(3):
        for c in (0, 2, 3, 4):
            for v in np.round(np.arange(-1.5, 1.51, 0.1), 2):
                bb = b.copy(); bb[c] = v; s = L.macro5(y, lp, ok, bb)
                if s > best + 1e-6: best, b = s, bb
    json.dump(dict(bias=[float(x) for x in b], macro5_cv=best, train=len(TR)), open(f"{OUT}/bias.json", "w"))
    print("보정값", np.round(b, 2).tolist(), "5폴드 macro", round(best, 4), flush=True)
    m = L.fit(TR, 20); m.save_model(f"{OUT}/model.txt")
    for g in TE: L.predict(m, g, f"{OUT}/test", 20)
    print(f"끝 {time.time() - t0:.0f}s", flush=True)
