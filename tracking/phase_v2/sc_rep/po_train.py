"""Train the PO score model (A=2024 only) + set the threshold and attribute constants.

1) Label: 1 if our frame time + SHIFT lies inside the same player's SC passing_option interval [t0, t1].
2) Split A into 2 match-level folds for cross prediction → THR maximising PO event F1 (within A only).
3) Final model = trained on all of A.  4) On cross-predicted events, fit pc(a·margin+b) to the logit of SC xpass_completion by least squares;
   the xT threshold for dangerous maximises F1 on SC dangerous TRUE events.
python src/phase_v2/sc_rep/po_train.py
"""
from __future__ import annotations
import os, sys, glob, json
import numpy as np, pandas as pd, joblib
from sklearn.ensemble import HistGradientBoostingClassifier
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sc_truth as st, val_eval as ve, po_obr

SHIFT = 0.25
VAL = st.VAL
_, HALF = st.good_games()
SC = pd.read_parquet(f"{VAL}/obe_base_sc.parquet")
SCPO = SC[SC.event_type == "passing_option"]


def labeled(gid, frac=1.0, seed=0):
    fr = pd.read_parquet(f"{VAL}/pof/{gid}.parquet")
    if frac < 1: fr = fr.sample(frac=frac, random_state=seed)
    s = SCPO[SCPO.gid == gid]
    y = np.zeros(len(fr), bool); t = fr.t.to_numpy() + SHIFT
    for pid, g in s.groupby("bp_pid"):
        m = (fr.pid.to_numpy() == int(pid))
        if not m.any(): continue
        tt = t[m]; a = g.t0.to_numpy(); b = g.t1.to_numpy()
        hit = ((tt[:, None] >= a[None, :] - 0.05) & (tt[:, None] <= b[None, :] + 0.05)).any(1)
        y[np.flatnonzero(m)[hit]] = True
    fr["y"] = y
    return fr


def fit(gids, frac=0.15):
    with Pool(40) as p: D = pd.concat(p.starmap(labeled, [(g, frac) for g in gids]), ignore_index=True)
    clf = HistGradientBoostingClassifier(max_iter=250, max_depth=8, learning_rate=0.1, random_state=0)
    clf.fit(D[po_obr.FEATS].to_numpy(np.float32), D.y.to_numpy())
    return clf, float(D.y.mean())


def events_for(gid, clf, thr, pc_ab=(1.0, 1.0), dxt=0.05):
    fr = pd.read_parquet(f"{VAL}/pof/{gid}.parquet")
    s = clf.predict_proba(fr[po_obr.FEATS].to_numpy(np.float32))[:, 1]
    return po_obr.po_events(None, fr, s, thr, pc_ab, dxt).assign(gid=gid)


def score_cache(gid, clf):
    fr = pd.read_parquet(f"{VAL}/pof/{gid}.parquet")
    return gid, fr.assign(score=clf.predict_proba(fr[po_obr.FEATS].to_numpy(np.float32))[:, 1])


THRS = (0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6)


def _ev_all(g, mpath):
    from threadpoolctl import threadpool_limits; threadpool_limits(1)
    clf = joblib.load(mpath)
    fr = pd.read_parquet(f"{VAL}/pof/{g}.parquet"); sc_ = clf.predict_proba(fr[po_obr.FEATS].to_numpy(np.float32))[:, 1]
    return {t: po_obr.po_events(None, fr, sc_, t).assign(gid=g) for t in THRS}


if __name__ == "__main__":
    A = sorted(g for g, h in HALF.items() if h == "A")
    rng = np.random.default_rng(1); perm = rng.permutation(A); A1, A2 = sorted(perm[: len(A) // 2]), sorted(perm[len(A) // 2:])
    c1, b1 = fit(A1); joblib.dump(c1, f"{VAL}/_po_c1.joblib"); c2, b2 = fit(A2); joblib.dump(c2, f"{VAL}/_po_c2.joblib")
    print("2겹 학습 완료 · 양성 비율", round(b1, 3), round(b2, 3), flush=True)
    tasks = [(g, f"{VAL}/_po_c2.joblib") for g in A1] + [(g, f"{VAL}/_po_c1.joblib") for g in A2]
    with Pool(40) as p: RR = p.starmap(_ev_all, tasks, chunksize=1)
    print("교차 점수 완료", flush=True)
    sca = SCPO[SCPO.gid.isin(A)]
    best = None
    for thr in THRS:
        E = pd.concat([r[thr] for r in RR], ignore_index=True)
        o, s = ve.matched(E, sca, shift=SHIFT); r = ve.event_f1(o, s)
        print(f"thr {thr}: F1 {r['f1']:.3f} P {r['prec']:.3f} R {r['rec']:.3f} 경기당 {r['per_game_ours']:.0f}/{r['per_game_sc']:.0f}", flush=True)
        if best is None or r["f1"] > best[0]: best = (r["f1"], thr, E, o, s)
    f1b, thr, E, o, s = best
    m = o[o.m_sc >= 0]; ss = s.loc[m.m_sc]
    xp = np.clip(ss.xpass_completion.astype(float).to_numpy(), 0.01, 0.99); X = m.lane_margin.to_numpy()
    ok = np.isfinite(xp) & np.isfinite(X); a_, b_ = np.polyfit(X[ok], np.log(xp[ok] / (1 - xp[ok])), 1)
    print("pc 적합 a,b", round(a_, 3), round(b_, 3))
    # dangerous threshold: TRUE-event F1
    sdg = (s.dangerous.astype(str).str.lower() == "true")
    bd = None
    for q in (0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.1):
        Eq = E.assign(dangerous=E.xt >= q)
        oo, sss = ve.matched(Eq[Eq.dangerous], s[sdg], shift=SHIFT); r = ve.event_f1(oo, sss)
        print(f"  dangerous xt≥{q}: TRUE사건 F1 {r['f1']:.3f} (재현 {len(oo)} / SC {len(sss)})")
        if bd is None or r["f1"] > bd[0]: bd = (r["f1"], q)
    clf, _ = fit(A)
    joblib.dump(dict(clf=clf, thr=thr, pc_ab=(float(a_), float(b_)), danger_xt=bd[1], shift=SHIFT, feats=po_obr.FEATS, f1_A_cv=f1b), f"{VAL}/po_model.joblib")
    print("저장", dict(thr=thr, pc_ab=(a_, b_), danger_xt=bd[1], f1_A_cv=f1b))
