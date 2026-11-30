"""OBR training v2: classifiers for detection, the 4 groups and attributes (targeted, received) on loose candidates (po_obr.obr v2). 2-fold cross-fitting on A, per-fold models saved.

python src/phase_v2/sc_rep/obr_train_v2.py <candidate parquet tag> [save tag=v2] [prm JSON]
    candidate file = val/obr_<tag>_obr.parquet (val_run --stage obr), SC = val/obr_<tag>_sc.parquet
"""
from __future__ import annotations
import os, sys, json
import numpy as np, pandas as pd, joblib
from sklearn.ensemble import HistGradientBoostingClassifier

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sc_truth as st, val_eval as ve, po_obr, obr_train

VAL = st.VAL; SHIFT = 0.25; GRP = obr_train.GRP
FEATS = po_obr.RUN_FEATS2 + ["po_smax", "po_xt", "n_link", "got", "linked_po", "po_pk_share"]
AT = ("targeted", "received")
AFE = FEATS + list(AT)


def X(d): return d[FEATS].astype(float).to_numpy(np.float32)


def hgb(): return HistGradientBoostingClassifier(max_iter=300, max_depth=6, learning_rate=0.08, random_state=0)


def fit_set(D, mask):
    m = dict(det=hgb().fit(X(D[mask]), D.y[mask])); ms = mask & D.y
    m["clf"] = hgb().fit(X(D[ms]), D.grp_sc[ms])
    m["attr"] = {a: hgb().fit(D.loc[ms, AFE].astype(float).to_numpy(np.float32), D.loc[ms, "y_" + a]) for a in AT}
    return m


if __name__ == "__main__":
    tag = sys.argv[1]; save = sys.argv[2] if len(sys.argv) > 2 else "v2"; prm = json.loads(sys.argv[3]) if len(sys.argv) > 3 else {}
    rn = pd.read_parquet(f"{VAL}/obr_{tag}_obr.parquet"); sc = pd.read_parquet(f"{VAL}/obr_{tag}_sc.parquet")
    A = rn[rn.half == "A"].reset_index(drop=True); sA = sc[(sc.half == "A") & (sc.event_type == "off_ball_run")].copy(); sA["grp"] = sA.event_subtype.map(GRP)
    rule = A[A.linked_po.astype(bool) | A.got.astype(bool)]
    o, s = ve.matched(rule, sA, shift=SHIFT); print("규칙판(스펙 게이트) 검출", {k: round(v, 3) for k, v in ve.event_f1(o, s).items()}, flush=True)
    o, s = ve.matched(A, sA, shift=SHIFT); A["y"] = (o.m_sc >= 0).to_numpy(); A["grp_sc"] = s.grp.reindex(o.m_sc).to_numpy()
    for a in AT: A["y_" + a] = (s[a].astype(str).str.lower() == "true").reindex(o.m_sc).fillna(False).to_numpy().astype(bool)
    print("느슨 후보", len(A), "경기당", round(len(A) / A.gid.nunique()), "SC 재현율 상한", round(A.y.sum() / len(sA), 3), flush=True)
    A["cv"] = A.gid.map(lambda g: 0 if st.fold_of(g) == 1 else 1); A["p"] = np.nan; A["pg"] = None
    for a in AT: A["q_" + a] = False
    folds = {}
    for k in (0, 1):
        tr, te = A.cv != k, A.cv == k
        m = fit_set(A, tr); folds[f"f{k + 1}"] = m
        A.loc[te, "p"] = m["det"].predict_proba(X(A[te]))[:, 1]; A.loc[te, "pg"] = m["clf"].predict(X(A[te]))
        for a in AT: A.loc[te, "q_" + a] = m["attr"][a].predict_proba(A.loc[te, AFE].astype(float).to_numpy(np.float32))[:, 1] > 0.5
    best = None
    for thr in np.arange(0.2, 0.71, 0.05):
        E = A[A.p > thr]; o2, s2 = ve.matched(E, sA, shift=SHIFT); r = ve.event_f1(o2, s2)
        print(f"thr {thr:.2f}: F1 {r['f1']:.3f} P {r['prec']:.3f} R {r['rec']:.3f} 경기당 {r['per_game_ours']:.0f}/{r['per_game_sc']:.0f}", flush=True)
        if best is None or r["f1"] > best[0]: best = (r["f1"], thr)
    thr = best[1]; E = A[A.p > thr]
    for g in ("dep", "wid", "sho", "box"):
        o3, s3 = ve.matched(E[E.pg == g], sA[sA.grp == g], shift=SHIFT); r = ve.event_f1(o3, s3)
        print(f"  묶음 {g} TRUE 사건 F1 {r['f1']:.3f} ({r['n_ours']}/{r['n_sc']})")
    for a in AT + ("dangerous",):
        sa = sA[sA[a].astype(str).str.lower() == "true"]; res = []
        for nm, col in (("규칙", a), ("학습", "q_" + a)):
            if col not in E: continue
            o3, s3 = ve.matched(E[E[col].astype(bool)], sa, shift=SHIFT); r = ve.event_f1(o3, s3); res.append(f"{nm} {r['f1']:.3f} ({r['n_ours']}/{r['n_sc']})")
        print(f"  {a} TRUE 사건 F1 " + " · ".join(res))
    full = fit_set(A, pd.Series(True, index=A.index))
    joblib.dump(dict(full=full, **folds, thr=float(thr), feats=FEATS, attr_feats=AFE, prm=prm, f1_A_cv=best[0]), f"{VAL}/obr_model_{save}.joblib")
    print("저장", f"obr_model_{save}.joblib", "prm", prm, "thr", round(thr, 2), "A 교차 F1", round(best[0], 3))
