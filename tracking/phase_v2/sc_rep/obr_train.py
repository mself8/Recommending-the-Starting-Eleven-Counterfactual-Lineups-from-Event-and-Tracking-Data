"""OBR learned version: detection classifier + 4-group subtype classifier on loose candidates (speed, duration, possessing team, non-carrier, PP overlap; no PO-link gate) (A=2024, 2-fold cross-fitting within A).

Rule version = candidates with linked_po or got (received), the spec gate as is.
Groups: dep = behind, run_ahead_of_the_ball / wid = pulling_wide, pulling_half_space, overlap, underlap / sho = coming_short, dropping_off, support / box = cross_receiver
python src/phase_v2/sc_rep/obr_train.py [tag]
"""
from __future__ import annotations
import os, sys
import numpy as np, pandas as pd, joblib
from sklearn.ensemble import HistGradientBoostingClassifier

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sc_truth as st, val_eval as ve, po_obr

VAL = st.VAL; SHIFT = 0.25
GRP = {"behind": "dep", "run_ahead_of_the_ball": "dep", "pulling_wide": "wid", "pulling_half_space": "wid", "overlap": "wid", "underlap": "wid",
       "coming_short": "sho", "dropping_off": "sho", "support": "sho", "cross_receiver": "box"}
FEATS = po_obr.RUN_FEATS + ["po_smax", "po_xt", "n_link", "got", "linked_po", "spd_max"]


def X(d): return d[FEATS].astype(float).to_numpy(np.float32)


def hgb(): return HistGradientBoostingClassifier(max_iter=300, max_depth=6, learning_rate=0.08, random_state=0)


if __name__ == "__main__":
    tag = sys.argv[1] if len(sys.argv) > 1 else "base"
    rn = pd.read_parquet(f"{VAL}/po_{tag}_obr.parquet"); sc = pd.read_parquet(f"{VAL}/po_{tag}_sc.parquet")
    A = rn[rn.half == "A"].reset_index(drop=True); sA = sc[(sc.half == "A") & (sc.event_type == "off_ball_run")].copy(); sA["grp"] = sA.event_subtype.map(GRP)
    rule = A[A.linked_po.astype(bool) | A.got.astype(bool)]
    o, s = ve.matched(rule, sA, shift=SHIFT); print("규칙판 검출", {k: round(v, 3) for k, v in ve.event_f1(o, s).items()})
    o, s = ve.matched(A, sA, shift=SHIFT); A["y"] = (o.m_sc >= 0).to_numpy(); A["grp_sc"] = s.grp.reindex(o.m_sc).to_numpy()
    print("느슨 후보", len(A), "SC 재현율 상한", round(A.y.sum() / len(sA), 3))
    gids = np.array(sorted(A.gid.unique())); perm = np.random.default_rng(1).permutation(gids); g1 = set(perm[: len(gids) // 2])
    A["cv"] = A.gid.map(lambda g: 0 if g in g1 else 1); A["p"] = np.nan; A["pg"] = None
    for k in (0, 1):
        tr, te = A.cv != k, A.cv == k
        A.loc[te, "p"] = hgb().fit(X(A[tr]), A.y[tr]).predict_proba(X(A[te]))[:, 1]
        A.loc[te, "pg"] = hgb().fit(X(A[tr & A.y]), A.grp_sc[tr & A.y]).predict(X(A[te]))
    best = None
    for thr in np.arange(0.2, 0.71, 0.05):
        E = A[A.p > thr]; o2, s2 = ve.matched(E, sA, shift=SHIFT); r = ve.event_f1(o2, s2)
        print(f"thr {thr:.2f}: F1 {r['f1']:.3f} P {r['prec']:.3f} R {r['rec']:.3f} 경기당 {r['per_game_ours']:.0f}/{r['per_game_sc']:.0f}")
        if best is None or r["f1"] > best[0]: best = (r["f1"], thr)
    thr = best[1]; E = A[A.p > thr]
    for g in ("dep", "wid", "sho", "box"):
        o3, s3 = ve.matched(E[E.pg == g], sA[sA.grp == g], shift=SHIFT); r = ve.event_f1(o3, s3)
        print(f"  묶음 {g} TRUE 사건 F1 {r['f1']:.3f} ({r['n_ours']}/{r['n_sc']})")
    AT = ("dangerous", "targeted", "received"); XA = lambda d: d[FEATS + list(AT)].astype(float).to_numpy(np.float32)
    for a in AT:
        A["y_" + a] = (s[a].astype(str).str.lower() == "true").reindex(o.m_sc).fillna(False).to_numpy().astype(bool); A["q_" + a] = False
        for k in (0, 1):
            tr, te = (A.cv != k) & A.y, A.cv == k
            A.loc[te, "q_" + a] = hgb().fit(XA(A[tr]), A.loc[tr, "y_" + a]).predict_proba(XA(A[te]))[:, 1] > 0.5
    E = A[A.p > thr]
    for a in AT:
        sa = sA[sA[a].astype(str).str.lower() == "true"]; res = []
        for nm, col in (("규칙", a), ("학습", "q_" + a)):
            o3, s3 = ve.matched(E[E[col].astype(bool)], sa, shift=SHIFT); r = ve.event_f1(o3, s3); res.append(f"{nm} {r['f1']:.3f} ({r['n_ours']}/{r['n_sc']})")
        print(f"  {a} TRUE 사건 F1 " + " · ".join(res))
    attr = {a: hgb().fit(XA(A[A.y]), A.loc[A.y, "y_" + a]) for a in AT}
    det = hgb().fit(X(A), A.y); cl = hgb().fit(X(A[A.y]), A.grp_sc[A.y])
    joblib.dump(dict(det=det, clf=cl, attr=attr, attr_feats=FEATS + list(AT), prm=dict(spd_min=3.6, min_fr=5, own_min=0.3), thr=float(thr), feats=FEATS, f1_A_cv=best[0]), f"{VAL}/obr_model.joblib")
    print("저장 thr", round(thr, 2), "A 교차 F1", round(best[0], 3))
