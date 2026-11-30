"""PO event classifier v2: event-level 'keep' classifier on loose PO candidates built from frame scores (cross) > 0.1 (A=2024 2-fold cross, per-fold models saved).

Differences from v1: frame threshold 0.2 → 0.1 (higher candidate ceiling), plus features for competition (score share, rank, number of simultaneous candidates), score trajectory (share >0.6, runs) and PP context (duration, one touch, start/end type, relative time).
Attributes: ahead = 3 m ahead of the carrier (SC definition, rule) · targeted/received by rule · dangerous/difficult/lines = self-defined (base-rate calibrated in pipeline_v2; only SC agreement is printed here for reference).
python src/phase_v2/sc_rep/po_event_train_v2.py [tag=v2]
"""
from __future__ import annotations
import os, sys
import numpy as np, pandas as pd, joblib
from sklearn.ensemble import HistGradientBoostingClassifier

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sc_truth as st, val_eval as ve, po_obr

VAL = st.VAL; SHIFT = 0.25
FE = ["score_max", "score_mean", "score_std", "s_start", "s_end", "frac06", "run06", "n_fr", "dur", "share_pk", "rank_pk", "n_hi5_pk", "n_cand_f_pk", "share_max", "n_cand_pp",
      "xt", "pc", "lane_margin", "targeted", "received", "c_ax", "c_ay", "l_last", "l_sec", "l_first", "ball_ax", "n_lines",
      "pp_dur", "pp_one", "pp_sk", "pp_endc", "pp_pass_ok", "rel_start", "rel_end", "pp_lost"] + ["pk_" + c for c in po_obr.FEATS]
REF = [("dangerous", "dangerous"), ("difficult", "difficult_pass_target"), ("ahead", "pass_ahead"), ("ahead_ball", "pass_ahead"), ("line_last", "last_line_break"),
       ("line_second", "second_last_line_break"), ("line_first", "first_line_break"), ("targeted", "targeted"), ("received", "received")]


def X(d): return d[FE].astype(float).to_numpy(np.float32)


def hgb(): return HistGradientBoostingClassifier(max_iter=400, max_depth=7, learning_rate=0.06, random_state=0)


if __name__ == "__main__":
    tag = sys.argv[1] if len(sys.argv) > 1 else "v2"
    pe = pd.read_parquet(f"{VAL}/po_{tag}_po.parquet"); sc = pd.read_parquet(f"{VAL}/po_{tag}_sc.parquet")
    A = pe[pe.half == "A"].reset_index(drop=True); sA = sc[(sc.half == "A") & (sc.event_type == "passing_option")]
    o, s = ve.matched(A, sA, shift=SHIFT); A["y"] = (o.m_sc >= 0).to_numpy()
    print("느슨 후보", len(A), "재현율 상한", round(A.y.sum() / len(sA), 3), flush=True)
    A["cv"] = A.gid.map(lambda g: 0 if st.fold_of(g) == 1 else 1); A["p"] = np.nan
    folds = {}
    for k in (0, 1):
        tr, te = A.cv != k, A.cv == k
        m = hgb().fit(X(A[tr]), A.y[tr]); folds[f"f{k + 1}"] = m
        A.loc[te, "p"] = m.predict_proba(X(A[te]))[:, 1]
    best = None
    for thr in np.arange(0.25, 0.66, 0.05):
        E = A[A.p > thr]; o2, s2 = ve.matched(E, sA, shift=SHIFT); r = ve.event_f1(o2, s2)
        print(f"thr {thr:.2f}: F1 {r['f1']:.3f} P {r['prec']:.3f} R {r['rec']:.3f} 경기당 {r['per_game_ours']:.0f}/{r['per_game_sc']:.0f}", flush=True)
        if best is None or r["f1"] > best[0]: best = (r["f1"], thr)
    thr = best[1]; E = A[A.p > thr]
    # learned ahead: SC pass_ahead as the label on matched candidates (A cross comparison with the rule version → save the better one)
    A["y_ahead"] = (s["pass_ahead"].astype(str).str.lower() == "true").reindex(o.m_sc).fillna(False).to_numpy().astype(bool); A["q_ahead"] = False
    FA = FE + ["ahead", "ahead_ball"]; XA = lambda d: d[FA].astype(float).to_numpy(np.float32)
    ahead_folds = {}
    for k in (0, 1):
        tr, te = (A.cv != k) & A.y, A.cv == k
        ma = HistGradientBoostingClassifier(max_iter=200, max_depth=5, learning_rate=0.08, random_state=0).fit(XA(A[tr]), A.loc[tr, "y_ahead"]); ahead_folds[f"f{k + 1}"] = ma
        A.loc[te, "q_ahead"] = ma.predict_proba(XA(A[te]))[:, 1] > 0.5
    E = A[A.p > thr]
    sa = sA[sA.pass_ahead.astype(str).str.lower() == "true"]
    o3, s3 = ve.matched(E[E.ahead.astype(bool)], sa, shift=SHIFT); f_rule = ve.event_f1(o3, s3)["f1"]
    o3, s3 = ve.matched(E[E.q_ahead.astype(bool)], sa, shift=SHIFT); f_learn = ve.event_f1(o3, s3)["f1"]
    print(f"  ahead 규칙(3 m) F1 {f_rule:.3f} vs 학습 {f_learn:.3f}", flush=True)
    use_learned_ahead = f_learn > f_rule
    for a, c in REF:
        sa = sA[sA[c].astype(str).str.lower() == "true"]
        o3, s3 = ve.matched(E[E[a].astype(bool)], sa, shift=SHIFT); r = ve.event_f1(o3, s3)
        print(f"  속성 {a:12s} TRUE 사건 F1 {r['f1']:.3f} ({r['n_ours']}/{r['n_sc']}) · TRUE% 재현 {E[a].astype(bool).mean():.3f} / SC {len(sa) / len(sA):.3f}", flush=True)
    full = hgb().fit(X(A), A.y)
    ahead = None
    if use_learned_ahead:
        ahead = dict(full=HistGradientBoostingClassifier(max_iter=200, max_depth=5, learning_rate=0.08, random_state=0).fit(XA(A[A.y]), A.loc[A.y, "y_ahead"]), **ahead_folds, feats=FA)
    joblib.dump(dict(full=full, **folds, thr=float(thr), feats=FE, frame_thr=0.1, f1_A_cv=best[0], ahead=ahead, ahead_f1_A=dict(rule=f_rule, learned=f_learn)), f"{VAL}/po_event_model_{tag}.joblib")
    print("저장", f"po_event_model_{tag}.joblib", "thr", round(thr, 2), "A 교차 F1", round(best[0], 3))
