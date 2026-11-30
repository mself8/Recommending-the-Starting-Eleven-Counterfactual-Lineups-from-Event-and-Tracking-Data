"""OBE training v2: classifiers for detection, the 5 types and outcome attributes (regain, possession_danger). Thresholds set by 2-fold cross-fitting on A (2024); per-fold models are also saved (for checking A).

Differences from v1
    - added features: retreat component, goal-side ratio, cosine, closing speed; possession chain (number of PPs, passes, duration); next PP (defending team or not, same player, start type, out); phase proxies (ball x, last 3 defenders, number of high defenders)
    - regain label = SC end_type in {direct_regain, indirect_regain} (v1 also included disruption; disruption is 'interference' without a change of possession, so it is dropped)
    - force_backward and stop/reduce/beaten are not learned (self-defined, base-rate calibrated in pipeline_v2); agreement with SC is printed for reference only
python src/phase_v2/sc_rep/obe_train_v2.py [tag=v2]
"""
from __future__ import annotations
import os, sys
import numpy as np, pandas as pd, joblib
from sklearn.ensemble import HistGradientBoostingClassifier

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sc_truth as st, val_eval as ve, obe_train

VAL = st.VAL; SHIFT = 0.25
NEW = ["gs_frac", "v_ret_mean", "back_frac", "fwd_frac", "cos_mean", "spd_def_max", "close_rate", "v_car_att", "ball_ax_end", "back3_end", "n_high_end",
       "n_pp_chain", "n_pass_chain", "t_team_poss", "p_pass_ok", "p_has_target", "next_team_def", "next_is_def", "next_sk", "ballout_next", "next_sp",
       "own_pp_3s", "own_pp_8s", "d_con_t", "con_rel"]
FEATS = obe_train.FEATS + NEW
DET = [f for f in FEATS if not f.startswith("pp_")]
SUB = obe_train.SUB
LEARN_ATTR = ["regain", "possession_danger"]
AFE = ["xt_max", "xt_poss", "lost_f", "gap_next", "back_pass_f", "end_pass", "end_shot", "end_clear", "lost_any_f", "gap_any", "next_any_kind", "next_any_is_def"]
REGAIN_LABEL = os.environ.get("REGAIN_LABEL", "v1")   # v1 = regain or disruption (the engagement ends the attacker's possession) . v2 = direct/indirect regain only
AF = FEATS + AFE
RULE_ATTR = ["force_backward", "stop_possession_danger", "reduce_possession_danger", "beaten_by_possession", "beaten_by_movement"]


def prep(ob):
    ob = obe_train.prep(ob)
    ob["d_con_t"] = (ob.f_con - ob.f0) / 10.0; ob["con_rel"] = ob.d_con_t - ob.pre_s
    ob["lost_any_f"] = ob.lost_any.astype(float); ob["gap_any"] = ob.gap_any.astype(float).fillna(99)
    return ob


def hgb(n=300, d=6): return HistGradientBoostingClassifier(max_iter=n, max_depth=d, learning_rate=0.08, random_state=0)


def fit_set(D, mask):
    """Train det, sub and attr on mask rows -> dict. (pp_* context columns must already be in D)"""
    m = dict(det=hgb().fit(D.loc[mask, DET].to_numpy(np.float32), D.y[mask]))
    ms = mask & D.y
    m["sub"] = hgb().fit(D.loc[ms, FEATS].to_numpy(np.float32), D.sc_sub[ms])
    m["attr"] = {}
    for a in LEARN_ATTR:
        if D.loc[ms, "y_" + a].sum() >= 20:
            m["attr"][a] = hgb(200, 5).fit(D.loc[ms, AF].astype(float).to_numpy(np.float32), D.loc[ms, "y_" + a])
    return m


if __name__ == "__main__":
    tag = sys.argv[1] if len(sys.argv) > 1 else "v2"
    ob = prep(pd.read_parquet(f"{VAL}/obe_{tag}_obe.parquet")); sc = pd.read_parquet(f"{VAL}/obe_{tag}_sc.parquet")
    obA = ob[ob.half == "A"].reset_index(drop=True); scA = sc[(sc.half == "A") & (sc.event_type == "on_ball_engagement")].copy()
    RG1 = ["direct_regain", "indirect_regain", "direct_disruption", "indirect_disruption"]; RG2 = ["direct_regain", "indirect_regain"]
    scA["regain"] = scA.end_type.isin(RG1 if REGAIN_LABEL == "v1" else RG2); scA["regain_v1"] = scA.end_type.isin(RG1); scA["regain_v2"] = scA.end_type.isin(RG2)
    print("regain 라벨", REGAIN_LABEL, flush=True)
    o, s = ve.matched(obA, scA, shift=SHIFT); obA["y"] = (o.m_sc >= 0).to_numpy(); obA["sc_sub"] = s.event_subtype.reindex(o.m_sc).to_numpy()
    for a in LEARN_ATTR + RULE_ATTR + ["regain_v1", "regain_v2"]:
        lab = s[a] if a in ("regain", "regain_v1", "regain_v2") else (s[a].astype(str).str.lower() == "true")
        obA["y_" + a] = lab.reindex(o.m_sc).fillna(False).to_numpy().astype(bool)
    print("후보", len(obA), "양성", obA.y.mean().round(3), flush=True)
    obA["cv"] = obA.gid.map(lambda g: 0 if st.fold_of(g) == 1 else 1)
    obA["p"] = np.nan; obA["pp_eng_prev"] = 0.0; obA["pp_eng_next"] = 0.0; obA["pp_n_def"] = 0.0
    for k in (0, 1):
        tr, te = obA.cv != k, obA.cv == k
        obA.loc[te, "p"] = hgb().fit(obA.loc[tr, DET].to_numpy(np.float32), obA.y[tr]).predict_proba(obA.loc[te, DET].to_numpy(np.float32))[:, 1]
    best = None
    for thr in np.arange(0.3, 0.61, 0.05):
        E = obA[obA.p > thr]; o2, s2 = ve.matched(E, scA, shift=SHIFT); r = ve.event_f1(o2, s2)
        print(f"thr {thr:.2f}: F1 {r['f1']:.3f} P {r['prec']:.3f} R {r['rec']:.3f}", flush=True)
        if best is None or r["f1"] > best[0]: best = (r["f1"], thr)
    thr = best[1]
    a_, b_, c_ = obe_train.ctx(obA, obA.p.to_numpy(), thr); obA["pp_eng_prev"] = a_; obA["pp_eng_next"] = b_; obA["pp_n_def"] = c_
    obA["psub"] = None; PR = np.zeros((len(obA), len(SUB)))
    for a in LEARN_ATTR: obA["q_" + a] = False
    folds = {}
    for k in (0, 1):
        tr, te = obA.cv != k, obA.cv == k
        m = fit_set(obA, tr); folds[f"f{k + 1}"] = m
        pr_ = m["sub"].predict_proba(obA.loc[te, FEATS].to_numpy(np.float32)); cls = list(m["sub"].classes_)
        PR[te.to_numpy()] = pr_[:, [cls.index(c) for c in SUB]]
        obA.loc[te, "psub"] = m["sub"].predict(obA.loc[te, FEATS].to_numpy(np.float32))
        for a, mdl in m["attr"].items(): obA.loc[te, "q_" + a] = mdl.predict_proba(obA.loc[te, AF].astype(float).to_numpy(np.float32))[:, 1] > 0.5
    E = obA[obA.p > thr]
    print("유형 TRUE 사건 F1 (A 교차)")
    for t in SUB:
        for nm, col in (("규칙", "subtype"), ("학습", "psub")):
            o3, s3 = ve.matched(E[E[col] == t], scA[scA.event_subtype == t], shift=SHIFT); r = ve.event_f1(o3, s3)
            print(f"  {t:15s} {nm} F1 {r['f1']:.3f} (재현 {r['n_ours']} / SC {r['n_sc']})", flush=True)
    # class weight search (A cross-fitted probabilities): argmax(p * w) maximizing mean TRUE-event F1 over the 5 types; 2 rounds of coordinate search
    def cls_f1(w):
        lab = np.array(SUB)[np.argmax(PR * np.asarray(w)[None, :], 1)]; EE = E.assign(pw=lab[E.index.to_numpy()]); out = {}
        for t in SUB:
            o3, s3 = ve.matched(EE[EE.pw == t], scA[scA.event_subtype == t], shift=SHIFT); out[t] = ve.event_f1(o3, s3)["f1"]
        return out
    w = [1.0] * len(SUB); base = cls_f1(w); print("  가중치 1 →", {k: round(v, 3) for k, v in base.items()}, "평균", round(np.mean(list(base.values())), 3), flush=True)
    bestm = np.mean(list(base.values()))
    for _ in range(2):
        for i, t in enumerate(SUB):
            for cand in (0.6, 0.75, 0.9, 1.1, 1.25, 1.5, 1.8):
                w2 = list(w); w2[i] = cand; r_ = cls_f1(w2); m_ = np.mean(list(r_.values()))
                if m_ > bestm + 1e-4: bestm, w = m_, w2
    fin = cls_f1(w); print("  가중치", dict(zip(SUB, w)), "→", {k: round(v, 3) for k, v in fin.items()}, "평균", round(bestm, 3), flush=True)
    for a in LEARN_ATTR:
        sa = scA[scA[a] if a == "regain" else (scA[a].astype(str).str.lower() == "true")]; res = []
        for nm, col in (("규칙", a), ("학습", "q_" + a)):
            o3, s3 = ve.matched(E[E[col].astype(bool)], sa, shift=SHIFT); r = ve.event_f1(o3, s3); res.append(f"{nm} {r['f1']:.3f} ({r['n_ours']}/{r['n_sc']})")
        print(f"  속성 {a:26s} TRUE 사건 F1 " + " · ".join(res) + f" · SC TRUE% {(sa.shape[0] / len(scA)):.3f}", flush=True)
    for lb in ("regain_v1", "regain_v2"):
        sa = scA[scA[lb]]; o3, s3 = ve.matched(E[E["q_regain"].astype(bool)], sa, shift=SHIFT); r = ve.event_f1(o3, s3)
        o4, s4 = ve.matched(E[E.lost_any.astype(bool) & (E.gap_any <= 8)], sa, shift=SHIFT); r4 = ve.event_f1(o4, s4)
        print(f"  (참고) 학습 regain 을 {lb} 라벨로 재면 F1 {r['f1']:.3f} · 규칙(lost_any & gap≤8) {r4['f1']:.3f} · SC TRUE% {len(sa) / len(scA):.3f}")
    for a in RULE_ATTR:
        sa = scA[scA[a].astype(str).str.lower() == "true"]; o3, s3 = ve.matched(E[E[a].astype(bool)], sa, shift=SHIFT); r = ve.event_f1(o3, s3)
        print(f"  (참고) 자체정의 {a:26s} SC 일치 F1 {r['f1']:.3f} · TRUE% 재현 {E[a].astype(bool).mean():.3f} / SC {len(sa) / len(scA):.3f}")
    full = fit_set(obA, pd.Series(True, index=obA.index))
    save = os.environ.get("OBE_SAVE", tag)
    joblib.dump(dict(full=full, **folds, thr=float(thr), feats=FEATS, det_feats=DET, attr_feats=AF, f1_A_cv=best[0], regain_label=REGAIN_LABEL, sub_w=dict(zip(SUB, [float(x) for x in w]))), f"{VAL}/obe_model_{save}.joblib")
    print("저장", f"obe_model_{save}.joblib", "thr", round(thr, 2), "A 교차 F1", round(best[0], 3))
