"""OBE training: replace the rule's 'eligibility' step with a classifier (detection), and classify the 5 types too (trained on A=2024, thresholds by 2-fold cross-fitting within A).

Candidates = all defenders passing only the rule's entry condition (within 10 m of the holder) (KEEP_ALL). Label = 1 if matched 1:1 with an SC OBE.
Type label = matched SC event_subtype. Outcome attributes (regain, etc.) keep the rules.
python src/phase_v2/sc_rep/obe_train.py
"""
from __future__ import annotations
import os, sys
import numpy as np, pandas as pd, joblib
from sklearn.ensemble import HistGradientBoostingClassifier

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sc_truth as st, val_eval as ve

VAL = st.VAL; SHIFT = 0.25
FEATS = ["rank", "d_start", "d_min", "d_end", "d_at_poss", "gs0", "gs1", "gs_poss", "disp", "back_v", "since_gain", "struct_end", "pair_end",
         "xt_entry", "xt_end", "n_cand", "pp_dur", "pre_s", "d_rank_end", "spd_def", "spd_car", "car_ax", "def_gk", "setpiece", "dur_e", "approach", "chain", "rule_keep", "sk",
         "v_def_tow", "v_car_tow", "v_def_tow0", "spd_def0", "rel_x0", "rel_y0", "def_ax", "pp_eng_prev", "pp_eng_next", "pp_n_def"]
ATTR = ["regain", "force_backward", "possession_danger", "stop_possession_danger", "reduce_possession_danger", "beaten_by_possession", "beaten_by_movement"]
AFE = ["xt_max", "xt_poss", "lost_f", "gap_next", "back_pass_f", "end_pass", "end_shot", "end_clear"] + ATTR
SUB = ["counter_press", "other", "pressing", "pressure", "recovery_press"]


def prep(ob):
    ob = ob.copy()
    ob["dur_e"] = ob.t1 - ob.t0; ob["approach"] = ob.d_start - ob.d_min
    ob["sk"] = ob.start_kind.map({"recv": 0, "touch": 1, "setpiece": 2}).fillna(3)
    for c in ("gs0", "gs1", "gs_poss", "def_gk", "setpiece", "chain", "rule_keep"): ob[c] = ob[c].astype(float)
    ob["lost_f"] = ob.p_lost.astype(float); ob["gap_next"] = (ob.p_next_t.astype(float) - ob.p_t1).fillna(99)
    ob["back_pass_f"] = ob.back_pass.astype(float); ob["end_pass"] = (ob.p_end == "pass").astype(float); ob["end_shot"] = (ob.p_end == "shot").astype(float)
    ob["end_clear"] = (ob.p_end == "clearance").astype(float)
    return ob


def X(df): return df[FEATS].to_numpy(np.float32)


def ctx(ob, p, thr):
    """Aggregate engagements with detection probability p > thr per PP: did the same defending team engage another PP within 4 s before or after this PP (chain context), and the number of engagements in this PP."""
    ob = ob.assign(_d=p > thr)
    pp = ob[ob._d].groupby(["gid", "pi"]).agg(team=("team", "first"), t0=("p_t1", "first"), n=("pid", "size")).reset_index()
    pp_t0 = ob.groupby(["gid", "pi"]).t0.min().rename("pt0")
    pp = pp.join(pp_t0, on=["gid", "pi"])
    prev = np.zeros(len(ob)); nxt = np.zeros(len(ob)); nd = np.zeros(len(ob))
    key = {}
    for (g, tm_), h in pp.groupby(["gid", "team"]): key[(g, tm_)] = (h.pi.to_numpy(), h.pt0.to_numpy(), h.t0.to_numpy(), h.n.to_numpy())
    nmap = pp.set_index(["gid", "pi"]).n
    for i, (g, tm_, pi, a, b) in enumerate(zip(ob.gid.to_numpy(), ob.team.to_numpy(), ob.pi.to_numpy(), ob.t0.to_numpy(), ob.p_t1.to_numpy())):
        if (g, tm_) not in key: continue
        P_, S_, E_, N_ = key[(g, tm_)]
        o_ = P_ != pi
        prev[i] = ((E_ < a) & (E_ >= a - 4) & o_).sum(); nxt[i] = ((S_ > b) & (S_ <= b + 4) & o_).sum()
    nd = ob.set_index(["gid", "pi"]).index.map(lambda x: nmap.get(x, 0)).to_numpy()
    return prev, nxt, nd


if __name__ == "__main__":
    ob = prep(pd.read_parquet(f"{VAL}/obe_loose_obe.parquet")); sc = pd.read_parquet(f"{VAL}/obe_loose_sc.parquet")
    obA = ob[ob.half == "A"].reset_index(drop=True); scA = sc[(sc.half == "A") & (sc.event_type == "on_ball_engagement")]
    o, s = ve.matched(obA, scA, shift=SHIFT); obA["y"] = o.m_sc >= 0; obA["sc_sub"] = s.event_subtype.reindex(o.m_sc).to_numpy()
    print("후보", len(obA), "양성", obA.y.mean().round(3), "규칙 F1", ve.event_f1(o[o.rule_keep.astype(bool)], s) if False else "")
    gids = np.array(sorted(obA.gid.unique())); perm = np.random.default_rng(1).permutation(gids); g1 = set(perm[: len(gids) // 2])
    obA["cv"] = obA.gid.map(lambda g: 0 if g in g1 else 1)
    obA["p"] = np.nan; obA["psub"] = None
    obA["pp_eng_prev"] = 0.0; obA["pp_eng_next"] = 0.0; obA["pp_n_def"] = 0.0
    DET = [f for f in FEATS if not f.startswith("pp_")]
    for k in (0, 1):
        tr, te = obA.cv != k, obA.cv == k
        c = HistGradientBoostingClassifier(max_iter=300, max_depth=6, learning_rate=0.08, random_state=0).fit(obA.loc[tr, DET].to_numpy(np.float32), obA.y[tr])
        obA.loc[te, "p"] = c.predict_proba(obA.loc[te, DET].to_numpy(np.float32))[:, 1]
    a_, b_, c_ = ctx(obA, obA.p.to_numpy(), 0.4); obA["pp_eng_prev"] = a_; obA["pp_eng_next"] = b_; obA["pp_n_def"] = c_
    for k in (0, 1):
        tr, te = obA.cv != k, obA.cv == k
        trs = tr & obA.y
        cs = HistGradientBoostingClassifier(max_iter=300, max_depth=6, learning_rate=0.08, random_state=0).fit(X(obA[trs]), obA.sc_sub[trs])
        obA.loc[te, "psub"] = cs.predict(X(obA[te]))
    best = None
    for thr in np.arange(0.3, 0.71, 0.05):
        E = obA[obA.p > thr]; o2, s2 = ve.matched(E, scA, shift=SHIFT); r = ve.event_f1(o2, s2)
        print(f"thr {thr:.2f}: F1 {r['f1']:.3f} P {r['prec']:.3f} R {r['rec']:.3f}")
        if best is None or r["f1"] > best[0]: best = (r["f1"], thr)
    thr = best[1]; E = obA[obA.p > thr]
    print("유형 TRUE 사건 F1 (A 교차)")
    for t in SUB:
        for nm, col in (("규칙", "subtype"), ("학습", "psub")):
            o3, s3 = ve.matched(E[E[col] == t], scA[scA.event_subtype == t], shift=SHIFT); r = ve.event_f1(o3, s3)
            print(f"  {t:15s} {nm} F1 {r['f1']:.3f} (재현 {r['n_ours']} / SC {r['n_sc']})")
    # outcome attributes: rule vs learned (SC attribute labels learned on matched candidates)
    sA = s.copy(); sA["regain"] = sA.end_type.isin(["direct_regain", "indirect_regain", "direct_disruption", "indirect_disruption"])
    AF = FEATS + AFE; attr_models = {}
    for a in ATTR:
        lab = sA[a].astype(str).str.lower().isin(["true"]) if a != "regain" else sA[a]
        obA["y_" + a] = lab.reindex(o.m_sc).fillna(False).to_numpy().astype(bool)
        obA["q_" + a] = False
        for k in (0, 1):
            tr, te = (obA.cv != k) & obA.y, obA.cv == k
            if obA.loc[tr, "y_" + a].sum() < 20: continue
            cc = HistGradientBoostingClassifier(max_iter=200, max_depth=5, learning_rate=0.08, random_state=0).fit(obA.loc[tr, AF].astype(float).to_numpy(np.float32), obA.loc[tr, "y_" + a])
            pp_ = cc.predict_proba(obA.loc[te, AF].astype(float).to_numpy(np.float32))[:, 1]
            obA.loc[te, "q_" + a] = pp_ > 0.5
        E = obA[obA.p > thr]; sa = sA[lab.to_numpy()]
        res = []
        for nm, col in (("규칙", a), ("학습", "q_" + a)):
            o3, s3 = ve.matched(E[E[col].astype(bool)], sa, shift=SHIFT); r = ve.event_f1(o3, s3); res.append(f"{nm} {r['f1']:.3f} ({r['n_ours']}/{r['n_sc']})")
        print(f"  속성 {a:26s} TRUE 사건 F1 " + " · ".join(res) + f" · SC TRUE% {lab.mean():.3f}")
        trall = obA.y
        if obA.loc[trall, "y_" + a].sum() >= 20:
            attr_models[a] = HistGradientBoostingClassifier(max_iter=200, max_depth=5, learning_rate=0.08, random_state=0).fit(obA.loc[trall, AF].astype(float).to_numpy(np.float32), obA.loc[trall, "y_" + a])
    c = HistGradientBoostingClassifier(max_iter=300, max_depth=6, learning_rate=0.08, random_state=0).fit(obA[DET].to_numpy(np.float32), obA.y)
    cs = HistGradientBoostingClassifier(max_iter=300, max_depth=6, learning_rate=0.08, random_state=0).fit(X(obA[obA.y]), obA.sc_sub[obA.y])
    joblib.dump(dict(det=c, sub=cs, attr=attr_models, attr_feats=AF, thr=float(thr), feats=FEATS, det_feats=DET, f1_A_cv=best[0]), f"{VAL}/obe_model.joblib")
    print("저장 thr", thr, "A 교차 F1", round(best[0], 3))
