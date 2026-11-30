"""v5 attribute classifiers: replace the self-defined rules (v2) with classifiers fitted to SC labels (v1 approach + extended v2 event features), and re-select regain and the 4 run groups in the same framework.

Data: events of A (2024, 168 matches) = ev_{obe,po,obr}_A_v2f produced by final_eval_v2 run A (v2 detection run with per-fold models; same feature columns as the production path).
Labels: attributes of the SC events paired at the detection stage under the same matching rule (same player, our events shifted +0.25 s, interval overlap +/-0.5 s, greedy 1:1).
Cross-fitting: match-level 2 folds from sc_truth.fold_of (same split as all v2 training). Variants are chosen by A cross-fitted TRUE-event F1, and the chosen variant is retrained on all of A.
Variants
    C_m50  train on matched events only (label = SC attribute), probability > 0.5          (v1 approach)
    C_mT   same model, threshold maximizing A cross-fitted F1
    C_jT   train on all detected events (label = matched & SC attribute TRUE), threshold maximizing A cross-fitted F1
    R_mT   (dangerous, difficult) regression on SC continuous values (log xthreat / logit xpass_completion), threshold maximizing A cross-fitted F1
    OLD_*  (regain, run groups) v2 models as is (per fold); only thresholds and class weights are re-chosen on A
V5_SRC=v2f|v5 python src/phase_v2/sc_rep/attr_train_v5.py po|obe|obr      (v2f = existing event columns -> tag base, v5 = events re-run with load_v5+augment -> tag ext)
Outputs: val/attr_model_v5_{kind}_{base|ext}.joblib . val/attr_sel_v5_{kind}_{tag}.csv . val/attr_oof_v5_{kind}_{tag}.parquet (A cross-fitted scores)
Final merge (per attribute, whichever of base/ext has higher A cross-fitted F1): python src/phase_v2/sc_rep/attr_merge_v5.py -> val/attr_model_v5.joblib
"""
from __future__ import annotations
import os, sys, time
os.environ.setdefault("OMP_NUM_THREADS", "24")
import numpy as np, pandas as pd, joblib
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v5lib as v, sc_truth as st

VAL = v.VAL
GRPS = ["dep", "wid", "sho", "box"]
FTAG = os.environ.get("V5_FEAT_TAG", "ext" if v.SRC_TAG == "v5" else "base")   # base = v2 event columns . ext = extended columns from load_v5+augment


def clf(): return HistGradientBoostingClassifier(max_iter=400, max_depth=7, learning_rate=0.06, random_state=0)
def clf_big(): return HistGradientBoostingClassifier(max_iter=1500, max_leaf_nodes=63, max_depth=None, learning_rate=0.04, l2_regularization=1.0, min_samples_leaf=40,
                                                     random_state=0, n_iter_no_change=30)
BIG = os.environ.get("V5_BIG", "0") == "1"   # include the C_jTb variant (large model)
def reg(): return HistGradientBoostingRegressor(max_iter=400, max_depth=7, learning_rate=0.06, random_state=0)


def X(D, feats): return D[feats].astype(float).to_numpy(np.float32)


def make(mode): return clf() if mode == "clf" else clf_big() if mode == "clf_big" else reg()


def crossfit(D, feats, y, train_mask, mode="clf"):
    """Match-level 2-fold cross-fitted scores + per-fold models. Scores for fold-k matches come from the model trained on the other fold (fold != k)."""
    sc = np.full(len(D), np.nan); ms = {}
    for k in (1, 2):
        tr = (D.fold.to_numpy() != k) & train_mask; te = D.fold.to_numpy() == k
        m = make(mode).fit(X(D[tr], feats), y[tr])
        sc[te] = m.predict_proba(X(D[te], feats))[:, 1] if mode != "reg" else m.predict(X(D[te], feats))
        ms[f"f{k}"] = m
    return sc, ms


def fit_full(D, feats, y, train_mask, mode="clf"):
    return make(mode).fit(X(D[train_mask], feats), y[train_mask])


def tune(P, score, s_true, grid, high=True):
    best = None
    for t in grid:
        om = (score > t) if high else (score < t)
        f, p, r = P.f1(om, s_true)
        if best is None or f > best[0]: best = (f, float(t), p, r, float(om.mean()))
    return best


def log(*a): print(*a, flush=True)


def run_binary(name, D, P, s_true, y_attr, matched, feats, sel, cont=None, cont_tf=None, cont_high=True, cont_grid=None):
    """Variants for one attribute -> recorded in sel; returns the best variant."""
    res = {}
    t0 = time.time()
    sc_m, ms_m = crossfit(D, feats, y_attr, matched, "clf")
    f50 = P.f1(sc_m > 0.5, s_true); res["C_m50"] = dict(f1=f50[0], thr=0.5, high=True, rate=float((sc_m > 0.5).mean()), mode="clf", train="matched", score=sc_m, models=ms_m)
    b = tune(P, sc_m, s_true, np.arange(0.1, 0.91, 0.025)); res["C_mT"] = dict(f1=b[0], thr=b[1], high=True, rate=b[4], mode="clf", train="matched", score=sc_m, models=ms_m)
    yj = y_attr & matched
    sc_j, ms_j = crossfit(D, feats, yj, np.ones(len(D), bool), "clf")
    b = tune(P, sc_j, s_true, np.arange(0.05, 0.81, 0.0125)); res["C_jT"] = dict(f1=b[0], thr=b[1], high=True, rate=b[4], mode="clf", train="all", score=sc_j, models=ms_j)
    if BIG:
        sc_b, ms_b = crossfit(D, feats, yj, np.ones(len(D), bool), "clf_big")
        b = tune(P, sc_b, s_true, np.arange(0.05, 0.81, 0.0125)); res["C_jTb"] = dict(f1=b[0], thr=b[1], high=True, rate=b[4], mode="clf_big", train="all", score=sc_b, models=ms_b)
    if cont is not None:
        ok = matched & np.isfinite(cont)
        sc_r, ms_r = crossfit(D, feats, cont_tf(cont), ok, "reg")
        b = tune(P, sc_r, s_true, cont_grid, high=cont_high)
        res["R_mT"] = dict(f1=b[0], thr=b[1], high=cont_high, rate=b[4], mode="reg", train="matched", score=sc_r, models=ms_r)
    for k_, r in res.items():
        sel.append(dict(attr=name, variant=k_, f1_A_cv=round(r["f1"], 4), thr=r["thr"], rate_ours=round(r["rate"], 4), rate_sc_in_ours_units=None))
        log(f"  {name:14s} {k_:6s} A교차 F1 {r['f1']:.4f} · 임계 {r['thr']:.4f} · TRUE 비율 {r['rate']:.4f}")
    bk = max(res, key=lambda k_: res[k_]["f1"]); log(f"  → {name} 선택 {bk} ({res[bk]['f1']:.4f}) · {time.time() - t0:.0f}s")
    return bk, res


def main(kind):
    t0 = time.time()
    sc = v.read_ev("sc", "A"); so, sp, sr = v.sc_tabs(sc)
    gfold = {int(g): st.fold_of(g) for g in sc.gid.unique()}
    out = dict(kind=kind, src_tag=v.SRC_TAG, attrs={}); sel = []
    if kind == "po":
        pe = v.read_ev("po", "A"); D, feats = v.feat_po(pe); D["fold"] = D.gid.map(gfold).astype(int)
        s = sp.reset_index(drop=True); P = v.Pairs(D, s); mo = P.assign(); matched = mo >= 0
        log(f"PO 사건 {len(D):,} · SC {len(s):,} · 검출 F1 {P.f1(np.ones(len(D), bool), np.ones(len(s), bool))[0]:.4f} · 특징 {len(feats)}")
        lab = {a: T_(s[c]) for a, c in v.PO_SC.items()}
        lab["line_any"] = lab["line_last"] | lab["line_second"] | lab["line_first"]
        cont = {"dangerous": s.xthreat.astype(float).to_numpy(), "difficult": s.xpass_completion.astype(float).to_numpy()}
        for a in ["dangerous", "difficult", "line_last", "line_second", "line_first", "line_any"]:
            sa = lab[a].to_numpy(); y = np.where(matched, sa[np.where(matched, mo, 0)], False)
            kw = {}
            if a == "dangerous": kw = dict(cont=np.where(matched, cont[a][np.where(matched, mo, 0)], np.nan), cont_tf=lambda x: np.log(np.clip(x, 0, None) + 1e-3), cont_high=True,
                                          cont_grid=np.log(np.arange(0.008, 0.0405, 0.001) + 1e-3))
            if a == "difficult": kw = dict(cont=np.where(matched, cont[a][np.where(matched, mo, 0)], np.nan), cont_tf=lambda x: np.log(np.clip(x, 0.01, 0.99) / (1 - np.clip(x, 0.01, 0.99))),
                                           cont_high=False, cont_grid=np.log(np.arange(0.45, 0.851, 0.01) / (1 - np.arange(0.45, 0.851, 0.01))))
            bk, res = run_binary(a, D, P, sa, y, matched, feats, sel, **kw)
            out["attrs"][a] = dict(res=res, best=bk, sc_rate=float(sa.mean()))
    elif kind == "obe":
        ob = v.read_ev("obe", "A"); D, feats = v.feat_obe(ob); D["fold"] = D.gid.map(gfold).astype(int)
        s = so.reset_index(drop=True); P = v.Pairs(D, s); mo = P.assign(); matched = mo >= 0
        log(f"OBE 사건 {len(D):,} · SC {len(s):,} · 검출 F1 {P.f1(np.ones(len(D), bool), np.ones(len(s), bool))[0]:.4f} · 특징 {len(feats)}")
        lab = {"force_backward": T_(s.force_backward).to_numpy(), "regain": s.regain.to_numpy().astype(bool)}
        for a in ["force_backward", "regain"]:
            sa = lab[a]; y = np.where(matched, sa[np.where(matched, mo, 0)], False)
            bk, res = run_binary(a, D, P, sa, y, matched, feats, sel)
            if a == "regain":   # v2 models (per fold) as is; only the threshold is re-chosen
                M = joblib.load(f"{VAL}/obe_model_v2.joblib"); sc_o = np.full(len(D), np.nan)
                for k in (1, 2):
                    te = D.fold.to_numpy() == k; sc_o[te] = M[f"f{k}"]["attr"]["regain"].predict_proba(X(D[te], M["attr_feats"]))[:, 1]
                f50 = P.f1(sc_o > 0.5, sa); b = tune(P, sc_o, sa, np.arange(0.1, 0.91, 0.025))
                res["OLD_50"] = dict(f1=f50[0], thr=0.5, high=True, rate=float((sc_o > 0.5).mean()), mode="old", score=sc_o)
                res["OLD_T"] = dict(f1=b[0], thr=b[1], high=True, rate=b[4], mode="old", score=sc_o)
                for k_ in ("OLD_50", "OLD_T"):
                    sel.append(dict(attr=a, variant=k_, f1_A_cv=round(res[k_]["f1"], 4), thr=res[k_]["thr"], rate_ours=round(res[k_]["rate"], 4)))
                    log(f"  {a:14s} {k_:6s} A교차 F1 {res[k_]['f1']:.4f} · 임계 {res[k_]['thr']:.4f} · TRUE 비율 {res[k_]['rate']:.4f}")
                bk = max(res, key=lambda k_: res[k_]["f1"]); log(f"  → {a} 최종 선택 {bk} ({res[bk]['f1']:.4f})")
            out["attrs"][a] = dict(res=res, best=bk, sc_rate=float(sa.mean()))
    elif kind == "obr":
        rn = v.read_ev("obr", "A"); D, feats = v.feat_obr(rn); D["fold"] = D.gid.map(gfold).astype(int)
        s = sr.reset_index(drop=True); P = v.Pairs(D, s); mo = P.assign(); matched = mo >= 0
        log(f"OBR 사건 {len(D):,} · SC {len(s):,} · 검출 F1 {P.f1(np.ones(len(D), bool), np.ones(len(s), bool))[0]:.4f} · 특징 {len(feats)}")
        sa = T_(s.dangerous).to_numpy(); y = np.where(matched, sa[np.where(matched, mo, 0)], False)
        cont = s.xthreat.astype(float).to_numpy()
        bk, res = run_binary("dangerous", D, P, sa, y, matched, feats, sel, cont=np.where(matched, cont[np.where(matched, mo, 0)], np.nan),
                             cont_tf=lambda x: np.log(np.clip(x, 0, None) + 1e-3), cont_high=True, cont_grid=np.log(np.arange(0.008, 0.0405, 0.001) + 1e-3))
        out["attrs"]["dangerous"] = dict(res=res, best=bk, sc_rate=float(sa.mean()))
        # 4 run groups: v2 per-fold classifier and new-feature classifier, each with a coordinate search over class weights (argmax p*w) maximizing mean F1 over the 4 groups
        sg = s.grp.to_numpy(); gtrue = {g: sg == g for g in GRPS}
        M = joblib.load(f"{VAL}/obr_model_v2.joblib"); PR_old = np.zeros((len(D), 4))
        for k in (1, 2):
            te = D.fold.to_numpy() == k; m = M[f"f{k}"]["clf"]; cls = list(m.classes_)
            PR_old[te] = m.predict_proba(X(D[te], M["feats"]))[:, [cls.index(g) for g in GRPS]]
        ygrp = np.where(matched, sg[np.where(matched, mo, 0)], None)
        PR_new = np.zeros((len(D), 4)); ms_new = {}
        for k in (1, 2):
            tr = (D.fold.to_numpy() != k) & matched; te = D.fold.to_numpy() == k
            m = clf().fit(X(D[tr], feats), ygrp[tr].astype(str)); cls = list(m.classes_); ms_new[f"f{k}"] = m
            PR_new[te] = m.predict_proba(X(D[te], feats))[:, [cls.index(g) for g in GRPS]]

        def gf1(PR, w):
            lab_ = np.array(GRPS)[np.argmax(PR * np.asarray(w)[None, :], 1)]
            return {g: P.f1(lab_ == g, gtrue[g])[0] for g in GRPS}

        gres = {}
        for nm, PR in (("OLD", PR_old), ("NEW", PR_new)):
            w = [1.0] * 4; base = gf1(PR, w); gres[nm] = dict(w=list(w), f1=base, mean=float(np.mean(list(base.values()))), PR=PR)
            bestm, wb = gres[nm]["mean"], list(w)
            for _ in range(2):
                for i in range(4):
                    for cand in (0.6, 0.75, 0.9, 1.1, 1.25, 1.5, 1.8):
                        w2 = list(wb); w2[i] = cand; r_ = gf1(PR, w2); m_ = float(np.mean(list(r_.values())))
                        if m_ > bestm + 1e-4: bestm, wb = m_, w2
            fw = gf1(PR, wb); gres[nm + "_W"] = dict(w=wb, f1=fw, mean=bestm, PR=PR)
        for nm, r in gres.items():
            sel.append(dict(attr="groups", variant=nm, f1_A_cv=round(r["mean"], 4), thr=str([round(x, 2) for x in r["w"]]), rate_ours=None,
                            **{f"f1_{g}": round(r["f1"][g], 4) for g in GRPS}))
            log(f"  런 묶음 {nm:6s} 평균 {r['mean']:.4f} · " + " ".join(f"{g} {r['f1'][g]:.4f}" for g in GRPS) + f" · w {r['w']}")
        bk = max(gres, key=lambda k_: gres[k_]["mean"]); log(f"  → 런 묶음 선택 {bk}")
        out["groups"] = dict(best=bk, w=gres[bk]["w"], res={k_: {kk: vv for kk, vv in r.items() if kk != "PR"} for k_, r in gres.items()}, new_models=ms_new,
                             PR_best=gres[bk]["PR"])
        ygrp_s = ygrp
    # final: retrain the chosen variant on all of A (OLD keeps the v2 model as is)
    final = {}
    for a, info in out["attrs"].items():
        r = info["res"][info["best"]]
        ent = dict(variant=info["best"], thr=r["thr"], high=r["high"], mode=r["mode"], feats=feats, f1_A_cv=r["f1"], rate_A=r["rate"], sc_rate_A=info["sc_rate"])
        if r["mode"] == "old":
            ent.update(src="obe_model_v2.joblib attr regain", feats=None)
        else:
            if kind == "po": sa = lab[a].to_numpy() if hasattr(lab[a], "to_numpy") else lab[a]
            elif kind == "obe": sa = lab[a]
            else: sa = T_(s.dangerous).to_numpy()
            y = np.where(matched, sa[np.where(matched, mo, 0)], False)
            if r["mode"] == "reg":
                c_ = (cont[a] if kind == "po" else cont); yc = np.where(matched, c_[np.where(matched, mo, 0)], np.nan)
                tf = (lambda x: np.log(np.clip(x, 0, None) + 1e-3)) if a == "dangerous" else (lambda x: np.log(np.clip(x, 0.01, 0.99) / (1 - np.clip(x, 0.01, 0.99))))
                ok = matched & np.isfinite(yc); ent["full"] = fit_full(D, feats, tf(yc), ok, "reg"); ent["target"] = "log(xthreat+1e-3)" if a == "dangerous" else "logit(xpass_completion)"
            else:
                tm = matched if r["train"] == "matched" else np.ones(len(D), bool); yy = y if r["train"] == "matched" else (y & matched)
                ent["full"] = fit_full(D, feats, yy, tm, r["mode"]); ent["train"] = r["train"]; ent["mode"] = "clf"   # at application time, probability > threshold (the large model is also a classifier)
            ent.update(r["models"])
        final[a] = ent
        log(f"최종 {a}: {ent['variant']} 임계 {ent['thr']:.4f} A교차 F1 {ent['f1_A_cv']:.4f}")
    model = dict(kind=kind, attrs=final, feats=feats)
    if kind == "obr":
        g = out["groups"]; gm = dict(variant=g["best"], w=g["w"], f1_A_cv=g["res"][g["best"]]["mean"])
        if g["best"].startswith("NEW"):
            gm.update(feats=feats, full=clf().fit(X(D[matched], feats), ygrp_s[matched].astype(str)), **g["new_models"])
        else:
            gm.update(feats=None, src="obr_model_v2.joblib clf")
        model["groups"] = gm
        log(f"최종 런 묶음: {gm['variant']} w {gm['w']} A교차 평균 F1 {gm['f1_A_cv']:.4f}")
    joblib.dump(model, f"{VAL}/attr_model_v5_{kind}_{FTAG}.joblib")
    pd.DataFrame(sel).to_csv(f"{VAL}/attr_sel_v5_{kind}_{FTAG}.csv", index=False)
    oof = D[["gid", "pid", "t0", "t1"]].copy()
    for a, info in out["attrs"].items():
        for k_, r in info["res"].items(): oof[f"{a}__{k_}"] = r["score"]
    if kind == "obr":
        oof["grp_best"] = np.array(GRPS)[np.argmax(out["groups"]["PR_best"] * np.asarray(out["groups"]["w"])[None, :], 1)]
    oof.to_parquet(f"{VAL}/attr_oof_v5_{kind}_{FTAG}.parquet", index=False)
    log(f"저장 attr_model_v5_{kind}_{FTAG}.joblib · 사건 {v.SRC_TAG} · {time.time() - t0:.0f}s")


def T_(x): return v.T(x)


if __name__ == "__main__":
    main(sys.argv[1])
