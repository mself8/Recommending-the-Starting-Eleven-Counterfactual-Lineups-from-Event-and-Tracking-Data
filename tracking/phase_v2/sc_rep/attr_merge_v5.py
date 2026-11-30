"""Merge v5 attribute models: for each attribute (and the 4 run groups), pick among feature sets base (v2 event columns), ext (load_v5+augment), ext2 (+pass geometry) the one with the highest A cross-fit F1 (ties go to the earlier set).
PO face o (line break, 'any line') flag: OR of the three line flags vs a dedicated line_any classifier, whichever has higher A cross-fit F1.

Input: val/attr_model_v5_{po,obe,obr}_{base,ext,ext2}.joblib, val/attr_oof_v5_po_{tag}.parquet (attr_train_v5)
Output: val/attr_model_v5.joblib = {po: {attr: model}, obe: {...}, obr: {dangerous}, groups: 4 run groups, po_any_mode: 'or'|'model', sel: selection table}, val/attr_sel_v5_final.csv
python src/phase_v2/sc_rep/attr_merge_v5.py
"""
from __future__ import annotations
import os, sys
import numpy as np, joblib, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sc_truth as st, v5lib as v

VAL = st.VAL
TAGS = ["base", "ext", "ext2"]


def main():
    out = {"po": {}, "obe": {}, "obr": {}}; rows = []
    for kind in ("po", "obe", "obr"):
        M = {t: joblib.load(f"{VAL}/attr_model_v5_{kind}_{t}.joblib") for t in TAGS if os.path.exists(f"{VAL}/attr_model_v5_{kind}_{t}.joblib")}
        for a in M["base"]["attrs"]:
            cand = {t: m["attrs"][a] for t, m in M.items() if a in m["attrs"]}
            bt = max(cand, key=lambda t: (round(cand[t]["f1_A_cv"], 6), -TAGS.index(t)))
            ent = dict(cand[bt]); ent["feat_set"] = bt; out[kind][a] = ent
            rows.append(dict(kind=kind, attr=a, pick=bt, variant=ent["variant"], thr=round(ent["thr"], 4), **{f"f1_A_cv_{t}": round(c["f1_A_cv"], 4) for t, c in cand.items()},
                             **{f"variant_{t}": c["variant"] for t, c in cand.items()}))
        if kind == "obr":
            cand = {t: m["groups"] for t, m in M.items()}
            bt = max(cand, key=lambda t: (round(cand[t]["f1_A_cv"], 6), -TAGS.index(t)))
            out["groups"] = dict(cand[bt]); out["groups"]["feat_set"] = bt
            rows.append(dict(kind="obr", attr="groups(4묶음 평균)", pick=bt, variant=cand[bt]["variant"], thr=str(cand[bt]["w"]),
                             **{f"f1_A_cv_{t}": round(c["f1_A_cv"], 4) for t, c in cand.items()}, **{f"variant_{t}": c["variant"] for t, c in cand.items()}))
    # face o: OR of three lines vs line_any classifier (A cross-fit scores = attr_oof_v5_po_{tag})
    sc = v.read_ev("sc", "A"); _, sp, _ = v.sc_tabs(sc); s = sp.reset_index(drop=True)
    pe = v.read_ev("po", "A"); P = v.Pairs(pe, s)
    oof = {t: pd.read_parquet(f"{VAL}/attr_oof_v5_po_{t}.parquet") for t in TAGS if os.path.exists(f"{VAL}/attr_oof_v5_po_{t}.parquet")}
    for t, o in oof.items(): assert len(o) == len(pe) and np.allclose(o.t0.to_numpy(), pe.t0.to_numpy()), f"OOF 순서 불일치 {t}"
    def flag(a):
        e = out["po"][a]; sc_ = oof[e["feat_set"]][f"{a}__{e['variant']}"].to_numpy(); return (sc_ > e["thr"]) if e["high"] else (sc_ < e["thr"])
    s_any = (v.T(s.last_line_break) | v.T(s.second_last_line_break) | v.T(s.first_line_break)).to_numpy()
    f_or = P.f1(flag("line_last") | flag("line_second") | flag("line_first"), s_any)[0]; f_m = P.f1(flag("line_any"), s_any)[0]
    out["po_any_mode"] = "model" if f_m > f_or else "or"
    rows.append(dict(kind="po", attr="면 o(아무 라인)", pick=out["po_any_mode"], variant=f"OR {f_or:.4f} vs 전용 {f_m:.4f}", thr=None))
    print(f"면 o 아무 라인: 세 라인 OR A교차 F1 {f_or:.4f} · line_any 분류기 {f_m:.4f} → {out['po_any_mode']}")
    S = pd.DataFrame(rows); out["sel"] = S
    joblib.dump(out, f"{VAL}/attr_model_v5.joblib"); S.to_csv(f"{VAL}/attr_sel_v5_final.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 20); print(S.to_string(index=False))


if __name__ == "__main__":
    main()
