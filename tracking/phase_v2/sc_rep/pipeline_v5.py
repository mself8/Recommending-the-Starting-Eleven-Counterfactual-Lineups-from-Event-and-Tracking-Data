"""v5 production path: detection, subtype, targeted/received and ahead stay as in v2 (pipeline_v2.detect, same models); only the attributes switch to classifiers fit to SC labels on set A (2024).

Changes v2 -> v5 (val/attr_model_v5.joblib; variants chosen by attr_train_v5 + attr_merge_v5 via A cross-fitting)
  OBE force_backward : self-defined rule (backward pass & end within 2.5 m & goal-side, threshold at A base rate) -> SC force_backward classifier
  OBE regain         : v2 classifier (trained on matched events, 0.5) -> same label (SC regain or disruption) with extended features, threshold from A cross-fitting
  PO dangerous       : location xT >= q rule -> SC dangerous (xthreat > 0.02) classifier
  PO difficult       : lane margin < q rule -> SC difficult_pass_target (xpass_completion < 0.65) classifier
  PO line_last/second/first : 6 m cluster line-geometry rule -> SC last/second_last/first_line_break classifiers
  PO face o (line break) : same 'any line' definition as v2: OR of the three line flags, or a dedicated 'any line' classifier, whichever has higher A cross-fit F1 (po_any_mode in attr_merge_v5)
  OBR dangerous      : linked PO location xT >= q rule -> SC run dangerous (xthreat > 0.02) classifier
  OBR 4 groups       : v2 classifier argmax -> chosen classifier argmax(probability x A cross-fit class weights)
  Features: v2 event columns + (extended) load_v5 pass geometry and augment (phase pair at pass time, time since turnover, position vs opponent depth rank, etc.)
Faces, column names and keys are the same as v2: obe(n, v regain rate, o active pressing rate, d force_backward rate), po(n, v dangerous, o line break (any line), d difficult),
    obr(n, v dangerous, o targeted, d received), obrdep/obrwid/obrsho/obrbox(n, v dangerous)
Outputs (existing files untouched): sc_rep/events_v5/{gid}.parquet, match_status_v5.csv, stats_long_v5.parquet, sc_rep_v5_p{8,6}_b{6,3,1}.parquet
Run: python src/phase_v2/sc_rep/pipeline_v5.py [--limit N] [--workers 40]
"""
from __future__ import annotations
import argparse, os, sys, time
from multiprocessing import Pool
import numpy as np, pandas as pd, joblib

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import phase_rules as pr, load_v5, pipeline_v2 as pl2, v5lib

PHDIR = pl2.PHDIR; OUT = pl2.OUT; VAL = pl2.VAL; EX = pl2.EX
VER = "v5"
NB, NP = pl2.NB, pl2.NP
GROUPS = pl2.GROUPS; STATS = pl2.STATS
PO_ATTR = ["dangerous", "difficult", "line_last", "line_second", "line_first"]
_AM = {}


def attr_models():
    if not _AM: _AM.update(joblib.load(f"{VAL}/attr_model_v5.joblib"))
    return _AM


def _score(ent, D, fold):
    m = ent["full"] if fold is None else ent[f"f{fold}"]
    X = D[ent["feats"]].astype(float).to_numpy(np.float32)
    return m.predict_proba(X)[:, 1] if ent["mode"] == "clf" else m.predict(X)


def _flag(ent, D, fold):
    if ent["mode"] == "old":     # reuse the regain classifier of the v2 obe model (only the threshold is v5)
        M = pl2.models()["obe"]; m = M["full"] if fold is None else M[f"f{fold}"]
        s = m["attr"]["regain"].predict_proba(D[M["attr_feats"]].astype(float).to_numpy(np.float32))[:, 1]
    else: s = _score(ent, D, fold)
    return (s > ent["thr"]) if ent["high"] else (s < ent["thr"])


def apply_v5(ob, pe, rn, fold=None):
    """v5 attribute flags. fold=None: model trained on all of A (production, B); 1/2: per-fold models (A cross-fitting, the fold that did not train on this match)."""
    AM = attr_models()
    if len(ob):
        D, _ = v5lib.feat_obe(ob)
        for a in ("force_backward", "regain"): ob[a] = _flag(AM["obe"][a], D, fold)
    if len(pe):
        D, _ = v5lib.feat_po(pe)
        for a in PO_ATTR: pe[a] = _flag(AM["po"][a], D, fold)
        pe["line_any"] = (pe.line_last | pe.line_second | pe.line_first) if AM.get("po_any_mode", "or") == "or" else _flag(AM["po"]["line_any"], D, fold)   # face o
    if len(rn):
        D, _ = v5lib.feat_obr(rn)
        rn["dangerous"] = _flag(AM["obr"]["dangerous"], D, fold)
        g = AM["groups"]
        if g["feats"] is not None:
            m = g["full"] if fold is None else g[f"f{fold}"]; PR = m.predict_proba(D[g["feats"]].astype(float).to_numpy(np.float32))
        else:
            M = pl2.models()["obr"]; m = (M["full"] if fold is None else M[f"f{fold}"])["clf"]; PR = m.predict_proba(D[M["feats"]].astype(float).to_numpy(np.float32))
        cls = list(m.classes_); PR = PR[:, [cls.index(x) for x in GROUPS]]
        rn["group"] = np.array(GROUPS)[np.argmax(PR * np.asarray(g["w"])[None, :], 1)]
    return ob, pe, rn


def detect(G, fold=None):
    """v2 detection as is + v5 extended feature columns (attribute flags are set in apply_v5)."""
    ob, pe, rn = pl2.detect(G, fold)
    return v5lib.augment(G, ob, pe, rn)


def work(task):
    lg, season, gid = task; t0 = time.time()
    try:
        G = load_v5.load(lg, season, gid)
        ob, pe, rn = apply_v5(*[d.assign(gid=gid) if len(d) else d for d in detect(G)])
        L = G["L"]; NPL = len(G["pl"])
        A = {s: np.zeros((NPL, NB, NP)) for s in STATS}
        def cell(j, f, ax):
            b = int(np.clip(np.floor(np.nan_to_num(ax) / L * NB), 0, NB - 1)); pair = int(G["pair"][f])
            if pair == 0: return b, 8
            own = G["team"][j] == G["poss"][f]; return b, 2 * (pair - 1) + (0 if own else 1)
        phv = []
        for r in ob.itertuples() if len(ob) else []:
            j = int(r.j); b, ph, lvl = pl2.obe_cell(G, r, L); phv.append(ph)
            A["ob_n"][j, b, ph] += 1; A["ob_rg"][j, b, ph] += r.regain; A["ob_fb"][j, b, ph] += r.force_backward
            A["ob_act"][j, b, ph] += r.subtype in ("pressing", "counter_press", "recovery_press")
        for r in pe.itertuples() if len(pe) else []:
            j = G["pidx"][int(r.pid)]; b, ph = cell(j, r.f0, G["AX"][r.f0, j])
            A["po_n"][j, b, ph] += 1; A["po_dg"][j, b, ph] += r.dangerous; A["po_df"][j, b, ph] += r.difficult
            A["po_lb"][j, b, ph] += r.line_any
        for r in rn.itertuples() if len(rn) else []:
            j = G["pidx"][int(r.pid)]; b, _ = cell(j, r.f1, G["AX"][r.f1, j]); _, ph = cell(j, r.f0, 0)
            A["or_n"][j, b, ph] += 1; A["or_dg"][j, b, ph] += r.dangerous; A["or_tg"][j, b, ph] += r.targeted; A["or_rc"][j, b, ph] += r.received
            A[f"g{r.group}_n"][j, b, ph] += 1; A[f"g{r.group}_dg"][j, b, ph] += r.dangerous
        os.makedirs(f"{OUT}/events_{VER}", exist_ok=True)
        keep_ob = ["pid", "t0", "t1", "f0", "f_con", "f1", "carrier", "subtype", "regain", "force_backward", "possession_danger", "d_min", "d_end", "xt_max", "xt_end"]
        keep_po = ["pid", "pi", "t0", "t1", "fpk", "score_max", "xt", "lane_margin", "dangerous", "difficult", "ahead", "line_last", "line_second", "line_first", "line_any",
                   "targeted", "received", "c_ax", "c_ay"]
        keep_rn = ["pid", "pi", "t0", "t1", "f0", "f1", "group", "dangerous", "targeted", "received", "sx", "sy", "ex", "ey", "spd_mean", "dist", "linked_po", "got"]
        ev = pd.concat([ob[keep_ob].assign(kind="obe", ph=phv) if len(ob) else None, pe[keep_po].assign(kind="po") if len(pe) else None,
                        rn[keep_rn].assign(kind="obr") if len(rn) else None], ignore_index=True)
        ev.assign(game_id=gid).to_parquet(f"{OUT}/events_{VER}/{gid}.parquet", index=False)
        rows = [dict(game_id=gid, team=int(G["team"][k]), shirt=G["shirt"].get(int(p), -1), api_pid=int(p), **{s: A[s][k].ravel() for s in STATS})
                for k, p in enumerate(G["pl"])]
        return rows, dict(game_id=gid, status="ok", sec=round(time.time() - t0, 1), n_obe=len(ob), n_po=len(pe), n_obr=len(rn),
                          obe_rg=int(ob.regain.sum()) if len(ob) else 0, obe_fb=int(ob.force_backward.sum()) if len(ob) else 0,
                          po_dg=int(pe.dangerous.sum()) if len(pe) else 0, po_df=int(pe.difficult.sum()) if len(pe) else 0, po_lb=int(pe.line_any.sum()) if len(pe) else 0,
                          or_dg=int(rn.dangerous.sum()) if len(rn) else 0)
    except Exception as e:
        import traceback
        return [], dict(game_id=gid, status=f"error {type(e).__name__}: {e} {traceback.format_exc()[-300:]}"[:500])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--workers", type=int, default=40); a = ap.parse_args()
    for f in [f"{OUT}/match_status_{VER}.csv", f"{OUT}/stats_long_{VER}.parquet"]: assert not os.path.exists(f) or a.limit, f"이미 있음: {f}"
    st_ = pd.read_parquet(f"{PHDIR}/align_games.parquet"); ok = st_[st_.status == "ok"]
    tasks = [(r.league, int(r.season), int(r.game_id)) for r in ok.itertuples()]
    if a.limit: tasks = tasks[:a.limit]
    t0 = time.time(); print(f"경기 {len(tasks)} · 작업자 {a.workers} · 속성 모델 val/attr_model_v5.joblib", flush=True)
    with Pool(a.workers) as pool: res = pool.map(work, tasks, chunksize=1)
    ms = pd.DataFrame([r[1] for r in res])
    sfx = "" if not a.limit else f"_limit{a.limit}"
    ms.to_csv(f"{OUT}/match_status_{VER}{sfx}.csv", index=False)
    okm = ms[ms.status == "ok"]
    print(f"계산 {time.time() - t0:.0f}s · 상태 {ms.status.str.split(' ').str[0].value_counts().to_dict()} · 경기당 {ms.sec.median():.1f}s", flush=True)
    if len(okm) < len(ms): print(ms[ms.status != "ok"].status.head(3).tolist(), flush=True); return
    print(f"사건 OBE {okm.n_obe.sum():,} · PO {okm.n_po.sum():,} · OBR {okm.n_obr.sum():,} · TRUE 비율 regain {okm.obe_rg.sum() / okm.n_obe.sum():.3f} fb {okm.obe_fb.sum() / okm.n_obe.sum():.3f}"
          f" · PO dangerous {okm.po_dg.sum() / okm.n_po.sum():.3f} difficult {okm.po_df.sum() / okm.n_po.sum():.3f} 라인 {okm.po_lb.sum() / okm.n_po.sum():.3f} · OBR dangerous {okm.or_dg.sum() / okm.n_obr.sum():.3f}", flush=True)
    if a.limit: return
    rows = [x for r in res for x in r[0]]
    D = pd.DataFrame([{k: v for k, v in r.items() if k not in STATS} for r in rows])
    ST = {s: np.stack([r[s] for r in rows]).reshape(len(rows), NB, NP) for s in STATS}
    pl = pd.read_csv(f"{EX}/players.csv", usecols=["game_id", "team_id", "player_id", "jersey_number"])
    br = pl.rename(columns={"team_id": "team", "jersey_number": "shirt"}).drop_duplicates(["game_id", "team", "shirt"])
    D = D.merge(br, on=["game_id", "team", "shirt"], how="left")
    print(f"선수-경기 {len(D):,} · TRK ID 연결 {D.player_id.notna().mean():.2%}", flush=True)
    okr = D.player_id.notna().to_numpy(); D = D[okr].reset_index(drop=True); ST = {s: v[okr] for s, v in ST.items()}
    long = D[["game_id", "player_id", "team", "shirt", "api_pid"]].copy()
    for s in STATS: long[s] = list(ST[s].reshape(len(D), -1).astype(np.float32))
    long.to_parquet(f"{OUT}/stats_long_{VER}.parquet", index=False)
    keys = pd.read_parquet(f"{PHDIR}/onball_phase_p8_b1.parquet", columns=["game_id", "player_id", "ph_trk"])
    ix = keys.merge(D[["game_id", "player_id"]].astype(np.int64).reset_index(), on=["game_id", "player_id"], how="left")["index"].to_numpy()
    print(f"키 {len(keys):,} 중 지표 있음 {np.isfinite(ix).mean():.1%} (ph_trk=1 {keys.ph_trk.mean():.1%})", flush=True)
    has = np.isfinite(ix); ixi = np.where(has, ix, 0).astype(int)
    S9 = {s: np.where(has[:, None, None], v[ixi], 0.0) for s, v in ST.items()}
    BAND = {6: [[0], [1], [2], [3], [4], [5]], 3: [[0, 1], [2, 3], [4, 5]], 1: [[0, 1, 2, 3, 4, 5]]}
    p6 = [[pr.PH8.index(p) for p in pr.PH8 if pr.TO6[p] == q] for q in pr.PH6]
    PHS = {8: (pr.PH8, [[i] for i in range(NP)]), 6: (pr.PH6, p6)}
    def r(a, b): return np.where(b > 0, a / np.where(b > 0, b, 1), 0.0)
    for npz, (names, groups) in PHS.items():
        for nb, bands in BAND.items():
            g = {s: np.stack([np.stack([v[:, bb][:, :, gg].sum((1, 2)) for gg in groups], -1) for bb in bands], 1) for s, v in S9.items()}
            F_ = {("obe", "n"): g["ob_n"], ("obe", "v"): r(g["ob_rg"], g["ob_n"]), ("obe", "o"): r(g["ob_act"], g["ob_n"]), ("obe", "d"): r(g["ob_fb"], g["ob_n"]),
                  ("po", "n"): g["po_n"], ("po", "v"): r(g["po_dg"], g["po_n"]), ("po", "o"): r(g["po_lb"], g["po_n"]), ("po", "d"): r(g["po_df"], g["po_n"]),
                  ("obr", "n"): g["or_n"], ("obr", "v"): r(g["or_dg"], g["or_n"]), ("obr", "o"): r(g["or_tg"], g["or_n"]), ("obr", "d"): r(g["or_rc"], g["or_n"])}
            for gg_ in GROUPS: F_[(f"obr{gg_}", "n")] = g[f"g{gg_}_n"]; F_[(f"obr{gg_}", "v")] = r(g[f"g{gg_}_dg"], g[f"g{gg_}_n"])
            cols, arrs = [], []
            for (ch, face) in F_:
                for b in range(nb):
                    for k_, pn in enumerate(names): cols.append(f"trk_{face}_{ch}_{b}_{pn}"); arrs.append(F_[(ch, face)][:, b, k_])
            Q = pd.concat([keys, pd.DataFrame(np.column_stack(arrs).astype(np.float32), columns=cols)], axis=1)
            fn = f"{OUT}/sc_rep_{VER}_p{npz}_b{nb}.parquet"; assert not os.path.exists(fn), f"이미 있음: {fn}"; Q.to_parquet(fn, index=False)
            print(f"  {os.path.basename(fn)} 열 {len(cols)} · {os.path.getsize(fn) / 2**20:.1f} MB", flush=True)
    print(f"완료 {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
