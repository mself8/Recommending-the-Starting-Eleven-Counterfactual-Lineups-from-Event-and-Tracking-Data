"""Rerun the tracking detections of the 168 SkillCorner-aligned matches of 2024 with 5-fold cross-fitting.

Fold models: f1–f5 built by model/cls5f (chain5.sh, SSAC5_SPLIT=y24). Match g is detected with f{k}, the model trained without the fold k that contains g.
  Fold split = sort the aligned matches and cut a default_rng(1) permutation into 5 parts (env5.fold_of_5); check_folds() confirms that it equals the split of the phase classifier y24 (p5lib.folds).
Procedure: same as pipeline_v5.work() of the earlier pipeline (load_v5.load -> pipeline_v5.detect -> apply_v5 -> ph from obe_cell -> save the same columns). Only the fold changes.
Output: <DATA_ROOT>/pipe/detect5/events_v5/<match_id>.parquet (same columns as events_v5), match_status.csv, folds.csv
Run (heavy computation): flock <REPO_ROOT>/.heavy.lock nice -n 19 python detect5.py run --workers 12
Check: python detect5.py check   (equal to the A run ev_*_A_v5 and the attributes of table A? fold split equal to that of the phase classifier?)
"""
from __future__ import annotations
import repo_paths as RP
import os, sys, time, json
os.environ.setdefault("SSAC5_SPLIT", "y24"); os.environ.setdefault("SSAC5_K", "5")
os.environ.setdefault("SSAC_OUT", f"{RP.DATA}/cls5f/y24/out"); os.environ.setdefault("SSAC_WORKERS", "12")
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(_k, "1")
sys.dont_write_bytecode = True
sys.path.insert(0, f"{RP.REPO}/model/cls5f")
import env5  # noqa: E402,F401  (5-fold environment: st.fold_of, patched pipeline_v2, model path = cls5f val)
import numpy as np, pandas as pd  # noqa: E402
import sc_truth as st, load_v5, pipeline_v5 as pl5  # noqa: E402
pl2 = pl5.pl2
OUT = f"{RP.DATA}/pipe/detect5"
KEEP_OB = ["pid", "t0", "t1", "f0", "f_con", "f1", "carrier", "subtype", "regain", "force_backward", "possession_danger", "d_min", "d_end", "xt_max", "xt_end"]
KEEP_PO = ["pid", "pi", "t0", "t1", "fpk", "score_max", "xt", "lane_margin", "dangerous", "difficult", "ahead", "line_last", "line_second", "line_first", "line_any",
           "targeted", "received", "c_ax", "c_ay"]
KEEP_RN = ["pid", "pi", "t0", "t1", "f0", "f1", "group", "dangerous", "targeted", "received", "sx", "sy", "ex", "ey", "spd_mean", "dist", "linked_po", "got"]


def a_games():
    A_, H = st.good_games(); seas = A_.groupby("gid").season.first().to_dict()
    return sorted(g for g in H if H[g] == "A"), seas


def detect_one(gid, season, fold, league="K-LEAGUE1"):
    """Detection and saving part of pipeline_v5.work() (with the fold as the only argument)."""
    G = load_v5.load(league, season, gid)
    ob, pe, rn = pl5.apply_v5(*[d.assign(gid=gid) if len(d) else d for d in pl5.detect(G, fold=fold)], fold=fold)
    phv = [pl2.obe_cell(G, r, G["L"])[1] for r in ob.itertuples()] if len(ob) else []
    ev = pd.concat([ob[KEEP_OB].assign(kind="obe", ph=phv) if len(ob) else None, pe[KEEP_PO].assign(kind="po") if len(pe) else None,
                    rn[KEEP_RN].assign(kind="obr") if len(rn) else None], ignore_index=True)
    return ev.assign(game_id=gid)


def _work(task):
    gid, season, fold, outdir = task; t0 = time.time()
    try:
        ev = detect_one(gid, season, fold)
        ev.to_parquet(f"{outdir}/{gid}.parquet", index=False)
        k = ev.kind.value_counts().to_dict()
        return dict(game_id=gid, fold=fold, status="ok", sec=round(time.time() - t0, 1), n_obe=k.get("obe", 0), n_po=k.get("po", 0), n_obr=k.get("obr", 0))
    except Exception as e:
        import traceback
        return dict(game_id=gid, fold=fold, status=f"error {type(e).__name__}: {e} {traceback.format_exc()[-300:]}"[:500])


def run(workers=12):
    from multiprocessing import Pool
    gids, seas = a_games()
    d = f"{OUT}/events_v5"; os.makedirs(d, exist_ok=True)
    tasks = [(g, int(seas[g]), st.fold_of(g), d) for g in gids]
    assert all(int(seas[g]) == 2024 for g in gids) and len(gids) == 168, (len(gids), set(seas[g] for g in gids))
    t0 = time.time()
    with Pool(workers) as p: res = p.map(_work, tasks, chunksize=1)
    S = pd.DataFrame(res); S.to_csv(f"{OUT}/match_status.csv", index=False)
    pd.DataFrame([(g, st.fold_of(g)) for g in gids], columns=["game_id", "fold"]).to_csv(f"{OUT}/folds.csv", index=False)
    json.dump(dict(models=f"{st.VAL} (cls5f y24: obe/po_event/obr v2 f1–f5, _po_cv1–5, attr_model_v5 f1–f5)", n_games=len(gids),
                   rule="경기 g 는 그 경기가 속한 겹 k 를 빼고 학습한 f{k} 로 검출", built=time.strftime("%F %T"),
                   status=S.status.str.split(" ").str[0].value_counts().to_dict(), sec=round(time.time() - t0)),
              open(f"{OUT}/manifest.json", "w"), ensure_ascii=False, indent=1)
    print(f"detect5 경기 {len(gids)} · {S.status.str.split(' ').str[0].value_counts().to_dict()} · {time.time() - t0:.0f}s", flush=True)


def run_full(workers=12):
    """Also re-detect the non-aligned 2024 matches and all 2025 matches with the cls5f y24 full model (fold=None, same settings),
    so that all of 2024–25 comes from the single cls5f chain. The 168 aligned matches keep the fold results of run(). 2026 stays det26_m2425."""
    from multiprocessing import Pool
    A, _ = a_games(); A = set(A)
    ag = pd.read_parquet(f"{os.environ['SSAC_OUT']}/tracking/align_games.parquet")
    ag = ag[(ag.status == "ok") & ag.season.isin([2024, 2025])]
    todo = ag[~ag.game_id.isin(A)]
    d = f"{OUT}/events_v5"; os.makedirs(d, exist_ok=True)
    t0 = time.time()
    with Pool(workers) as p:
        res = p.map(_work_full, [(int(r.game_id), int(r.season), r.league, d) for r in todo.itertuples()], chunksize=1)
    S = pd.DataFrame(res); S.to_csv(f"{OUT}/match_status_full.csv", index=False)
    F = pd.read_csv(f"{OUT}/folds.csv"); F["model"] = "f" + F.fold.astype(str)
    F = pd.concat([F.assign(season=2024, league="K-LEAGUE1"),
                   pd.DataFrame(dict(game_id=todo.game_id.astype(int).to_numpy(), fold=0, model="full", season=todo.season.astype(int).to_numpy(), league=todo.league.to_numpy()))],
                  ignore_index=True)
    F.to_csv(f"{OUT}/models.csv", index=False)
    J = json.load(open(f"{OUT}/manifest.json"))
    J["full"] = dict(rule="2024 비정렬·2025 전 경기 = cls5f y24 전체 모형(f1–f5 를 고른 같은 설정, A 168경기 전부로 학습)", n_games=len(todo),
                     status=S.status.str.split(" ").str[0].value_counts().to_dict(), sec=round(time.time() - t0), built=time.strftime("%F %T"))
    json.dump(J, open(f"{OUT}/manifest.json", "w"), ensure_ascii=False, indent=1)
    print(f"detect5 전체 모형 경기 {len(todo)} · {S.status.str.split(' ').str[0].value_counts().to_dict()} · {time.time() - t0:.0f}s", flush=True)


def _work_full(task):
    gid, season, league, outdir = task; t0 = time.time()
    try:
        ev = detect_one(gid, season, None, league)
        ev.to_parquet(f"{outdir}/{gid}.parquet", index=False)
        k = ev.kind.value_counts().to_dict()
        return dict(game_id=gid, season=season, league=league, model="full", status="ok", sec=round(time.time() - t0, 1),
                    n_obe=k.get("obe", 0), n_po=k.get("po", 0), n_obr=k.get("obr", 0))
    except Exception as e:
        import traceback
        return dict(game_id=gid, season=season, league=league, model="full", status=f"error {type(e).__name__}: {e} {traceback.format_exc()[-300:]}"[:500])


def check_folds():
    """Is the fold split the same as that of the phase classifier y24 (p5lib.folds: sort -> default_rng(1) permutation -> 5 parts, from 0)?"""
    gids, _ = a_games()
    A = sorted(int(g) for g in gids); perm = np.random.default_rng(1).permutation(A)
    p5 = {int(g): i * 5 // len(A) for i, g in enumerate(perm)}
    same = all(st.fold_of(g) - 1 == p5[g] for g in A)
    sizes = pd.Series([st.fold_of(g) for g in A]).value_counts().sort_index().to_dict()
    # same set of matches as the cv outputs of the phase classifier?
    cv = sorted(int(f[:-4]) for f in os.listdir(f"{RP.DATA}/phase5/y24/cv"))
    return dict(same_as_phase5_folds=bool(same), fold_sizes=sizes, same_game_set_as_phase5_cv=(cv == A), n=len(A))


def check():
    """Are the detect5 files equal to the 5-fold A run (ev_*_A_v5: same detect(G, fold)) and to the attributes of table A (flags_*_A_v5)?"""
    FIN = f"{st.VAL}/final"; d = f"{OUT}/events_v5"
    gids, _ = a_games()
    E = pd.concat([pd.read_parquet(f"{d}/{g}.parquet") for g in gids if os.path.exists(f"{d}/{g}.parquet")], ignore_index=True)
    out = dict(folds=check_folds(), n_files=int(E.game_id.nunique()))
    T = lambda s: s.astype(str).str.lower() == "true"
    for kind, nm, flags in (("obe", "obe", ["subtype", "regain", "force_backward", "possession_danger"]),
                            ("po", "po", ["dangerous", "difficult", "targeted", "received", "ahead", "line_last", "line_second", "line_first", "line_any"]),
                            ("obr", "obr", ["group", "dangerous", "targeted", "received"])):
        a = E[E.kind == kind].rename(columns={"game_id": "gid"}).sort_values(["gid", "pid", "t0", "t1"]).reset_index(drop=True)
        b = pd.read_parquet(f"{FIN}/ev_{nm}_A_v5.parquet", columns=["gid", "pid", "t0", "t1"]).sort_values(["gid", "pid", "t0", "t1"]).reset_index(drop=True)
        r = dict(n_detect5=len(a), n_runA=len(b), keys_same=bool(len(a) == len(b) and np.allclose(a[["gid", "pid", "t0", "t1"]].to_numpy(float), b.to_numpy(float))))
        fl = f"{FIN}/flags_{nm}_A_v5.parquet"
        if os.path.exists(fl):
            F = pd.read_parquet(fl).sort_values(["gid", "pid", "t0", "t1"]).reset_index(drop=True)
            if len(F) == len(a):
                r["flags_same"] = {c: float((a[c].astype(str).str.lower() == F[c].astype(str).str.lower()).mean()) for c in flags if c in F.columns}
        out[kind] = r
    print(json.dumps(out, ensure_ascii=False, indent=1))
    json.dump(out, open(f"{OUT}/check.json", "w"), ensure_ascii=False, indent=1)
    return out


ORIG_EV = f"{RP.UPSTREAM}/t2425_phase/sc_rep/events_v5"   # v5 of the earlier pipeline (full model)


def _load_events(d, gids):
    E = pd.concat([pd.read_parquet(f"{d}/{g}.parquet") for g in gids], ignore_index=True).rename(columns={"game_id": "gid"})
    for c in E.columns:
        if E[c].dtype == object and set(E[c].dropna().astype(str).unique()) <= {"True", "False"}: E[c] = E[c].astype(str) == "True"
    return E[E.kind == "obe"].reset_index(drop=True), E[E.kind == "po"].reset_index(drop=True), E[E.kind == "obr"].reset_index(drop=True)


def indicators(ob, pe, rn, sc, ap):
    """Same matching and metrics as final_eval_v5.table() (F1, precision, recall, player-match Spearman). The on-screen metrics are left out."""
    import val_eval as ve, v5lib
    T = lambda x: x.astype(str).str.lower() == "true"
    so, sp, sr = v5lib.sc_tabs(sc); P = ve.played(ve.val_players("A"), ap); rows = []
    def ind(name, o, s_):
        oo, ss = ve.matched(o.reset_index(drop=True), s_.reset_index(drop=True), shift=0.25); r = ve.event_f1(oo, ss)
        c, _ = ve.pg_counts(np.ones(len(oo), bool), np.ones(len(ss), bool), P, oo, ss)
        rows.append(dict(지표=name, F1=round(r["f1"], 3), 정밀도=round(r["prec"], 3), 재현율=round(r["rec"], 3), 경기당=round(r["per_game_ours"], 1),
                         경기당_SC=round(r["per_game_sc"], 1), Spearman=round(c["spearman"], 3)))
    ind("OBE 검출", ob, so)
    for t in ["pressing", "pressure", "counter_press", "recovery_press", "other"]: ind(f"OBE 유형 {t}", ob[ob.subtype == t], so[so.event_subtype == t])
    for a in ["regain", "force_backward"]: ind(f"OBE 속성 {a}", ob[ob[a].astype(bool)], so[so[a] if a == "regain" else T(so[a])])
    ind("PO 검출", pe, sp)
    for a, sca in [("dangerous", "dangerous"), ("difficult", "difficult_pass_target"), ("targeted", "targeted"), ("received", "received")]:
        ind(f"PO 속성 {a}", pe[pe[a].astype(bool)], sp[T(sp[sca])])
    sp_any = T(sp.last_line_break) | T(sp.second_last_line_break) | T(sp.first_line_break)
    ind("PO 속성 line_any", pe[pe.line_any.astype(bool)], sp[sp_any])
    ind("OBR 검출", rn, sr)
    for g in ["dep", "wid", "sho", "box"]: ind(f"OBR 묶음 {g}", rn[rn.group == g], sr[sr.grp == g])
    for a in ["dangerous", "targeted", "received"]: ind(f"OBR 속성 {a}", rn[rn[a].astype(bool)], sr[T(sr[a])])
    return pd.DataFrame(rows)


def pg_corr(A, B):
    """Correlation of the per-player-match counts of two detection results on the same matches (per tensor row)."""
    from scipy.stats import spearmanr, pearsonr
    def counts(ob, pe, rn):
        res = lambda r, f: "regain" if r else ("back" if f else "none")
        grp = {"pressure": "압박", "other": "압박", "pressing": "프레싱", "recovery_press": "프레싱", "counter_press": "역압박"}
        k = pd.concat([pd.DataFrame(dict(gid=ob.gid, pid=ob.pid, key="T접촉 " + ob.subtype.map(grp) + " " + [res(r, f) for r, f in zip(ob.regain, ob.force_backward)])),
                       pd.DataFrame(dict(gid=pe.gid, pid=pe.pid, key=np.where(pe.received, "선택지 받음", np.where(pe.line_any, "T09 라인 돌파 선택지(받음 포함)", "T10 그 밖(받음 포함)")))),
                       pd.DataFrame(dict(gid=rn.gid, pid=rn.pid, key="런 " + rn.group + "_" + rn.received.astype(int).astype(str)))])
        return k.groupby(["gid", "pid", "key"]).size()
    a, b = counts(*A), counts(*B)
    D = pd.concat([a.rename("fold"), b.rename("orig")], axis=1).fillna(0).reset_index()
    full = D.set_index(["gid", "pid", "key"]).unstack("key", fill_value=0).stack("key", future_stack=True).reset_index().fillna(0)
    rows = []
    for key, g in full.groupby("key"):
        rows.append(dict(행=key, 선수경기=len(g), 평균_겹=round(g.fold.mean(), 2), 평균_ORIG=round(g.orig.mean(), 2),
                         Spearman=round(float(spearmanr(g.fold, g.orig).correlation), 3), Pearson=round(float(pearsonr(g.fold, g.orig)[0]), 3)))
    return pd.DataFrame(rows)


def compare():
    FIN = f"{st.VAL}/final"; gids, _ = a_games()
    sc = pd.read_parquet(f"{FIN}/ev_sc_A_v5.parquet"); ap = pd.read_parquet(f"{FIN}/ev_players_A_v5.parquet")
    for d in (sc,):
        for c in d.columns:
            if d[c].dtype == object and set(d[c].dropna().unique()) <= {"True", "False"}: d[c] = d[c] == "True"
    F = _load_events(f"{OUT}/events_v5", gids); W = _load_events(ORIG_EV, gids)
    I = indicators(*F, sc, ap).merge(indicators(*W, sc, ap), on="지표", suffixes=("_겹", "_ORIG전체"))
    C = pg_corr(F, W)
    os.makedirs(f"{OUT}/compare", exist_ok=True)
    I.to_csv(f"{OUT}/compare/indicators_fold_vs_orig.csv", index=False); C.to_csv(f"{OUT}/compare/pg_corr_fold_vs_orig.csv", index=False)
    pd.set_option("display.width", 250); print(I.to_string(index=False)); print(C.to_string(index=False))


if __name__ == "__main__":
    cmd = sys.argv[1]
    w = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 12
    if cmd == "run": run(w)
    elif cmd == "run_full": run_full(w)
    elif cmd == "check": check()
    elif cmd == "folds": print(check_folds())
    elif cmd == "compare": compare()
