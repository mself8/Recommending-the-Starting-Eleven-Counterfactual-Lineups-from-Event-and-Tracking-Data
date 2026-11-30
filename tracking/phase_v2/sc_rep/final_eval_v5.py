"""v5 check evaluation: same matching and metrics as final_eval_v2, only the attributes use v5 classifiers.

run   : python final_eval_v5.py run A|B   runs production detection (pipeline_v5.detect = v2 detection as is + extended feature columns) and saves events, SC and players (ev_*_{half}_v5).
        A uses per-fold detection models (the fold that did not train on that match). Attribute flags are not saved (added in table). Compare with v2f events using check.
check : python final_eval_v5.py check A|B  checks that event keys (gid, pid, t0, t1) of ev_*_{half}_v5 equal those of ev_*_{half}_v2f.
table : python final_eval_v5.py table A|B  A: per-fold attribute models (A cross-fitting), B: model trained on all of A. Per metric F1, on-screen F1, Spearman, ICC, base rates.
        B appends a timestamp to val/b_looks_v5.log.
"""
from __future__ import annotations
import os, sys, time
from multiprocessing import Pool
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import load_v5, sc_truth as st, val_eval as ve, pipeline_v5 as pl5, v5lib

SHIFT = 0.25; FIN = f"{st.VAL}/final"; TAG = "v5"
PO_REF = [("dangerous", "dangerous"), ("difficult", "difficult_pass_target"), ("targeted", "targeted"), ("received", "received"), ("ahead", "pass_ahead"),
          ("line_last", "last_line_break"), ("line_second", "second_last_line_break"), ("line_first", "first_line_break")]
OBE_ATTR = ["regain", "force_backward", "possession_danger"]
NEWV5 = {"regain", "force_backward", "dangerous", "difficult", "line_last", "line_second", "line_first", "line_any"}


def T(x): return x.astype(str).str.lower() == "true"


def work(task):
    gid, season = task
    try:
        G = load_v5.load("K-LEAGUE1", season, gid)
        ob, pe, rn = pl5.detect(G, fold=st.fold_of(gid))
        S = st.sc_events(gid)
        ap = pd.DataFrame(dict(gid=gid, pid=G["pl"].astype(int), frames=G["pres"].sum(0), posn=[G["posn"].get(int(p)) for p in G["pl"]]))
        return [d.assign(gid=gid) if len(d) else d for d in (ob, pe, rn)] + [S.assign(gid=gid), ap]
    except Exception as e:
        import traceback; print("ERR", gid, e, traceback.format_exc()[-300:], flush=True); return None


def save(df, fn):
    df = df.copy()
    for c in df.columns:
        if df[c].dtype == object: df[c] = df[c].astype(str)
    df.to_parquet(fn, index=False)


def run(half):
    A_, H = st.good_games(); seas = A_.groupby("gid").season.first().to_dict()
    gids = [g for g in sorted(H) if H[g] == half]; t0 = time.time()
    with Pool(40) as p: R = [r for r in p.map(work, [(g, int(seas[g])) for g in gids], chunksize=1) if r is not None]
    for i, nm in enumerate(("obe", "po", "obr", "sc", "players")):
        fn = f"{FIN}/ev_{nm}_{half}_{TAG}.parquet"; assert not os.path.exists(fn), f"이미 있음: {fn}"
        save(pd.concat([r[i] for r in R if len(r[i])], ignore_index=True), fn)
    print(f"{half} 경기 {len(R)} / {len(gids)} · {time.time() - t0:.0f}s", flush=True)


def check(half):
    for nm in ("obe", "po", "obr"):
        a = pd.read_parquet(f"{FIN}/ev_{nm}_{half}_v2f.parquet", columns=["gid", "pid", "t0", "t1"]); b = pd.read_parquet(f"{FIN}/ev_{nm}_{half}_{TAG}.parquet", columns=["gid", "pid", "t0", "t1"])
        same = len(a) == len(b) and bool((a.to_numpy() == b.to_numpy()).all())
        print(f"{half} {nm}: v2f {len(a):,} · v5 {len(b):,} · 사건 키 같음 {same}", flush=True)
        assert same, f"{nm} 검출이 v2f 와 다름"


def apply_half(half, ob, pe, rn):
    """A: per-fold (fold_of) models for each match, B: full model."""
    if half == "B": return pl5.apply_v5(ob, pe, rn, fold=None)
    outs = []
    for k in (1, 2):
        f_ = lambda d: d[d.gid.map(st.fold_of) == k].copy() if len(d) else d
        outs.append(pl5.apply_v5(f_(ob), f_(pe), f_(rn), fold=k))
    return tuple(pd.concat([o[i] for o in outs]).sort_index() for i in range(3))


def table(half):
    ob = pd.read_parquet(f"{FIN}/ev_obe_{half}_{TAG}.parquet"); pe = pd.read_parquet(f"{FIN}/ev_po_{half}_{TAG}.parquet"); rn = pd.read_parquet(f"{FIN}/ev_obr_{half}_{TAG}.parquet")
    sc = pd.read_parquet(f"{FIN}/ev_sc_{half}_{TAG}.parquet"); ap = pd.read_parquet(f"{FIN}/ev_players_{half}_{TAG}.parquet")
    for d in (ob, pe, rn):
        for c in d.columns:
            if d[c].dtype == object and set(d[c].unique()) <= {"True", "False"}: d[c] = d[c] == "True"
    ob, pe, rn = apply_half(half, ob, pe, rn)
    vis = pd.read_parquet(f"{st.VAL}/sc_vis.parquet")[["gid", "event_id", "vis_frac"]]
    ivs = pd.read_parquet(f"{st.VAL}/sc_vis_intervals.parquet"); align = pd.read_parquet(f"{st.VAL}/align.parquet"); players = pd.read_parquet(f"{st.VAL}/players.parquet")
    for d in (ob, pe, rn): d["ovis"] = ve.ours_vis_frac(d, ivs, align, players) if len(d) else []
    so, sp, sr = v5lib.sc_tabs(sc)
    P = ve.played(ve.val_players(half), ap); rows = []
    def ind(name, o, s, version):
        oo, ss = ve.matched(o, s, shift=SHIFT); r = ve.event_f1(oo, ss); rv = ve.event_f1_vis(oo, ss, vis); rs = ve.event_f1_vis_sym(oo, ss, vis, oo.ovis.to_numpy())
        c, _ = ve.pg_counts(np.ones(len(oo), bool), np.ones(len(ss), bool), P, oo, ss)
        rows.append(dict(지표=name, 판=version, F1=round(r["f1"], 3), F1_화면안=round(rs["f1"], 3), F1_화면안_SC측만=round(rv["f1"], 3), 정밀도=round(r["prec"], 3), 재현율=round(r["rec"], 3),
                         경기당_재현=round(r["per_game_ours"], 1), 경기당_SC=round(r["per_game_sc"], 1), SC_화면안비율=round(rv["sc_on_share"], 3), 재현_화면안비율=round(rs["ours_on_share"], 3),
                         Spearman=round(c["spearman"], 3), ICC=round(c["icc"], 3)))
    ind("OBE 검출", ob, so, "학습(v2)")
    for t in ["pressing", "pressure", "counter_press", "recovery_press", "other"]: ind(f"OBE 유형 {t}", ob[ob.subtype == t], so[so.event_subtype == t], "학습(v2)")
    for a in OBE_ATTR:
        sa = so[so[a] if a == "regain" else T(so[a])]
        ind(f"OBE 속성 {a}", ob[ob[a].astype(bool)], sa, "학습(v5)" if a in NEWV5 else "학습(v2)")
    ind("PO 검출", pe, sp, "학습(v2)")
    for a, sca in PO_REF: ind(f"PO 속성 {a}", pe[pe[a].astype(bool)], sp[T(sp[sca])], "학습(v5)" if a in NEWV5 else ("학습(v2)" if a == "ahead" else "규칙(v2)"))
    sp_any = T(sp.last_line_break) | T(sp.second_last_line_break) | T(sp.first_line_break)
    ind("PO 속성 line_any", pe[pe.line_any.astype(bool)], sp[sp_any], "학습(v5)")
    ind("OBR 검출", rn, sr, "학습(v2)")
    for g in ["dep", "wid", "sho", "box"]: ind(f"OBR 묶음 {g}", rn[rn.group == g], sr[sr.grp == g], "학습(v5)")
    for a in ["dangerous", "targeted", "received"]: ind(f"OBR 속성 {a}", rn[rn[a].astype(bool)], sr[T(sr[a])], "학습(v5)" if a == "dangerous" else "학습(v2)")
    D = pd.DataFrame(rows)
    br = [("OBE", a, float(ob[a].astype(bool).mean()), float((so[a] if a == "regain" else T(so[a])).mean())) for a in OBE_ATTR] + \
         [("PO", a, float(pe[a].astype(bool).mean()), float(T(sp[s_]).mean())) for a, s_ in PO_REF] + \
         [("PO", "line_any", float(pe.line_any.astype(bool).mean()), float(sp_any.mean()))] + \
         [("OBR", a, float(rn[a].astype(bool).mean()), float(T(sr[a]).mean())) for a in ["dangerous", "targeted", "received"]] + \
         [("OBE유형", t, float((ob.subtype == t).mean()), float((so.event_subtype == t).mean())) for t in ["pressing", "pressure", "counter_press", "recovery_press", "other"]] + \
         [("OBR묶음", g, float((rn.group == g).mean()), float((sr.grp == g).mean())) for g in ["dep", "wid", "sho", "box"]]
    BR = pd.DataFrame(br, columns=["사건", "속성", "재현_TRUE", "SC_TRUE"]).round(4)
    fo = f"{FIN}/indicators_{half}_{TAG}.csv"; assert not os.path.exists(fo), f"이미 있음: {fo} (B 는 한 번만)"
    D.to_csv(fo, index=False); BR.to_csv(f"{FIN}/baserate_{half}_{TAG}.csv", index=False)
    save(ob[["gid", "pid", "t0", "t1", "subtype", "regain", "force_backward", "possession_danger"]], f"{FIN}/flags_obe_{half}_{TAG}.parquet")
    save(pe[["gid", "pid", "t0", "t1"] + [a for a, _ in PO_REF] + ["line_any"]], f"{FIN}/flags_po_{half}_{TAG}.parquet")
    save(rn[["gid", "pid", "t0", "t1", "group", "dangerous", "targeted", "received"]], f"{FIN}/flags_obr_{half}_{TAG}.parquet")
    if half == "B":
        with open(f"{st.VAL}/b_looks_v5.log", "a") as fh: fh.write(f"{time.strftime('%F %T')} tag={TAG} (v5 table B — 사전등록 val/preregister_B_v5.txt 뒤 1회)\n")
    pd.set_option("display.width", 250); print(D.to_string(index=False)); print(BR.to_string(index=False))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "run": run(sys.argv[2])
    elif cmd == "check": check(sys.argv[2])
    elif cmd == "table": table(sys.argv[2])
