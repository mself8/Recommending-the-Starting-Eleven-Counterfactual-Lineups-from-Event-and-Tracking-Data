"""Evaluation for checking v2.

run      : python final_eval_v2.py run A|B [tag=v2]   : runs the production path (pipeline_v2.detect) and saves events (with numeric columns), SC and players. For A, per-fold models (the ones that did not train on that match).
calib    : python final_eval_v2.py calib [tag=v2]     : sets self-defined attribute thresholds on A events to match the SC A base rates; saves val/attr_calib_v2.json.
table    : python final_eval_v2.py table A|B [tag=v2] : with calibrated thresholds, per-metric F1 · on-screen F1 · Spearman · ICC · base-rate table. B is logged to b_looks.log.
"""
from __future__ import annotations
import json, os, sys, time
from multiprocessing import Pool
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import load, sc_truth as st, val_eval as ve, obr_train, pipeline_v2 as pl

SHIFT = 0.25; FIN = f"{st.VAL}/final"
PO_REF = [("dangerous", "dangerous"), ("difficult", "difficult_pass_target"), ("targeted", "targeted"), ("received", "received"), ("ahead", "pass_ahead"),
          ("line_last", "last_line_break"), ("line_second", "second_last_line_break"), ("line_first", "first_line_break")]
OBE_ATTR = ["regain", "force_backward", "possession_danger", "stop_possession_danger", "reduce_possession_danger", "beaten_by_possession", "beaten_by_movement"]
SELF = {"force_backward", "stop_possession_danger", "reduce_possession_danger", "beaten_by_possession", "beaten_by_movement", "dangerous", "difficult", "line_last", "line_second", "line_first"}


def T(x): return x.astype(str).str.lower() == "true"


def work(task):
    gid, season = task
    try:
        G = load.load("K-LEAGUE1", season, gid)
        ob, pe, rn = pl.detect(G, fold=st.fold_of(gid))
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


def run(half, tag):
    A_, H = st.good_games(); seas = A_.groupby("gid").season.first().to_dict()
    gids = [g for g in sorted(H) if H[g] == half]; t0 = time.time()
    with Pool(40) as p: R = [r for r in p.map(work, [(g, int(seas[g])) for g in gids], chunksize=1) if r is not None]
    os.makedirs(FIN, exist_ok=True)
    for i, nm in enumerate(("obe", "po", "obr", "sc", "players")):
        save(pd.concat([r[i] for r in R if len(r[i])], ignore_index=True), f"{FIN}/ev_{nm}_{half}_{tag}.parquet")
    print(f"{half} 경기 {len(R)} · {time.time() - t0:.0f}s", flush=True)


def sc_tabs(sc):
    lab = pl.models()["obe"].get("regain_label", "v1")
    RG = ["direct_regain", "indirect_regain"] + (["direct_disruption", "indirect_disruption"] if lab == "v1" else [])
    so = sc[sc.event_type == "on_ball_engagement"].copy(); so["regain"] = so.end_type.isin(RG)
    sp = sc[sc.event_type == "passing_option"].copy()
    sr = sc[sc.event_type == "off_ball_run"].copy(); sr["grp"] = sr.event_subtype.map(obr_train.GRP)
    return so, sp, sr


def q_for_rate(vals, elig, rate, n_all, high=True):
    """Threshold over elig rows such that the TRUE share relative to all n_all equals rate. high=True: vals ≥ q, False: vals < q."""
    v = np.asarray(vals, float)[np.asarray(elig, bool)]; v = v[np.isfinite(v)]
    want = int(round(rate * n_all))
    if want <= 0: return float(np.inf) if high else float(-np.inf)
    if want >= len(v): return float(v.min()) if (high and len(v)) else (float(v.max()) + 1e-6 if len(v) else 0.0)
    vs = np.sort(v)
    return float(vs[-want]) if high else float(vs[want])


def calib(tag):
    ob = pd.read_parquet(f"{FIN}/ev_obe_A_{tag}.parquet"); pe = pd.read_parquet(f"{FIN}/ev_po_A_{tag}.parquet"); sc = pd.read_parquet(f"{FIN}/ev_sc_A_{tag}.parquet")
    so, sp, sr = sc_tabs(sc)
    C = {}
    C["po_xt"] = q_for_rate(pe.xt, np.ones(len(pe), bool), T(sp.dangerous).mean(), len(pe))
    C["po_margin"] = q_for_rate(pe.lane_margin, np.ones(len(pe), bool), T(sp.difficult_pass_target).mean(), len(pe), high=False)
    tgt = (T(sp.last_line_break) | T(sp.second_last_line_break) | T(sp.first_line_break)).mean()
    best = None
    for m in np.arange(-2.0, 3.01, 0.25):
        rate = np.mean([(np.isfinite(pe[ln]) & (pe.pk_car_ax < pe[ln] - m) & (pe.c_ax > pe[ln] + m)).to_numpy() for ln in ("l_last", "l_sec", "l_first")], axis=0)
        anyr = (np.vstack([(np.isfinite(pe[ln]) & (pe.pk_car_ax < pe[ln] - m) & (pe.c_ax > pe[ln] + m)).to_numpy() for ln in ("l_last", "l_sec", "l_first")]).any(0)).mean()
        if best is None or abs(anyr - tgt) < best[0]: best = (abs(anyr - tgt), float(m), anyr)
    C["line_m"] = best[1]
    rg = ob.regain.astype(bool).to_numpy(); gs1 = ob.gs1.astype(bool).to_numpy(); gs0 = ob.gs0.astype(bool).to_numpy(); n = len(ob)
    C["fb_dx"] = q_for_rate(ob.pass_dx, (ob.d_end <= 2.5).to_numpy() & gs1 & np.isfinite(ob.pass_dx), T(so.force_backward).mean(), n, high=False)
    C["stop_xt"] = q_for_rate(ob.xt_end, rg & (ob.d_end <= 2).to_numpy(), T(so.stop_possession_danger).mean(), n)
    C["reduce_dxt"] = q_for_rate(ob.xt_max - ob.xt_end, gs1 & (ob.d_end <= 5).to_numpy() & (ob.p_end != "shot").to_numpy(), T(so.reduce_possession_danger).mean(), n)
    C["bbp_dxt"] = q_for_rate(ob.xt_end - ob.xt_entry, gs0 & (ob.d_start <= 5).to_numpy() & ~gs1 & ~rg, T(so.beaten_by_possession).mean(), n)
    C["bbm_dxt"] = q_for_rate(ob.xt_poss - ob.xt_entry, (ob.pre_s > 0).to_numpy() & ~ob.gs_poss.astype(bool).to_numpy(), T(so.beaten_by_movement).mean(), n)
    rn = pd.read_parquet(f"{FIN}/ev_obr_A_{tag}.parquet")
    C["obr_xt"] = q_for_rate(rn.po_xt_r0, np.ones(len(rn), bool), T(sr.dangerous).mean(), len(rn))
    C = {k: (float(v) if np.isfinite(v) else (1e9 if v > 0 else -1e9)) for k, v in C.items()}
    json.dump(C, open(f"{st.VAL}/attr_calib_v2.json", "w"), indent=1)
    print("보정 임계", C, "| 라인 any 비율 재현", round(best[2], 4), "SC", round(tgt, 4))


def table(half, tag):
    ob = pd.read_parquet(f"{FIN}/ev_obe_{half}_{tag}.parquet"); pe = pd.read_parquet(f"{FIN}/ev_po_{half}_{tag}.parquet"); rn = pd.read_parquet(f"{FIN}/ev_obr_{half}_{tag}.parquet")
    sc = pd.read_parquet(f"{FIN}/ev_sc_{half}_{tag}.parquet"); ap = pd.read_parquet(f"{FIN}/ev_players_{half}_{tag}.parquet")
    for d in (ob, pe, rn):
        for c in d.columns:
            if d[c].dtype == object and set(d[c].unique()) <= {"True", "False"}: d[c] = d[c] == "True"
    C = pl.load_calib(); ob, pe, rn = pl.apply_attrs(ob, pe, rn, C)
    vis = pd.read_parquet(f"{st.VAL}/sc_vis.parquet")[["gid", "event_id", "vis_frac"]]
    ivs = pd.read_parquet(f"{st.VAL}/sc_vis_intervals.parquet"); align = pd.read_parquet(f"{st.VAL}/align.parquet"); players = pd.read_parquet(f"{st.VAL}/players.parquet")
    for d in (ob, pe, rn): d["ovis"] = ve.ours_vis_frac(d, ivs, align, players) if len(d) else []
    so, sp, sr = sc_tabs(sc)
    P = ve.played(ve.val_players(half), ap); rows = []
    def ind(name, o, s, version):
        oo, ss = ve.matched(o, s, shift=SHIFT); r = ve.event_f1(oo, ss); rv = ve.event_f1_vis(oo, ss, vis); rs = ve.event_f1_vis_sym(oo, ss, vis, oo.ovis.to_numpy())
        c, _ = ve.pg_counts(np.ones(len(oo), bool), np.ones(len(ss), bool), P, oo, ss)
        rows.append(dict(지표=name, 판=version, F1=round(r["f1"], 3), F1_화면안=round(rs["f1"], 3), F1_화면안_SC측만=round(rv["f1"], 3), 정밀도=round(r["prec"], 3), 재현율=round(r["rec"], 3),
                         경기당_재현=round(r["per_game_ours"], 1), 경기당_SC=round(r["per_game_sc"], 1), SC_화면안비율=round(rv["sc_on_share"], 3), 재현_화면안비율=round(rs["ours_on_share"], 3),
                         Spearman=round(c["spearman"], 3), ICC=round(c["icc"], 3)))
    ind("OBE 검출", ob, so, "학습")
    for t in ["pressing", "pressure", "counter_press", "recovery_press", "other"]: ind(f"OBE 유형 {t}", ob[ob.subtype == t], so[so.event_subtype == t], "학습")
    for a in OBE_ATTR:
        sa = so[so[a] if a == "regain" else T(so[a])]
        ind(f"OBE 속성 {a}", ob[ob[a].astype(bool)], sa, "자체정의" if a in SELF else "학습")
    ind("PO 검출", pe, sp, "학습")
    for a, sca in PO_REF: ind(f"PO 속성 {a}", pe[pe[a].astype(bool)], sp[T(sp[sca])], "자체정의" if a in SELF else "규칙")
    ind("OBR 검출", rn, sr, "학습")
    for g in ["dep", "wid", "sho", "box"]: ind(f"OBR 묶음 {g}", rn[rn.group == g], sr[sr.grp == g], "학습")
    for a in ["dangerous", "targeted", "received"]: ind(f"OBR 속성 {a}", rn[rn[a].astype(bool)], sr[T(sr[a])], "자체정의" if a == "dangerous" else "학습")
    D = pd.DataFrame(rows)
    br = [("OBE", a, float(ob[a].astype(bool).mean()), float((so[a] if a == "regain" else T(so[a])).mean())) for a in OBE_ATTR] + \
         [("PO", a, float(pe[a].astype(bool).mean()), float(T(sp[s_]).mean())) for a, s_ in PO_REF] + \
         [("OBR", a, float(rn[a].astype(bool).mean()), float(T(sr[a]).mean())) for a in ["dangerous", "targeted", "received"]] + \
         [("OBE유형", t, float((ob.subtype == t).mean()), float((so.event_subtype == t).mean())) for t in ["pressing", "pressure", "counter_press", "recovery_press", "other"]] + \
         [("OBR묶음", g, float((rn.group == g).mean()), float((sr.grp == g).mean())) for g in ["dep", "wid", "sho", "box"]]
    BR = pd.DataFrame(br, columns=["사건", "속성", "재현_TRUE", "SC_TRUE"]).round(3)
    D.to_csv(f"{FIN}/indicators_{half}_{tag}.csv", index=False); BR.to_csv(f"{FIN}/baserate_{half}_{tag}.csv", index=False)
    pos = ap.merge(P, on=["gid", "pid"])
    for nm, d in (("obe", ob), ("po", pe), ("obr", rn)):
        c = d.groupby(["gid", "pid"]).size().rename(nm); pos = pos.join(c, on=["gid", "pid"])
    pos = pos.fillna({"obe": 0, "po": 0, "obr": 0}); pos.groupby("posn")[["obe", "po", "obr"]].mean().round(1).to_csv(f"{FIN}/position_{half}_{tag}.csv")
    if half == "B":
        with open(f"{st.VAL}/b_looks.log", "a") as fh: fh.write(f"{time.strftime('%F %T')} tag={tag} (v2 table)\n")
    pd.set_option("display.width", 250); print(D.to_string(index=False)); print(BR.to_string(index=False))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "run": run(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "v2")
    elif cmd == "calib": calib(sys.argv[2] if len(sys.argv) > 2 else "v2")
    elif cmd == "table": table(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "v2")
