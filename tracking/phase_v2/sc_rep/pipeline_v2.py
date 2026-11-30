"""v2 production path: SkillCorner-style 3 event channels (+4 run groups) -> player-match input features for all 2024-25 matches, `sc_rep_v2_p{8,6}_b{6,3,1}.parquet`.

Differences from v1 (build_sc_rep.py)
  - Models: obe_model_v2, po_event_model_v2 (frame threshold 0.1, competition/PP context features), obr_model_v2 (relaxed candidates: PP linked within +-1 s, no possession-share gate)
  - Self-defined attributes (replace SC's own model-threshold metrics; thresholds matched to set A base rates = val/attr_calib_v2.json):
      PO  dangerous = xT at the player's location at pass time >= po_xt
          difficult = pass lane margin (min opponent TTI - ball arrival time, s) < po_margin
          line_last/second/first = relative to defensive lines (clusters with 6 m depth gaps, >=2 players): carrier x < line - m and player x > line + m (m = line_m)
          ahead = >=3 m ahead of the carrier in attacking x (same as SC definition), targeted/received = from source pass events
      OBE force_backward = PP ends with a pass going >= -fb_dx m backward, defender within 2.5 m of the end and goal-side
          stop_possession_danger = regain & ball xT at PP end >= stop_xt & end distance <= 2 m
          reduce_possession_danger = max ball xT during engagement - end xT >= reduce_dxt & goal-side at end & end distance <= 5 m & not a shot
          beaten_by_possession = end xT - entry xT >= bbp_dxt & goal-side and within 5 m at entry & not goal-side at end & no regain
          beaten_by_movement = entry before PP start & PP start xT - entry xT >= bbm_dxt & not goal-side at PP start
          regain (learned) = defending team regains possession (SC direct/indirect_regain; disruption excluded), possession_danger (learned) = proxy for SC EPV>3%
      OBR dangerous = xT at the linked highest-scoring PO location >= obr_xt (calibrated separately on the OBR base rate), targeted/received (learned)
      PO ahead = rule (3 m) vs learned version compared on set A, higher one used (ahead key in model file); subtype = argmax(probability x class weight sub_w, maximizing mean F1 over 5 subtypes in A cross-fitting)
  - OBE zone/phase = contact (nearest) frame, defending team view (defensive code when the possessing team at that frame is the carrier's team; else PP end -> PP start -> none)
Faces: obe(n engagements, v regain rate, o active pressing (pressing/counter/recovery) rate, d force_backward rate), po(n, v dangerous, o line breaking, d difficult),
    obr(n, v dangerous, o targeted, d received), obrdep/obrwid/obrsho/obrbox(n, v dangerous)
Run: python src/phase_v2/sc_rep/pipeline_v2.py [--limit N] [--workers 40]
"""
from __future__ import annotations
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "..", "..")))
import trk_paths as MP  # noqa: E402
import argparse, json, os, sys, time
from multiprocessing import Pool
import numpy as np, pandas as pd, joblib

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import phase_rules as pr, load, obe, po_obr, obe_train, obe_train_v2

PHDIR = MP.OUT_TRK; OUT = PHDIR + "/sc_rep"; VAL = OUT + "/val"
EX = (MP.ROOT + "/vaep/output")
# 2026 (default behavior unchanged): PH_DIR moves only inputs/outputs; trained classifiers (VAL) are read from existing files (no retraining)
EX = os.environ.get("PH_EX", EX)
if os.environ.get("PH_DIR"): PHDIR = os.environ["PH_DIR"]; OUT = PHDIR + "/sc_rep"
VER = "v2"
NB, NP = 6, 9
GROUPS = ["dep", "wid", "sho", "box"]
STATS = ["ob_n", "ob_rg", "ob_act", "ob_fb", "po_n", "po_dg", "po_lb", "po_df", "or_n", "or_dg", "or_tg", "or_rc"] + [f"g{g}_{s}" for g in GROUPS for s in ("n", "dg")]
DEFAULT_CALIB = dict(po_xt=0.05, po_margin=-0.73, line_m=1.0, fb_dx=-8.0, stop_xt=0.05, reduce_dxt=0.03, bbp_dxt=0.02, bbm_dxt=0.03, obr_xt=0.05)
_M = {}


def models():
    if not _M:
        _M["obe"] = joblib.load(f"{VAL}/obe_model_{VER}.joblib"); _M["poev"] = joblib.load(f"{VAL}/po_event_model_{VER}.joblib")
        _M["obr"] = joblib.load(f"{VAL}/obr_model_{VER}.joblib"); _M["pof"] = joblib.load(f"{VAL}/po_model.joblib")
        _M["pof_f1"] = joblib.load(f"{VAL}/_po_c2.joblib"); _M["pof_f2"] = joblib.load(f"{VAL}/_po_c1.joblib")   # matches in fold k use the frame model trained on the other fold
    return _M


def load_calib():
    f = f"{VAL}/attr_calib_{VER}.json"
    C = dict(DEFAULT_CALIB)
    if os.path.exists(f): C.update(json.load(open(f)))
    return C


def pick(M, fold): return M["full"] if fold is None else M[f"f{fold}"]


def detect(G, fold=None):
    """One match -> (OBE, PO, OBR) event tables. All numeric columns are kept so attribute flags can be recomputed with apply_attrs."""
    from threadpoolctl import threadpool_limits; threadpool_limits(1)
    M = models(); MO, MPE, MR = M["obe"], M["poev"], M["obr"]
    ob = pd.DataFrame(obe.run(G, {"KEEP_ALL": True}))
    if len(ob):
        ob = obe_train_v2.prep(ob.assign(gid=G["gid"])); mo = pick(MO, fold)
        p = mo["det"].predict_proba(ob[MO["det_feats"]].to_numpy(np.float32))[:, 1]
        a_, b_, c_ = obe_train.ctx(ob, p, MO["thr"]); ob["pp_eng_prev"] = a_; ob["pp_eng_next"] = b_; ob["pp_n_def"] = c_
        ob = ob[p > MO["thr"]].copy()
        if len(ob):
            pr_ = mo["sub"].predict_proba(ob[MO["feats"]].to_numpy(np.float32)); cls = list(mo["sub"].classes_)
            w = np.array([MO.get("sub_w", {}).get(c, 1.0) for c in cls]); ob["subtype"] = np.array(cls)[np.argmax(pr_ * w[None, :], 1)]
            XA = ob[MO["attr_feats"]].astype(float).to_numpy(np.float32)
            for a_, mdl in mo["attr"].items(): ob[a_] = mdl.predict_proba(XA)[:, 1] > 0.5
    _, fr = po_obr.po_frames(G)
    pe = pd.DataFrame()
    if len(fr):
        pf = M["pof"]["clf"] if fold is None else M[f"pof_f{fold}"]
        s = pf.predict_proba(fr[po_obr.FEATS].to_numpy(np.float32))[:, 1]
        pe = po_obr.po_events(G, fr, s, MPE["frame_thr"], M["pof"]["pc_ab"], M["pof"]["danger_xt"])
    if len(pe):
        pe["keep"] = pick(MPE, fold).predict_proba(pe[MPE["feats"]].astype(float).to_numpy(np.float32))[:, 1] > MPE["thr"]
        pe["ahead_rule"] = pe.ahead
        if MPE.get("ahead"):
            ma = pick(MPE["ahead"], fold); pe["ahead"] = ma.predict_proba(pe[MPE["ahead"]["feats"]].astype(float).to_numpy(np.float32))[:, 1] > 0.5
    rn = po_obr.obr(G, pe, keep_all=True, **MR["prm"]) if len(pe) else pd.DataFrame()
    if len(rn):
        mr = pick(MR, fold); Xr = rn[MR["feats"]].astype(float).to_numpy(np.float32)
        rn = rn[mr["det"].predict_proba(Xr)[:, 1] > MR["thr"]].copy()
        if len(rn):
            Xr = rn[MR["feats"]].astype(float).to_numpy(np.float32); rn["group"] = mr["clf"].predict(Xr)
            XA = rn[MR["attr_feats"]].astype(float).to_numpy(np.float32)
            for a_, mdl in mr["attr"].items(): rn[a_] = mdl.predict_proba(XA)[:, 1] > 0.5
    if len(pe): pe = pe[pe.keep].drop(columns=["keep"]).copy()
    return ob, pe, rn


def apply_attrs(ob, pe, rn, C):
    """Self-defined attribute flags (thresholds C). Learned attributes (regain, possession_danger, OBR targeted/received) are left unchanged."""
    if len(ob):
        rg = ob.regain.astype(bool); gs1 = ob.gs1.astype(bool); gs0 = ob.gs0.astype(bool)
        ob["force_backward"] = (ob.pass_dx <= C["fb_dx"]) & (ob.d_end <= 2.5) & gs1
        ob["stop_possession_danger"] = rg & (ob.xt_end >= C["stop_xt"]) & (ob.d_end <= 2)
        ob["reduce_possession_danger"] = (ob.xt_max - ob.xt_end >= C["reduce_dxt"]) & gs1 & (ob.d_end <= 5) & (ob.p_end != "shot")
        ob["beaten_by_possession"] = (ob.xt_end - ob.xt_entry >= C["bbp_dxt"]) & gs0 & (ob.d_start <= 5) & ~gs1 & ~rg
        ob["beaten_by_movement"] = (ob.pre_s > 0) & (ob.xt_poss - ob.xt_entry >= C["bbm_dxt"]) & ~ob.gs_poss.astype(bool)
    if len(pe):
        pe["dangerous"] = pe.xt >= C["po_xt"]; pe["difficult"] = pe.lane_margin < C["po_margin"]
        m = C["line_m"]; car = pe.pk_car_ax
        for col, ln in (("line_last", "l_last"), ("line_second", "l_sec"), ("line_first", "l_first")):
            pe[col] = np.isfinite(pe[ln]) & (car < pe[ln] - m) & (pe.c_ax > pe[ln] + m)
    if len(rn): rn["dangerous"] = rn.po_xt_r0 >= C.get("obr_xt", C["po_xt"])
    return ob, pe, rn


def obe_cell(G, r, L):
    """v2: contact frame, defending team view. Returns (band, phase_code, fallback_level)."""
    j = int(r.j); car_team = G["poss"]; team = G["team"][j]
    for lvl, f in enumerate((int(r.f_con), int(r.f1), int(r.f1) - int(round(r.pp_dur * 10)))):
        f = int(np.clip(f, 0, G["F"] - 1)); pair = int(G["pair"][f])
        if pair > 0 and car_team[f] != team and car_team[f] > 0:
            b = int(np.clip(np.floor(np.nan_to_num(G["AX"][int(r.f_con), j]) / L * NB), 0, NB - 1))
            return b, 2 * (pair - 1) + 1, lvl
    b = int(np.clip(np.floor(np.nan_to_num(G["AX"][int(r.f_con), j]) / L * NB), 0, NB - 1))
    return b, 8, 3


def work(task):
    lg, season, gid = task; t0 = time.time()
    try:
        G = load.load(lg, season, gid); C = load_calib()
        ob, pe, rn = apply_attrs(*detect(G), C)
        L = G["L"]; NPL = len(G["pl"])
        A = {s: np.zeros((NPL, NB, NP)) for s in STATS}
        def cell(j, f, ax):
            b = int(np.clip(np.floor(np.nan_to_num(ax) / L * NB), 0, NB - 1)); pair = int(G["pair"][f])
            if pair == 0: return b, 8
            own = G["team"][j] == G["poss"][f]; return b, 2 * (pair - 1) + (0 if own else 1)
        n_att_v1 = n_att_v2 = 0; fb = np.zeros(4, int); phv = []
        for r in ob.itertuples() if len(ob) else []:
            j = int(r.j); _, ph1 = cell(j, r.f0, G["AX"][r.f0, j]); n_att_v1 += ph1 in (0, 2, 4, 6)
            b, ph, lvl = obe_cell(G, r, L); n_att_v2 += ph in (0, 2, 4, 6); fb[lvl] += 1; phv.append(ph)
            A["ob_n"][j, b, ph] += 1; A["ob_rg"][j, b, ph] += r.regain; A["ob_fb"][j, b, ph] += r.force_backward
            A["ob_act"][j, b, ph] += r.subtype in ("pressing", "counter_press", "recovery_press")
        for r in pe.itertuples() if len(pe) else []:
            j = G["pidx"][int(r.pid)]; b, ph = cell(j, r.f0, G["AX"][r.f0, j])
            A["po_n"][j, b, ph] += 1; A["po_dg"][j, b, ph] += r.dangerous; A["po_df"][j, b, ph] += r.difficult
            A["po_lb"][j, b, ph] += (r.line_last or r.line_second or r.line_first)
        for r in rn.itertuples() if len(rn) else []:
            j = G["pidx"][int(r.pid)]; b, _ = cell(j, r.f1, G["AX"][r.f1, j]); _, ph = cell(j, r.f0, 0)
            A["or_n"][j, b, ph] += 1; A["or_dg"][j, b, ph] += r.dangerous; A["or_tg"][j, b, ph] += r.targeted; A["or_rc"][j, b, ph] += r.received
            A[f"g{r.group}_n"][j, b, ph] += 1; A[f"g{r.group}_dg"][j, b, ph] += r.dangerous
        os.makedirs(f"{OUT}/events_{VER}", exist_ok=True)
        keep_ob = ["pid", "t0", "t1", "f0", "f_con", "f1", "carrier", "subtype", "regain", "force_backward", "possession_danger", "stop_possession_danger",
                   "reduce_possession_danger", "beaten_by_possession", "beaten_by_movement", "d_min", "d_end", "xt_max", "xt_end"]
        keep_po = ["pid", "pi", "t0", "t1", "fpk", "score_max", "xt", "lane_margin", "dangerous", "difficult", "ahead", "line_last", "line_second", "line_first", "targeted", "received", "c_ax", "c_ay"]
        keep_rn = ["pid", "pi", "t0", "t1", "f0", "f1", "group", "dangerous", "targeted", "received", "sx", "sy", "ex", "ey", "spd_mean", "dist", "linked_po", "got"]
        ev = pd.concat([ob[keep_ob].assign(kind="obe", ph=phv) if len(ob) else None, pe[keep_po].assign(kind="po") if len(pe) else None,
                        rn[keep_rn].assign(kind="obr") if len(rn) else None], ignore_index=True)
        ev.assign(game_id=gid).to_parquet(f"{OUT}/events_{VER}/{gid}.parquet", index=False)
        rows = [dict(game_id=gid, team=int(G["team"][k]), shirt=G["shirt"].get(int(p), -1), api_pid=int(p), **{s: A[s][k].ravel() for s in STATS})
                for k, p in enumerate(G["pl"])]
        return rows, dict(game_id=gid, status="ok", sec=round(time.time() - t0, 1), n_obe=len(ob), n_po=len(pe), n_obr=len(rn), obe_att_v1=n_att_v1, obe_att_v2=n_att_v2,
                          fb_con=int(fb[0]), fb_end=int(fb[1]), fb_start=int(fb[2]), fb_none=int(fb[3]))
    except Exception as e:
        import traceback
        return [], dict(game_id=gid, status=f"error {type(e).__name__}: {e} {traceback.format_exc()[-300:]}"[:500])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--workers", type=int, default=40); a = ap.parse_args()
    st = pd.read_parquet(f"{PHDIR}/align_games.parquet"); ok = st[st.status == "ok"]
    tasks = [(r.league, int(r.season), int(r.game_id)) for r in ok.itertuples()]
    if a.limit: tasks = tasks[:a.limit]
    t0 = time.time(); print(f"경기 {len(tasks)} · 작업자 {a.workers} · 보정 {load_calib()}", flush=True)
    with Pool(a.workers) as pool: res = pool.map(work, tasks, chunksize=1)
    ms = pd.DataFrame([r[1] for r in res]); ms.to_csv(f"{OUT}/match_status_{VER}.csv", index=False)
    okm = ms[ms.status == "ok"]
    print(f"계산 {time.time() - t0:.0f}s · 상태 {ms.status.str.split(' ').str[0].value_counts().to_dict()} · 경기당 {ms.sec.median():.1f}s", flush=True)
    print(f"OBE 공격 페이즈 칸 비율: v1 규칙(진입 프레임·점유 기준) {okm.obe_att_v1.sum() / okm.n_obe.sum():.3f} → v2(접촉 프레임·수비 관점) {okm.obe_att_v2.sum() / okm.n_obe.sum():.3f}"
          f" · 폴백 접촉 {okm.fb_con.sum()} / PP끝 {okm.fb_end.sum()} / PP시작 {okm.fb_start.sum()} / none {okm.fb_none.sum()}", flush=True)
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
            fn = f"{OUT}/sc_rep_{VER}_p{npz}_b{nb}.parquet"; Q.to_parquet(fn, index=False)
            print(f"  {os.path.basename(fn)} 열 {len(cols)} · {os.path.getsize(fn) / 2**20:.1f} MB", flush=True)
    print(f"완료 {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
