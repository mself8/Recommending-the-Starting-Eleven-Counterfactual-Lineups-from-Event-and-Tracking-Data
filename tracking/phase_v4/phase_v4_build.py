"""Phase v4 production — apply the v4 labeler (label_v4) to all 2024–25 tracking matches (906) to build frame codes, segment tables and per-action phases. v2 and v3 files are not touched.

Output (outputs/t2425_phase/phase_v4/) — same format as v3, only the column suffix is _v4
  frames/{gid}.parquet       period_order·frame_index·match_time·pair_v4 (0 excluded · 1 transition · 2 build-up · 3 finish · 4 create)·team_v4 (possession team by the same PP rule as v3)
                             ·lab_v4 (raw label: chaotic, direct, set_play from the v3 rules + the 4 v4 classes; transitions regained in the opponent half are quick_break)·since_v4·kind_v4·npp_v4·tpid_v4
                             ·p_bu·p_cr·p_fin·p_tr (learned-model probabilities, before bias)
  phase_segments_v4.parquet  same format as phase_segments.parquet, 2 rows per segment (team perspectives)
  action_phase_v4.parquet    same format as action_phase.parquet (game_id·action_id·ph·route) — same convention as phase_v3_build (nearest frame within ±0.5 s; if excluded, in-play frame within ±1 s)
  build_status_v4.csv
Run: python src/phase_v4/phase_v4_build.py [--workers 40] [--limit N]
"""
from __future__ import annotations
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "..")))
import trk_paths as MP  # noqa: E402
import argparse, os, sys, time, warnings
from multiprocessing import Pool
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, ROOT + "/phase_v3"); sys.path.insert(0, ROOT + "/phase_v2"); sys.path.insert(0, ROOT + "/phase_v2/sc_rep")
import phase_rules as pr, frames_v3 as fv, load, cache_org as co, label_v4 as lv4

PHDIR = MP.OUT_TRK; OUT = PHDIR + "/phase_v4"
EX = (MP.ROOT + "/vaep/output")
GAP_MS, SNAP_MS = 500, 1000
CODE = {"x": 0, "transition": 1, "build_up": 2, "finish": 3, "create": 4}
LB = None


def nearest(tm, q):
    k = np.clip(np.searchsorted(tm, q), 1, len(tm) - 1)
    return np.where(np.abs(tm[k - 1] - q) <= np.abs(tm[k] - q), k - 1, k)


def work(task):
    global LB
    warnings.filterwarnings("ignore")
    lg, season, gid, A = task; t0 = time.time()
    try:
        if LB is None: LB = lv4.Labeler()
        G = load.load(lg, season, gid); FR, PP = fv.frame_tables(G, lg, season, gid); O = co.org_features(G)
        R = LB.label(FR, PP, O)
        team = R["team"]; code = np.array([CODE[v] for v in R["lab4"]], np.int8); code[team <= 0] = 0
        fr = G["fr"]; cx = R["ctx"]; prb = R["prob"]
        FRV = pd.DataFrame(dict(period_order=fr.period_order.to_numpy(), frame_index=fr.frame_index.to_numpy(), match_time=fr.match_time.to_numpy(),
                                pair_v4=code, team_v4=team.astype(np.int64), lab_v4=R["lab_raw"].astype(str), since_v4=cx["since"].astype(np.float32),
                                kind_v4=cx["kind"], npp_v4=cx["npp"], tpid_v4=np.asarray(cx["tpid"]).astype(np.int32),
                                p_bu=prb[:, 0].astype(np.float16), p_cr=prb[:, 1].astype(np.float16), p_fin=prb[:, 2].astype(np.float16), p_tr=prb[:, 3].astype(np.float16)))
        os.makedirs(f"{OUT}/frames", exist_ok=True); FRV.to_parquet(f"{OUT}/frames/{gid}.parquet", index=False)
        m = G["m"]; home, away = m["home"], m["away"]
        rows = []; tmm = fr.match_time.to_numpy()
        for po in np.unique(fr.period_order):
            idx = np.flatnonzero(fr.period_order.to_numpy() == po)
            c = code[idx]; t_ = team[idx]
            ch = np.r_[True, (c[1:] != c[:-1]) | (t_[1:] != t_[:-1])]
            st = np.flatnonzero(ch); en = np.r_[st[1:], len(c)]
            for a, b in zip(st, en):
                k = int(c[a]); p = int(t_[a])
                for tm_ in (home, away):
                    ph = "excl" if k == 0 else pr.PH8[2 * (k - 1) + (0 if tm_ == p else 1)]
                    rows.append((gid, int(po), int(tmm[idx[a]]), int(tmm[idx[b - 1]]) + 100, b - a, tm_, ph))
        seg = pd.DataFrame(rows, columns=["game_id", "period", "t0_ms", "t1_ms", "n_frames", "team", "phase"])
        n = len(A["action_id"]); ph = np.full(n, 8, np.int8); route = np.full(n, 3, np.int8)
        per = A["period_id"]; tsec = A["time_seconds"]; ateam = A["team_id"]
        for po in (0, 1):
            gi = np.flatnonzero(fr.period_order.to_numpy() == po)
            if not len(gi): continue
            sel = np.flatnonzero(per == po + 1)
            if not len(sel): continue
            tm = tmm[gi].astype(float); cc = code[gi]; tt = team[gi]
            q = tsec[sel] * 1000 + (pr.P2_OFFSET_MS if po == 1 else 0)
            k = nearest(tm, q); dt = np.abs(tm[k] - q); cov = dt <= GAP_MS
            kin = np.flatnonzero(cc > 0); pk = cc[k]; direct = cov & (pk > 0); kk = k.copy()
            if len(kin):
                j = kin[nearest(tm[kin], tm[k]) if len(kin) > 1 else np.zeros(len(k), int)]
                snap = cov & (pk == 0) & (np.abs(tm[j] - tm[k]) <= SNAP_MS); kk = np.where(snap, j, k)
            else: snap = np.zeros(len(k), bool)
            ok = direct | snap
            pp_ = cc[kk]; own = tt[kk] == ateam[sel]
            ph[sel] = np.where(ok, 2 * (pp_.astype(int) - 1) + np.where(own, 0, 1), 8)
            route[sel] = np.where(direct, 0, np.where(snap, 1, np.where(cov, 2, 3)))
        act = pd.DataFrame(dict(game_id=gid, action_id=A["action_id"], ph=ph, route=route))
        labc = pd.Series(R["lab_raw"][team > 0]).value_counts().to_dict()
        return seg, act, dict(game_id=gid, status="ok", sec=round(time.time() - t0, 1), **{f"lab_{k}": int(v) for k, v in labc.items()})
    except Exception as e:
        import traceback
        return None, None, dict(game_id=gid, status=f"error {type(e).__name__}: {e} {traceback.format_exc()[-300:]}"[:500])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=40); ap.add_argument("--limit", type=int, default=0); a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True); t0 = time.time()
    g = pd.read_csv(f"{EX}/games.csv"); g = g[g.season.isin([2024, 2025])]
    st = pd.read_parquet(f"{PHDIR}/align_games.parquet"); ok = st[st.status == "ok"]
    sp = pd.read_parquet(f"{EX}/spadl_all.parquet", columns=["game_id", "action_id", "period_id", "time_seconds", "team_id"])
    sp = sp[sp.game_id.isin(set(g.game_id))].sort_values(["game_id", "period_id", "time_seconds", "action_id"])
    okset = set(ok.game_id.astype(int)); tasks, notrk = [], []
    for gid, A in sp.groupby("game_id"):
        arr = {c: A[c].to_numpy() for c in A.columns if c != "game_id"}; arr["team_id"] = np.nan_to_num(arr["team_id"], nan=-1).astype(np.int64)
        if int(gid) in okset:
            r = ok[ok.game_id == gid].iloc[0]; tasks.append((r.league, int(r.season), int(gid), arr))
        else: notrk.append((int(gid), arr))
    if a.limit: tasks = tasks[:a.limit]
    print(f"경기 {len(tasks)} (트래킹 없음 {len(notrk)})", flush=True)
    with Pool(a.workers) as pool: res = pool.map(work, tasks, chunksize=1)
    okr = [r for r in res if r[0] is not None]
    seg = pd.concat([r[0] for r in okr], ignore_index=True)
    act = pd.concat([r[1] for r in okr] + [pd.DataFrame(dict(game_id=gid, action_id=arr["action_id"], ph=np.int8(8), route=np.int8(4))) for gid, arr in notrk], ignore_index=True)
    stt = pd.DataFrame([r[2] for r in res] + [dict(game_id=gid, status="notrk") for gid, _ in notrk])
    sfx = "" if not a.limit else "_test"
    seg.to_parquet(f"{OUT}/phase_segments_v4{sfx}.parquet", index=False); act.to_parquet(f"{OUT}/action_phase_v4{sfx}.parquet", index=False); stt.to_csv(f"{OUT}/build_status_v4{sfx}.csv", index=False)
    print(f"완료 {time.time() - t0:.0f}s · 상태 {stt.status.str.split(' ').str[0].value_counts().to_dict()} · 행동 {len(act):,}", flush=True)
    a3 = pd.read_parquet(f"{OUT.replace('phase_v4', 'phase_v3')}/action_phase_v3.parquet")
    m = a3.merge(act, on=["game_id", "action_id"], suffixes=("_v3", "_v4"))
    print("행동 페이즈 분포 v3 → v4:", {pr.PH8[k]: (round(float((m.ph_v3 == k).mean()), 3), round(float((m.ph_v4 == k).mean()), 3)) for k in range(9)}, flush=True)
    print("v3 와 같은 행동 비율", round(float((m.ph_v3 == m.ph_v4).mean()), 3), flush=True)


if __name__ == "__main__":
    main()
