"""On-ball engagement (OBE) — ports the player-aware-epv/src/engagement.py rules to Bepro arrays, with the 2 improvements found in the EPV work.

Engagement window (same as engagement.py)
  window = [max(previous PP end, PP start − 2 s), PP end]
  entry  = first frame a non-possession player comes within 10 m of the carrier · end = PP end
  eligible = (nearest #1 & (end distance ≤ 5 m or closed ≥ 3 m since entry)) or end distance ≤ 3.5 m
Types (5)
  (1) duel: already within 2 m at PP start → other
  (2) counter_press: entry within [−2, +3] s of the attacking team's gain (in-play turnover) & attacking team's structural phase (transition rule excluded) is build-up or create
      — EPV improvement 1 (clock = loss → gain, phase gate). Spec "within 3 seconds of the ball being turned over".
  (3) stationary (defender moves < 1.5 m) → other · (4) retreating toward own goal at ≥ 1 m/s while closing ≥ 1 m → recovery_press, otherwise other
  (5) remaining pressure → pressing if part of a pressing chain (build-up/create PPs following within 4 s and ≥ 2 PPs with non-other engagement)
Outcome attributes (approximated with the xT grid (t2425 build_xt, 12×8) instead of SkillCorner's own EPV/progression models — xT at the ball position is taken as 'possession threat')
  regain          next touch after the PP is by the opponent (defending team) within 8 s (SC also counts a recovery after a shot as regain) — matches SC end_type ∈ {direct/indirect regain, disruption}
  force_backward  PP ends with a backward pass (−8 m or more in attack direction) and the defender is within 2.5 m at the end and goal-side
  possession_danger  max ball xT from engagement start to PP end ≥ XT_HI
  stop_possession_danger   PP-end xT ≥ XT_STOP & regain & end distance ≤ 2 m
  reduce_possession_danger max xT during engagement − end xT ≥ XT_DROP & goal-side at end & end distance ≤ 5 m & not ending in a shot
  beaten_by_possession     end xT − entry xT ≥ XT_GAIN_P & goal-side and within 5 m at entry & not goal-side at end & not regain
  beaten_by_movement       entry before PP start & PP-start xT − entry xT ≥ XT_GAIN_M & not goal-side at PP start
  XT_* are set on A (2024).
"""
from __future__ import annotations
import numpy as np
from load import xt_at

ENTER_M, LOOKBACK_S, END_NEAREST_M, END_ANY_M, APPROACH_M = 10.0, 2.0, 5.0, 3.5, 3.0
DUEL_M, STAT_M, BACK_V, CLOSE_MIN = 2.0, 1.5, 1.0, 1.0
CNT_LO, CNT_HI = -2.0, 3.0
CHAIN_GAP_S, FASTBREAK_M, FASTBREAK_DEF = 4.0, 15.0, 8
XT_HI, XT_STOP, XT_DROP, XT_GAIN_P, XT_GAIN_M = 0.05, 0.05, 0.03, 0.02, 0.03   # chosen on A (2024) to maximize ICC
REGAIN_S, FB_DX = 8.0, -8.0


def run(G, prm=None):
    p_ = dict(ENTER_M=ENTER_M, END_NEAREST_M=END_NEAREST_M, END_ANY_M=END_ANY_M, APPROACH_M=APPROACH_M, CNT_LO=CNT_LO, CNT_HI=CNT_HI,
              XT_HI=XT_HI, XT_STOP=XT_STOP, XT_DROP=XT_DROP, XT_GAIN_P=XT_GAIN_P, XT_GAIN_M=XT_GAIN_M, REGAIN_S=REGAIN_S, FB_DX=FB_DX, CHAIN_TRANS=False, LOOKBACK_S=LOOKBACK_S)
    if prm: p_.update(prm)
    POS, AX, team, tm, per = G["POS"], G["AX"], G["team"], G["tm"], G["per"]
    L, W = G["L"], G["W"]
    out = []; prev_end = {}
    for pi, p in enumerate(G["pp"]):
        k, f0, f1, po = p["k"], p["f0"], p["f1"], p["po"]
        lb = np.searchsorted(tm, tm[f0] - p_["LOOKBACK_S"]); lb = max(lb, int(np.searchsorted(per, po)))
        w0 = max(prev_end.get(po, -1) + 1, lb); w0 = min(w0, f0); prev_end[po] = f1
        seg = POS[w0:f1 + 1]
        opp = np.flatnonzero((team != team[k]) & (team > 0))
        d = np.hypot(seg[:, opp, 0] - seg[:, k:k + 1, 0], seg[:, opp, 1] - seg[:, k:k + 1, 1])   # [T, nopp]
        near = d <= p_["ENTER_M"]
        if not near.any(): continue
        # attack direction (carrier's team): AX is in each player's team direction, so the defender's x in the carrier's direction = L − AX_def
        cax = AX[w0:f1 + 1, k]; dax = L - AX[w0:f1 + 1][:, opp]                                  # coordinates in the carrier's attack direction
        bx = np.where(G["sgn"][w0:f1 + 1, k] > 0, G["BX"][w0:f1 + 1], L - G["BX"][w0:f1 + 1]); by = np.where(G["sgn"][w0:f1 + 1, k] > 0, G["BY"][w0:f1 + 1], W - G["BY"][w0:f1 + 1])
        xt = xt_at(np.nan_to_num(bx, nan=0), np.nan_to_num(by, nan=W / 2), L, W)
        cand = []
        for jj in np.flatnonzero(near.any(0)):
            i0 = int(np.flatnonzero(near[:, jj])[0]); tail = d[i0:, jj]; fin = np.isfinite(tail)
            if not fin.any(): continue
            cand.append((float(np.nanmin(tail)), jj, i0, float(tail[fin][0]), float(tail[fin][-1])))
        cand.sort()
        gain_t = G["last_to"][f0] if G["poss"][f0] == p["team"] else np.nan
        for rank, (dmin, jj, i0, ds, de) in enumerate(cand, 1):
            rule_keep = (rank == 1 and (de <= p_["END_NEAREST_M"] or ds - dmin >= p_["APPROACH_M"])) or de <= p_["END_ANY_M"]
            if not rule_keep and not p_.get("KEEP_ALL"): continue
            j = opp[jj]; fe = w0 + i0; T = f1 - w0
            gs0 = dax[i0, jj] > cax[i0]; gs1 = dax[T, jj] > cax[T]
            dur = max(tm[f1] - tm[fe], 1e-3)
            disp = float(np.hypot(*(POS[f1, j] - POS[fe, j])))
            back_v = float(dax[T, jj] - dax[i0, jj]) / dur
            k0 = f0 - w0; dpo = d[k0, jj]
            tail_ = d[i0:, jj]; f_con = int(fe + np.nanargmin(np.where(np.isfinite(tail_), tail_, np.inf))) if np.isfinite(tail_).any() else f1
            out.append(dict(pi=pi, pid=int(G["pl"][j]), j=j, carrier=p["pid"], team=int(team[j]), po=po, f0=fe, f1=f1, t0=tm[fe], t1=tm[f1], f_con=f_con,
                            ball_ax_end=float(bx[T]) if np.isfinite(bx[T]) else np.nan, back3_end=float(G["back3"][f1]), n_high_end=float(G["n_high"][f1]),
                            gs_frac=float(np.mean(dax[i0:, jj] > cax[i0:])), **_ctx(G, pi, j, f1),
                            rank=rank, d_start=ds, d_min=dmin, d_end=de, d_at_poss=float(dpo) if np.isfinite(dpo) else np.nan,
                            gs0=bool(gs0), gs1=bool(gs1), gs_poss=bool(dax[k0, jj] > cax[k0]), disp=disp, back_v=back_v,
                            since_gain=tm[fe] - gain_t, struct_end=int(G["struct"][f1]), pair_end=int(G["pair"][f1]),
                            xt_entry=float(xt[i0]), xt_poss=float(xt[k0]), xt_end=float(xt[T]), xt_max=float(xt[i0:].max()),
                            p_end=p["end"], p_lost=bool(p["lost"]), p_next_t=p["next_t"], p_t1=p["t1"], rule_keep=bool(rule_keep), n_cand=len(cand),
                            pp_dur=float(tm[f1] - tm[f0]), pre_s=float(tm[f0] - tm[fe]), d_rank_end=int((np.array([c[4] for c in cand]) < de).sum()) + 1,
                            spd_def=float(np.nanmean(np.hypot(*G["VEL"][fe:f1 + 1, j].T))) if f1 >= fe else 0.0,
                            spd_car=float(np.nanmean(np.hypot(*G["VEL"][f0:f1 + 1, k].T))),
                            car_ax=float(cax[k0]), def_gk=bool(G["gk"][j]), start_kind=p["start_kind"], setpiece=bool(p["setpiece"]),
                            **_kin(G, j, k, fe, f1, L),
                            pass_dx=float(p.get("pass_dx", 0.0)) if p["end"] == "pass" else np.nan,
                            lost_any=bool(p.get("lost_any", False)), gap_any=(p["next_any_t"] - p["t1"]) if p.get("next_any_t") is not None else 99.0,
                            next_any_kind=int(p.get("next_any_kind", -1)), next_any_is_def=float(p.get("next_any_pid") == int(G["pl"][j])),
                            back_pass=bool(p["end"] == "pass" and p.get("pass_dx", 0) <= p_["FB_DX"])))
    for e in out: e["subtype"] = subtype(e, p_)
    chains(out, G, p_)
    for e in out:
        if e["chain"] and e["subtype"] == "pressure": e["subtype"] = "pressing"
        lost_q = e["p_lost"] and e["p_next_t"] is not None and (e["p_next_t"] - e["p_t1"]) <= p_["REGAIN_S"]
        e["regain"] = bool(lost_q)
        e["force_backward"] = bool(e["back_pass"] and e["d_end"] <= 2.5 and e["gs1"])
        e["possession_danger"] = e["xt_max"] >= p_["XT_HI"]
        e["stop_possession_danger"] = bool(e["xt_end"] >= p_["XT_STOP"] and lost_q and e["d_end"] <= 2)
        e["reduce_possession_danger"] = bool(e["xt_max"] - e["xt_end"] >= p_["XT_DROP"] and e["gs1"] and e["d_end"] <= 5 and e["p_end"] != "shot")
        e["beaten_by_possession"] = bool(e["xt_end"] - e["xt_entry"] >= p_["XT_GAIN_P"] and e["gs0"] and e["d_start"] <= 5 and not e["gs1"] and not lost_q)
        e["beaten_by_movement"] = bool(e["f0"] < G["pp"][e["pi"]]["f0"] and e["xt_poss"] - e["xt_entry"] >= p_["XT_GAIN_M"] and not e["gs_poss"])
    return out


def _kin(G, j, k, fe, f1, L):
    """Defender/carrier motion: velocity components toward each other, defender speed at entry, position relative to the carrier (carrier attack direction).
    v2 additions: mean retreat component (carrier attack direction +x = toward the defender's own goal) and share of retreat frames, mean cosine between defender velocity and carrier direction, closing speed."""
    P = G["POS"][fe:f1 + 1]; V = G["VEL"][fe:f1 + 1]
    r = P[:, k] - P[:, j]; n = np.linalg.norm(r, axis=1, keepdims=True); u = r / np.maximum(n, 1e-3)
    vd = (V[:, j] * u).sum(1); vc = -(V[:, k] * u).sum(1)
    sg = G["sgn"][fe, k] or 1
    rel_x = float((P[0, j, 0] - P[0, k, 0]) * sg); rel_y = float(abs(P[0, j, 1] - P[0, k, 1]))
    spd = np.hypot(V[:, j, 0], V[:, j, 1]); mv = spd > 0.5
    v_ret = V[:, j, 0] * sg
    dd = n[:, 0]; dur = max(G["tm"][f1] - G["tm"][fe], 0.1)
    return dict(v_def_tow=float(np.nanmean(vd)), v_car_tow=float(np.nanmean(vc)), v_def_tow0=float(vd[0]), spd_def0=float(np.hypot(*V[0, j])),
                rel_x0=rel_x, rel_y0=rel_y, def_ax=float(L - G["AX"][fe, j]) if np.isfinite(G["AX"][fe, j]) else np.nan,
                v_ret_mean=float(np.nanmean(v_ret)), back_frac=float(np.mean(v_ret > 0.5)), fwd_frac=float(np.mean(v_ret < -0.5)),
                cos_mean=float(np.nanmean(vd[mv] / spd[mv])) if mv.any() else 0.0, spd_def_max=float(np.nanmax(spd)) if len(spd) else 0.0,
                close_rate=float((dd[0] - dd[-1]) / dur) if np.isfinite(dd[0]) and np.isfinite(dd[-1]) else 0.0,
                v_car_att=float(np.nanmean(V[:, k, 0] * sg)))


def _ctx(G, pi, j, f1):
    """Possession chain and next-PP context. Chain = consecutive PPs of the same team (broken when an opponent PP intervenes)."""
    PP = G["pp"]; p = PP[pi]; tm = G["tm"]; team_def = int(G["team"][j]); pid_def = int(G["pl"][j])
    q = pi; n_pass = 0
    while q - 1 >= 0 and PP[q - 1]["team"] == p["team"] and PP[q - 1]["po"] == p["po"]:
        q -= 1; n_pass += int(PP[q]["end"] == "pass" and bool(PP[q]["pass_ok"]))
    n_chain = pi - q
    nxt = PP[pi + 1] if pi + 1 < len(PP) and PP[pi + 1]["po"] == p["po"] else None
    d = dict(n_pp_chain=float(n_chain), n_pass_chain=float(n_pass), t_team_poss=float(tm[f1] - PP[q]["t0"]),
             p_pass_ok=(float(bool(p["pass_ok"])) if p["pass_ok"] is not None else -1.0), p_has_target=float(p["target"] is not None),
             next_team_def=float(nxt is not None and nxt["team"] == team_def), next_is_def=float(nxt is not None and nxt["pid"] == pid_def),
             next_sk={"recv": 0, "touch": 1, "setpiece": 2}.get(nxt["start_kind"], 3) if nxt is not None else -1,
             ballout_next=float(nxt is not None and (G["bs"][f1 + 1:nxt["f0"] + 1] == "ballout").any()) if nxt is not None else 1.0,
             next_sp=float(nxt is not None and nxt["setpiece"]))
    # does a defending-team PP start within 3 s / 8 s?
    t_end = tm[f1]; q2 = pi + 1; own3 = own8 = 0.0
    while q2 < len(PP) and PP[q2]["po"] == p["po"] and PP[q2]["t0"] - t_end <= 8.0:
        if PP[q2]["team"] == team_def:
            own8 = 1.0
            if PP[q2]["t0"] - t_end <= 3.0: own3 = 1.0
            break
        q2 += 1
    d.update(own_pp_3s=own3, own_pp_8s=own8)
    return d


def subtype(e, p_):
    if np.isfinite(e["d_at_poss"]) and e["d_at_poss"] <= DUEL_M: return "other"
    sg = e["since_gain"]
    if np.isfinite(sg) and p_["CNT_LO"] <= sg <= p_["CNT_HI"] and e["struct_end"] in (2, 4): return "counter_press"
    if e["disp"] < STAT_M: return "other"
    if e["back_v"] >= BACK_V: return "recovery_press" if e["d_start"] - e["d_end"] >= CLOSE_MIN else "other"
    return "pressure"


def chains(engs, G, p_):
    for e in engs: e["chain"] = False
    by = {}
    for e in engs:
        if e["subtype"] == "other" or e["struct_end"] not in (2, 4): continue
        if not p_["CHAIN_TRANS"] and e["pair_end"] == 1: continue
        by.setdefault((e["po"], e["team"]), {}).setdefault(e["pi"], []).append(e)
    for pm in by.values():
        run, prev = [], None
        for pi in sorted(pm):
            p = G["pp"][pi]
            if run and prev is not None and p["t0"] - prev > CHAIN_GAP_S: _close(run); run = []
            run.append(pm[pi]); prev = p["t1"]
            if p.get("adv", 0) >= FASTBREAK_M and p.get("ahead_end", 99) < FASTBREAK_DEF: _close(run); run, prev = [], None
        _close(run)


def _close(run):
    if len(run) >= 2:
        for es in run:
            for e in es: e["chain"] = True
