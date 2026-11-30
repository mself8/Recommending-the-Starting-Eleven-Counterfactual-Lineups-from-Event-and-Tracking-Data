"""Step 2: attempts and outcome labels + second part of step 3: the players on the pitch for each attempt.

Attempt = a segment in which the same team continues the same attacking phase without a break. It ends as soon as the period, the team in possession, the phase or the team possession number (tpid) changes.
  The team in possession and the team possessions come from the player possessions built from the Bepro events (frames_v3). Dead-ball frames (ballout etc.) have no team in possession, so they break an attempt.
  A team possession ends at the frame where the team's last player possession ends (G1 check, condition 1: frames in which the ball travels after it was lost, before an opponent touches it, are not our possession).
Outcome categories; the first rule from the top that matches applies:
  1. a shot by the team within the attempt (Bepro shot, penalty kicks included)               → success (all phases; shots during build-up are rare and counted separately)
  2. an own goal by an opponent player within the attempt (Bepro ownGoal)                     → success (end_reason own_goal_for)
  3. next frame: same team, same team possession, different phase (ball kept)                 → phase table PHASE_NEXT (set play: failure, since it ended without a shot)
  4. next frame: opponent's ball (directly, without a dead ball)                              → failure (turnover; restart_theirs if the next possession is a set play: our foul, offside etc.)
  5. after a dead ball the next possession is ours                                            → interrupted (failure for the set-play phase)
  6. after a dead ball the next possession is the opponent's                                  → failure (restart_theirs: ball out, our foul, offside)
  7. no further possession in that period                                                     → unknown (period_end)
Phase table (the phase changes while the ball is kept): build-up→create/finish success, create→finish success, create→build-up recycled, finish→build-up/create recycled,
  transition→finish success, transition→build-up/create settled, set play→any phase failure, build-up/create/finish→transition or set play unknown (not defined; counted by end_reason).
Brief opponent touch flag (does not change the default outcome): for an attempt that ended in a turnover, if the opponent's team possession has a single player possession, no successful pass and lasts under 2 s, and the ball then comes straight back to us (the attempting team),
  brief_loss = True (back_to_us = how the ball came back: open_play, dead_ball or the restart type). E.g. a clearance that goes out for our corner kick. The flag allows these attempts to be counted as interrupted instead.
Variants: --variant raw (default: the classifier output as it is) · smooth (option: lablib.smooth, λ from check/lambda.json)
  · merge (option: within the same team possession, a segment shorter than 1 s is merged into the previous segment; into the next one if it is the first segment of the possession)
  · clear (refined definition, built on the smoothed version): the team possession changes only when a team clearly has the ball (clear_possessions; 2 or more ball touches or 2 s or more; a set-play restart is always clear).
Players on the pitch: the players in lineups with on ≤ time < off at the start time of the attempt (period, t_start).
  on_pitch_team, on_pitch_opp = canonical player_id of the earlier pipeline (−1 for players that could not be matched), on_pitch_team_api, on_pitch_opp_api = v2 IDs (same order).
Output: <DATA_ROOT>/pipe/labels/attempts.parquet (smooth, merge, clear: attempts_<variant>.parquet)
python attempts.py [--variant raw|smooth|merge|clear] [--workers 16] [--games ...]
"""
import repo_paths as RP_
import sys; sys.path.insert(0, f"{RP_.REPO}/pipe/ingest26/labels_main")
import argparse, json, os, time, warnings
import numpy as np, pandas as pd
from multiprocessing import Pool
import lablib as LB

OUT = LB.OUT; RAW = LB.RAW
BU, CR, FIN, TR, SP = range(5)
PHASE_NEXT = {(BU, CR): "success", (BU, FIN): "success", (CR, FIN): "success", (CR, BU): "recycled", (FIN, BU): "recycled", (FIN, CR): "recycled",
              (TR, FIN): "success", (TR, BU): "settled", (TR, CR): "settled"}
ONBALL = {"pass", "passReceived", "cross", "crossReceived", "shot", "takeOn", "tackle", "interception", "recovery", "clearance", "aerialClearance", "block", "duel", "save",
          "setPiece", "turnoverWon", "turnoverLost", "ballReceived", "stepIn", "mistake", "offside", "foul", "ownGoal"}
SPN = {1: "throw_in", 2: "free_kick", 3: "corner", 4: "goal_kick", 5: "penalty", 9: "other_sp"}
TOUCH = {"passReceived", "ballReceived", "crossReceived", "recovery", "interception", "turnoverWon", "stepIn", "pass", "cross", "shot", "clearance", "aerialClearance",
         "takeOn", "setPiece", "turnoverLost"}                                   # events that create a player possession (same as load.TOUCH of the earlier pipeline)
CLEAR_TOUCH, CLEAR_SEC = 2, 2.0     # clear variant: 2 or more ball touches, or holding the ball for 2 s or more, = 'clear possession'
VARIANT = "raw"; LAM = None; LINEUPS = None


def events(lg, season, gid):
    ev = json.load(open(f"{RAW}/{lg}/{season}/match/{gid}/event_data.json"))["data"]; rows = []
    for e in ev:
        kinds = [x["event_type"] for x in e["events"]]
        if not set(kinds) & ONBALL: continue
        pr = {x["event_type"]: (x.get("property") or {}) for x in e["events"]}
        po = int(e["period_order"]); sp = pr.get("setPiece", {}).get("type")
        desc = "+".join(k + (":" + str(pr[k]["outcome"]) if pr[k].get("outcome") in ("success", "fail") else "") + (":" + pr[k]["type"] if k in ("setPiece", "foul") and pr[k].get("type") else "") for k in kinds if k in ONBALL)
        rows.append(dict(period=po + 1, t=e["event_time"] / 1000 - (LB.P2_START if po >= 1 else 0.0), team=int(e["team_id"]) if e.get("team_id") else -1,
                         pid=int(e["player_id"]) if e.get("player_id") else -1, shot="shot" in kinds, goal=pr.get("shot", {}).get("outcome") == "goal",
                         xg=pr.get("shot", {}).get("xg"), pen=sp == "penaltyKick", own_goal="ownGoal" in kinds, offside="offside" in kinds,
                         foul=pr.get("foul", {}).get("type") if "foul" in kinds else None, sp=sp, desc=desc, touch=bool(set(kinds) & TOUCH)))
    E = pd.DataFrame(rows)
    return E.sort_values(["period", "t"], kind="stable").reset_index(drop=True) if len(E) else E


def nearest_frame(per, t, p, q, tol=0.5):
    idx = np.flatnonzero(per == p)
    if not len(idx): return -1
    k = np.clip(np.searchsorted(t[idx], q), 1, len(idx) - 1)
    k = k - 1 if abs(t[idx][k - 1] - q) <= abs(t[idx][k] - q) else k
    return int(idx[k]) if abs(t[idx][k] - q) <= tol else -1


D_MERGE = 1.0   # merge variant: segments shorter than this many seconds are merged into the previous segment


def labels_for(season, gid, FR, P):
    if VARIANT == "raw": return FR.lab.to_numpy()
    if VARIANT == "merge":
        import select_merge as SM
        lab = FR.lab.to_numpy().copy(); tp = FR.tpid.to_numpy().astype(np.int64); team = FR.team.to_numpy()
        lab = SM.merge_short(lab, np.where(team > 0, tp, -1), FR.t.to_numpy(), D_MERGE); lab[team <= 0] = -1
        return lab
    pr = np.load(f"{OUT}/prob/{season}/{gid}.npy"); tag = LB.model_of(season, gid)[0]
    team = FR.team.to_numpy(); tp = FR.tpid.to_numpy().astype(np.int64)
    lp = LB.L.lp_game(pr, LB.bias_of(tag), P, team); lab = LB.smooth(lp, tp, LAM); lab[team <= 0] = -1
    return lab


def clear_possessions(FR, P, E, spmap):
    """clear variant: the team possession changes only when a team clearly has the ball.
    A team possession (tpid) is 'clear' if it starts with a set-play restart, contains a shot, has CLEAR_TOUCH or more ball touches by that team, or the team's player possessions last CLEAR_SEC s or more.
    While the ball stays alive (possessions that follow each other without a dead ball), an opponent possession that is not clear is given to the team of the previous possession (a single clearance, a blocked ball that runs loose, etc.).
    Returns: team, possession number, flag of the reassigned frames."""
    team0 = FR.team.to_numpy(); tp0 = FR.tpid.to_numpy().astype(np.int64); per = FR.period.to_numpy(); t = FR.t.to_numpy(); n = len(FR)
    team2, tp2, reas = team0.copy(), tp0.copy(), np.zeros(n, bool)
    idx = np.flatnonzero(tp0 > 0)
    if not len(idx): return team2, tp2, reas
    cut = np.r_[True, (tp0[idx][1:] != tp0[idx][:-1]) | (np.diff(idx) != 1)]
    bs = idx[cut]; be = np.r_[idx[np.flatnonzero(cut)[1:] - 1], idx[-1]]
    P_tp = tp0[np.clip(P.f0.to_numpy(), 0, n - 1)]; Pt = P.team.to_numpy()
    Et = E.t.to_numpy() if len(E) else np.zeros(0); Ep = E.period.to_numpy() if len(E) else np.zeros(0)
    Etm = E.team.to_numpy() if len(E) else np.zeros(0); Eto = E.touch.to_numpy() if len(E) else np.zeros(0, bool); Esh = E.shot.to_numpy() if len(E) else np.zeros(0, bool)
    cur_team, cur_id, prev_end = None, None, -10
    for a, b in zip(bs, be):
        T = int(team0[a]); k = int(tp0[a])
        own = (P_tp == k) & (Pt == T)
        if own.any():
            f0s = P.f0.to_numpy()[own]; f1s = P.f1.to_numpy()[own]; i0 = int(P.i.to_numpy()[own][np.argmin(f0s)])
            held = t[min(int(f1s.max()), n - 1)] - t[int(f0s.min())] + 0.1; sp = bool(spmap.get(i0, 0))
        else: held, sp = 0.0, False
        inb = (Etm == T) & (Ep == per[a]) & (Et >= t[a] - 0.05) & (Et <= t[b] + 0.05)
        ntouch = int(np.sum(Eto & inb)); shot = bool(np.any(Esh & inb))
        clear = sp or shot or ntouch >= CLEAR_TOUCH or held >= CLEAR_SEC
        if a != prev_end + 1 or (a > 0 and per[a] != per[a - 1]): cur_team = None     # start afresh after a dead ball or a change of period
        if cur_team is None or T == cur_team or clear:
            if cur_team is None or T != cur_team: cur_team, cur_id = T, k
            team2[a:b + 1] = cur_team; tp2[a:b + 1] = cur_id
        else:
            team2[a:b + 1] = cur_team; tp2[a:b + 1] = cur_id; reas[a:b + 1] = True
        prev_end = b
    return team2, tp2, reas


def end_at_last_touch(team_b, tp_b, P):
    """A team possession ends at the frame where the team's last player possession ends (G1 check, condition 1: the time after the ball is lost and before an opponent touches it is not our possession).
    Frames after the last player possession (ball in flight etc.) have no team in possession (−1)."""
    n = len(team_b); team_a = team_b.copy()
    P_tp = tp_b[np.clip(P.f0.to_numpy(), 0, n - 1)]; P_team = team_b[np.clip(P.f0.to_numpy(), 0, n - 1)]
    own = (P.team.to_numpy() == P_team) & (P_tp > 0)
    last = pd.Series(P.f1.to_numpy()[own]).groupby(P_tp[own]).max().to_dict()
    idx = np.flatnonzero(tp_b > 0)
    lf = np.array([last.get(int(k), n) for k in tp_b[idx]])
    team_a[idx[idx > lf]] = -1
    return team_a


def build(task):
    lg, season, gid = task
    warnings.filterwarnings("ignore")
    try:
        FR = pd.read_parquet(f"{OUT}/frames/{season}/{gid}.parquet"); P = pd.read_parquet(f"{OUT}/pp/{season}/{gid}.parquet")
        S0 = pd.read_parquet(f"{OUT}/phase/{season}/{gid}.parquet", columns=["label_model", "label_fold"]).head(1)
        E = events(lg, season, gid)
        spmap = dict(zip(P.i.to_numpy(), np.where(P.setpiece.to_numpy(), P.sp_type.to_numpy(), 0)))
        if VARIANT == "clear":                                                 # smoothed version + clear possessions
            team_b, tp_b, reas = clear_possessions(FR, P, E, spmap)
            tag = LB.model_of(season, gid)[0]
            lp = LB.L.lp_game(np.load(f"{OUT}/prob/{season}/{gid}.npy"), LB.bias_of(tag), P, team_b); lp[reas] = 0.0     # reassigned frames carry no evidence (the previous label continues)
            lab = LB.smooth(lp, np.where(team_b > 0, tp_b, -1), LAM); lab[team_b <= 0] = -1
        else:
            lab = labels_for(season, gid, FR, P); team_b = FR.team.to_numpy(); tp_b = FR.tpid.to_numpy().astype(np.int64)
        team = end_at_last_touch(team_b, tp_b, P); lab = np.where(team > 0, lab, -1).astype(np.int8)
        per = FR.period.to_numpy(); t = FR.t.to_numpy(); tp = np.where(team > 0, tp_b, -1); ppi = FR.ppi.to_numpy(); n = len(FR)
        brk = np.r_[True, (lab[1:] != lab[:-1]) | (team[1:] != team[:-1]) | (per[1:] != per[:-1]) | (tp[1:] != tp[:-1])]
        st = np.flatnonzero(brk); en = np.r_[st[1:], n] - 1
        keep = (lab[st] >= 0) & (team[st] > 0); A, B = st[keep], en[keep]
        run = np.full(n, -1, np.int32)
        for k, (a, b) in enumerate(zip(A, B)): run[a:b + 1] = k
        K = len(A)
        nxtv = np.minimum.accumulate(np.where(team > 0, np.arange(n), n)[::-1])[::-1]          # first frame from i on that has a team in possession
        pf0 = dict(zip(P.i.to_numpy(), P.f0.to_numpy()))
        tp_first = {int(k): int(v) for k, v in pd.Series(np.arange(n)[tp > 0]).groupby(tp[tp > 0]).min().items()}   # first frame of each team possession
        def sp_at(f):                                                       # set-play type if the player possession that starts at frame f is a set play
            i = int(ppi[f]); return SPN.get(int(spmap.get(i, 0))) if i >= 0 and pf0.get(i) == f and spmap.get(i, 0) else None
        # per team possession: length, number of player possessions, whether it has a successful pass (for the brief opponent touch flag)
        tpv = tp[tp > 0]; idx_tp = np.arange(n)[tp > 0]
        tp_last = {int(k): int(v) for k, v in pd.Series(idx_tp).groupby(tpv).max().items()}
        P_tp = tp[np.clip(P.f0.to_numpy(), 0, n - 1)]
        tp_npp = pd.Series(1, index=P_tp).groupby(level=0).sum().to_dict()
        tp_pass = pd.Series(((P.end == "pass") & (P.pass_ok == True)).to_numpy(), index=P_tp).groupby(level=0).any().to_dict()
        lu = LINEUPS.get(gid); G = GAMES.loc[gid]
        home, away = int(G.home_team_id), int(G.away_team_id)
        # attach shots and own goals to the attempts
        shots = np.zeros(K, np.int16); goals = np.zeros(K, np.int16); xg = np.zeros(K); ogf = np.zeros(K, bool); unmatched = 0; pens = np.zeros(K, np.int16)
        RT = team[A]; RP = per[A]; RTS = t[A]; RTE = t[B] + 0.1
        # for the last attempt of a possession also keep the end of the underlying possession (including the ball flight after the last touch): to attach shots whose frame lies in the cut-off tail
        vb = tp_b > 0; blk_last = pd.Series(np.arange(n)[vb]).groupby(tp_b[vb]).max().to_dict()
        last_run = np.r_[tp[A][1:] != tp[A][:-1], True] if K else np.zeros(0, bool)
        RTEb = np.where(last_run, np.maximum(RTE, np.array([t[blk_last.get(int(tp_b[a]), int(b))] + 0.1 for a, b in zip(A, B)]) if K else RTE), RTE)
        for e in E[E.shot | E.own_goal].itertuples():
            ben = e.team if e.shot else (away if e.team == home else home)          # an own goal counts for the other team
            f = nearest_frame(per, t, e.period, e.t); k = run[f] if f >= 0 and team[f] == ben else -1
            if k < 0 and f >= 0 and team_b[f] == ben:                              # shot frame after the last touch of that team's possession (e.g. no player possession of the shooter) → last attempt of that possession
                c = np.flatnonzero((RT == ben) & (RP == e.period) & (tp[A] == tp_b[f]) & (B <= f))
                if len(c): k = c[np.argmax(B[c])]
            if k < 0:                                                               # the latest attempt of that team that ended at most 3 s earlier, with no opponent attempt starting in between
                c = np.flatnonzero((RT == ben) & (RP == e.period) & (RTS <= e.t + 0.5) & ((RTE >= e.t - 3.0) | (RTEb >= e.t - 1.0)))
                if len(c):
                    k = c[np.argmax(RTEb[c])]
                    if ((RT != ben) & (RP == e.period) & (RTS >= RTE[k] - 0.05) & (RTS <= e.t)).any(): k = -1
            if k < 0: unmatched += 1; continue
            if e.shot: shots[k] += 1; goals[k] += int(e.goal); xg[k] += float(e.xg or 0); pens[k] += int(bool(e.pen))
            else: ogf[k] = True
        rows = []
        Et = E.t.to_numpy() if len(E) else np.zeros(0); Ep = E.period.to_numpy() if len(E) else np.zeros(0)
        for k in range(K):
            a, b = int(A[k]), int(B[k]); T = int(team[a]); p = int(lab[a]); po = int(per[a]); opp = away if T == home else home
            nxt_phase, nxt_team, restart, nb = -1, -1, None, b + 1
            if shots[k] > 0: out, why = "success", "shot"
            elif ogf[k]: out, why = "success", "own_goal_for"
            elif nb >= n or per[nb] != po:
                out, why = "unknown", "period_end"
            elif team[nb] == T and tp[nb] == tp[b]:
                nxt_phase, nxt_team = int(lab[nb]), T
                out = "failure" if p == SP else PHASE_NEXT.get((p, nxt_phase), "unknown")
                why = "phase_change" if out != "unknown" else ("to_transition" if nxt_phase == TR else "to_set_piece")
            else:
                m = int(nxtv[nb]) if nxtv[nb] < n else -1
                if m >= 0 and per[m] != po: m = -1
                if m < 0: out, why = "unknown", "period_end"
                else:
                    nxt_team = int(team[m]); nxt_phase = int(lab[m]); i = int(ppi[m])
                    sp_t = int(spmap.get(i, 0))
                    dead = bool((team_b[nb:m] <= 0).any())                       # a dead-ball frame lies in between (not just the ball-flight frames after the last touch)
                    restart = SPN.get(sp_t, "other_sp") if sp_t else ("dead_ball" if dead else None)
                    if nxt_team == T: out, why = ("failure" if p == SP else "interrupted"), ("restart_ours" if dead or sp_t else "new_possession")
                    else: out, why = "failure", ("restart_theirs" if dead or sp_t else "turnover")
            ops, onp, opa, back, brief = np.nan, -1, None, None, False
            if why == "turnover":                                              # did the opponent possession end after one brief touch, with the ball coming back to us?
                s2 = nb if team[nb] > 0 else int(nxtv[nb])
                k2 = int(tp[s2]); e2 = tp_last.get(k2, s2); ops = round(float(t[e2] - t[s2]) + 0.1, 3); onp = int(tp_npp.get(k2, 0)); opa = bool(tp_pass.get(k2, False))
                m2 = int(nxtv[e2 + 1]) if e2 + 1 < n and nxtv[e2 + 1] < n else -1
                if m2 >= 0 and per[m2] == po and team[m2] == T:
                    sp2 = sp_at(m2); back = sp2 if sp2 else ("dead_ball" if m2 > e2 + 1 else "open_play")
                brief = back is not None and onp <= 1 and not opa and ops < 2.0
            t0, t1 = float(t[a]), float(t[b]) + 0.1
            w = np.flatnonzero((Ep == po) & (Et >= t0 - 0.2) & (Et <= t1 + 0.3)) if len(E) else []
            last = next((E.desc.iat[j] for j in w[::-1] if E.team.iat[j] == T), None)
            j2 = np.flatnonzero((Ep == po) & (Et > t1 - 0.05) & (Et <= t1 + 30)) if len(E) else []
            nev = (("ours:" if E.team.iat[j2[0]] == T else "theirs:") + E.desc.iat[j2[0]]) if len(j2) else None
            # fouls and offsides near the end (from the team's side)
            wf = np.flatnonzero((Ep == po) & (Et >= t1 - 1.0) & (Et <= t1 + 3.0)) if len(E) else []
            fw = any(E.foul.iat[j] == "foulWon" and E.team.iat[j] == T for j in wf); fc = any(E.foul.iat[j] == "foul" and E.team.iat[j] == T for j in wf)
            off = any(E.offside.iat[j] and E.team.iat[j] == T for j in wf)
            rows.append(dict(match_id=gid, team_id=T, opp_id=opp, home=T == home, phase=LB.PH_KO[p], phase_code=p, period=po, t_start=round(t0, 3), t_end=round(t1, 3),
                             duration=round(t1 - t0, 3), f0=a, f1=b, poss_id=int(tp[a]), outcome=out, end_reason=why,
                             next_phase=LB.PH_KO[nxt_phase] if nxt_phase >= 0 else None, next_team=nxt_team, restart_type=restart,
                             foul_won=fw, foul_committed=fc, offside=off, n_shots=int(shots[k]), n_pen=int(pens[k]), n_goals=int(goals[k]), xg_bepro=round(float(xg[k]), 4),
                             start_restart=sp_at(a), poss_start=(sp_at(tp_first[int(tp[a])]) or "open_play") if int(tp[a]) in tp_first else None,
                             opp_poss_sec=ops, opp_poss_npp=onp, opp_poss_pass=opa, back_to_us=back, brief_loss=brief,
                             last_event=last, next_event=nev))
        D = pd.DataFrame(rows)
        D.insert(0, "attempt_id", (np.int64(gid) * 10000 + np.arange(len(D))).astype(np.int64))
        D.insert(2, "season", season); D.insert(3, "league", lg); D.insert(4, "date", G.date)
        D["label_model"] = S0.label_model.iloc[0]; D["label_fold"] = int(S0.label_fold.iloc[0])
        # players on the pitch
        ont, oft, onta, ofta = [], [], [], []
        if lu is not None:
            onk = lu.on_period.to_numpy() * 1e4 + lu.on_t.to_numpy(); offk = lu.off_period.to_numpy() * 1e4 + lu.off_t.to_numpy()
            tm = lu.team_id.to_numpy(); pid = lu.player_id.to_numpy(); pida = lu.api_pid.to_numpy(); gk = lu.is_gk.to_numpy()
            at = D.period.to_numpy() * 1e4 + D.t_start.to_numpy()
            M = (onk[None, :] <= at[:, None] + 1e-6) & (at[:, None] < offk[None, :] - 1e-6)
            for r, (T, O) in enumerate(zip(D.team_id.to_numpy(), D.opp_id.to_numpy())):
                mt, mo = M[r] & (tm == T), M[r] & (tm == O)
                ont.append(pid[mt].tolist()); oft.append(pid[mo].tolist()); onta.append(pida[mt].tolist()); ofta.append(pida[mo].tolist())
            D["gk_on_team"] = [int((M[r] & (tm == T) & gk).sum()) for r, T in enumerate(D.team_id.to_numpy())]
            D["gk_on_opp"] = [int((M[r] & (tm == O) & gk).sum()) for r, O in enumerate(D.opp_id.to_numpy())]
        else:
            ont = [[] for _ in range(len(D))]; oft = [[] for _ in range(len(D))]; onta = [[] for _ in range(len(D))]; ofta = [[] for _ in range(len(D))]
            D["gk_on_team"] = 0; D["gk_on_opp"] = 0
        D["on_pitch_team"] = ont; D["on_pitch_opp"] = oft; D["on_pitch_team_api"] = onta; D["on_pitch_opp_api"] = ofta
        D["n_on_team"] = [len(x) for x in ont]; D["n_on_opp"] = [len(x) for x in oft]
        return D, dict(match_id=gid, status="ok", attempts=len(D), shots=int(E.shot.sum()) if len(E) else 0, own_goals=int(E.own_goal.sum()) if len(E) else 0,
                       unmatched=unmatched, shots_matched=int(shots.sum()))
    except Exception as e:
        import traceback
        return None, dict(match_id=gid, status=f"error {type(e).__name__}: {e} {traceback.format_exc()[-500:]}"[:800])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--variant", default="raw", choices=["raw", "smooth", "merge", "clear"]); ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--games", default=""); ap.add_argument("--out", default=""); ap.add_argument("--root", default=""); a = ap.parse_args()
    VARIANT = a.variant
    if a.root: OUT = a.root
    if VARIANT in ("smooth", "clear"): LAM = float(json.load(open(f"{OUT}/check/lambda.json"))["lam"])
    st = pd.read_csv(f"{OUT}/phase_status{'_test' if a.root else ''}.csv"); st = st[st.status == "ok"]
    sfx = "_test" if a.root else ""
    GAMES = pd.read_parquet(f"{OUT}/games{sfx}.parquet").set_index("match_id")
    Lu = pd.read_parquet(f"{OUT}/lineups{sfx}.parquet"); LINEUPS = {g: d.reset_index(drop=True) for g, d in Lu.groupby("match_id")}
    tasks = [(r.league, int(r.season), int(r.match_id)) for r in st.itertuples()]
    if a.games: tasks = [x for x in tasks if x[2] in {int(v) for v in a.games.split(",")}]
    t0 = time.time()
    with Pool(min(a.workers, 16)) as p: R = p.map(build, tasks, chunksize=2)
    D = pd.concat([r[0] for r in R if r[0] is not None], ignore_index=True); S = pd.DataFrame([r[1] for r in R])
    name = {"raw": "attempts", "smooth": "attempts_smooth", "merge": "attempts_merge", "clear": "attempts_clear"}[VARIANT]
    path = a.out or (f"{OUT}/{name}{'_test' if a.games else ''}.parquet")
    D.to_parquet(path, index=False); S.to_csv(path.replace(".parquet", "_status.csv"), index=False)
    print(f"{name} · 경기 {D.match_id.nunique()} · 시도 {len(D):,} · 오류 {int((S.status != 'ok').sum())} · 슈팅 {int(S.shots.sum())} 중 못 붙인 것 {int(S.unmatched.sum())} · λ {LAM} · {time.time() - t0:.0f}s")
    for r in S[S.status != "ok"].head(3).itertuples(): print(r.match_id, r.status)
    print(pd.crosstab(D.phase, D.outcome, margins=True).to_string())
