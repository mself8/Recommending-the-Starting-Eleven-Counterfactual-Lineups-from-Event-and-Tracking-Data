"""Compute the numbers of the G1 check list. Result tables go to <DATA_ROOT>/pipe/labels/check/g1_*.csv, the summary to standard output.
python report_g1.py [--items 1,2,3,4,7,8,9,10,11] [--variant raw|smooth]
"""
import repo_paths as RP
import sys; sys.path.insert(0, f"{RP.REPO}/pipe/labels")
import argparse, json, os
import numpy as np, pandas as pd
from multiprocessing import Pool
import lablib as LB
L = LB.L
OUT = LB.OUT; CK = f"{OUT}/check"; os.makedirs(CK, exist_ok=True)
KO = list(LB.PH_KO); SC_REF = {"빌드업": 32.0, "창출": 58.2, "마무리": 39.5, "전환": 47.5, "세트피스": 4.8}
pd.set_option("display.width", 250)


def att_name(v): return {"raw": "attempts", "smooth": "attempts_smooth", "merge": "attempts_merge", "clear": "attempts_clear"}[v]


def item1():
    st = pd.read_csv(f"{OUT}/phase_status.csv"); ok = st[st.status == "ok"].copy()
    al = set(L.G24)
    exp = np.where((ok.season == 2024) & ok.match_id.isin(al), "y24_cv", np.where(ok.season.isin([2024, 2025]), "y24", "y2425"))
    got = np.where(ok.label_fold >= 0, ok.label_model + "_cv", ok.label_model)
    fold_ok = np.where(ok.label_fold >= 0, ok.label_fold == ok.match_id.map(LB.FOLD24).fillna(-9), True)
    ok["expected"] = exp; ok["got"] = got; ok["pass"] = (exp == got) & fold_ok
    T = ok.groupby(["season", "league", "got"]).size().unstack(fill_value=0)
    print("[1] 라벨 출처(경기 수)\n" + T.to_string()); print("    규칙과 다른 경기", int((~ok["pass"]).sum()))
    ok[["league", "season", "match_id", "label_model", "label_fold", "expected", "got", "pass"]].to_csv(f"{CK}/g1_1_label_source.csv", index=False)


def counts_tm(D):
    c = D.groupby(["match_id", "team_id", "phase"]).size().unstack(fill_value=0).reindex(columns=KO, fill_value=0)
    return c


def item2(v):
    D = pd.read_parquet(f"{OUT}/{att_name(v)}.parquet", columns=["match_id", "season", "league", "team_id", "phase", "duration", "poss_id"])
    c = counts_tm(D).reset_index(); meta = D.drop_duplicates("match_id").set_index("match_id")[["season", "league"]]
    c = c.join(meta, on="match_id")
    T = c.groupby(["season", "league"])[KO].mean().round(1).reset_index().astype({"season": str})
    T = pd.concat([T, pd.DataFrame([dict(season="스킬코너", league="2024 정렬", **SC_REF)])], ignore_index=True).set_index(["season", "league"])
    print(f"[2] 팀-경기당 시도 수 ({v})\n" + T.to_string())
    S = pd.read_csv(f"{CK}/sc_counts_aligned.csv")
    m = c.merge(S, on=["match_id", "team_id"], how="inner")
    rows = []
    for k, ph in enumerate(KO):
        a, b = m[ph].to_numpy(float), m[f"inst_{k}"].to_numpy(float)
        rows.append(dict(phase=ph, ours=round(a.mean(), 1), sc=round(b.mean(), 1), ratio=round(a.mean() / b.mean(), 2), corr=round(float(np.corrcoef(a, b)[0, 1]), 2),
                         per_game_ratio_med=round(float(np.median(a / np.maximum(b, 1))), 2)))
    R = pd.DataFrame(rows); print(f"    정렬 {m.match_id.nunique()}경기 팀-경기 {len(m)} 같은 경기 대조\n" + R.to_string(index=False))
    poss = D.groupby(["match_id", "team_id"]).poss_id.nunique().rename("our_attempt_poss").reset_index().merge(S[["match_id", "team_id", "sc_poss", "our_poss"]], on=["match_id", "team_id"])
    print(f"    팀 소유 수(팀-경기당): 스킬코너 {poss.sc_poss.mean():.1f} · 우리 {poss.our_poss.mean():.1f} (비율 {poss.our_poss.mean() / poss.sc_poss.mean():.2f})")
    T.to_csv(f"{CK}/g1_2_counts_{v}.csv"); R.to_csv(f"{CK}/g1_2_aligned_{v}.csv", index=False)
    return T, R, poss


def item2b():
    """Check of step 1: number of phase segments (phase files, default labels) per team-match. Unlike attempts, they are not broken at changes of the team possession number."""
    st = pd.read_csv(f"{OUT}/phase_status.csv"); st = st[st.status == "ok"]; rows = []
    for r in st.itertuples():
        S = pd.read_parquet(f"{OUT}/phase/{r.season}/{r.match_id}.parquet", columns=["team_id", "phase"])
        c = S.groupby(["team_id", "phase"]).size().unstack(fill_value=0).reindex(columns=KO, fill_value=0)
        for t, x in c.iterrows(): rows.append(dict(match_id=r.match_id, season=r.season, league=r.league, team_id=t, **x.to_dict()))
    D = pd.DataFrame(rows); T = D.groupby(["season", "league"])[KO].mean().round(1).reset_index().astype({"season": str})
    T = pd.concat([T, pd.DataFrame([dict(season="스킬코너", league="2024 정렬", **SC_REF)])], ignore_index=True).set_index(["season", "league"])
    print("[2b] 페이즈 구간 수(팀-경기당, 기본 라벨)\n" + T.to_string()); T.to_csv(f"{CK}/g1_2b_segments.csv")


def item3(v):
    D = pd.read_parquet(f"{OUT}/{att_name(v)}.parquet", columns=["phase", "duration", "outcome", "end_reason", "n_shots"])
    rows = []
    for ph in KO + ["전체"]:
        d = D if ph == "전체" else D[D.phase == ph]; s = d.duration < 1.0
        q = d.duration.quantile([.1, .25, .5, .75, .9]).round(1).to_list()
        rows.append(dict(phase=ph, n=len(d), q10=q[0], q25=q[1], q50=q[2], q75=q[3], q90=q[4], lt1s=round(float(s.mean()), 3),
                         lt1s_success_by_phase_change=round(float(((d.outcome == "success") & (d.end_reason == "phase_change"))[s].mean()), 3),
                         lt1s_outcome=d[s].outcome.value_counts(normalize=True).round(3).to_dict()))
    R = pd.DataFrame(rows); print(f"[3] 시도 길이(초) ({v})\n" + R.drop(columns="lt1s_outcome").to_string(index=False))
    R.to_csv(f"{CK}/g1_3_duration_{v}.csv", index=False); return R


def item4(v):
    D = pd.read_parquet(f"{OUT}/{att_name(v)}.parquet", columns=["season", "league", "phase", "outcome"])
    cats = ["success", "failure", "interrupted", "settled", "recycled", "unknown"]
    T = pd.crosstab([D.phase, D.league, D.season], D.outcome, normalize="index").reindex(columns=cats, fill_value=0).round(3)
    N = D.groupby(["phase", "league", "season"]).size().rename("n")
    T = T.join(N); print(f"[4] 결과 범주 비율 ({v})\n" + T.to_string())
    flags = []
    for (ph, lg), d in T.groupby(level=[0, 1]):
        for c in cats:
            x = d[c].to_numpy()
            if x.max() - x.min() > 0.05: flags.append(dict(phase=ph, league=lg, category=c, by_season=dict(zip(d.index.get_level_values(2), x.round(3)))))
    F = pd.DataFrame(flags); print(f"    시즌 사이 5%p 넘게 다른 칸 {len(F)}"); print(F.to_string(index=False) if len(F) else "")
    # success rate (success / (success + failure))
    sf = D[D.outcome.isin(["success", "failure"])]
    SR = sf.assign(s=sf.outcome == "success").groupby(["phase", "league", "season"]).s.mean().unstack().round(3)
    print("    성공률 = 성공/(성공+실패)\n" + SR.to_string())
    T.to_csv(f"{CK}/g1_4_outcomes_{v}.csv"); F.to_csv(f"{CK}/g1_4_flags_{v}.csv", index=False); SR.to_csv(f"{CK}/g1_4_success_rate_{v}.csv")
    return T, F, SR


def item_x(v):
    """Counts of edge cases of the definition: end reason × outcome, shots during build-up, own goals, set plays that ended with the ball kept, missing team terms on the 2024 opening day."""
    D = pd.read_parquet(f"{OUT}/{att_name(v)}.parquet", columns=["phase", "outcome", "end_reason", "n_shots", "restart_type", "next_team", "team_id"])
    T = pd.crosstab([D.phase, D.end_reason], D.outcome); print(f"[x] 끝난 이유 × 결과 ({v})\n" + T.to_string())
    print("    빌드업 중 슈팅(success)", int(((D.phase == "빌드업") & (D.end_reason == "shot")).sum()), "· 자책골로 success", int((D.end_reason == "own_goal_for").sum()))
    sp = D[(D.phase == "세트피스") & (D.outcome == "failure")]
    print("    세트피스 failure 중 공을 지킨 채 끝남(페이즈 바뀜·우리 재시작·새 소유)", int(sp.end_reason.isin(["phase_change", "restart_ours", "new_possession"]).sum()), "/", len(sp))
    T.to_csv(f"{CK}/g1_x_end_reason_{v}.csv")


def item_lost(v):
    """Check of G1 condition 1: among the attempts that became success through phase_change, the share whose last event is a failure or a ball loss, and the share of those whose next attempt failed without any event of ours (same definition as the separate g1_check rigour check)."""
    D = pd.read_parquet(f"{OUT}/{att_name(v)}.parquet", columns=["attempt_id", "match_id", "team_id", "outcome", "end_reason", "last_event"]).sort_values("attempt_id").reset_index(drop=True)
    nx = D.shift(-1); same = (nx.match_id == D.match_id) & (nx.team_id == D.team_id)
    empty_fail = same & nx.last_event.isna() & (nx.outcome == "failure")
    ps = (D.outcome == "success") & (D.end_reason == "phase_change")
    lost = D.last_event.fillna("").str.contains("fail|turnoverLost")
    sf = D.outcome.isin(["success", "failure"]).sum()
    a = float((ps & lost).sum() / max(ps.sum(), 1)); b = float((ps & lost & empty_fail).sum() / max((ps & lost).sum(), 1)); c = float((ps & ~lost & empty_fail).sum() / max((ps & ~lost).sum(), 1))
    print(f"[조건1] ({v}) phase_change success 중 마지막 이벤트가 실패·공 잃음 {a:.3f} · 그중 다음 시도가 우리 이벤트 없이 실패 {b:.3f} · 대조(표시 없는 success) {c:.3f} · 확실한 오류(둘 다) 학습 시도의 {float((ps & lost & empty_fail).sum() / max(sf, 1)):.4f}")


def item6(v, k=20, seed=0):
    """List for sample inspection: 20 attempts per phase × outcome (random, seed 0). The event flow is shown with show_attempt.py <attempt_id>."""
    D = pd.read_parquet(f"{OUT}/{att_name(v)}.parquet", columns=["attempt_id", "match_id", "season", "league", "team_id", "phase", "period", "t_start", "t_end", "outcome",
                                                               "end_reason", "next_phase", "restart_type", "foul_won", "foul_committed", "offside", "n_shots", "brief_loss", "last_event", "next_event"])
    S = D.groupby(["phase", "outcome"], group_keys=False).apply(lambda d: d.sample(min(k, len(d)), random_state=seed))
    S.to_csv(f"{CK}/g1_6_samples_{v}.csv", index=False); print(f"[6] 표본 {len(S)}개 → check/g1_6_samples_{v}.csv (python show_attempt.py <attempt_id>)")


def item7(v):
    D = pd.read_parquet(f"{OUT}/{att_name(v)}.parquet", columns=["attempt_id", "match_id", "team_id", "opp_id", "period", "t_start", "on_pitch_team", "on_pitch_opp",
                                                               "on_pitch_team_api", "on_pitch_opp_api", "n_on_team", "n_on_opp", "gk_on_team", "gk_on_opp"])
    Lu = pd.read_parquet(f"{OUT}/lineups.parquet")
    print(f"[7] 경기장 선수 ({v}) · 시도 {len(D):,}")
    print("    우리 팀 인원 분포", D.n_on_team.value_counts().sort_index().to_dict(), "· 상대", D.n_on_opp.value_counts().sort_index().to_dict())
    print("    골키퍼 수(우리)", D.gk_on_team.value_counts().sort_index().to_dict(), "· (상대)", D.gk_on_opp.value_counts().sort_index().to_dict())
    # expected head count = 11 − players of that team sent off before that time (independent code path: counted directly from the dismissal table)
    R = Lu[Lu.off_reason == "red"][["match_id", "team_id", "off_period", "off_t"]]
    key = D.period.to_numpy() * 1e4 + D.t_start.to_numpy(); exp_t = np.full(len(D), 11); exp_o = np.full(len(D), 11)
    for r in R.itertuples():
        k = r.off_period * 1e4 + r.off_t; after = (D.match_id.to_numpy() == r.match_id) & (key >= k)
        exp_t -= (after & (D.team_id.to_numpy() == r.team_id)); exp_o -= (after & (D.opp_id.to_numpy() == r.team_id))
    bad_t = D.n_on_team.to_numpy() != exp_t; bad_o = D.n_on_opp.to_numpy() != exp_o
    print(f"    11 초과 {int((D.n_on_team > 11).sum() + (D.n_on_opp > 11).sum())} · 기대 인원(11 − 퇴장)과 다름: 우리 {int(bad_t.sum())} · 상대 {int(bad_o.sum())} · 퇴장 뒤 시도 {int((exp_t < 11).sum())}")
    # recheck the lineup time condition (all attempts, exploded and joined with the lineups)
    X = pd.concat([D[["attempt_id", "match_id", "period", "t_start", c]].explode(c).rename(columns={c: "api_pid"}) for c in ("on_pitch_team_api", "on_pitch_opp_api")])
    X = X.dropna(subset=["api_pid"]).astype({"api_pid": np.int64}).merge(Lu[["match_id", "api_pid", "on_period", "on_t", "off_period", "off_t"]], on=["match_id", "api_pid"], how="left")
    at = X.period * 1e4 + X.t_start; onk = X.on_period * 1e4 + X.on_t; offk = X.off_period * 1e4 + X.off_t
    viol = int((~((onk <= at + 1e-6) & (at < offk - 1e-6))).sum()); miss = int(X.on_period.isna().sum())
    print(f"    선수-시도 {len(X):,}행에서 on ≤ 시각 < off 위반 {viol} · 명단에 없는 선수 {miss}")
    neg = int(sum((np.asarray(x) < 0).sum() for x in D.on_pitch_team) + sum((np.asarray(x) < 0).sum() for x in D.on_pitch_opp))
    print(f"    정규 ID 를 못 이은 선수-시도 {neg} · 명단 행 중 정규 ID 없음 {int((Lu.player_id < 0).sum())}/{len(Lu)}")
    bad = D[bad_t | bad_o][["attempt_id", "match_id", "team_id", "period", "t_start", "n_on_team", "n_on_opp"]].assign(exp_team=exp_t[bad_t | bad_o], exp_opp=exp_o[bad_t | bad_o])
    bad.to_csv(f"{CK}/g1_7_onpitch_mismatch_{v}.csv", index=False)
    return bad


ACT = {"pass", "passReceived", "cross", "crossReceived", "shot", "takeOn", "tackle", "interception", "recovery", "clearance", "aerialClearance", "block", "duel", "save",
       "setPiece", "turnoverWon", "turnoverLost", "ballReceived", "stepIn", "mistake", "offside", "foul", "ownGoal"}


def _sub_game(args):
    lg, season, gid, lu = args
    ev = json.load(open(f"{LB.RAW}/{lg}/{season}/match/{gid}/event_data.json"))["data"]; I = {int(r.api_pid): r for r in lu.itertuples()}; out = []
    for e in ev:
        if not e.get("player_id"): continue
        ks = {x["event_type"] for x in e["events"]} & ACT
        if not ks: continue
        pid = int(e["player_id"]); po = int(e["period_order"]) + 1; t = e["event_time"] / 1000 - (LB.P2_START if po == 2 else 0)
        r = I.get(pid)
        if r is None: out.append((gid, pid, po, t, "not_in_lineups", "+".join(sorted(ks)))); continue
        if (po, t) < (r.on_period, r.on_t - 2.0): out.append((gid, pid, po, t, "before_on", "+".join(sorted(ks))))
        elif (po, t) > (r.off_period, r.off_t + 2.0): out.append((gid, pid, po, t, "after_off_" + r.off_reason, "+".join(sorted(ks))))
    return out


def item8():
    G = pd.read_parquet(f"{OUT}/games.parquet"); Lu = pd.read_parquet(f"{OUT}/lineups.parquet"); LG = {g: d for g, d in Lu.groupby("match_id")}
    tasks = [(r.league, int(r.season), int(r.match_id), LG.get(r.match_id, Lu.iloc[:0])) for r in G.itertuples()]
    with Pool(8) as p: R = p.map(_sub_game, tasks, chunksize=8)
    V = pd.DataFrame([x for r in R for x in r], columns=["match_id", "player_id", "period", "t", "kind", "events"])
    print(f"[8] 교체 시각 일관성: 경기 {len(G)} · 온볼 행동이 출전 구간 밖(±2초 여유)인 경우", V.kind.value_counts().to_dict())
    print("    관련 경기 수", V.groupby("kind").match_id.nunique().to_dict())
    V.to_csv(f"{CK}/g1_8_sub_violations.csv", index=False); return V


def item9(v, n=50, seed=0):
    import team_terms as TTm
    TT = pd.read_parquet(f"{OUT}/{ {'raw': 'team_terms', 'smooth': 'team_terms_smooth', 'merge': 'team_terms_merge', 'clear': 'team_terms_clear'}[v] }.parquet")
    A = pd.read_parquet(f"{OUT}/{att_name(v)}.parquet", columns=["match_id", "date", "league", "team_id", "opp_id", "phase_code", "outcome"])
    A = A[A.outcome.isin(["success", "failure"])].assign(y=lambda d: (d.outcome == "success").astype(float), d=lambda d: pd.to_datetime(d.date))
    S = TT[TT.has_tracking].sample(n, random_state=seed); diffs = []
    for r in S.itertuples():
        D0 = pd.Timestamp(r.date)
        for k, en in enumerate(TTm.EN):
            pl = A[(A.league == r.league) & (A.phase_code == k) & (A.d < D0)]
            if not len(pl): pl = A[(A.phase_code == k) & (A.d < D0)]
            mu = pl.y.mean() if len(pl) else np.nan
            o = A[(A.team_id == r.team_id) & (A.phase_code == k) & (A.d < D0)]; w = 0.5 ** ((D0 - o.d).dt.days.to_numpy() / TTm.HALF)       # weights per single attempt (independent code path)
            sr = (np.sum(w * o.y) + TTm.N0 * mu) / (np.sum(w) + TTm.N0)
            q = A[(A.opp_id == r.opp_id) & (A.phase_code == k) & (A.d < D0)]; wq = 0.5 ** ((D0 - q.d).dt.days.to_numpy() / TTm.HALF)
            stp = (np.sum(wq * (1 - q.y)) + TTm.N0 * (1 - mu)) / (np.sum(wq) + TTm.N0)
            diffs.append(dict(match_id=r.match_id, team_id=r.team_id, phase=en, d_sr=abs(sr - getattr(r, f"sr_{en}")), d_stop=abs(stp - getattr(r, f"opp_stop_{en}"))))
    Dd = pd.DataFrame(diffs).fillna(0)
    print(f"[9] 팀 항 다시 계산({v}): {n} 팀-경기 · 최대 차 sr {Dd.d_sr.max():.2e} · opp_stop {Dd.d_stop.max():.2e}")
    # do the team terms of the target match stay the same when its outcomes are flipped?
    games = pd.read_parquet(f"{OUT}/games.parquet"); E, _, _ = TTm.elo_games(); pre = TTm.elo(E)
    att = pd.read_parquet(f"{OUT}/{att_name(v)}.parquet", columns=["match_id", "team_id", "opp_id", "phase_code", "outcome"])
    same = []
    for r in S.head(10).itertuples():
        a2 = att.copy(); m = a2.match_id == r.match_id
        a2.loc[m, "outcome"] = a2.loc[m, "outcome"].map({"success": "failure", "failure": "success"}).fillna(a2.loc[m, "outcome"])
        t1 = TTm.team_terms(att, games[games.match_id == r.match_id], pre); t2 = TTm.team_terms(a2, games[games.match_id == r.match_id], pre)
        cols = [c for c in t1.columns if c.startswith(("sr_", "opp_stop_"))]
        same.append(bool(np.allclose(t1[cols].to_numpy(float), t2[cols].to_numpy(float), equal_nan=True)))
    print(f"    대상 경기 결과 뒤집기: {len(same)}경기 중 팀 항이 그대로인 경기 {sum(same)}")
    Dd.to_csv(f"{CK}/g1_9_team_terms_recompute_{v}.csv", index=False)


def item10():
    import team_terms as TTm
    E, n_both, bad = TTm.elo_games(); pre = TTm.elo(E)
    # (a) pre-match values: recompute for 30 random matches from the matches before that date only
    rng = np.random.default_rng(0); pick = rng.choice(E.match_id.to_numpy(), 30, replace=False); dmax = 0.0
    for g in pick:
        d = E.loc[E.match_id == g, "date"].iloc[0]; sub = pd.concat([E[E.date < d], E[E.match_id == g]]); p2 = TTm.elo(sub)
        dmax = max(dmax, abs(p2[g][0] - pre[g][0]), abs(p2[g][1] - pre[g][1]))
    # (b) comparison with the earlier Elo script (one update per match, in match order): 2021–25
    G = pd.read_csv(f"{RP.LEGACY_ROOT}/vaep/output/games.csv"); G["d"] = pd.to_datetime(G.game_date, utc=True); G = G.sort_values(["d", "game_id"]).reset_index(drop=True)
    r, lg, old = {}, {}, {}
    for row in G.itertuples(index=False):
        h, a, c = row.home_team_id, row.away_team_id, row.competition_id
        for t in (h, a):
            if t not in r: r[t] = 1500.0 if not lg else np.mean([r[u] for u in r if lg.get(u) == c] or [1500.0])
            lg[t] = c
        old[row.game_id] = r[h] - r[a]
        e = 1 / (1 + 10 ** (-(r[h] - r[a] + 100.0) / 400)); gd = row.home_score - row.away_score; s = 1.0 if gd > 0 else (0.0 if gd < 0 else 0.5)
        q = abs(gd); m = 1.0 if q <= 1 else (1.5 if q == 2 else (11 + q) / 8); dl = 30 * m * (s - e); r[h] += dl; r[a] -= dl
    gg = [g for g in old if g in pre]; a1 = np.array([old[g] for g in gg]); a2 = np.array([pre[g][0] - pre[g][1] for g in gg])
    print(f"[10] Elo: 경기표 {len(E)}경기 · 2024–25 두 표 대조 {n_both}경기 불일치 {len(bad)} · 날짜 전 경기만으로 다시 계산한 값과 최대 차 {dmax:.2e}")
    print(f"     기존 코드(하나씩 갱신)와 2021–25 {len(gg)}경기: 상관 {np.corrcoef(a1, a2)[0, 1]:.6f} · 최대 차 {np.abs(a1 - a2).max():.3f} · 같은 경기 비율 {np.mean(np.abs(a1 - a2) < 1e-9):.3f}")


def item11():
    GL = LB.game_list(); st = pd.read_csv(f"{OUT}/phase_status.csv"); ex = json.load(open(f"{LB.RAW}/excluded_tracking_matches.json"))
    cat = {int(m["match_id"]): m["category"] for m in ex["matches"]}
    A = pd.read_parquet(f"{OUT}/attempts.parquet", columns=["match_id"]); has_att = set(A.match_id.unique())
    GL["event_ok"] = GL.has_event_file & (GL.event_bytes > 0)
    GL["trk_target"] = GL.has_trk_file & (GL.trk_bytes > 0) & ~GL.excluded
    GL["label_ok"] = GL.match_id.isin(set(st[st.status == "ok"].match_id)); GL["attempts"] = GL.match_id.isin(has_att)
    stx = st.set_index("match_id").status
    GL["missing_reason"] = np.where(~GL.event_ok, "이벤트 없음", np.where(GL.excluded, "트래킹 불완전(목록 " + GL.match_id.map(cat).fillna("?") + ")",
                           np.where(~GL.label_ok, GL.match_id.map(stx).fillna("라벨 실패").astype(str).str.slice(0, 40), "")))
    T = GL.groupby(["season", "league"]).agg(경기=("match_id", "size"), 이벤트=("event_ok", "sum"), 트래킹=("trk_target", "sum"), 라벨=("label_ok", "sum"), 시도=("attempts", "sum"))
    T["둘다(이벤트+트래킹)"] = GL[GL.event_ok & GL.label_ok].groupby(["season", "league"]).size()
    print("[11] 경기 수\n" + T.to_string()); R = GL[GL.missing_reason != ""].groupby(["season", "league", "missing_reason"]).size()
    print("    빠진 경기와 이유\n" + R.to_string())
    GL.to_csv(f"{CK}/g1_11_games.csv", index=False); T.to_csv(f"{CK}/g1_11_counts.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--items", default="1,2,3,4,7,8,9,10,11"); ap.add_argument("--variant", default="raw"); a = ap.parse_args()
    it = set(a.items.split(","))
    if "1" in it: item1()
    if "2" in it: item2(a.variant)
    if "2b" in it: item2b()
    if "3" in it: item3(a.variant)
    if "4" in it: item4(a.variant)
    if "x" in it: item_x(a.variant)
    if "lost" in it: item_lost(a.variant)
    if "6" in it: item6(a.variant)
    if "7" in it: item7(a.variant)
    if "8" in it: item8()
    if "9" in it: item9(a.variant)
    if "10" in it: item10()
    if "11" in it: item11()
