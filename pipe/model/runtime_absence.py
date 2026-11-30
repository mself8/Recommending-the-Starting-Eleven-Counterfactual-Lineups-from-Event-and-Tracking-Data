"""Run time 2 (Section 7 of the paper, 'a ranked list of replacements for any absent starter'): the ranking of the replacement candidates for one absent starter, and the time of recommendation + cards + replacement ranking together. Read-only.
Imports runtime_final.py and measures with the same setting (recommend_auxdfrn), the same 100 random team-matches (np.random.default_rng(1129)), the same repetitions (3, median per case) and one CPU thread.
The replacement ranking is computed as in pipe/recommend/figcand/absence_recent.py, which made Section 5.3 and Figure 6 of the paper.
  Absent player (chosen outside the timing): the first absent regular starter of the case, found by the rule of absence_recent.py: started at least 4 of the team's previous 5 matches, not in this squad, goalkeeper group excluded.
    Slot player = among the coach's starters of the same position group, the one with the lowest share of starts in that season before the match.
    If the case has no absent regular starter, one of the coach's starters who is not a goalkeeper is drawn at random (np.random.default_rng(11291), in sample order) and treated as absent. Slot player = that player.
  Timed part: find the bench players of the squad in the same group as the slot (squad = a26 players.csv, position = fc.pos_of). For each candidate, compute the card fc.swap.
    The card changes only that slot of the coach's eleven; the opponent is the expected eleven (the opponent's starters in its previous match, or the confirmed eleven if missing). Then sort by ΔD̂.
    For a real absence, the 'if the absent regular starter had played' card (slot → absent regular starter) is computed as well (as in absence_recent.py).
Measured (per repetition, per case):
  ① replacement ranking only: one request; the player-vector cache is cleared.
  ② within one request, recommendation + cards (runtime_final.one), then the replacement ranking. The ranking reuses the player vectors built by the recommendation.
Preparation (timed separately): the same as the preparation of runtime_final, reading the squad, label-starter and position tables, and a first call on one case outside the sample.
Output: <DATA_ROOT>/pipe/model/runtime_absence/{times.csv, times_all.csv, cases.csv, summary.json}
Run: nice -n 19 python runtime_absence.py"""
import repo_paths as RP
import os
import sys
import time
T00 = time.perf_counter()
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import runtime_final as RF                                                     # noqa: E402  (sets the configuration, paths, one thread and fc)
import argparse, json, resource                                                # noqa: E401,E402
from collections import Counter                                                # noqa: E402
from pathlib import Path                                                       # noqa: E402
fc, np, pd, torch = RF.fc, RF.np, RF.pd, RF.torch
T_IMPORT = time.perf_counter() - T00
TAB = {}


def tables():
    """The tables read by absence_recent.main() (squads, dates, seasons) and the squad index per case."""
    g = fc.games(); pl = fc.squads().copy(); pl["date"] = pl.game_id.map(g.date).astype(str).str[:10]; pl["season"] = pl.game_id.map(g.season)
    TAB.update(pl=pl, squad={k: v for k, v in pl.groupby(["game_id", "team_id"])}); fc.lineups(); fc._sqpos(); fc.pos_season(2025); fc.pos_season(2026)


def find_absence(te, m, t):
    """The computation of absence_recent.py for one case, unchanged: the first absent regular starter and the slot player. None if there is none."""
    season = fc.SEASON[te]; r = fc.crow(te)[(m, t)]; P = TAB["pl"][TAB["pl"].season == season]
    d = r.date; tm = P[P.team_id == t]; before = tm[tm.date < d]; nb = before.game_id.nunique()
    if nb == 0: return None
    st = before[before.is_starter.astype(bool)]; starts = st.groupby("player_id").game_id.nunique(); rate = (starts / nb).to_dict()
    squad = set(P[(P.game_id == m) & (P.team_id == t)].player_id.astype(int))
    gl = before.drop_duplicates("game_id").sort_values(["date", "game_id"]).game_id.tolist()
    if len(gl) < 5: return None
    last5 = set(gl[-5:]); recent = st[st.game_id.isin(last5)].groupby("player_id").game_id.nunique().to_dict()
    regs = [int(p) for p, n in recent.items() if n >= 4 and int(p) not in squad]
    if not regs: return None
    mpos = st.groupby("player_id").starting_position_name.agg(lambda s: Counter(s.dropna()).most_common(1)[0][0] if s.notna().any() else "").to_dict()
    for a in sorted(regs, key=lambda p: (-recent.get(p, 0), -rate[p])):
        gp = fc.GROUP.get(mpos.get(a, ""), "")
        if not gp or gp == "GK": continue
        stand = [p for p in r.coach if fc.GROUP.get(fc.pos_of(m, p, season), "") == gp]
        if not stand: continue
        return dict(kind="real", absent=int(a), slot=int(min(stand, key=lambda p: rate.get(p, 0.0))), group=gp)
    return None


def ranking(te, m, t, ab):
    """One ranking of the replacement candidates → (ranking [(player, ΔD̂)], number of cards). For a real absence the slot player (the coach's replacement, at 0) is added to the candidates; for a simulated absence he is left out."""
    season = fc.SEASON[te]; r = fc.crow(te)[(m, t)]; oc = fc.crow(te).get((m, int(r.opp_id))); ox = list(oc.prev) if oc is not None and oc.prev is not None and len(oc.prev) == 11 else None
    P = TAB["squad"][(m, t)]; bench = [int(q) for q in P[~P.is_starter.astype(bool)].player_id if fc.GROUP.get(fc.pos_of(m, int(q), season), "") == ab["group"]]
    n = 0
    if ab["kind"] == "real": fc.swap(te, m, t, ab["slot"], ab["absent"], opp_xi=ox); n += 1                    # 'if the absent regular starter had played' (not put in the ranking)
    cand = [(q, fc.swap(te, m, t, ab["slot"], q, opp_xi=ox)[2]) for q in bench]; n += len(cand)
    if ab["kind"] == "real": cand.append((ab["slot"], 0.0))
    return sorted(cand, key=lambda x: -x[1]), n


def timed(fn, *a):
    w, c = time.perf_counter(), time.process_time(); out = fn(*a); return out, time.perf_counter() - w, time.process_time() - c


def main():
    p = argparse.ArgumentParser(); p.add_argument("--n", type=int, default=100); p.add_argument("--seed", type=int, default=1129); p.add_argument("--reps", type=int, default=3)
    p.add_argument("--out", default=f"{RP.DATA}/pipe/model/runtime_absence"); a = p.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    assert fc.recommend is RF.recsys_frn.recommend and fc.OUT.name == "recommend_auxdfrn", (fc.recommend, fc.OUT)
    load0 = os.getloadavg(); prep = dict(import_s=T_IMPORT); dumps = {}
    for te in ("A", "B"):
        t0 = time.perf_counter(); fc.PM(te); t1 = time.perf_counter(); fc.crow(te); fc.ctx(te); fc.const(); fc.sD(te); t2 = time.perf_counter(); dumps[te] = RF.auxfc._dump(fc.SEASON[te])
        prep[te] = dict(model_load_s=t1 - t0, tables_s=t2 - t1)
    t0 = time.perf_counter(); tables(); prep["absence_tables_s"] = time.perf_counter() - t0
    keys = [(te, m, t) for te in ("A", "B") for (m, t) in sorted(fc.crow(te))]; pick = np.random.default_rng(a.seed).choice(len(keys), a.n, replace=False); sample = [keys[i] for i in pick]
    rng = np.random.default_rng(11291); AB = {}; t0 = time.perf_counter()
    for te, m, t in sample:                                                                                        # choose the absent player (outside the timing)
        ab = find_absence(te, m, t)
        if ab is None:
            r = fc.crow(te)[(m, t)]; season = fc.SEASON[te]; cs_ = [int(q) for q in r.coach if fc.GROUP.get(fc.pos_of(m, q, season), "") not in ("", "GK")]; s = cs_[int(rng.integers(len(cs_)))]
            ab = dict(kind="simulated", absent=s, slot=s, group=fc.GROUP.get(fc.pos_of(m, s, season), ""))
        AB[(te, m, t)] = ab
    prep["find_absence_s"] = time.perf_counter() - t0
    for te in ("A", "B"):                                                                                         # first call (one case outside the sample) = preparation
        k = next(k for k in keys if k[0] == te and k not in set(sample)); r = fc.crow(te)[k[1:]]; season = fc.SEASON[te]
        prep[te]["first_rec_cards_s"] = RF.one(*k, check=dumps[te])["t_total"]
        s = next(int(q) for q in r.coach if fc.GROUP.get(fc.pos_of(k[1], q, season), "") not in ("", "GK")); fc.PM(te)._vcache.clear()
        _, w, _ = timed(ranking, te, k[1], k[2], dict(kind="simulated", absent=s, slot=s, group=fc.GROUP.get(fc.pos_of(k[1], s, season), ""))); prep[te]["first_ranking_s"] = w
    rows, loads = [], []
    for rp in range(a.reps):
        loads.append(os.getloadavg())
        for te, m, t in sample:
            ab = AB[(te, m, t)]; fc.PM(te)._vcache.clear(); (rk, n), w_alone, c_alone = timed(ranking, te, m, t, ab)               # ① replacement ranking only
            d = RF.one(te, m, t, check=dumps[te]); (rk2, _), w_flow, _ = timed(ranking, te, m, t, ab)                             # ② recommendation + cards → replacement ranking
            rows.append(dict(rep=rp, test=te, season=fc.SEASON[te], match_id=m, team_id=t, kind=ab["kind"], group=ab["group"], absent=ab["absent"], slot=ab["slot"], n_bench_cards=n, n_cand=len(rk),
                             top=rk[0][0] if rk else None, same_rank=[x[0] for x in rk] == [x[0] for x in rk2], t_abs=w_alone, cpu_abs=c_alone, t_rec_cards=d["t_total"], t_abs_flow=w_flow,
                             t_all=d["t_total"] + w_flow, same_rec=d["same_rec"], same_G=d["same_G"]))
    load1 = os.getloadavg(); R = pd.DataFrame(rows); R.to_csv(out / "times_all.csv", index=False)
    agg = {k: (k, "median") for k in ("t_abs", "cpu_abs", "t_rec_cards", "t_abs_flow", "t_all")}
    agg.update({k: (k, "first") for k in ("kind", "group", "absent", "slot", "n_bench_cards", "n_cand", "top")}); agg.update(same_rank=("same_rank", "all"), same_rec=("same_rec", "all"), same_G=("same_G", "all"))
    T = R.groupby(["test", "season", "match_id", "team_id"], sort=False).agg(**agg).reset_index(); T.to_csv(out / "times.csv", index=False)
    pd.DataFrame([dict(test=k[0], match_id=k[1], team_id=k[2], **v) for k, v in AB.items()]).to_csv(out / "cases.csv", index=False)
    st = RF.stats
    S = dict(sample_seed=a.seed, absent_seed=11291, n=len(T), reps=a.reps, prep=prep, kinds=T.kind.value_counts().to_dict(), groups=T.group.value_counts().to_dict(), n_cards=st(T.n_bench_cards),
             ranking=st(T.t_abs), ranking_cpu=st(T.cpu_abs), ranking_by_kind={k: st(g.t_abs) for k, g in T.groupby("kind")}, rec_cards=st(T.t_rec_cards), ranking_in_flow=st(T.t_abs_flow), all=st(T.t_all),
             season={int(s): dict(ranking=st(g.t_abs), all=st(g.t_all)) for s, g in T.groupby("season")},
             by_rep={int(rp): dict(ranking=st(g.t_abs), all=st(g.t_all), load_at_start=loads[rp]) for rp, g in R.groupby("rep")},
             same_rank_alone_vs_flow=int(T.same_rank.sum()), same_as_final_dump=dict(rec=int(T.same_rec.sum()), G=int(T.same_G.sum()), of=len(T)), torch_threads=torch.get_num_threads(),
             cuda_available=torch.cuda.is_available(), maxrss_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, loadavg_before=load0, loadavg_after=load1, nice=os.nice(0),
             wall_s=time.perf_counter() - T00, started=time.strftime("%F %T"))
    json.dump(S, open(out / "summary.json", "w"), ensure_ascii=False, indent=1, default=str)
    f = lambda d: f"중앙값 {d['median']:.3f} · 95% {d['p95']:.3f} · 최대 {d['max']:.3f} · 평균 {d['mean']:.3f}초 (n {d['n']})"   # noqa: E731
    print("준비:", {k: (round(v, 2) if isinstance(v, float) else {kk: round(vv, 2) for kk, vv in v.items()}) for k, v in prep.items()})
    for k in ("ranking", "ranking_cpu", "rec_cards", "ranking_in_flow", "all"): print(f"{k}: {f(S[k])}")
    for k, d in S["ranking_by_kind"].items(): print(f"대체 순위({k}): {f(d)}")
    for s, d in S["season"].items(): print(f"{s}: 대체 순위 {f(d['ranking'])} | 합 {f(d['all'])}")
    for rp, d in S["by_rep"].items(): print(f"반복 {rp}: 대체 순위 {f(d['ranking'])} | 합 {f(d['all'])} · 시작 부하 {tuple(round(x, 1) for x in d['load_at_start'])}")
    print("사례 종류", S["kinds"], "| 무리", S["groups"], "| 카드 수", S["n_cards"], "| 순위 같음(단독 vs 한 요청)", S["same_rank_alone_vs_flow"], "| 최종 덤프와 같음", S["same_as_final_dump"], "| 최대 RSS", round(S["maxrss_gb"], 2), "GB")


if __name__ == "__main__":
    main()
