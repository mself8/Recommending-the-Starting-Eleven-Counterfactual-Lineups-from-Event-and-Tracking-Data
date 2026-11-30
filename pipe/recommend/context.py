"""Builds the recommender input (case table). The recommender input code of the earlier pipeline was ported to the data of this study (2024–26); the original code is read-only.

What was ported (original → here)
  · declared_grid, past_lanes, lane_of, LEVELS, lvl_of
      → the coach's declared grid (5 lines × 3 lanes), each player's slot, past lane (decayed mode, half-life of 10 starts)
  · the player-level step → line shares q (lines of past declared starts, half-life of 10 starts, +0.01)
  · lane_logp → past lane → lane on the day, 3×3 log-probabilities LP (declared line-ups of the training period only)
  · the role-balance build step → role profile τ (shares of defensive, final-third, and shot/take-on/carry actions; half-life of 60 in league match order),
      slot profiles MU(formation, line, lane) and MUkn(line, lane, count) (coach line-ups of the training period, at least 20), library (formations used at least 20 times in the training period)
  · PRI (PRI_TEAMIDX=1) → formation habit log((team decayed count + 2·league frequency) / (decay sum + 2)), half-life of 10 team matches
  · FRN → foreign = foreign == 1 in player_bio_cur.parquet (nationality in the official K League website profile ≠ Korea)
Differences from the original (all listed for the record; set before any results were reported)
  1. Data range: 2024–26 (same range as the model). The original used a 2024–25 view (GRID_VIEW).
  2. Past lane: computed for every squad player from past declared starts. The original gave a past lane only to the starters of that match, and bench players used the lane of their position name.
  3. Position (goalkeeper or not, fallback lane) and fallback line: the original pos_pa used the whole training-period record (static), plus past records for players who appeared later.
     Here everything uses only records before the match (no leakage, same for tests A and B); without past records, the position listed in that match's squad (public before the match) is used.
     The fallback line (q = 0.05, and 0.8 for that line, when there is no past declared start) is, in order: the mode of past declared lines → the usual line of the position name (table set from the 2024 declared line-ups) → 2.
  4. τ: the original snapshot covered matches only up to 'before' the player's previous appearance, so it was one match late. Here it covers all matches before the target match.
Output: <OUT>/cases/cases_{A,B}.pkl (one row per team-match), <OUT>/cases/ctx_{A,B}.pkl (library, slot profiles, LP, foreign players, etc.), cases/READY
python context.py
"""
import glob
import json
import math
import time
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

from rcommon import A26, RAW, LABELS, OUT, TESTS, games, splits, cid_fn, log

LEVELS = np.array([0.247, 0.416, 0.581, 0.747, 0.916]); GK_MAX_LVL = 0.15
LANE_LO, LANE_HI = 0.35, 0.65
LEFTPOS = {"LB", "LWB", "LW", "LM", "LF"}; RIGHTPOS = {"RB", "RWB", "RW", "RM", "RF"}
HL_START = 10.0                                   # half-life of q and lane (in starts)
SNAP_HL = 60.0                                    # half-life of τ (in league match order)
SHAPE_HL = 10.0                                   # half-life of the formation habit (in team matches)
DEF_T = {8, 9, 10, 18}; FIN_T = {7, 11, 12, 13, 21}; ALL_T = set(range(17)) - {17} | {18, 19, 21, 22}; ATT_B = {4, 5}


def lvl_of(y): return int(np.argmin(np.abs(LEVELS - y)))
def lane_of(x): return 0 if x < LANE_LO else (2 if x > LANE_HI else 1)
def lab(G): return "-".join(str(int(x)) for x in np.asarray(G).sum(1) if x > 0)


def _mode_first(vals):
    c = Counter(vals); m = max(c.values()); return sorted(k for k, v in c.items() if v == m)[0]


def _vc_first(vals):
    c = Counter(vals); m = max(c.values()); return next(v for v in vals if c[v] == m)


def declared_grid(g, cid):
    """(gid, tid) → 5×3 player counts, (gid, tid, pid) → (line, lane). Only team-matches where all 10 outfield players have coordinates (as in the original)."""
    paths = {int(p.split("/")[-2]): p for p in glob.glob(str(RAW / "*" / "*" / "match" / "*" / "lineup.json"))}
    season = dict(zip(g.game_id, g.season)); cells, per, miss = {}, {}, 0
    for gid in g.game_id:
        p = paths.get(int(gid))
        if p is None: miss += 1; continue
        d = json.load(open(p))["result"]; buck = defaultdict(list)
        for e in d:
            q = e.get("position") or {}
            if not (e.get("is_starting_lineup") and "x" in q and "y" in q): continue
            buck[int(e.get("team_id", -1))].append((cid(e["player_id"], season[gid]), float(q["y"]), float(q["x"])))
        for tid, ps in buck.items():
            out = [(pp, y, x) for pp, y, x in ps if y > GK_MAX_LVL]
            if len(out) != 10: continue
            G = np.zeros((5, 3), int)
            for pp, y, x in out:
                k, l = lvl_of(y), lane_of(x); G[k, l] += 1; per[(int(gid), tid, int(pp))] = (k, l)
            cells[(int(gid), tid)] = G
    return cells, per, miss


def role_snapshots(g, cid):
    """Per player: (match order, decay-weighted cumulative counts [defensive, final third, shot/take-on/carry, all]) → τ(p, t) = all matches before the target match."""
    S = pd.read_parquet(A26 / "vaep_all/spadl_all.parquet", columns=["game_id", "team_id", "player_id", "type_id", "start_x"])
    S = S[S.game_id.isin(g.game_id) & S.player_id.notna() & S.type_id.isin(ALL_T)].copy()
    gi = g.set_index("game_id"); S["season"] = gi.season.reindex(S.game_id).to_numpy(); S["gpos"] = gi.gpos.reindex(S.game_id).to_numpy()
    S["pid"] = [cid(p, s) for p, s in zip(S.player_id.astype(np.int64), S.season)]
    away = S.team_id.astype(float).to_numpy() != gi.home_team_id.reindex(S.game_id).astype(float).to_numpy()   # in SPADL the home team attacks toward +x (same flip as onball_vaep_event in the original)
    x = np.where(away, 105.0 - S.start_x.to_numpy(), S.start_x.to_numpy()); band = np.clip((x / 105.0 * 6).astype(int), 0, 5)
    S["d"] = S.type_id.isin(DEF_T).astype(float); S["a"] = np.isin(band, list(ATT_B)).astype(float); S["f"] = S.type_id.isin(FIN_T).astype(float); S["n"] = 1.0
    A = S.groupby(["pid", "gpos"])[["d", "a", "f", "n"]].sum().reset_index().sort_values(["pid", "gpos"])
    lam = math.log(2) / SNAP_HL; snap = {}
    for p, d in A.groupby("pid"):
        t = d.gpos.to_numpy(); w = np.exp(lam * t)[:, None]; c = np.cumsum(d[["d", "a", "f", "n"]].to_numpy() * w, 0)
        snap[int(p)] = (t, c)
    # direction check: median start x of shots after flipping the away team (> 52.5 if toward the attacking side)
    sh = x[S.type_id.to_numpy() == 11]
    return snap, float(np.median(sh))


def tau_at(snap, p, t):
    s = snap.get(int(p))
    if s is None: return None
    tt, c = s; j = np.searchsorted(tt, t, "left") - 1                       # only matches before t
    if j < 0 or c[j, 3] <= 0: return None
    return c[j, :3] / c[j, 3]


def build_all():
    T0 = time.time(); fh = open(OUT / "logs" / "context.log", "a")
    log(f"=== {time.strftime('%F %T')} 사례 표 만들기", fh)
    g = games(); cid = cid_fn(); gi = g.set_index("game_id"); gpos = dict(zip(g.game_id, g.gpos)); day_of = dict(zip(g.game_id, g.day))
    pl = pd.read_csv(A26 / "vaep_all/players.csv"); pl = pl[pl.game_id.isin(g.game_id)].copy()
    pl["gpos"] = pl.game_id.map(gpos); pl["day"] = pl.game_id.map(day_of)
    squad = {(int(m), int(t)): [int(x) for x in d.player_id] for (m, t), d in pl.groupby(["game_id", "team_id"], sort=False)}
    st_pl = {(int(m), int(t)): [int(x) for x in d.player_id] for (m, t), d in pl[pl.is_starter.astype(bool)].groupby(["game_id", "team_id"])}
    listed = {(int(a), int(b)): c for a, b, c in zip(pl.game_id, pl.player_id, pl.starting_position_name) if isinstance(c, str)}
    CELL, PER, miss = declared_grid(g, cid)
    log(f"경기 {len(g):,}(2024–26) · 명단 팀-경기 {len(squad):,} · 발표 격자 팀-경기 {len(CELL):,} · lineup.json 없음 {miss}", fh)
    # ── past records (before that day's matches): position mode, declared-line history, lane history ──
    per_by_game = defaultdict(list)
    for (gid, tid, p), (k, l) in PER.items(): per_by_game[gid].append((p, k, l))
    pos_by_game = defaultdict(list)
    for a, b, c in zip(pl.game_id, pl.player_id, pl.starting_position_name):
        if isinstance(c, str): pos_by_game[int(a)].append((int(b), c))
    hpos, hline, hlane = defaultdict(list), defaultdict(list), defaultdict(list)
    POS, LV, Q, PLANE = {}, {}, {}, {}
    dec = 0.5 ** (1.0 / HL_START)
    for d_, day in g.groupby("day", sort=True):
        gids = day.game_id.astype(int).tolist()
        for gid in gids:                                                    # matches on the same day are looked up before the update (as in the original)
            for t in (int(gi.loc[gid, "home_team_id"]), int(gi.loc[gid, "away_team_id"])):
                for p in squad.get((gid, t), []):
                    hp = hpos.get(p); POS[(gid, p)] = _mode_first(hp) if hp else None
                    hl = hline.get(p)
                    if hl:
                        w = 0.5 ** (np.arange(len(hl) - 1, -1, -1) / HL_START); q = np.bincount(hl, weights=w, minlength=5) + 0.01; Q[(gid, p)] = q / q.sum()
                        LV[(gid, p)] = int(_vc_first(hl))
                    hn = hlane.get(p)
                    if hn:
                        v = np.zeros(3)
                        for l_ in hn: v *= dec; v[l_] += 1.0
                        PLANE[(gid, p)] = int(np.argmax(v))
        for gid in gids:
            for p, c in pos_by_game.get(gid, []): hpos[p].append(c)
            for p, k, l in per_by_game.get(gid, []): hline[p].append(k); hlane[p].append(l)
    # position name → usual line (set from the 2024 declared starters; used only as the fallback line for players without past records)
    s24 = set(g[g.season == 2024].game_id.astype(int)); cnt = defaultdict(Counter)
    for (gid, tid, p), (k, l) in PER.items():
        if gid in s24 and (gid, p) in listed: cnt[listed[(gid, p)]][k] += 1
    POSLINE = {nm: int(c.most_common(1)[0][0]) for nm, c in cnt.items()}
    log(f"포지션 이름 → 평소 줄(2024): {dict(sorted(POSLINE.items()))}", fh)
    snap, shx = role_snapshots(g, cid)
    log(f"역할 스냅숏 선수 {len(snap):,} · 원정 뒤집기 뒤 슈팅 시작 x 중앙값 {shx:.1f} m(공격 쪽이면 > 52.5)", fh)
    bio = pd.read_parquet(A26 / "player_bio_cur.parquet"); FRN = set(bio[bio.foreign == 1].pid.astype(int)); BIO = set(bio.pid.astype(int))
    # team match index (formation habit, PRI_TEAMIDX=1) and the starters of the previous match
    TIDX, cnt_t, prev, last = {}, Counter(), {}, {}
    for r in g.itertuples(index=False):
        for t in (int(r.home_team_id), int(r.away_team_id)):
            TIDX[(int(r.game_id), t)] = cnt_t[t]; cnt_t[t] += 1
            prev[(int(r.game_id), t)] = last.get(t)
            xi = st_pl.get((int(r.game_id), t))
            if xi is not None and len(xi) == 11: last[t] = list(xi)
    shp_by_team = defaultdict(list)
    for (gid, tid), G in CELL.items(): shp_by_team[tid].append((gpos[gid], gid, tuple(G.ravel())))
    for tid in shp_by_team: shp_by_team[tid].sort()
    L = pd.read_parquet(LABELS / "lineups.parquet", columns=["match_id", "team_id", "player_id", "started"])
    XI = {(int(m), int(t)): [int(x) for x in d.player_id] for (m, t), d in L[L.started.astype(bool)].groupby(["match_id", "team_id"])}
    for te, spec in TESTS.items():
        sp = splits(te); split_of = {**{m: "fit" for m in sp["fit"]}, **{m: "val" for m in sp["val"]}, **{m: "test" for m in sp["test"]}}
        train_s = set(spec["train"]); FIT = {k: G for k, G in CELL.items() if int(gi.loc[k[0], "season"]) in train_s}
        cn = Counter(tuple(np.asarray(G).ravel()) for G in FIT.values()); LIB = [np.array(k, int).reshape(5, 3) for k, v in cn.items() if v >= 20]
        glob_, gt = cn, sum(cn.values())
        # LP: declared starters of the training period (those with a past lane) → 3×3 log-probabilities
        M = np.ones((3, 3))
        for (gid, tid, p), (k, l) in FIT_PER(PER, FIT):
            q = PLANE.get((gid, p))
            if q is not None: M[q, l] += 1
        LP = np.log(M / M.sum(1, keepdims=True))
        # slot profiles
        acc, acc_kn = defaultdict(list), defaultdict(list)
        per_tm = defaultdict(list)
        for (gid, tid, p), kl in PER.items(): per_tm[(gid, tid)].append((p, kl))
        for (gid, tid), G in FIT.items():
            cells = defaultdict(list)
            for p, (k, l) in per_tm[(gid, tid)]:
                v = tau_at(snap, p, gpos[gid])
                if v is not None: cells[(k, l)].append(v)
            shape = tuple(G.ravel())
            for (k, l), vs in cells.items():
                if len(vs) == G[k, l]:
                    s_ = np.sum(vs, 0); acc[(shape, k, l)].append(s_); acc_kn[(k, l, len(vs))].append(s_)
        MU = {key: (np.mean(vs, 0), np.std(vs, 0).clip(0.03)) for key, vs in acc.items() if len(vs) >= 20}
        MUkn = {key: (np.mean(vs, 0), np.std(vs, 0).clip(0.03)) for key, vs in acc_kn.items() if len(vs) >= 20}
        log(f"[{te}] 학습 {sorted(train_s)} 발표 라인업 {len(FIT):,} · 라이브러리 {len(LIB)} {[lab(G) for G in LIB]} · 칸 전형 {len(MU)} · 대체 {len(MUkn)}", fh)
        log(f"[{te}] LP(과거 레인→그날 레인, %): " + " | ".join(" ".join(f"{100 * math.exp(LP[i, j]):.1f}" for j in range(3)) for i in range(3)), fh)
        LIBK = [tuple(G.ravel()) for G in LIB]; lam_ = math.log(2) / SHAPE_HL
        rows = []
        for m in sp["fit"] + sp["val"] + sp["test"]:
            m = int(m); r = gi.loc[m]
            for t, o, home in ((int(r.home_team_id), int(r.away_team_id), True), (int(r.away_team_id), int(r.home_team_id), False)):
                pool = squad[(m, t)]; tt = gpos[m]
                gks = [p for p in pool if (POS.get((m, p)) or listed.get((m, p))) == "GK"]
                qmap, lane, tau = {}, {}, {}
                for p in pool:
                    tau[p] = tau_at(snap, p, tt)
                    if p in gks: continue
                    q = Q.get((m, p))
                    if q is None:
                        lv = LV.get((m, p))
                        if lv is None: lv = POSLINE.get(POS.get((m, p)) or listed.get((m, p)), 2)
                        q = np.full(5, .05); q[lv] = .8
                    qmap[p] = np.asarray(q, float)
                    l_ = PLANE.get((m, p))
                    if l_ is None:
                        nm = POS.get((m, p)) or listed.get((m, p)) or "?"; l_ = 0 if nm in LEFTPOS else (2 if nm in RIGHTPOS else 1)
                    lane[p] = int(l_)
                c_ = Counter(); w = 0.0
                for t_, g_, shp in shp_by_team.get(t, []):
                    if t_ >= tt: break
                    dw = math.exp(-lam_ * (TIDX[(m, t)] - TIDX[(g_, t)])); c_[shp] += dw; w += dw
                pri = {k: math.log((c_.get(k, 0.0) + 2.0 * glob_.get(k, 0) / gt) / (w + 2.0)) for k in LIBK}
                G = CELL.get((m, t)); cc = {p: kl for p, kl in per_tm.get((m, t), [])} if G is not None else None
                rows.append(dict(match_id=m, team_id=t, opp_id=o, season=int(r.season), date=str(r.game_date.date()), day=int(r.day), gpos=int(tt), home=home,
                                 split=split_of[m], pool=pool, gks=gks, coach=XI[(m, t)], opp_xi=XI[(m, o)], prev=prev.get((m, t)),
                                 coach_G=G, coach_cell=cc, qmap=qmap, lane=lane, tau=tau, pri=pri,
                                 n_nobio=sum(p not in BIO for p in pool), n_frn_coach=sum(p in FRN for p in XI[(m, t)])))
        C = pd.DataFrame(rows)
        chk = sum(set(C.coach.iloc[i]) != set(st_pl.get((C.match_id.iloc[i], C.team_id.iloc[i]), [])) for i in range(len(C)))
        nogk = int((C.gks.str.len() == 0).sum()); coach_gk = sum(len(set(c) & set(k)) != 1 for c, k in zip(C.coach, C.gks))
        log(f"[{te}] 팀-경기 {len(C):,}(시험 {int((C.split == 'test').sum()):,}) · 선발 ≠ players.csv 선발 {chk} · 골키퍼 없는 명단 {nogk} · 감독 11명 골키퍼 수 ≠ 1 {coach_gk}"
            f" · 감독 격자 없음 {int(C.coach_G.isna().sum())} · 직전 11명 없음 {int(C.prev.isna().sum())} · 명단 크기 {C.pool.str.len().min()}–{C.pool.str.len().max()}", fh)
        C.to_pickle(OUT / "cases" / f"cases_{te}.pkl")
        pd.to_pickle(dict(LIB=LIB, MU=MU, MUkn=MUkn, LP=LP, FRN=FRN, BIO=BIO, POSLINE=POSLINE, glob=dict(glob_), CELL=CELL, PER=PER), OUT / "cases" / f"ctx_{te}.pkl")
    open(OUT / "cases" / "READY", "w").write(time.strftime("%F %T") + "\n")
    log(f"끝 {(time.time() - T0) / 60:.1f}분", fh)


def FIT_PER(PER, FIT):
    for (gid, tid, p), kl in PER.items():
        if (gid, tid) in FIT: yield (gid, tid, p), kl


if __name__ == "__main__":
    build_all()
