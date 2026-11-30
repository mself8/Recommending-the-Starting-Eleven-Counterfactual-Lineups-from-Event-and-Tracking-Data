#!/usr/bin/env python
"""Post-hoc check metrics of Table 3 and Appendix C.

Definitions: Section 4.2 and Appendix C of the paper.
Ported from the code of the earlier pipeline (read-only) to the data of this study; each metric follows the original implementation.

  metric key       column
  gap_eff          gap effect
  gap_plc          placebo (gap of the previous eleven)
  shuffle_z        shuffle z (24 nulls)
  gap_minus_plc    gap − placebo (paired)
  gap_eff_both     gap effect for the gate (team-matches where both are defined)
  gate             gate (1 if the upper CI bounds of gap_eff_both and gap_minus_plc are both < 0)
  ppo, ppo_plc     points per overlapping starter, and its placebo
  bring_on         bring-on alignment
  take_off         take-off alignment
  net_move         net move (centred with 200 random draws)
  flow             flow (lift statistic)
  overlap          overlap (mean of o_i)
  shape            formation match (exact 5×3 match)

Intervals: 95% bootstrap resampling team-seasons per season (teams within a season). One resampling matrix per season is shared
by all columns and all families (so that paired differences use the same resamples). Interval of the two-season average = distribution of the averaged per-season resample statistics.

Run: flock $REPO_ROOT/.heavy.lock nice -n 19 python pipe/recommend/evalc/evalc.py [--families prop,vaepsum] [--seasons 2025,2026]
  --families omitted = all <family>_<season>.pkl in the rec folder. Fake-family check: --rec-dir .../evalc/fake/rec --out .../evalc/fake
"""
import repo_paths as RP
import argparse
import json
import os
import re
import time
from collections import Counter
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "4")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

PIPE = Path(f"{RP.DATA}/pipe")
REC_DIR = PIPE / "recommend" / "rec"
CASES_DIR = PIPE / "recommend" / "cases"
OUT_DIR = PIPE / "recommend" / "evalc"
A26 = PIPE / "ingest26" / "a26_merged"
LAB = PIPE / "labels26"
XG = A26 / "ssac27_xg"
PV3 = PIPE / "model" / "points_v3"
TEST = {2025: "A", 2026: "B"}
POS_FROM = 2024          # first season used for the static position mode (data range of the model). Test 2025 = 2024 records = 100% match with pos_pa of the original
POSG = {"GK": "GK", "CB": "DF", "LB": "DF", "RB": "DF", "LWB": "DF", "RWB": "DF", "CM": "MF", "LM": "MF", "RM": "MF", "CDM": "MF", "CAM": "MF",
        "DM": "MF", "AM": "MF", "LW": "FW", "RW": "FW", "CF": "FW", "ST": "FW", "SS": "FW", "LF": "FW", "RF": "FW"}   # POSG of the original + LF, RF
OFF_REASONS = {"sub", "sub_tracking"}      # substituted off (not sent off, red)
LABEL = {"vaepsum": "과거 VAEP 합", "mins": "과거 출전 시간 합", "teambuilder": "TeamBuilder", "rapm": "RAPM",
         "linear_notrk": "선형 모형(트래킹 행 제외)", "linear": "선형 모형", "higformer": "HIGFormer",
         "prop_notrk": "제안 모형(트래킹 행 제외)", "prop": "제안 모형"}
NOT_OURS = {"teambuilder", "higformer"}    # rows that do not use this study's recommender (shuffle z undefined)
METRICS = [("gap_eff", "격차 효과"), ("shuffle_z", "셔플 z"), ("gap_plc", "플라시보(격차)"), ("gap_minus_plc", "격차 − 플라시보"),
           ("gap_eff_both", "격차 효과(둘 다 정의)"), ("gate", "게이트"), ("ppo", "겹친 선발당 승점"), ("ppo_plc", "겹친 선발당 승점 플라시보"),
           ("bring_on", "투입"), ("take_off", "아웃"), ("net_move", "순이동"), ("flow", "흐름"), ("overlap", "겹침"), ("shape", "형태 일치")]
MKO = dict(METRICS)

HEADER = """[ORIG 대비 달라진 점]
1. 자료: 관측 npxG 차 = ssac27_xg/team_npxg.parquet npxg(SSAC xG, 시즌 전방 적합; npxg_orig 안 씀) 팀 − 상대. 흐름 슈팅 = 같은 폴더 shot_xg.parquet xg(pen==1 제외).
   승점 = labels26/games.parquet home_score·away_score(3·1·0). 투입·아웃 = labels26/lineups.parquet(비선발 행 = 투입, 선발 중 off_reason sub·sub_tracking = 아웃; 퇴장 제외).
   벤치 = a26 vaep_all/players.csv 경기 명단 ∪ 감독 11명 − 감독 11명(ORIG FULLBENCH=1과 같음, 모든 가족이 같은 벤치). ORIG는 outputs/subs.parquet·games.csv·ORIG shot_xg.
2. 시간 단위: 분 = lineups on_t(전·후반 안 경과 초)와 games p1_end·p2_end(초)로 잰다. 후반 시각 = p1_end/60 + on_t/60, 슈팅은 p1_end/60 + (minute − 45).
   경기 길이 T = (p1_end + p2_end)/60. ORIG는 SPADL 행동 시각(전반 길이 = 전반 마지막 행동, T = 마지막 행동 시각). 투입 뒤 구간은 [t_on, T](끝 포함), 앞 구간은 [0, t_on).
3. 시즌: ORIG는 2025 한 시즌(팀 고정 효과 = 팀). 여기는 2025·2026 시즌별(팀-시즌 = 시즌 안의 팀)과 두 시즌 단순 평균. 격차 표준편차는 시즌마다 그 시즌 회귀 표본에서 잰다.
4. 부트스트랩: ORIG는 열마다 따로 뽑았다(격차·격차−플라시보 600, 승점·겹침·흐름 2000, 투입·아웃·순이동 500). 여기는 시즌마다 팀-시즌 재표본 행렬 하나(반복 NB, default_rng([0, 시즌]))를
   모든 열·가족이 같이 쓴다. 고정 효과 칸(팀-시즌, 팀-경기×포지션 그룹)이 팀-시즌 안에 있으므로 재표본 추정값은 칸 안 중심화 값의 팀-시즌 합으로 정확히 계산된다(ORIG fe_ols와 같은 값).
5. 포지션 그룹: 테스트 시즌 이전(2024 ~ 시험 직전 시즌) 기록의 최빈 포지션(먼저 나온 최빈값), 그 기록이 없는 선수는 그 경기 날짜 전까지의 최빈 포지션, 없으면 UNK.
   2025 시험은 ORIG pos_pa(정적 2024 기록)와 같고, 2026 시험은 2024–25 기록을 쓴다. ORIG POSG에 없는 LF·RF는 FW로 넣었다(ORIG에서는 UNK).
6. 필드 선발 선수(아웃 부합도와 순이동 귀무의 아웃 후보) = 그 경기 선발 GK(lineups is_gk)를 뺀 선발. ORIG는 최빈 포지션이 GK인 선수를 뺐다(원고 정의 '필드 선발 선수'를 따름).
7. 순이동 귀무: 같은 크기 무작위 교체 200회(벤치에서 투입 수, 필드 선발에서 아웃 수). 난수는 팀-경기마다 고정(default_rng([시즌, match_id, team_id]))이라 가족 사이에 같은 난수를 쓴다.
   ORIG는 한 난수열을 가족·사례 순서대로 썼다. 순이동 평균은 ORIG처럼 교체가 있는 팀-경기에서 낸다.
8. 형태 일치: G가 None이면 감독 모양 유지로 보고 일치로 센다. 감독 격자(coach_G)가 없는 팀-경기는 분모에서 뺀다(t2425_shape_eval과 같음).
   본 연구 추천기를 쓰는 행만 낸다(TeamBuilder·HIGFormer는 n/a; HIGFormer는 G가 모두 None이라 정의상 100%가 된다).
9. 게이트: 원고 부록 C대로 둘 다 정의되는 팀-경기에서 격차 효과(gap_eff_both)와 격차 − 플라시보의 구간 상한이 모두 0보다 작으면 1. ORIG에는 게이트 코드가 따로 없다.
10. 셔플 z의 두 시즌 평균: 시드 k마다 두 시즌 귀무 효과를 평균한 24개 값의 평균·표준편차로 낸다.
"""


def log(msg, fh=None):
    print(msg, flush=True)
    if fh is not None:
        fh.write(msg + "\n"); fh.flush()


def vc_first(vals):
    """As _vc_first of the original: the first-occurring value among the modes."""
    c = Counter(vals); m = max(c.values()); return next(v for v in vals if c[v] == m)


def listlike(x):
    """Whether x is a non-empty list or array, not None or NaN (empty cells of dumps saved as a DataFrame)."""
    return x is not None and not isinstance(x, (float, np.floating)) and len(x) > 0


def as_set(x):
    return {int(p) for p in x} if listlike(x) else set()


# ---------------------------------------------------------------- data
class Data:
    def __init__(self, fh, outcome="npxg"):
        g = pd.read_parquet(LAB / "games.parquet")
        self.T = dict(zip(g.match_id.astype(int), (g.p1_end + g.p2_end) / 60.0))
        self.P1 = dict(zip(g.match_id.astype(int), g.p1_end / 60.0))
        self.SEASON = dict(zip(g.match_id.astype(int), g.season.astype(int)))
        self.PTS, self.OPP = {}, {}
        for r in g.itertuples(index=False):
            m, h, a, hs, as_ = int(r.match_id), int(r.home_team_id), int(r.away_team_id), int(r.home_score), int(r.away_score)
            self.PTS[(m, h)] = 3.0 if hs > as_ else 1.0 if hs == as_ else 0.0
            self.PTS[(m, a)] = 3.0 if as_ > hs else 1.0 if hs == as_ else 0.0
            self.OPP[(m, h)], self.OPP[(m, a)] = a, h
        tn = pd.read_parquet(XG / "team_npxg.parquet", columns=["game_id", "team_id", "npxg"])
        npx = dict(zip(zip(tn.game_id.astype(int), tn.team_id.astype(int)), tn.npxg.astype(float)))
        self.Y = {k: npx[k] - npx[(k[0], o)] for k, o in self.OPP.items() if k in npx and (k[0], o) in npx}
        sh = pd.read_parquet(XG / "shot_xg.parquet", columns=["game_id", "team_id", "period_id", "minute", "xg", "pen"])
        sh = sh[sh.game_id.isin(self.T) & (sh.pen == 0)].copy()
        assert set(sh.period_id.unique()) <= {1, 2}, "슈팅 period_id가 1·2 밖"
        sh["clock"] = np.where(sh.period_id == 1, sh.minute, sh.game_id.map(self.P1) + sh.minute - 45.0)
        self.SH = {int(m): (d.team_id.to_numpy(int), d.clock.to_numpy(float), d.xg.to_numpy(float)) for m, d in sh.groupby("game_id")}
        if outcome == "D":                                                   # diagnosis: outcome = phase-points difference D (labels26 points_clear); flow puts segment points at the segment end time
            P = pd.read_parquet(LAB / "points_clear.parquet", columns=["match_id", "team_id", "D"])
            self.Y = {(int(a), int(b)): float(c) for a, b, c in zip(P.match_id, P.team_id, P.D)}
            S = pd.read_parquet(LAB / "points_clear_seg.parquet", columns=["attempt_id", "match_id", "team_id", "pts"])
            A = pd.read_parquet(LAB / "attempts_clear.parquet", columns=["attempt_id", "match_id", "team_id", "period", "t_end"])
            S = S.merge(A, on=["attempt_id", "match_id", "team_id"], how="left"); S = S[S.match_id.isin(self.T) & (S.pts > 0)]
            assert S.t_end.notna().all() and set(S.period.unique()) <= {1, 2}, "구간 점수 시각이 없거나 period가 1·2 밖"
            S["clock"] = np.where(S.period == 1, S.t_end / 60.0, S.match_id.map(self.P1) + S.t_end / 60.0)
            self.SH = {int(m): (d.team_id.to_numpy(int), d.clock.to_numpy(float), d.pts.to_numpy(float)) for m, d in S.groupby("match_id")}
            log(f"결과 변수 = 페이즈 점수 차 D(points_clear) · 팀-경기 {len(self.Y):,} · 흐름 = 구간 점수(구간 끝 시각) {len(S):,}개", fh)
        lu = pd.read_parquet(LAB / "lineups.parquet")
        assert set(lu.loc[~lu.started, "on_period"].unique()) <= {1, 2}, "투입 on_period가 1·2 밖"
        st, on = lu[lu.started], lu[~lu.started]
        key = lambda d: list(zip(d.match_id.astype(int), d.team_id.astype(int)))
        self.START = st.groupby(["match_id", "team_id"]).player_id.apply(lambda s: {int(x) for x in s}).to_dict()
        self.GKST = st[st.is_gk].groupby(["match_id", "team_id"]).player_id.apply(lambda s: {int(x) for x in s}).to_dict()
        off = st[st.off_reason.isin(OFF_REASONS)]
        self.OFF = off.groupby(["match_id", "team_id"]).player_id.apply(lambda s: {int(x) for x in s}).to_dict()
        on_clock = np.where(on.on_period == 1, on.on_t / 60.0, on.match_id.map(self.P1) + on.on_t / 60.0)
        self.ON = {}
        for (m, t), p, c in zip(key(on), on.player_id.astype(int), on_clock):
            self.ON.setdefault((m, t), {})[p] = float(c)
        ga = pd.read_csv(A26 / "vaep_all/games.csv", usecols=["game_id", "game_date", "season"])
        ga["d"] = pd.to_datetime(ga.game_date).dt.normalize()
        self.DATE = dict(zip(ga.game_id.astype(int), ga.d))
        pl = pd.read_csv(A26 / "vaep_all/players.csv", usecols=["game_id", "team_id", "player_id", "starting_position_name"])
        self.SQ = pl.groupby(["game_id", "team_id"]).player_id.apply(lambda s: {int(x) for x in s}).to_dict()
        pr = pl.dropna(subset=["starting_position_name"]).merge(ga[["game_id", "d", "season"]], on="game_id")
        self.POSREC = pr[pr.season >= POS_FROM].sort_values(["d", "game_id"], kind="stable").reset_index(drop=True)
        self._pos = {}
        log(f"자료: 경기 {len(self.T):,} · npxG 팀-경기 {len(self.Y):,} · 비페널티 슈팅 {len(sh):,} · 선발 {len(st):,} · 투입 {len(on):,} · "
            f"아웃(교체) {len(off):,} · 명단 행 {len(pl):,} · 포지션 기록({POS_FROM}~) {len(self.POSREC):,}", fh)

    def posgroup_fn(self, season):
        """Position-group function per season: (match_id, player_id) → GK/DF/MF/FW/UNK."""
        if season in self._pos:
            return self._pos[season]
        R = self.POSREC
        static = R[R.season < season].groupby("player_id").starting_position_name.apply(lambda v: vc_first(list(v))).to_dict()
        hist = {int(p): (d.d.to_numpy(), d.starting_position_name.tolist()) for p, d in R[R.season >= season].groupby("player_id")}
        cache = {}

        def f(m, p):
            k = (m, p)
            if k not in cache:
                if p in static:
                    pos = static[p]
                else:
                    h = hist.get(p); pos = None
                    if h is not None:
                        j = int(np.searchsorted(h[0], np.datetime64(self.DATE[m], "ns"), side="left"))   # up to the date of that match (same day excluded)
                        pos = vc_first(h[1][:j]) if j else None
                cache[k] = POSG.get(pos, "UNK") if pos else "UNK"
            return cache[k]
        self._pos[season] = f
        return f

    def flow(self, m, t, ton):
        """Team npxG difference per 90 minutes after the substitution minus the value before it (t_on ≥ 15, T − t_on ≥ 5)."""
        T = self.T[m]
        if not (ton >= 15 and T - ton >= 5):
            return np.nan
        tm, ck, xg = self.SH.get(m, (np.zeros(0, int), np.zeros(0), np.zeros(0)))
        own, pre = tm == t, ck < ton
        d_pre = xg[pre & own].sum() - xg[pre & ~own].sum()
        d_post = xg[~pre & own].sum() - xg[~pre & ~own].sum()
        return d_post / (T - ton) * 90.0 - d_pre / ton * 90.0


# ---------------------------------------------------------------- test team-matches and bootstrap
def test_universe(season, fh):
    """List of test team-matches (match_id, team_id): split == 'test' of the case table if it is READY, otherwise splits.json of the main model."""
    t = TEST[season]; f = CASES_DIR / f"cases_{t}.pkl"
    if (CASES_DIR / "READY").exists() and f.exists():
        c = pd.read_pickle(f); c = c[(c.split == "test") & (c.season.astype(int) == season)]
        keys = sorted(zip(c.match_id.astype(int), c.team_id.astype(int))); src = f.name
    else:
        test = set(json.load(open(PV3 / f"{t}_full" / "splits.json"))["test"])
        g = pd.read_parquet(LAB / "games.parquet"); g = g[g.match_id.isin(test)]
        keys = sorted([(int(r.match_id), int(x)) for r in g.itertuples() for x in (r.home_team_id, r.away_team_id)]); src = f"points_v3/{t}_full/splits.json"
    log(f"시험 팀-경기 {season}: {len(keys):,} ({src}) · 팀-시즌 {len({k[1] for k in keys})}", fh)
    return keys


class Boot:
    """Team-season cluster bootstrap: CNT[b, g] = number of times team-season g is drawn in resample b (same distribution as rng.choice(gs, len(gs), replace=True) in the original)."""

    def __init__(self, teams, nb, seed):
        self.teams = sorted(teams); self.ix = {x: i for i, x in enumerate(self.teams)}; G = len(self.teams)
        rng = np.random.default_rng(seed)
        self.CNT = np.stack([np.bincount(rng.choice(G, G, replace=True), minlength=G) for _ in range(nb)]).astype(float)

    def g(self, team, v):
        return np.bincount([self.ix[x] for x in team], weights=np.asarray(v, float), minlength=len(self.teams))

    def ratio(self, num, den):
        with np.errstate(divide="ignore", invalid="ignore"):
            return (self.CNT @ num) / (self.CNT @ den)


def ci(bs):
    bs = np.asarray(bs, float)
    if not np.isfinite(bs).any():
        return np.nan, np.nan
    lo, hi = np.nanpercentile(bs, [2.5, 97.5]); return float(lo), float(hi)


def fe_slope(x, y, cell, team, bt):
    """y = a_cell + b·x: OLS slope after centring within cells (fe_ols and fe_beta of the original); each cell must lie within one team-season."""
    x, y = np.asarray(x, float), np.asarray(y, float); ok = np.isfinite(x) & np.isfinite(y)
    x, y, cell, team = x[ok], y[ok], np.asarray(cell)[ok], np.asarray(team)[ok]
    if len(x) == 0:
        return np.nan, np.full(len(bt.CNT), np.nan), 0
    ci_ = pd.factorize(cell)[0]; n = np.bincount(ci_).astype(float)
    xd = x - (np.bincount(ci_, x) / n)[ci_]; yd = y - (np.bincount(ci_, y) / n)[ci_]
    sxy, sxx = bt.g(team, xd * yd), bt.g(team, xd * xd)
    est = float(sxy.sum() / sxx.sum()) if sxx.sum() > 0 else np.nan
    return est, bt.ratio(sxy, sxx), int(len(x))


def mean_stat(v, team, bt):
    v = np.asarray(v, float); ok = np.isfinite(v); team = np.asarray(team)[ok]
    if not ok.any():
        return np.nan, np.full(len(bt.CNT), np.nan), 0
    return float(v[ok].mean()), bt.ratio(bt.g(team, v[ok]), bt.g(team, np.ones(ok.sum()))), int(ok.sum())


def res(est, bs, n, **extra):
    lo, hi = ci(bs) if bs is not None else (np.nan, np.nan)
    return dict(est=(float(est) if est is not None and np.isfinite(est) else np.nan), lo=lo, hi=hi, n=int(n), bs=bs, **extra)


# ---------------------------------------------------------------- evaluation per family × season
def evaluate(fam, season, rows, nulls, D, bt, nperm, fh):
    posf = D.posgroup_fn(season)
    n = len(rows); M = np.array([int(r["match_id"]) for r in rows]); TM = np.array([int(r["team_id"]) for r in rows])
    bad = [(m, t) for m, t in zip(M, TM) if t not in bt.ix]
    if bad:
        raise SystemExit(f"{fam} {season}: 시험 팀-시즌 밖 팀 {bad[:5]}")
    keys = list(zip(M.tolist(), TM.tolist()))
    dup = n - len(set(keys))
    Rs = [as_set(r["rec"]) for r in rows]; Cs = [as_set(r["coach"]) for r in rows]
    Ps = [(as_set(r.get("prev")) if listlike(r.get("prev")) else None) for r in rows]
    mis_c = sum(C != D.START.get(k, set()) for C, k in zip(Cs, keys))
    n11 = sum(len(R) != 11 for R in Rs)
    out = {}
    # outcome agreement and realism
    y = np.array([D.Y.get(k, np.nan) for k in keys]); pts = np.array([D.PTS.get(k, np.nan) for k in keys])
    o = np.array([len(R & C) for R, C in zip(Rs, Cs)], float)
    op = np.array([len(P & C) if P else np.nan for P, C in zip(Ps, Cs)], float)
    out["ppo"] = res(*fe_slope(o, pts, TM, TM, bt))
    out["ppo_plc"] = res(*fe_slope(op, pts, TM, TM, bt))
    out["overlap"] = res(*mean_stat(o, TM, bt))
    # gap effect, placebo, shuffle z, gap − placebo, gate
    gap = np.array([float(r["gap"]) if r.get("gap") is not None else np.nan for r in rows])
    plc = np.array([float(r["plc"]) if r.get("plc") is not None else np.nan for r in rows])

    def eff(x, mask):
        mask = mask & np.isfinite(x) & np.isfinite(y)
        if mask.sum() < 3:
            return np.nan, np.full(len(bt.CNT), np.nan), int(mask.sum())
        sd = float(np.std(x[mask], ddof=1))
        if not sd > 0:
            return np.nan, np.full(len(bt.CNT), np.nan), int(mask.sum())
        return fe_slope(np.where(mask, x / sd, np.nan), y, TM, TM, bt)
    allm = np.ones(n, bool); both = np.isfinite(gap) & np.isfinite(plc)
    out["gap_eff"] = res(*eff(gap, allm)); out["gap_plc"] = res(*eff(plc, allm))
    eb, bb, nb_ = eff(gap, both); ep, bp, _ = eff(plc, both)
    out["gap_eff_both"] = res(eb, bb, nb_); out["gap_minus_plc"] = res(eb - ep, bb - bp, nb_)
    hi1, hi2 = out["gap_eff_both"]["hi"], out["gap_minus_plc"]["hi"]
    out["gate"] = res(float(hi1 < 0 and hi2 < 0) if np.isfinite(hi1) and np.isfinite(hi2) else np.nan, None, nb_)
    if nulls is not None and np.isfinite(out["gap_eff"]["est"]):
        nulls = np.asarray(nulls, float)
        if nulls.shape[1] != n:
            raise SystemExit(f"{fam} {season}: 귀무 열 {nulls.shape[1]} ≠ 사례 {n}")
        vals = np.array([eff(gn, np.isfinite(gap))[0] for gn in nulls])
        mu, sg = float(np.nanmean(vals)), float(np.nanstd(vals, ddof=1))
        out["shuffle_z"] = res((out["gap_eff"]["est"] - mu) / max(sg, 1e-9), None, len(vals), null_mean=mu, null_sd=sg, null_vals=vals.tolist())
    else:
        out["shuffle_z"] = res(np.nan, None, 0)
    # substitutions: bring on, take off, net move, flow
    m1, m2, m3, fl = [], [], [], []
    no_sq = 0
    for i, (k, R, C) in enumerate(zip(keys, Rs, Cs)):
        m, t = k
        P = D.SQ.get(k, set()) | C; B = P - C
        onmap = D.ON.get(k, {}); ON = set(onmap) & P; no_sq += len(set(onmap) - P)
        OFF = D.OFF.get(k, set()) & C; gk = D.GKST.get(k, set()) & C; F = C - gk
        for p in sorted(B):
            m1.append((f"{i}_{posf(m, p)}", float(p in ON), float(p in R), t))
        for p in sorted(F):
            m2.append((f"{i}_{posf(m, p)}", float(p in OFF), float(p not in R), t))
        if ON or OFF:
            obs = len(R & ((C | ON) - OFF)) - len(R & C)
            Bl, Fl = sorted(B), sorted(F); kon, koff = min(len(ON), len(Bl)), min(len(OFF), len(Fl))
            rng = np.random.default_rng([season, m, t])
            rb = np.array([p in R for p in Bl], float); rf = np.array([p in R for p in Fl], float)
            a = rb[np.argsort(rng.random((nperm, len(Bl))), axis=1)[:, :kon]].sum(1) if kon else np.zeros(nperm)
            b = rf[np.argsort(rng.random((nperm, len(Fl))), axis=1)[:, :koff]].sum(1) if koff else np.zeros(nperm)
            m3.append((obs, float(np.mean(a - b)), t))
        for p in sorted(ON & B):
            fl.append((D.flow(m, t, onmap[p]), float(p in R), t))
    for key, rows_, lab in (("bring_on", m1, "투입"), ("take_off", m2, "아웃")):
        A = pd.DataFrame(rows_, columns=["cell", "yv", "xv", "team"])
        e, b_, _ = fe_slope(A.xv.to_numpy(), A.yv.to_numpy(), A.cell.to_numpy(), A.team.to_numpy(), bt)
        out[key] = res(e, b_, len({c.split("_")[0] for c in A.cell}), rows=int(len(A)), base_rate=float(A.yv.mean()) if len(A) else np.nan)
    T3 = pd.DataFrame(m3, columns=["obs", "null", "team"])
    e, b_, n3 = mean_stat((T3.obs - T3.null).to_numpy(), T3.team.to_numpy(), bt)
    out["net_move"] = res(e, b_, n3, obs_mean=float(T3.obs.mean()) if len(T3) else np.nan, null_mean=float(T3.null.mean()) if len(T3) else np.nan)
    F_ = pd.DataFrame(fl, columns=["v", "al", "team"]); F_ = F_[np.isfinite(F_.v)]
    A_, N_ = F_[F_.al == 1], F_[F_.al == 0]
    if len(A_) and len(N_):
        e = A_.v.mean() - N_.v.mean()
        b_ = bt.ratio(bt.g(A_.team, A_.v), bt.g(A_.team, np.ones(len(A_)))) - bt.ratio(bt.g(N_.team, N_.v), bt.g(N_.team, np.ones(len(N_))))
    else:
        e, b_ = np.nan, np.full(len(bt.CNT), np.nan)
    out["flow"] = res(e, b_, len(F_), n_al=int(len(A_)), n_nal=int(len(N_)), mean_al=float(A_.v.mean()) if len(A_) else np.nan,
                      mean_nal=float(N_.v.mean()) if len(N_) else np.nan)
    # formation match
    same, tsh = [], []
    for r, t in zip(rows, TM):
        cg = r.get("coach_G")
        if not listlike(cg):
            continue
        G = r.get("G")
        same.append(1.0 if not listlike(G) else float(np.array_equal(np.asarray(G, float), np.asarray(cg, float)))); tsh.append(t)
    out["shape"] = res(*mean_stat(np.array(same), np.array(tsh), bt)) if fam not in NOT_OURS else res(np.nan, None, 0)   # formation match only for rows of this study's recommender
    log(f"  {fam:14s} {season}: 사례 {n:,} (중복 {dup}) · 팀 {len(set(TM))} · 추천≠11명 {n11} · 감독 11명≠lineups 선발 {mis_c} · prev 없음 "
        f"{sum(P is None for P in Ps)} · gap 결측 {int(np.isnan(gap).sum())} · plc 결측 {int(np.isnan(plc).sum())} · 명단 밖 투입 {no_sq} · "
        f"y 결측 {int(np.isnan(y).sum())} · 귀무 {'있음 ' + str(np.shape(nulls)) if nulls is not None else '없음'}", fh)
    return out


def average(r25, r26):
    """Simple two-season average: mean of the point estimates; the resamples also average the per-season statistics."""
    out = {}
    for k, _ in METRICS:
        a, b = r25.get(k), r26.get(k)
        if a is None or b is None:
            continue
        n = a["n"] + b["n"]
        if k == "gate":
            continue
        if k == "shuffle_z":
            va, vb = a.get("null_vals"), b.get("null_vals")
            if va and vb and np.isfinite(r25["gap_eff"]["est"]) and np.isfinite(r26["gap_eff"]["est"]):
                kk = min(len(va), len(vb)); v = (np.array(va[:kk]) + np.array(vb[:kk])) / 2
                mu, sg = float(np.nanmean(v)), float(np.nanstd(v, ddof=1)); g = (r25["gap_eff"]["est"] + r26["gap_eff"]["est"]) / 2
                out[k] = res((g - mu) / max(sg, 1e-9), None, kk, null_mean=mu, null_sd=sg)
            else:
                out[k] = res(np.nan, None, 0)
            continue
        est = (a["est"] + b["est"]) / 2
        bs = (a["bs"] + b["bs"]) / 2 if a["bs"] is not None and b["bs"] is not None else None
        out[k] = res(est, bs, n)
    hi1, hi2 = out["gap_eff_both"]["hi"], out["gap_minus_plc"]["hi"]
    out["gate"] = res(float(hi1 < 0 and hi2 < 0) if np.isfinite(hi1) and np.isfinite(hi2) else np.nan, None, out["gap_minus_plc"]["n"])
    return out


# ---------------------------------------------------------------- output
def fmt(r, k, nd=3):
    if r is None or not np.isfinite(r["est"]):
        return "–"
    if k == "gate":
        return "통과" if r["est"] == 1 else "실패"
    if k == "shuffle_z":
        return f"{r['est']:+.2f}"
    if k in ("overlap",):
        s = f"{r['est']:.2f}"
    elif k == "shape":
        s = f"{r['est'] * 100:.1f}%"
        return s + (f" [{r['lo'] * 100:.1f}, {r['hi'] * 100:.1f}]" if np.isfinite(r["lo"]) else "")
    else:
        s = f"{r['est']:+.{nd}f}"
    if np.isfinite(r["lo"]):
        s += f" [{r['lo']:+.{nd}f}, {r['hi']:+.{nd}f}]" if k != "overlap" else f" [{r['lo']:.2f}, {r['hi']:.2f}]"
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--families", default="", help="쉼표 목록(생략 = rec 폴더의 덤프 전부)")
    ap.add_argument("--seasons", default="2025,2026")
    ap.add_argument("--rec-dir", default=str(REC_DIR))
    ap.add_argument("--out", default=str(OUT_DIR))
    ap.add_argument("--nboot", type=int, default=2000)
    ap.add_argument("--nperm", type=int, default=200)
    ap.add_argument("--tag", default="table3", help="출력 파일 이름 앞부분")
    ap.add_argument("--outcome", choices=["npxg", "D"], default="npxg", help="격차 효과·플라시보·흐름의 결과 변수(기본 npxG 차; D = 페이즈 점수 차, 진단용)")
    a = ap.parse_args()
    rec_dir, out = Path(a.rec_dir), Path(a.out); out.mkdir(parents=True, exist_ok=True)
    seasons = [int(s) for s in a.seasons.split(",") if s]
    T0 = time.time(); fh = open(out / f"{a.tag}.log", "w")
    log(f"evalc {time.strftime('%Y-%m-%d %H:%M:%S')} · 덤프 {rec_dir} · 출력 {out} · 부트스트랩 {a.nboot} · 순이동 귀무 {a.nperm}", fh)
    log(HEADER, fh)
    found = sorted({m.group(1) for f in rec_dir.glob("*.pkl") if (m := re.match(r"^(.+)_(\d{4})\.pkl$", f.name))})
    fams = [f for f in a.families.split(",") if f] or sorted(found, key=lambda f: (list(LABEL).index(f) if f in LABEL else 99, f))
    log(f"가족: {fams} (rec 폴더에 있는 것: {found})", fh)
    D = Data(fh, a.outcome)
    R = {}; draws = {}
    for s in seasons:
        keys = test_universe(s, fh)
        bt = Boot({k[1] for k in keys}, a.nboot, [0, s])
        for f in fams:
            p = rec_dir / f"{f}_{s}.pkl"
            if not p.exists():
                log(f"  ⚠ {f} {s}: 덤프 없음 — 건너뜀 ({p})", fh); continue
            rows = pd.read_pickle(p)
            rows = rows.to_dict("records") if isinstance(rows, pd.DataFrame) else list(rows)
            pn = rec_dir / f"{f}_{s}_nulls.npy"; nulls = np.load(pn) if pn.exists() else None
            notest = len({(int(r["match_id"]), int(r["team_id"])) for r in rows} - set(keys))
            other = sum(int(r.get("season", s)) != s for r in rows)
            if notest or other:
                log(f"  ⚠ {f} {s}: 시험 팀-경기 밖 사례 {notest} · 다른 시즌 행 {other}", fh)
            R.setdefault(f, {})[str(s)] = evaluate(f, s, rows, nulls, D, bt, a.nperm, fh)
    for f in R:
        if all(str(s) in R[f] for s in (2025, 2026)):
            R[f]["avg"] = average(R[f]["2025"], R[f]["2026"])
    # JSON, CSV, resamples
    js = dict(meta=dict(created=time.strftime("%Y-%m-%d %H:%M:%S"), rec_dir=str(rec_dir), nboot=a.nboot, nperm=a.nperm, seasons=seasons,
                        boot_seed="numpy default_rng([0, season]), 팀-시즌 군집, 모든 열·가족 공통", ci="백분위 2.5/97.5",
                        metrics={k: v for k, v in METRICS}, differences_from_orig=HEADER.strip().split("\n")),
              families={})
    rows_csv = []
    for f in R:
        js["families"][f] = dict(label=LABEL.get(f, f), ours=f not in NOT_OURS, seasons={})
        for s, rr in R[f].items():
            js["families"][f]["seasons"][s] = {k: {kk: vv for kk, vv in v.items() if kk not in ("bs", "null_vals")} for k, v in rr.items()}
            for k, v in ((k, rr[k]) for k, _ in METRICS if k in rr):
                rows_csv.append(dict(family=f, label=LABEL.get(f, f), season=s, metric=k, metric_ko=MKO[k], est=v["est"], lo=v["lo"], hi=v["hi"], n=v["n"]))
                if v.get("bs") is not None:
                    draws[f"{f}|{s}|{k}"] = np.asarray(v["bs"], float)
    clean = lambda o: None if isinstance(o, float) and not np.isfinite(o) else o
    def walk(o):
        if isinstance(o, dict): return {k: walk(v) for k, v in o.items()}
        if isinstance(o, list): return [walk(v) for v in o]
        if isinstance(o, (np.floating, np.integer)): return clean(o.item())
        return clean(o)
    json.dump(walk(js), open(out / f"{a.tag}.json", "w"), ensure_ascii=False, indent=1)
    pd.DataFrame(rows_csv).to_csv(out / f"{a.tag}.csv", index=False)
    np.savez_compressed(out / f"{a.tag}_boot.npz", **draws)
    # summary table
    cols = ["gap_eff", "shuffle_z", "gap_minus_plc", "gate", "ppo", "ppo_plc", "bring_on", "take_off", "net_move", "flow", "overlap", "shape"]
    for s in [str(x) for x in seasons] + (["avg"] if any("avg" in R[f] for f in R) else []):
        log(f"\n[표 3·D3/D6 꼴 — {s}] 점추정 [95% 구간] (n은 표 CSV)", fh)
        for f in R:
            if s not in R[f]:
                continue
            rr = R[f][s]
            log(f"  {LABEL.get(f, f)}  ({f})", fh)
            log("    " + " · ".join(f"{MKO[k]} {fmt(rr.get(k), k)}" for k in cols[:6]), fh)
            log("    " + " · ".join(f"{MKO[k]} {fmt(rr.get(k), k)}" for k in cols[6:]), fh)
    log(f"\n저장: {out / (a.tag + '.json')} · {out / (a.tag + '.csv')} · {out / (a.tag + '_boot.npz')} · {time.time() - T0:.0f}초", fh)
    fh.close()


if __name__ == "__main__":
    main()
