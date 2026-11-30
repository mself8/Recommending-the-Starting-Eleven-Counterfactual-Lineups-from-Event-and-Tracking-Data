"""Copy of train_points_def.py (md5 8311ac2f, the current main model) for two ablations. Difference: two groups are added to --team-cols (everything else is the same as the original).
  nomc = without the match-condition terms (home, Elo difference): only the two team-record columns (own scoring record P̄⁺, opponent conceding record P̄⁻); initial values and matching linear baseline Btr (= per-phase Poisson regression on those two columns; adds one column to the baseline table)
  notr = without the team-record terms: only the two match-condition columns (Elo difference, home); initial values and matching linear baseline B1 (an existing baseline)
Copy of train_points.py (md5 e0f766b6, training code of the main VAEP-version model). One difference: the player auxiliary head grows from 5 outputs (attack) to 10 (5 attack + 5 defence) (for the defensive split experiment).
  Defensive targets (def_targets.py): d_hb·d_mb·d_lb·d_dt·d_ds = prevented points × DEFCON blocks (high, medium and low block, defending transition, defending set play = opponent phases 0–4). The attacking targets v_* are the same as in the VAEP version (S6). --player-aux folder = final_vaep_def/A or B.
  log E[d_{p,φ}] = log(minutes / 90) + c'_φ + γ'_φ·F_opp(φ) + ω'_φ·v_p      (F_opp = the 4 attacking-side team terms of the opponent team in that match (opponent's past value · own past conceded value · Elo difference · home); the player stops the opponent's attack, so the team terms of the opponent's row are used)
  Loss = L_team + λ·(c_att·L_att + c_def·L_def), with c = T0 / A0 computed separately for attack and defence in the same way (A0 = deviance of the base prediction for those auxiliary cells). λ is the same for attack and defence ⇒ the multiplier of the attack term is the same as in the VAEP version.
  Matches without DEFCON values (126485 in 2024) have missing defensive targets, so only the defensive cells of that match are removed from the loss (the attacking cells stay).
  Selection, early stopping, epochs, set block, seeds and prediction are the same as in train_points.py (selection by team deviance only).
Prediction of team-match phase points (the target is changed to phase points).
Target = labels/points_clear.parquet: point sum per team-match × 5 attacking phases (build-up→create 1 · create→finish 2 · finish→shot 3, points of skipped steps included, 0 if the ball is lost).

Model (the structure of the attempt model with only the output changed; the encoder, player vectors, score head, team terms and the two-team set block are the same):
  log E[P_{A,φ}] = base_φ + team terms_φ·[own value_φ, opponent value in the paired defending phase_φ, Elo difference, home] + Σ_{players of A} w_p·attack_φ(p) − Σ_{players of B} w_p·defence_{paired φ}(p) + interaction_φ
  - Team terms follow the 'unified' principle: the points-based team terms of the label step (own past points per phase, points the opponent conceded in the paired defending phase in past matches; 45-day half-life + pseudo-observations; pre-match values).
    The file and the column prefixes are given with --team-terms, --tt-own and --tt-opp (the defaults are the older past success and stop rates, for synthetic checks).
  - w_p = minutes played / match length (first half + second half, games.parquet p1_end + p2_end). Training and the on-pitch mode weight every player who played by playing time;
    the pre-match mode sets w = 1 for the 11 starters. Home is part of the team terms (as in B2).
  - Interaction = two-team set block (attacking team side 0, defending team side 1) → 5 phases. The set is all players who played in the on-pitch mode and the starters in the pre-match mode.
    The key-side log w_p is added to the attention scores (in both SAB and PMA). In the pre-match mode w = 1, so the added value is 0.
  - Loss = Poisson deviance (log link). The base and the team terms start from the B2 fit; the score head and the last interaction layer start at 0.
Baselines (Poisson regression per phase, no regularization; team terms standardized per phase on the first 80% of team-matches, missing = 0):
  B0 = constant, B0h = [home], B1 = [Elo difference, home], B2 = [past success rate_φ, opponent's past stop rate_φ, Elo difference, home]
Training rules (same as the other runs): learning-rate grid {1e-4, 3e-4, 1e-3}, validation on the last 20% of matches of the training period in date order (Poisson deviance in the pre-match mode), early stopping (patience 10, at most 60),
  stage 2 (set block only, the starting point is also a candidate) + WARM_INNER, mean over 5 seeds, inputs standardized on the player-match rows of the first 80% of matches (clipped at ±5), no season dummies, 7 excluded matches.
Outputs: <out>/pred_test.parquet (one row per team-match × phase: target, baselines and mean model predictions), result.json, run.log, splits.json. The metrics are computed by report_points.py.
Player auxiliary targets (--player-aux; method A, 'predict the points of each player directly'): an auxiliary head that outputs the expected points per 90 minutes per phase from the player vector v_p is added and trained jointly in stage 1.
  log E[s_{p,φ}] = log(minutes / 90) + c_φ + γ_φ·[own value, opponent value, Elo difference, home] (team terms of the player's team) + ω_φ·v_p   (s = final stage-0 player-match-phase points; test matches are not used)
  Loss = team loss ÷ T0 + λ × player loss ÷ A0 (loss = mean deviance per cell; T0, A0 = deviance of a base prediction that outputs only the phase means, without player or team information). In practice the whole loss is multiplied by T0: L_team + λ·(T0/A0)·L_player (with λ = 0 it is exactly the plain team loss).
  Player loss = Poisson (default) or Tweedie deviance (--aux-dist, --aux-tw). λ in {0.1, 0.3, 1.0} is chosen together with the learning rate by the validation team deviance (the player deviance is only reported). The prediction (team total points) is unchanged.
  The linear terms of the auxiliary head start from a per-phase Poisson regression on the player-matches of the training period (minutes as exposure); ω starts at 0. Without the auxiliary head (default) the computation and the random-number order are unchanged.
  Leakage rules: player points are read only from the training-season files and attached only to training matches (fit + validation) (stops if any test match is found). All player history rows used for a sample come before that match's date (stops on any violation).
--deterministic: torch.use_deterministic_algorithms(True) strict, CUBLAS_WORKSPACE_CONFIG=:4096:8, cudnn.deterministic (for reproducible results).
python train_points.py --test A --tensor-dir <tensor_v2> --out <folder> [--shuffle-labels]
"""
import repo_paths as RP
import argparse, json, math, os, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import PoissonRegressor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mcommon import PIPE, PH_ALIAS, SPLITS, HIST_K, log
import inputs, data, labels
from nets import SAB, PMA, seg_sum
from train_npxg import Encoder

BCOLS = {"B0": [], "B0h": [3], "B1": [2, 3], "B2": [0, 1, 2, 3], "Btr": [0, 1]}             # team-term columns: 0 own value_φ · 1 opponent value in the paired defending phase_φ · 2 Elo difference · 3 home
TEAMCOLS = {"full": ([0, 1, 2, 3], "B2"), "home": ([3], "B0h"), "nomc": ([0, 1], "Btr"), "notr": ([2, 3], "B1")}            # columns of the model team terms and the matching linear baseline (initial values). home = 'players + home only' (as in the earlier pipeline)
EXCL = f"{RP.DATA}/pipe/labels/exclude_lineup.csv"            # old default (= the list of the default root). Runs use default_exclude(root)


def default_exclude(root):
    """Default exclusion list = <root>/labels/exclude_lineup.csv (follows --root; for the default root it is the same file as EXCL)."""
    return str(Path(root) / "labels" / "exclude_lineup.csv")


def load_points(root, name="points_clear"):
    """→ match_id, team_id, y0…y4 (point sums of phases 0–4). Reads both the long format (phase column + points column) and the wide format (one column per phase).
    points_clear*_test.parquet are test files of an old rule and are not read."""
    assert "_test" not in name, f"{name}: 옛 규칙의 시험 파일은 쓰지 않는다"
    P = pd.read_parquet(Path(root) / "labels" / f"{name}.parquet"); cols = list(P.columns)
    pc = next((c for c in ("phase_code", "ph", "phase") if c in cols), None); vc = next((c for c in ("points", "point", "pts", "score") if c in cols), None)
    if pc and vc:
        P["k"] = P[pc].map(lambda v: PH_ALIAS.get(v, v)).astype(int)
        W = P.pivot_table(index=["match_id", "team_id"], columns="k", values=vc, aggfunc="sum").reindex(columns=range(5)).fillna(0.0)
    else:
        pick = [[c for c in cols if c.split("_")[-1] == s and c not in ("match_id", "team_id")] for s in labels.PHS]
        assert all(len(c) == 1 for c in pick), f"점수 표 열을 읽지 못했다: {cols}"
        W = P.set_index(["match_id", "team_id"])[[c[0] for c in pick]]; W.columns = range(5)
    W.columns = [f"y{k}" for k in range(5)]; W = W.reset_index().astype({"match_id": np.int64, "team_id": np.int64})
    assert not W.duplicated(["match_id", "team_id"]).any() and (W[[f"y{k}" for k in range(5)]] >= 0).all().all()
    return W


def team_matches(root, test, excl, PI, points):
    """Match lists of the test (training and test) and the team-match table. Only matches in which both teams have points, 11 starters and an input date."""
    lab = Path(root) / "labels"; G = pd.read_parquet(lab / "games.parquet"); G["dur"] = (G.p1_end + G.p2_end) / 60.0
    tr_s, te_s = SPLITS[test]; G = G[G.season.isin(list(tr_s) + [te_s]) & ~G.match_id.isin(list(excl)) & G.match_id.isin(list(PI.match_day))]
    L = pd.read_parquet(lab / "lineups.parquet", columns=["match_id", "team_id", "player_id", "started", "minutes"])
    L = L[L.match_id.isin(G.match_id)]; n11 = L[L.started.astype(bool)].groupby(["match_id", "team_id"]).size()
    pk = set(zip(points.match_id, points.team_id)); ok = []
    for r in G.itertuples():
        ok.append(all((r.match_id, t) in pk and n11.get((r.match_id, t), 0) == 11 for t in (r.home_team_id, r.away_team_id)))
    G = G[np.array(ok, bool)].copy(); order = lambda ms: sorted(ms, key=lambda m: (PI.match_day[m], m))
    train_m = order(G.match_id[G.season.isin(tr_s)]); test_m = order(G.match_id[G.season == te_s]); cut = int(0.8 * len(train_m))
    return G.set_index("match_id"), L, train_m[:cut], train_m[cut:], test_m, int(len(ok) - sum(ok))


def load_team_terms(root, name="team_terms_clear", own="sr_", opp="opp_stop_", log_=False):
    """Team-term table: match_id, team_id, own value per phase (own + bu…sp), opponent value in the paired defending phase (opp + bu…sp), elo_diff, home.
    Runs under the 'unified' principle pass the points-based team-term file of the label step and its column prefixes. If Elo difference and home are missing, they are joined from team_terms_clear."""
    assert "_test" not in name, f"{name}: 시험 파일은 쓰지 않는다"
    lab = Path(root) / "labels"; T = pd.read_parquet(name if str(name).endswith(".parquet") else lab / f"{name}.parquet")   # a .parquet path selects that file (e.g. team records without the faulty matches)
    need = [own + p for p in labels.PHS] + [opp + p for p in labels.PHS]; miss = [c for c in need if c not in T.columns]
    assert not miss, f"{name}: 팀 항 열이 없다 {miss} (있는 열: {list(T.columns)})"
    if labels.TT_ELO not in T.columns or labels.TT_HOME not in T.columns:
        T = T.drop(columns=[c for c in (labels.TT_ELO, labels.TT_HOME) if c in T.columns]).merge(
            pd.read_parquet(lab / "team_terms_clear.parquet", columns=["match_id", "team_id", labels.TT_ELO, labels.TT_HOME]), on=["match_id", "team_id"], how="left")
    T = T[["match_id", "team_id"] + need + [labels.TT_ELO, labels.TT_HOME]].copy(); T.columns = ["match_id", "team_id"] + [f"own_{p}" for p in labels.PHS] + [f"opp_{p}" for p in labels.PHS] + ["elo_diff", "home"]
    if log_:                                                               # same transform as B2 of the label step: log(pp_φ), log(pc_φ) (clipped below at 1e-3); missing values stay (0 after standardization)
        for c in [f"own_{p}" for p in labels.PHS] + [f"opp_{p}" for p in labels.PHS]: T[c] = np.log(T[c].clip(lower=1e-3))
    return T.astype({"match_id": np.int64, "team_id": np.int64})


def team_feats(T, keys):
    """Raw team terms per phase for each team-match [n, 5, 4] = [own value_φ, opponent value in the paired defending phase_φ, Elo difference, home] (table of load_team_terms)."""
    assert not T.duplicated(["match_id", "team_id"]).any(), "팀 항 표에 같은 (경기, 팀) 행이 둘 이상"
    M = pd.DataFrame(keys, columns=["match_id", "team_id"]).merge(T, on=["match_id", "team_id"], how="left")
    F = np.zeros((len(M), 5, 4)); F[:, :, 0] = M[[f"own_{p}" for p in labels.PHS]].to_numpy(np.float64); F[:, :, 1] = M[[f"opp_{p}" for p in labels.PHS]].to_numpy(np.float64)
    F[:, :, 2] = M["elo_diff"].to_numpy(np.float64)[:, None]; F[:, :, 3] = M["home"].astype(float).to_numpy()[:, None]
    return F


class Scaler:
    """Mean and standard deviation per phase from the first 80% of team-matches; missing values become 0 (= the mean)."""
    def __init__(self, F):
        self.mu = np.nan_to_num(np.nanmean(F, 0)); sd = np.nanstd(F, 0); self.sd = np.where(sd > 1e-9, sd, 1.0)

    def __call__(self, F): return np.nan_to_num((F - self.mu) / self.sd, nan=0.0).astype(np.float32)


def fit_baselines(Fz, Y):
    """Fz [n, 5, 4], Y [n, 5] → {name: [(intercept, coefficients) per phase]}."""
    out = {}
    for nm, c in BCOLS.items():
        out[nm] = []
        for k in range(5):
            if not c: out[nm].append((float(np.log(max(Y[:, k].mean(), 1e-9))), np.zeros(0))); continue
            pr = PoissonRegressor(alpha=0.0, max_iter=5000, tol=1e-10).fit(Fz[:, k, c], Y[:, k]); out[nm].append((float(pr.intercept_), pr.coef_.astype(np.float64)))
    return out


def predict_baselines(fits, Fz):
    z0 = np.zeros(len(Fz))                                                   # B0: constant (the same value for every team-match)
    return {nm: np.stack([np.exp(b + (Fz[:, k, BCOLS[nm]] @ w if len(w) else z0)) for k, (b, w) in enumerate(par)], 1) for nm, par in fits.items()}


def build(ms, G, L, PI, prow, K=HIST_K):
    """Per match: history tokens of the home and away players (starters or players who played), side (0 home · 1 away), on-pitch weight w = minutes / match length, pre-match weight = 1 for starters."""
    day = PI.meta.day.to_numpy(); Lg = {m: d for m, d in L.groupby("match_id")}; out = []
    for m in ms:
        g = G.loc[m]; dm = PI.match_day[m]; D = Lg[m]; D = D[D.started.astype(bool) | (D.minutes > 0)]
        rows, dts, seg, side, wp, w0, pid, mn = [], [], [], [], [], [], [], []
        for i, r in enumerate(D.itertuples()):
            rr = prow.get(PI.pid_map.get(int(r.player_id), int(r.player_id)), np.zeros(0, np.int64)); rr = rr[day[rr] < dm][-K:]
            if len(rr) == 0: rr = np.array([-1]); d_ = np.zeros(1, np.float32)
            else: d_ = (dm - day[rr]).astype(np.float32)
            rows.append(rr); dts.append(d_); seg.append(np.full(len(rr), i)); side.append(0 if r.team_id == g.home_team_id else 1)
            wp.append(float(np.clip(r.minutes / g.dur, 0.0, 1.0))); w0.append(1.0 if bool(r.started) else 0.0); pid.append(int(r.player_id)); mn.append(float(r.minutes))
        assert set(side) == {0, 1}
        out.append(dict(rows=np.concatenate(rows), dt=np.concatenate(dts), seg=np.concatenate(seg), side=np.array(side), w_pitch=np.array(wp, np.float32), w_pre=np.array(w0, np.float32),
                        pid=np.array(pid, np.int64), mins=np.array(mn, np.float64)))                                # player IDs and minutes (for the auxiliary targets; not used in any other computation)
    return out


DEFC = [f"d_{p}" for p in ("hb", "mb", "lb", "dt", "ds")]                       # defensive target columns (final_vaep_def, def_targets.py): high, medium and low block, defending transition, defending set play = opponent phases 0–4


def load_player_points(d, seasons, unit):
    """Stage-0 player phase points → {(match_id, player_id): [10]}: first 5 = attack <unit>_bu…<unit>_sp (missing = 0), last 5 = defence d_hb…d_ds. Reads <d>/<season>.parquet for the training seasons only (the test-season file is not opened).
    Defence is missing only in matches without DEFCON values (the whole match) and is kept missing: attach_aux removes the defensive cells of that match from the loss. Stops on a duplicated player-match or a negative value."""
    need = [f"{unit}_{p}" for p in labels.PHS]; out = {}
    for s in seasons:
        f = Path(d) / f"{s}.parquet"; assert f.exists(), f"선수 페이즈 점수 파일이 없다: {f}"
        P = pd.read_parquet(f); miss = [c for c in ["match_id", "player_id"] + need + DEFC if c not in P.columns]; assert not miss, f"{f}: 열이 없다 {miss} (있는 열: {list(P.columns)})"
        assert not P.duplicated(["match_id", "player_id"]).any(), f"{f}: 같은 (경기, 선수) 행이 둘 이상"
        V = np.nan_to_num(P[need].to_numpy(np.float64), nan=0.0); assert (V > -1e-9).all(), f"{f}: 음수 점수"
        Q = P[DEFC].to_numpy(np.float64); nan = np.isnan(Q).any(1); assert np.isnan(Q[nan]).all() and (Q[~nan] > -1e-9).all(), f"{f}: 수비 열의 결측·음수"
        bad = set(P.match_id[nan]) & set(P.match_id[~nan]); assert not bad, f"{f}: 같은 경기에 수비 정답이 있는 선수와 없는 선수가 섞여 있다 {sorted(bad)[:3]}"
        for m, pid, v, q in zip(P.match_id.astype(np.int64), P.player_id.astype(np.int64), np.clip(V, 0.0, None), np.where(nan[:, None], np.nan, np.clip(Q, 0.0, None))): out[int(m), int(pid)] = np.concatenate([v, q])
    return out


def gk_rows(root, matches):
    """(match, player) pairs in which the player played as goalkeeper (lineups is_gk; removed from the auxiliary targets)."""
    G = pd.read_parquet(Path(root) / "labels" / "lineups.parquet", columns=["match_id", "player_id", "is_gk"]); G = G[G.match_id.isin(set(matches)) & G.is_gk.astype(bool)]
    return set(zip(G.match_id.astype(int), G.player_id.astype(int)))


def assert_history(S, ms, PI):
    """History date check: every player history row used for a sample comes before that match's date (0 rows on the same day or later). Stops on any violation → number of rows checked."""
    day = PI.meta.day.to_numpy(); bad = n = 0
    for i, m in enumerate(ms):
        r = S[i]["rows"]; r = r[r >= 0]; n += len(r); bad += int((day[r] >= PI.match_day[m]).sum())
    assert bad == 0, f"이력 날짜 위반 {bad}건"; return n


def aux_scale(Y, S, I):
    """Deviance (mean per cell) of a base prediction that outputs only the phase means, without player or team information: team T0 = phase mean of the team-match points; player A0 (attack and defence separately, same formula) = per-phase mean per 90 minutes over outfield player-matches with minutes played × minutes / 90. → (T0, A0 attack, A0 defence)."""
    yt = Y[I].reshape(-1, 5).astype(np.float64); t0 = deviance(yt, np.broadcast_to(yt.mean(0), yt.shape)); out = [float(t0)]
    for mk, cols in (("ax_ok", slice(0, 5)), ("ax_okd", slice(5, 10))):
        ya = np.concatenate([S[i]["ax_y"][S[i][mk]][:, cols] for i in I]).astype(np.float64); ea = np.concatenate([np.exp(S[i]["ax_off"][S[i][mk]]) for i in I]).astype(np.float64); r = ya.sum(0) / ea.sum(); mu = np.clip(r[None] * ea[:, None], 1e-9, None); out.append(deviance(ya, mu))
    return tuple(out)


def attach_aux(S, ms, PP, GK, allowed):
    """Attaches to each sample (match) the player auxiliary targets ax_y [n, 10] (5 attack + 5 defence), the masks ax_ok (outfield players who played in a training match in allowed; attacking cells) and ax_okd (those of them with defensive targets for that match; defensive cells), and the offset ax_off = log(minutes / 90).
    Matches outside allowed (training-season matches: fit + validation), i.e. test matches, are all False and do not enter the loss. Player-matches with minutes that are missing from PP get 0 attacking points, and their defensive cells are removed as unknown (the counts are returned)."""
    n_ok = n_miss = n_okd = n_nodef = 0
    for i, m in enumerate(ms):
        e = S[i]; n = len(e["pid"]); y = np.zeros((n, 10), np.float32); ok = np.zeros(n, bool); okd = np.zeros(n, bool)
        if int(m) in allowed:
            for j in range(n):
                p = int(e["pid"][j])
                if e["mins"][j] <= 0 or (int(m), p) in GK: continue
                ok[j] = True; n_ok += 1; q = PP.get((int(m), p))
                if q is None: n_miss += 1
                else:
                    y[j, :5] = q[:5]
                    if np.isfinite(q[5:]).all(): y[j, 5:] = q[5:]; okd[j] = True; n_okd += 1
                    else: n_nodef += 1
        e["ax_y"], e["ax_ok"], e["ax_okd"], e["ax_off"] = y, ok, okd, np.log(np.maximum(e["mins"], 1e-3) / 90.0).astype(np.float32)    # players with 0 minutes have ok = False and are not used
    return dict(n_ok=n_ok, n_miss=n_miss, n_okd=n_okd, n_nodef=n_nodef)


def aux_glm(D, sel):
    """Initial values of the linear terms of the auxiliary head: Poisson regression per phase, log(points/minutes) = intercept + γ·team terms (minutes = exposure, no regularization), players of the matches in sel only (attack = ax_ok with the team terms of the player's team, defence = ax_okd with the team terms of the opponent team) → (10 intercepts, coefficients [10, nf])."""
    c, g = [], []
    for mk, opp, cols in (("ax_ok", False, 0), ("ax_okd", True, 5)):
        X, Y, w = [], [], []
        for i in sel:
            e = D.S[i]; ok = e[mk]
            if not ok.any(): continue
            Fm = D.F[i].cpu().numpy(); sd_ = e["side"][ok]; X.append(Fm[1 - sd_ if opp else sd_]); Y.append(e["ax_y"][ok][:, cols:cols + 5]); w.append(np.maximum(e["mins"][ok], 1e-3) / 90.0)
        X, Y, w = np.concatenate(X), np.concatenate(Y), np.concatenate(w)
        for k in range(5):
            pr = PoissonRegressor(alpha=0.0, max_iter=5000, tol=1e-10).fit(X[:, k], Y[:, k] / w, sample_weight=w); c.append(float(pr.intercept_)); g.append(pr.coef_.astype(np.float64))
    return np.array(c), np.stack(g)


class Data:
    """Targets of match i: Y[i] = [home 5, away 5]; team terms F[i] = [home, away] × 5 × (number of model team-term columns)."""
    def __init__(self, S, Y, F, zr, dev):
        self.S, self.zr, self.dev = S, zr, dev; self.Y = torch.as_tensor(Y, dtype=torch.float32, device=dev); self.F = torch.as_tensor(F, dtype=torch.float32, device=dev)

    def batch(self, sel):
        rows, dts, segs, gi, wp, w0, off = [], [], [], [], [], [], 0
        for j, i in enumerate(sel):
            e = self.S[i]; r = e["rows"].copy(); r[r < 0] = self.zr; n = len(e["side"])
            rows.append(r); dts.append(e["dt"]); segs.append(e["seg"] + off); gi.append(2 * j + e["side"]); wp.append(e["w_pitch"]); w0.append(e["w_pre"]); off += n
        gi = np.concatenate(gi); b = dict(rows=torch.as_tensor(np.concatenate(rows)).to(self.dev), dt=torch.as_tensor(np.concatenate(dts)).to(self.dev),
                                          seg=torch.as_tensor(np.concatenate(segs)).to(self.dev), n_tgt=off, gi=torch.as_tensor(gi).to(self.dev), n_team=2 * len(sel))
        for nm, w in (("pitch", np.concatenate(wp)), ("pre", np.concatenate(w0))):
            b[f"w_{nm}"] = torch.as_tensor(w).to(self.dev); keep = w > 0; idx, row, pos, sd = [], [], [], []
            for t in range(2 * len(sel)):                                    # set t = side t%2 attacking in match t//2: attacking team players, then defending team players
                a_ = np.flatnonzero(keep & (gi == t)); d_ = np.flatnonzero(keep & (gi == (t ^ 1)))
                idx += [a_, d_]; row.append(np.full(len(a_) + len(d_), t)); pos.append(np.arange(len(a_) + len(d_))); sd += [np.zeros(len(a_), np.int64), np.ones(len(d_), np.int64)]
            b[f"set_{nm}"] = dict(idx=torch.as_tensor(np.concatenate(idx)).to(self.dev), row=torch.as_tensor(np.concatenate(row)).to(self.dev), pos=torch.as_tensor(np.concatenate(pos)).to(self.dev),
                                  side=torch.as_tensor(np.concatenate(sd)).to(self.dev), m=int(max(len(p) for p in pos)))
        ix = torch.as_tensor(np.asarray(sel), device=self.dev)
        b["F"] = self.F[ix].reshape(-1, 5, self.F.shape[-1])
        if "ax_y" in self.S[sel[0]]:                                          # player auxiliary targets (attach_aux): per player 5 attack + 5 defence points, two masks and the minutes offset (same player order as the other player columns)
            b["ax_y"] = torch.as_tensor(np.concatenate([self.S[i]["ax_y"] for i in sel])).to(self.dev); b["ax_ok"] = torch.as_tensor(np.concatenate([self.S[i]["ax_ok"] for i in sel])).to(self.dev); b["ax_okd"] = torch.as_tensor(np.concatenate([self.S[i]["ax_okd"] for i in sel])).to(self.dev)
            b["ax_off"] = torch.as_tensor(np.concatenate([self.S[i]["ax_off"] for i in sel])).to(self.dev)
        return b, self.Y[ix].reshape(-1, 5)                                   # team order: [home, away] for each match


def seg_softmax2(s, seg, n):
    """Softmax of [rows, P] scores within each target (seg), separately for each phase column."""
    mx = torch.full((n, s.shape[1]), -1e30, dtype=s.dtype, device=s.device).scatter_reduce(0, seg[:, None].expand(-1, s.shape[1]), s, reduce="amax", include_self=True)
    e = torch.exp(s - mx[seg]); return e / seg_sum(e, seg, n)[seg]


class PhaseEncoder(Encoder):
    """Per-phase player vectors (test variant): the phase tokens of the match encoder are not summed, and the history pooling (decay + attention) is also done per phase → [targets, P, h].
    The decay weights are the same as in Encoder; the attention scores apply the same layers (att, dt) to each phase token."""
    def forward(self, Xg, b):
        tok = self.menc.forward_phases(Xg[b["rows"]]); dt, seg, n = b["dt"], b["seg"], b["n_tgt"]           # [rows, P, h]
        w = torch.exp(-self.lam * dt); w = w / seg_sum(w, seg, n).clamp(min=1e-6)[seg]
        sc = seg_softmax2(self.att(tok + self.dt(torch.log1p(dt).unsqueeze(-1))[:, None]).squeeze(-1), seg, n)   # [rows, P]
        return seg_sum((w[:, None] + sc).unsqueeze(-1) * tok, seg, n)                                       # [targets, P, h]


class GroupEncoder(Encoder):
    """Phase-group player vectors (combination tests C and E): one token per group (sum of the phase parts in the group, the same out layer) and history pooling (separate attention layers per group) → [targets, number of groups, h].
    The groups share the encoder weights. C = 5 attacking cells · 5 defending cells, E = build-up / create + finish / transition / set play, and the paired defending groups."""
    def __init__(self, PI, h, drop, groups):
        super().__init__(PI, h, drop); self.groups = [list(gr) for gr in groups]; del self.att, self.dt
        self.gatt = nn.ModuleList([nn.Sequential(nn.Tanh(), nn.Linear(h, 1)) for _ in self.groups]); self.gdt = nn.ModuleList([nn.Linear(1, h) for _ in self.groups])

    def forward(self, Xg, b):
        m, sv = self.menc.phase_parts(Xg[b["rows"]]); dt, seg, n = b["dt"], b["seg"], b["n_tgt"]
        tok = torch.stack([self.menc.out(torch.cat([torch.relu(m[:, gr].sum(1)), sv], -1)) for gr in self.groups], 1)        # [rows, groups, h]
        w = torch.exp(-self.lam * dt); w = w / seg_sum(w, seg, n).clamp(min=1e-6)[seg]; ldt = torch.log1p(dt).unsqueeze(-1)
        sc = seg_softmax2(torch.stack([self.gatt[j](tok[:, j] + self.gdt[j](ldt)).squeeze(-1) for j in range(len(self.groups))], 1), seg, n)
        return seg_sum((w[:, None] + sc).unsqueeze(-1) * tok, seg, n)                                       # [targets, groups, h]


GROUPS = {"C": [[0, 1, 2, 3, 4], [5, 6, 7, 8, 9]], "E": [[0], [1, 2], [3], [4], [5], [6, 7], [8], [9]]}   # score cells: attack 0–4 (build-up, create, finish, transition, set play), defence 5–9 (paired defending phases)


def corr_pen(sc, b):
    """Phase mean of the squared correlation between paired attack and defence ratings (players who played in the batch; combination test D)."""
    m = b["w_pitch"] > 0; A = sc[m, :5] - sc[m, :5].mean(0); Dd = sc[m, 5:] - sc[m, 5:].mean(0)
    c = (A * Dd).sum(0) / (A.norm(dim=0) * Dd.norm(dim=0)).clamp(min=1e-8); return (c ** 2).mean()


class PointsNet(nn.Module):
    def __init__(self, PI, h=16, drop=0.2, heads=4, nf=4, phase_vec=False, phase_corr=False, groups=None, aux=False):
        super().__init__(); self.phase_vec, self.phase_corr = phase_vec, phase_corr; self.groups = None if groups is None else [list(gr) for gr in groups]; self.aux = bool(aux)
        if self.groups is not None:                                                    # phase groups (combination tests C and E): one vector and head per group
            assert not phase_vec and not phase_corr and sorted(sum(self.groups, [])) == list(range(10)), "묶음은 점수 칸 10개를 한 번씩 나눠야 한다"
            self.enc = GroupEncoder(PI, h, drop, self.groups)
        else: self.enc = (PhaseEncoder if phase_vec else Encoder)(PI, h, drop)
        self.base = nn.Parameter(torch.zeros(5)); self.tw = nn.Parameter(torch.zeros(5, nf))
        if phase_vec:                                                                  # score k comes only from the vector of tensor phase cell k: attack 0–4 = build-up…set play, defence 5–9 = paired defending phases (high block…defending set play)
            assert self.enc.menc.NP == 10, "페이즈별 선수 벡터는 페이즈 축 10칸 텐서에서만"
            self.hw = nn.Parameter(torch.zeros(10, h)); self.hb = nn.Parameter(torch.zeros(10))
        elif self.groups is not None:
            self.gheads = nn.ModuleList([nn.Linear(h, len(gr)) for gr in self.groups]); self.register_buffer("ginv", torch.as_tensor(np.argsort(sum(self.groups, [])), dtype=torch.long))
        else: self.head = nn.Linear(h, 10)
        if phase_corr:                                                                 # shared head + per-phase correction (test A): correction k = head on the history vector of phase cell k (pooled per phase with the same match encoder and attention layers), L2 penalty on its size (in fit)
            assert not phase_vec and self.enc.menc.NP == 10, "페이즈별 보정은 공유 판에 더하고, 페이즈 축 10칸 텐서에서만"
            self.cw = nn.Parameter(torch.zeros(10, h)); self.cb = nn.Parameter(torch.zeros(10))
        self.side = nn.Embedding(2, h); self.sabs = nn.ModuleList([SAB(h, heads, drop)]); self.pma = PMA(h, heads, drop)
        self.g = nn.Sequential(nn.Dropout(drop), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, 5))
        for lin in ([] if phase_vec else list(self.gheads) if self.groups is not None else [self.head]) + [self.g[-1]]: nn.init.zeros_(lin.weight); nn.init.zeros_(lin.bias)
        if self.aux:                                                                   # player auxiliary head: per-phase intercept, team-term coefficients and player-vector weights (all start at 0 and use no random numbers, so the other initial values and the random-number order are unchanged)
            assert not phase_vec and not phase_corr and self.groups is None, "선수 보조 머리는 공유 판에서만"
            self.ax_c = nn.Parameter(torch.zeros(10)); self.ax_g = nn.Parameter(torch.zeros(10, nf)); self.ax_w = nn.Parameter(torch.zeros(10, h))   # attack 0–4 · defence 5–9

    def lin_params(self): return [self.base, self.tw] + ([self.ax_c, self.ax_g] if self.aux else [])
    def set_params(self): return [p for n_, p in self.named_parameters() if n_.startswith(("sabs", "pma", "g.", "side"))]

    def init_linear(self, b2):
        with torch.no_grad():
            self.base.copy_(torch.tensor([b for b, _ in b2], dtype=torch.float32)); self.tw.copy_(torch.tensor(np.stack([w for _, w in b2]), dtype=torch.float32))

    def init_aux(self, c, g):
        with torch.no_grad(): self.ax_c.copy_(torch.as_tensor(np.asarray(c), dtype=torch.float32)); self.ax_g.copy_(torch.as_tensor(np.asarray(g), dtype=torch.float32))

    def aux_logmu(self, b):
        """Log expected points of the auxiliary head [targets, 10] = log(minutes/90) + intercept + team terms·γ + ω·v (v = player vectors of the last scores() call, which must be on this batch). Attack 0–4 uses the team terms of the player's team, defence 5–9 those of the opponent team (the attack being stopped) (gi ^ 1)."""
        g_ = b["gi"]; off = b["ax_off"][:, None]                                       # same order of additions as in train_points.py (bit-exact reproduction)
        att = off + self.ax_c[:5] + (b["F"][g_] * self.ax_g[:5]).sum(-1) + self._v @ self.ax_w[:5].t(); dfn = off + self.ax_c[5:] + (b["F"][g_ ^ 1] * self.ax_g[5:]).sum(-1) + self._v @ self.ax_w[5:].t(); return torch.cat([att, dfn], 1)

    def aux_loss(self, b, dist="poisson", tw=1.5):
        """Mean loss over the phase cells of outfield player-matches with minutes played (Poisson or Tweedie quasi-deviance without the terms that depend only on y), split into attack (ax_ok) and defence (ax_okd) → (attack, defence). Defensive cells only for players with defensive targets in that match."""
        z = self.aux_logmu(b).clamp(max=12); y = b["ax_y"]
        if dist == "poisson": ll = torch.exp(z) - y * z
        else: mu = torch.exp(z); ll = -y * mu.pow(1 - tw) / (1 - tw) + mu.pow(2 - tw) / (2 - tw)
        wa = b["ax_ok"].to(z.dtype)[:, None]; wd = b["ax_okd"].to(z.dtype)[:, None]
        return (ll[:, :5] * wa).sum() / (wa.sum() * 5).clamp(min=1.0), (ll[:, 5:] * wd).sum() / (wd.sum() * 5).clamp(min=1.0)

    def scores(self, Xg, b):
        """10 scores per player (5 attack + 5 defence) and the vectors fed to the set block. The per-phase variant has a head per phase vector and feeds the phase-mean vector to the set block."""
        v = self.enc(Xg, b)
        if self.phase_vec: sc, vs = (v * self.hw[None]).sum(-1) + self.hb[None], v.mean(1)
        elif self.groups is not None: sc, vs = torch.cat([self.gheads[j](v[:, j]) for j in range(len(self.groups))], 1)[:, self.ginv], v.mean(1)   # group order → score-cell order
        else:
            sc, vs = self.head(v), v
            if self.phase_corr:
                vp = PhaseEncoder.forward(self.enc, Xg, b); self._corr = (vp * self.cw[None]).sum(-1) + self.cb[None]; sc = sc + self._corr   # [targets, 10] correction (the penalty is applied in fit)
        self._sc = sc                                                                  # for the correlation penalty (combination test D)
        self._v = vs                                                                   # player vectors for the player auxiliary head
        return sc, vs

    def forward(self, Xg, b, mode, use_set):
        sc, v = self.scores(Xg, b); w = b[f"w_{mode}"][:, None]; n2 = b["n_team"]
        SA = seg_sum(w * sc[:, :5], b["gi"], n2); SD = seg_sum(w * sc[:, 5:], b["gi"], n2)
        opp = torch.arange(n2, device=v.device) ^ 1
        z = self.base[None] + (b["F"] * self.tw[None]).sum(-1) + SA - SD[opp]     # [teams 2G, 5] log expected points
        if use_set:
            s = b[f"set_{mode}"]; V = torch.zeros(n2, s["m"], v.shape[1], device=v.device)
            V[s["row"], s["pos"]] = v[s["idx"]] + self.side.weight[s["side"]]
            kb = torch.full((n2, s["m"]), float("-inf"), device=v.device); kb[s["row"], s["pos"]] = torch.log(b[f"w_{mode}"][s["idx"]])   # key-side log w_p (0 in the pre-match mode), −inf for empty positions
            X_ = V
            for s_ in self.sabs: X_ = s_(X_, kbias=kb)
            z = z + self.g(self.pma(X_, kbias=kb))
        return z


def deviance(y, mu):
    """Mean Poisson deviance 2·[y log(y/μ) − (y − μ)] (2μ when y = 0)."""
    y = np.asarray(y, np.float64); mu = np.clip(np.asarray(mu, np.float64), 1e-9, None)
    return float(np.mean(2 * (np.where(y > 0, y * np.log(np.where(y > 0, y, 1) / mu), 0.0) - (y - mu))))


def fit(a, PI, Xg, D, tr, va, seed, stage, lr, b2, epochs=None, warm=None, fh=None, tag="", lam=0.0, lamD=0.0, fix=None, lam_ax=0.0, lam_axd=0.0, ax_init=None):
    """tr, va = match indices. Training uses the on-pitch mode (weighted by playing time); validation uses the Poisson deviance in the pre-match mode. → (model, chosen epoch, best validation value, prediction function)."""
    torch.manual_seed(seed); rng = np.random.default_rng(seed); net = PointsNet(PI, a.h, a.drop, nf=D.F.shape[-1], phase_vec=getattr(a, "phase_vec", False), phase_corr=getattr(a, "phase_corr", False), groups=getattr(a, "groups", None), aux=getattr(a, "aux", False)).to(D.dev); use_set = stage == 2
    if warm is not None: net.load_state_dict(warm)
    else:
        net.init_linear(b2)
        if ax_init is not None: net.init_aux(*ax_init)                                 # linear terms of the player auxiliary head (intercepts, team-term coefficients)
    setp = {id(p) for p in net.set_params()}
    if stage == 2:
        for p in net.parameters(): p.requires_grad_(id(p) in setp)
        groups = [{"params": [p for p in net.parameters() if id(p) in setp], "lr": lr, "weight_decay": a.wd}]
    elif stage == "A2":                                                       # second step of the players-first balance: team-record and Elo coefficients only (the home column is fixed through fix)
        for p in net.parameters(): p.requires_grad_(p is net.tw)
        groups = [{"params": [net.tw], "lr": lr, "weight_decay": 0.0}]
    else:
        lid = {id(p) for p in net.lin_params()}
        groups = [{"params": net.lin_params(), "lr": lr, "weight_decay": 0.0}, {"params": [p for p in net.parameters() if id(p) not in lid and id(p) not in setp], "lr": lr, "weight_decay": a.wd}]
    if fix is not None:                                                        # team-term columns to fix (zero gradient for those columns): team-record and Elo columns for b05 and A1, the home column for A2
        mk = torch.as_tensor([0.0 if f_ else 1.0 for f_ in fix], device=D.dev); net.tw.register_hook(lambda g_: g_ * mk)
    opt = torch.optim.AdamW(groups)
    def pred(ix, mode):
        net.eval(); o = []
        with torch.no_grad():
            for s in range(0, len(ix), 64): bb, _ = D.batch(ix[s:s + 64]); o.append(torch.exp(net(Xg, bb, mode, use_set).clamp(max=12)))
        return torch.cat(o).cpu().numpy()                                     # [teams 2n, 5] expected points
    def vdev(ix): return deviance(D.Y[torch.as_tensor(ix, device=D.dev)].reshape(-1, 5).cpu().numpy(), pred(ix, "pre"))
    best, best_ep, pat, state = np.inf, -1, 0, None
    if stage in (2, "A2") and va is not None and not (stage == 2 and getattr(a, "force_set", False)):   # for stage 2 and A2 the starting point is also a candidate (with --force-set, stage 2 takes the best validation result among models trained for at least 1 epoch)
        best = vdev(va); state = {k: t.detach().clone() for k, t in net.state_dict().items()}
    for ep in range(epochs or a.max_epochs):
        net.train(); perm = rng.permutation(tr)
        for s in range(0, len(perm), a.bm):
            bb, yb = D.batch(perm[s:s + a.bm]); opt.zero_grad(); z = net(Xg, bb, "pitch", use_set).clamp(max=12)
            L = (torch.exp(z) - yb * z).mean()
            if lam > 0 and stage == 1: L = L + lam * (net._corr ** 2).mean()      # L2 penalty on the size of the per-phase correction (mean over players and phases)
            if lamD > 0 and stage == 1: L = L + lamD * corr_pen(net._sc, bb)      # penalty on the correlation of paired attack and defence ratings (combination test D)
            if (lam_ax > 0 or lam_axd > 0) and stage == 1:                        # player auxiliary targets: attack λ·c_att + defence λ·c_def (a side whose multiplier is 0 is not added)
                la_, ld_ = net.aux_loss(bb, getattr(a, "aux_dist", "poisson"), getattr(a, "aux_tw", 1.5))
                if lam_ax > 0: L = L + lam_ax * la_
                if lam_axd > 0: L = L + lam_axd * ld_
            L.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
        if va is None: continue
        v = vdev(va)
        if v < best - 1e-7: best, best_ep, pat, state = v, ep, 0, {k: t.detach().clone() for k, t in net.state_dict().items()}
        else: pat += 1
        if fh is not None and (ep < 2 or ep % 10 == 9): log(f"  [{tag} 단계{stage} lr {lr:g}] ep {ep + 1} 검증 이탈도 {v:.5f} (최저 {best:.5f}, ep {best_ep + 1})", fh)
        if pat >= a.patience: break
    if state is not None: net.load_state_dict(state)
    return net, best_ep + 1, best, pred


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--test", choices=["A", "B"], required=True); p.add_argument("--input", choices=["tensor", "orig"], default="tensor")
    p.add_argument("--root", default=str(PIPE)); p.add_argument("--tensor-dir", default=""); p.add_argument("--points", default="points_clear")
    p.add_argument("--team-terms", default="team_terms_clear", help="팀 항 파일(labels/<이름>.parquet, 또는 .parquet 경로). '통일' 원칙 실행은 라벨 단계의 점수 기반 팀 항 파일")
    p.add_argument("--tt-own", default="sr_", help="우리 쪽 페이즈별 열 접두어(+ bu…sp)"); p.add_argument("--tt-opp", default="opp_stop_", help="상대 쪽 짝 수비 페이즈 열 접두어(+ bu…sp)")
    p.add_argument("--tt-log", action="store_true", help="우리 쪽·상대 쪽 값을 로그로 바꾼 뒤 표준화(라벨 단계 B2와 같은 변환)")
    p.add_argument("--zero-family", default="", help="입력에서 이 계열(행 코드 첫 글자, 예: T = 트래킹 21행)의 칸을 모두 0으로 두고 학습한다(절제 '트래킹 뺌')")
    p.add_argument("--team-cols", choices=list(TEAMCOLS), default="full", help="모형 팀 항: full = [우리 쪽, 상대 쪽, Elo 차, 홈](초기값 B2), home = 홈만(초기값 B0h, '선수 + 홈만')")
    p.add_argument("--exclude-matches", default="", help="제외 경기 목록. 빈 값이면 <root>/labels/exclude_lineup.csv"); p.add_argument("--out", required=True); p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--force-set", action="store_true", help="집합 블록을 늘 켠다: 2단계 선택에서 시작점(0에폭)을 후보로 두지 않고 1에폭 이상 학습한 판 가운데 검증 최선")
    p.add_argument("--balance", choices=["cur", "b05", "b0", "A"], default="cur", help="팀·선수 밸런스(조합 시험): cur 현행 · b05 팀 기록·Elo 계수 = B2 × 0.5 고정 · b0 홈 + 선수 · A 선수 먼저 두 단계")
    p.add_argument("--sep", choices=["shared", "C", "D", "CD", "E"], default="shared", help="평점 분리(조합 시험): shared 현행 · C 공격·수비 입력 분리 · D 짝 상관 벌점 · CD · E 페이즈 묶음")
    p.add_argument("--corr-pen", default="1e-3,1e-2,1e-1", help="짝 공격·수비 상관 벌점 세기 후보(D·CD)")
    p.add_argument("--phase-corr", action="store_true", help="공유 헤드 + 페이즈별 보정(시험 A): 보정 크기에 L2 벌점, 세기는 --corr-l2 후보에서 검증 이탈도로 고름")
    p.add_argument("--corr-l2", default="1e3,1e4,1e5", help="페이즈별 보정 L2 벌점 세기 후보(쉼표)")
    p.add_argument("--phase-vec", action="store_true", help="페이즈별 선수 벡터(시험): 점수 k를 페이즈 칸 k의 이력 벡터에서만 낸다")
    p.add_argument("--seed-start", type=int, default=0, help="시드 묶음 시작 번호: 학습률 선택·2단계 판단은 이 시드, 최종은 이 번호부터 --seeds개(시드 흔들림 점검)")
    p.add_argument("--max-epochs", type=int, default=60); p.add_argument("--patience", type=int, default=10); p.add_argument("--lr-grid", default="1e-4,3e-4,1e-3")
    p.add_argument("--wd", type=float, default=5e-2); p.add_argument("--drop", type=float, default=0.2); p.add_argument("--h", type=int, default=16); p.add_argument("--bm", type=int, default=16)
    p.add_argument("--shuffle-labels", action="store_true", help="학습 구간 정답을 페이즈마다 팀-경기 사이에서 섞는다(시험 정답은 그대로)")
    p.add_argument("--player-aux", default="", help="선수 보조 정답 폴더(final_vaep_def/A 또는 B: <시즌>.parquet에 공격 v_*와 수비 d_*가 있음). 주면 1단계에서 팀 이탈도 + λ × (c_공격·선수 공격 이탈도 + c_수비·선수 수비 이탈도)로 함께 학습")
    p.add_argument("--aux-unit", default="v", help="선수 점수 열 접두어(0단계 최종판 v_bu…v_sp, 초안 seg_·mat_)")
    p.add_argument("--aux-lam", default="0.1,0.3,1.0", help="선수 보조 정답 세기 λ 후보(쉼표). 학습률과 함께 검증 팀 이탈도로 고른다. 0만 주면 보조 손실을 끈 대조(보조 머리가 있을 뿐 학습은 기본과 같다)")
    p.add_argument("--aux-dist", choices=["poisson", "tweedie"], default="poisson", help="선수 보조 손실: poisson(기본) · tweedie")
    p.add_argument("--aux-tw", type=float, default=1.5, help="트위디 지수 p(1 < p < 2)")
    p.add_argument("--deterministic", action="store_true", help="결정적 설정(use_deterministic_algorithms strict, CUBLAS_WORKSPACE_CONFIG, cudnn.deterministic)")
    p.add_argument("--dry-run", action="store_true", help="자료만 구성하고 멈춘다(학습 없음): 선수 보조 정답의 건수·평균·0 비율과 시작점의 팀·선수 손실 크기를 적는다")
    a = p.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True); fh = open(out / "run.log", "a"); T0 = time.time()
    a.aux = bool(a.player_aux)
    if a.aux: assert a.balance == "cur" and a.sep == "shared" and not a.phase_vec and not a.phase_corr, "선수 보조 정답은 본 모델 설정(공유 헤드·현행 밸런스)에서만(절제 = --team-cols home, --zero-family T 는 허용)"
    if a.deterministic:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"; torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False; torch.use_deterministic_algorithms(True)   # stops if an operation is not supported (checked: every operation is supported in strict mode)
    a.groups = GROUPS.get("C" if a.sep in ("C", "CD") else a.sep) if a.sep in ("C", "CD", "E") else None
    if a.balance == "b0": a.team_cols = "home"                                 # home + players (initialized from B0h)
    if a.balance in ("b05", "A"): assert a.team_cols == "full", "b05·A 밸런스는 팀 항 네 열 모형에서"
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); torch.set_num_threads(4)
    log(f"=== {time.strftime('%F %T')} 페이즈 점수 · 시험 {a.test} · 입력 {a.input} · {vars(a)}", fh)
    PI = inputs.load_input(a.input, a.root, a.tensor_dir or None)
    if a.zero_family:                                                      # ablation: all count and value cells of that family's rows are set to 0 (the 3 scalars stay)
        fi = [j for j, nm in enumerate(PI.fam_names or []) if str(nm).startswith(a.zero_family)]; assert len(fi) == 1, f"계열 {a.zero_family}을 찾지 못했다: {PI.fam_names}"
        f0, f1 = PI.fam[fi[0]]; zc = np.unique(PI.tidx[:, f0:f1].ravel()); PI.X[:, zc] = 0.0
        log(f"절제: 계열 {PI.fam_names[fi[0]]}(행 {f0}–{f1 - 1})의 입력 칸 {len(zc):,}개를 0으로 둔다", fh)
    Pts = load_points(a.root, a.points); excl = labels.read_match_list(a.exclude_matches or default_exclude(a.root))
    G, L, fit_m, val_m, te_m, n_drop = team_matches(a.root, a.test, excl, PI, Pts)
    ms = fit_m + val_m + te_m; tr_m = fit_m + val_m; mi = {m: i for i, m in enumerate(ms)}; ix = lambda xs: np.array([mi[m] for m in xs])
    I_fit, I_val, I_tr, I_te = ix(fit_m), ix(val_m), ix(tr_m), ix(te_m)
    log(f"경기 적합 {len(fit_m)} · 검증 {len(val_m)} · 시험 {len(te_m)} (빠진 경기: 점수·선발 11명 없음 {n_drop}, 제외 목록 {len(excl)})", fh)
    keys = [(m, int(G.loc[m, t])) for m in ms for t in ("home_team_id", "away_team_id")]               # team-match order: [home, away] for each match
    Y = pd.DataFrame(keys, columns=["match_id", "team_id"]).merge(Pts, on=["match_id", "team_id"], how="left")[[f"y{k}" for k in range(5)]].to_numpy(np.float64).reshape(len(ms), 2, 5)
    if a.shuffle_labels:                                                   # shuffle per phase among the team-matches of the training period
        rng = np.random.default_rng(12345); Yt = Y[I_tr].reshape(-1, 5).copy()
        for k in range(5): Yt[:, k] = Yt[rng.permutation(len(Yt)), k]
        Y[I_tr] = Yt.reshape(-1, 2, 5)
    T = load_team_terms(a.root, a.team_terms, a.tt_own, a.tt_opp, a.tt_log); Fr = team_feats(T, keys).reshape(len(ms), 2, 5, 4)
    sc = Scaler(Fr[I_fit].reshape(-1, 5, 4)); Fz = sc(Fr.reshape(-1, 5, 4)).reshape(len(ms), 2, 5, 4)
    log(f"팀 항 결측(팀-경기·페이즈) {np.isnan(Fr).any(-1).mean():.4f} · 점수 평균(학습) " + " · ".join(f"{np.mean(Y[I_tr][:, :, k]):.3f}" for k in range(5)), fh)
    flat = lambda I: (Fz[I].reshape(-1, 5, 4), Y[I].reshape(-1, 5))
    bl_fit = fit_baselines(*flat(I_fit)); bl_tr = fit_baselines(*flat(I_tr))
    json.dump(dict(fit=[int(m) for m in fit_m], val=[int(m) for m in val_m], test=[int(m) for m in te_m], excluded=sorted(int(m) for m in excl)), open(out / "splits.json", "w"))
    rows_fit = np.flatnonzero(PI.meta.match_id.isin(fit_m).to_numpy()); s1 = np.zeros(PI.X.shape[1]); s2 = np.zeros(PI.X.shape[1])   # input standardization (the same chunked computation as train.py)
    for c0 in range(0, len(rows_fit), 4096):
        B_ = PI.X[rows_fit[c0:c0 + 4096]].astype(np.float64); s1 += B_.sum(0); s2 += (B_ ** 2).sum(0)
    mu = s1 / len(rows_fit); sd = np.sqrt(np.maximum(s2 / len(rows_fit) - mu ** 2, 0.0)).clip(1e-6); mu[PI.rawcols] = 0.0; sd[PI.rawcols] = 1.0
    mu32, sd32 = mu.astype(np.float32), sd.astype(np.float32); Xs = np.empty((len(PI.X) + 1, PI.X.shape[1]), np.float32); Xs[-1] = 0.0
    for c0 in range(0, len(PI.X), 4096):
        c1 = min(c0 + 4096, len(PI.X)); Xs[c0:c1] = np.clip((PI.X[c0:c1] - mu32) / sd32, -5, 5)
    Xg = torch.as_tensor(Xs).to(dev); del Xs
    tc, mb = TEAMCOLS[a.team_cols]; log(f"모형 팀 항: {a.team_cols} (열 {tc}, 초기값·짝 선형 기준선 {mb})", fh)
    S = build(ms, G, L, PI, data.player_rows(PI)); D = Data(S, Y, np.ascontiguousarray(Fz[..., tc]), len(PI.X), dev)
    ax_fit = ax_tr = None; aux_info = {}
    if a.aux:                                                              # player auxiliary targets (method A): read only the training-season files and attach them only to training matches (fit + validation); test matches do not enter the loss
        PP = load_player_points(a.player_aux, SPLITS[a.test][0], a.aux_unit); leak = {m for m, _ in PP} & {int(m) for m in te_m}; assert not leak, f"시험 경기의 선수 점수가 학습 파일에 있다: {sorted(leak)[:5]}"
        n_hist = assert_history(S, ms, PI)                                 # 0 history-date violations (otherwise stop)
        info = attach_aux(S, ms, PP, gk_rows(a.root, tr_m), {int(m) for m in tr_m}); assert not any(S[i]["ax_ok"].any() for i in I_te), "시험 경기에 선수 보조 정답이 붙어 있다"
        aux_info = dict(dir=a.player_aux, unit=a.aux_unit, dist=a.aux_dist, tw=a.aux_tw, seasons=list(SPLITS[a.test][0]), history_rows_checked=n_hist, **info); ax_fit, ax_tr = aux_glm(D, I_fit), aux_glm(D, I_tr)
        log(f"선수 보조 정답: {a.player_aux} ({a.aux_unit}, {a.aux_dist}) · 학습 시즌 {aux_info['seasons']} · 뛴 필드 선수-경기 {aux_info['n_ok']:,}(점수 행 없음 {aux_info['n_miss']:,}; 수비 정답 있음 {aux_info['n_okd']:,} · DEFCON 없어 수비 칸을 뺀 것 {aux_info['n_nodef']:,}) · 이력 날짜 위반 0건({n_hist:,}행 확인) · 절편(적합) 공격 " + " ".join(f"{x:.2f}" for x in ax_fit[0][:5]) + " 수비 " + " ".join(f"{x:.2f}" for x in ax_fit[0][5:]), fh)
        YD = np.concatenate([S[i]["ax_y"][S[i]["ax_okd"]] for i in I_tr])[:, 5:]; MD_ = np.concatenate([S[i]["mins"][S[i]["ax_okd"]] for i in I_tr]); log("수비 보조 정답 점검(학습 경기 뛴 필드 선수-경기): 90분당 평균 " + " · ".join(f"{YD[:, k].sum() / (MD_.sum() / 90):.3f}" for k in range(5)) + " · 0인 칸 비율 " + " ".join(f"{(YD[:, k] == 0).mean():.2f}" for k in range(5)) + " · 최댓값 " + " ".join(f"{YD[:, k].max():.2f}" for k in range(5)), fh)
        YA = np.concatenate([S[i]["ax_y"][S[i]["ax_ok"]] for i in I_tr])[:, :5]; MA = np.concatenate([S[i]["mins"][S[i]["ax_ok"]] for i in I_tr]); YT = Y[I_tr].reshape(-1, 5)
        log("선수 보조 정답 점검(학습 경기 뛴 필드 선수-경기): 90분당 평균 " + " · ".join(f"{YA[:, k].sum() / (MA.sum() / 90):.3f}" for k in range(5)) + " · 0인 칸 비율 " + " ".join(f"{(YA[:, k] == 0).mean():.2f}" for k in range(5))
            + " · 팀-경기 페이즈 점수 평균(비교) " + " ".join(f"{YT[:, k].mean():.2f}" for k in range(5)) + " · 선수 점수 합/팀 점수 합 " + " ".join(f"{YA[:, k].sum() / YT[:, k].sum():.2f}" for k in range(5)), fh)
    v0 = deviance(Y[I_val].reshape(-1, 5), predict_baselines({mb: bl_fit[mb]}, Fz[I_val].reshape(-1, 5, 4))[mb])
    log(f"시작점(= {mb}, 앞 80% 적합) 검증 이탈도 {v0:.5f}", fh)
    def init_of(bl):                                                       # initial linear terms and fixed columns per balance setting (combination tests)
        if a.balance == "b05": return [(b_, w_ * np.array([0.5, 0.5, 0.5, 1.0])) for b_, w_ in bl["B2"]], [True, True, True, False]   # team record and Elo fixed at B2 × 0.5; intercept and home are trained
        if a.balance == "A": return [(b_, np.array([0.0, 0.0, 0.0, w_[0]])) for b_, w_ in bl["B0h"]], [True, True, True, False]       # A1 = home + players (team record and Elo fixed at 0)
        return bl[mb], None
    init_fit, fix1 = init_of(bl_fit); init_tr, _ = init_of(bl_tr); FIXA2 = [False, False, False, True]   # A2: only the team-record and Elo coefficients are trained (home fixed)
    def player_dev(net, ix):                                               # player deviance (mean Poisson deviance over the phase cells of outfield player-matches with minutes played; reported only, not used for selection) → (attack, defence)
        net.eval(); num, den = [0.0, 0.0], [0.0, 0.0]
        with torch.no_grad():
            for s in range(0, len(ix), 64):
                bb, _ = D.batch(ix[s:s + 64]); net.scores(Xg, bb); mu_ = np.clip(torch.exp(net.aux_logmu(bb).clamp(max=12)).cpu().numpy().astype(np.float64), 1e-9, None); y_ = bb["ax_y"].cpu().numpy().astype(np.float64)
                d_ = 2 * (np.where(y_ > 0, y_ * np.log(np.where(y_ > 0, y_, 1) / mu_), 0.0) - (y_ - mu_))
                for q_, (mk_, sl_) in enumerate((("ax_ok", slice(0, 5)), ("ax_okd", slice(5, 10)))): ok_ = bb[mk_].cpu().numpy(); num[q_] += d_[ok_][:, sl_].sum(); den[q_] += ok_.sum() * 5
        return float(num[0] / max(den[0], 1)), float(num[1] / max(den[1], 1))
    c_ax, c_axd, T0A0 = 1.0, 1.0, None
    if a.aux:                                                              # λ normalization (attack and defence separately, in the same way): team deviance T0 ÷ deviance A0 of those auxiliary cells for the base prediction (phase means; fit matches; the same value is used in selection and in the final runs) → loss L_team + λ·(c_att·L_att + c_def·L_def)
        T0A0 = aux_scale(Y, S, I_fit); c_ax, c_axd = T0A0[0] / T0A0[1], T0A0[0] / T0A0[2]; net_ = PointsNet(PI, a.h, a.drop, nf=D.F.shape[-1], aux=True).to(dev); net_.init_linear(init_fit); net_.init_aux(*ax_fit); net_.eval(); (pd0, pd0d), (pv0, pv0d) = player_dev(net_, I_fit), player_dev(net_, I_val); del net_
        log(f"기본 예측(페이즈 평균) 이탈도: 팀 T0 {T0A0[0]:.4f} · 선수 공격 A0 {T0A0[1]:.4f} · 선수 수비 A0 {T0A0[2]:.4f}(뛴 필드 선수, 분 노출) ⇒ 정규화 배수 c = T0/A0: 공격 {c_ax:.4f} · 수비 {c_axd:.4f}; 시작점 선수 이탈도(선형 항만) 공격: 적합 {pd0:.4f} · 검증 {pv0:.4f}, 수비: 적합 {pd0d:.4f} · 검증 {pv0d:.4f}. λ = 0.1·0.3·1.0의 실제 배수 λ·c: 공격 {0.1 * c_ax:.3f}·{0.3 * c_ax:.3f}·{c_ax:.3f}, 수비 {0.1 * c_axd:.3f}·{0.3 * c_axd:.3f}·{c_axd:.3f}", fh)
    if a.dry_run:
        log(f"--dry-run: 자료 구성만 하고 멈춘다 ({(time.time() - T0) / 60:.1f}분)", fh); return
    cand = []; lams_ax = [float(x) for x in a.aux_lam.split(",")] if a.aux else [0.0]
    for lam in ([float(x) for x in a.corr_l2.split(",")] if a.phase_corr else [0.0]):     # the per-phase correction variant chooses penalty strength × learning rate jointly on validation
        for lamD in ([float(x) for x in a.corr_pen.split(",")] if a.sep in ("D", "CD") else [0.0]):   # the same for the paired-correlation penalty variant
            for lamA in lams_ax:
              for lr in [float(x) for x in a.lr_grid.split(",")]:
                tg = "선택" + (f" λ {lam:g}" if a.phase_corr else "") + (f" λD {lamD:g}" if lamD else "") + (f" λ선수 {lamA:g}" if a.aux else "")
                n_, e_, v_, _ = fit(a, PI, Xg, D, I_fit, I_val, a.seed_start, 1, lr, init_fit, fh=fh, tag=tg, lam=lam, lamD=lamD, fix=fix1, lam_ax=lamA * c_ax, lam_axd=lamA * c_axd, ax_init=ax_fit); _pdv = player_dev(n_, I_val) if a.aux else (float("nan"), float("nan")); cand.append((v_, lr, n_, e_, lam, lamD, lamA, _pdv[0], _pdv[1]))
    v1, lr, n1, ep1, lam, lamD, lamA, _pd, _pdd = min(cand, key=lambda c: c[0])
    nA, epA, vA = n1, 0, v1
    LRA2 = 1e-3                                                            # A2 (15 linear coefficients) uses the largest learning rate of the grid: with smaller rates it does not converge within 60 epochs
    if a.balance == "A": nA, epA, vA, _ = fit(a, PI, Xg, D, I_fit, I_val, a.seed_start, "A2", LRA2, init_fit, warm=n1.state_dict(), fh=fh, tag="선택 A2", fix=FIXA2)
    _, ep2, v2, _ = fit(a, PI, Xg, D, I_fit, I_val, a.seed_start, 2, lr, init_fit, warm=nA.state_dict(), fh=fh, tag="선택")
    log("학습률 선택(검증 이탈도): " + " · ".join((f"λ {c[4]:g} · " if a.phase_corr else "") + (f"λD {c[5]:g} · " if a.sep in ("D", "CD") else "") + (f"λ선수 {c[6]:g} · " if a.aux else "") + f"{c[1]:g} → {c[0]:.5f}(ep {c[3]}" + (f", 선수 공격 {c[7]:.4f} · 수비 {c[8]:.4f}" if a.aux else "") + ")" for c in cand)
        + (f" ⇒ λ {lam:g}" if a.phase_corr else "") + (f" ⇒ λD {lamD:g}" if a.sep in ("D", "CD") else "") + (f" ⇒ λ선수 {lamA:g}" if a.aux else "") + f" ⇒ {lr:g}" + (f" · A2 ep {epA}(검증 {v1:.5f} → {vA:.5f})" if a.balance == "A" else "")
        + f" · 2단계 ep {ep2}" + (" (집합 블록 쓰지 않음: 검증 개선 없음)" if ep2 == 0 else ""), fh)
    P_pre, P_pitch, P_s1 = [], [], []
    SEEDS = list(range(a.seed_start, a.seed_start + a.seeds))
    for s in SEEDS:
        m1, _, _, pr1 = fit(a, PI, Xg, D, I_tr, None, s, 1, lr, init_tr, epochs=ep1, lam=lam, lamD=lamD, fix=fix1, lam_ax=lamA * c_ax, lam_axd=lamA * c_axd, ax_init=ax_tr); P_s1.append(pr1(I_te, "pre")); pr = pr1; net = m1
        if epA > 0: net, _, _, pr = fit(a, PI, Xg, D, I_tr, None, s, "A2", LRA2, init_tr, epochs=epA, warm=net.state_dict(), fix=FIXA2)
        if ep2 > 0: net, _, _, pr = fit(a, PI, Xg, D, I_tr, None, s, 2, lr, init_tr, epochs=ep2, warm=net.state_dict())
        P_pre.append(pr(I_te, "pre")); P_pitch.append(pr(I_te, "pitch")); torch.save({k: t.detach().cpu() for k, t in net.state_dict().items()}, out / f"seed{s}.pt")   # save the model for diagnostics
    te_keys = [k for m in te_m for k in ((m, int(G.loc[m, "home_team_id"])), (m, int(G.loc[m, "away_team_id"])))]
    Ft = Fz[I_te].reshape(-1, 5, 4); B = predict_baselines(bl_tr, Ft); Yt = Y[I_te].reshape(-1, 5)
    R = []
    for k in range(5):
        d = dict(match_id=[m for m, _ in te_keys], team_id=[t for _, t in te_keys], home=np.tile([1, 0], len(te_m)), ph=k, y=Yt[:, k],
                 **{nm: B[nm][:, k] for nm in B}, model_pre=np.mean(P_pre, 0)[:, k], model_pitch=np.mean(P_pitch, 0)[:, k], stage1_pre=np.mean(P_s1, 0)[:, k],
                 **{f"model_pre_s{s}": P_pre[i][:, k] for i, s in enumerate(SEEDS)})
        R.append(pd.DataFrame(d))
    Pd = pd.concat(R, ignore_index=True); Pd.to_parquet(out / "pred_test.parquet", index=False)
    res = dict(test=a.test, input=a.input, tensor_dir=a.tensor_dir, points=a.points, team_terms=a.team_terms, tt_log=a.tt_log, team_cols=a.team_cols, zero_family=a.zero_family, phase_vec=a.phase_vec, phase_corr=a.phase_corr, seed_start=a.seed_start, seeds=SEEDS, matched_baseline=mb, shuffle=a.shuffle_labels, n_fit=len(fit_m), n_val=len(val_m), n_test=len(te_m), lr=lr,
               lr_grid=[dict(lr=c[1], val_dev=c[0], ep1=c[3], **({"corr_l2": c[4]} if a.phase_corr else {}), **({"corr_pen": c[5]} if a.sep in ("D", "CD") else {}), **({"aux_lam": c[6], "player_val_dev": c[7], "player_val_dev_def": c[8]} if a.aux else {})) for c in cand], corr_l2=lam if a.phase_corr else None,
               aux=a.aux, aux_lam=lamA if a.aux else None, aux_norm=dict(T0=T0A0[0], A0=T0A0[1], c=c_ax, A0_def=T0A0[2], c_def=c_axd) if a.aux else None, aux_info=aux_info if a.aux else None, aux_player_val_dev=_pd if a.aux else None, aux_player_val_dev_def=_pdd if a.aux else None, aux_out=10 if a.aux else 0, deterministic=a.deterministic,
               force_set=a.force_set, balance=a.balance, sep=a.sep, groups=a.groups, corr_pen=lamD if a.sep in ("D", "CD") else None, epA2=epA, val_dev_A2=vA,
               ep1=ep1, ep2=ep2, set_block_used=bool(ep2 > 0), val_dev_start=v0, val_dev_stage1=v1, val_dev_stage2=v2,
               dev_test={c: deviance(Pd.y, Pd[c]) for c in list(B) + ["model_pre", "model_pitch", "stage1_pre"]}, minutes=round((time.time() - T0) / 60, 1),
               b2_tr={PH: dict(intercept=b, coef=list(map(float, w))) for PH, (b, w) in zip(labels.PHS, bl_tr["B2"])})
    json.dump(res, open(out / "result.json", "w"), ensure_ascii=False, indent=1)
    log("시험 평균 포아송 이탈도: " + " · ".join(f"{c} {v:.5f}" for c, v in res["dev_test"].items()), fh)
    log(f"끝 {(time.time() - T0) / 60:.1f}분 → {out}", fh)


if __name__ == "__main__":
    main()
