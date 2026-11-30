"""Baseline scores for the recommendation evaluation of Table 3.

Restores exactly the fit of the Table 2 baselines (points_v3/table2/{A,B}_pred.parquet) and predicts the points difference D̂ (team viewpoint) for any eleven.
The fitted constants are read from a cache built by table2_morning.py (a copy of the original pipe/model/table2_points.py, history = 'morning'):
  <DATA_ROOT>/pipe/recommend/baselines/{A,B}_fit.pkl · tensor_csr.npz · tensor_meta.parquet
To rebuild the cache (heavy-computation lock): table2_morning.py --test A|B (the command is in the header of that file).

Usage:
    sys.path.insert(0, f"{RP.REPO}/pipe/recommend/baselines"); import bscore
    B = bscore.load("A")                                           # 'A' = train 2024, test 2025; 'B' = train 2024–25, test 2026
    d = B.predict("linear", match_id, team_id, [xi1, xi2], opp_xi)  # np.ndarray(2): D̂ from the viewpoint of team team_id
    c = B.contrib("vaepsum", match_id, team_id, roster)            # first-order contribution per player; divide by B.sD["vaepsum"] to match the s_D units of the main model

Formulas (as in the original; home = 1 if the team is at home in that match, else 0; player history up to the day before the match date):
- vaepsum, mins: s_p = player score from the history (45-day half-life) (vaepsum = VAEP/90 shrunk with 450 minutes, mins = decayed mean minutes played).
  History rows = 'morning': all squad player-matches of the input-tensor matches (bench players with 0 minutes included; rows without VAEP count as 0). So players who were only on the bench also have a score.
  col = sum of s_p over our eleven (players without history are filled with the mean of the players with history in the same eleven; col = 0 if none has history),
  z = clip((col − μ)/σ, −5, 5), D̂ = b0 + b_home·home + b_z·z. The opponent's eleven is not used (opp_xi is ignored).
- rapm: D̂ = c_home·(+1 home / −1 away) + Σ_{our eleven} r_p − Σ_{opponent eleven} r_q. Ratings r exist only for players who played in training-period (fit + validation) matches, else 0.
- linear, linear_notrk: x_p = 45-day decayed mean of the raw-unit rows of the input tensor (zero vector without history), Δ = Σ_{ours} x_p − Σ_{opponent} x_q (float32),
  Z = clip((Δ − μ)/σ, −5, 5) (per column), C = ((Z − m)·Wᵀ − c_μ)/c_σ (PCA 20), D̂ = b0 + b_home·home + β·C. notrk drops the 21 rows of the T family (5,040 columns).

contrib(name, match, team, players) = first-order (additive) contribution ignoring the clipping (±5), in the order of players:
- vaepsum, mins: b_z·s_p/σ. Players without history = mean contribution of the players with history among players (the original's 'fill with the mean of the rest' applied within players).
  If players is the eleven, this equals the original exactly; if the whole squad is passed, the fill value becomes the squad mean (approximation).
- rapm: r_p (players without a rating = 0, as in the original).
- linear, linear_notrk: a·x_p, a = Σ_k (β_k/c_σk)·W_k / σ (the PCA and ridge coefficients mapped back to the raw space). Players without history = 0 (as in the original).
predict(xi) = const(name, match, team, opp_xi) + Σ contrib(name, match, team, xi)  — equal up to floating-point error when no clipping applies (check with clipped()).
  Note: for linear and linear_notrk, column clipping applies to 97–100% of the coach's elevens. The exact D̂ comes from predict; contrib is only an approximation for the search
  (200 random elevens × 60 test matches: within-match correlation 0.95–0.97, top-1 of the approximation = top-1 of predict in 73–80%). For vaepsum, mins and rapm the correlation is 1.000.
sD[name] = SD of D̂ of the coach's eleven over the training period (fit + validation matches, team-matches from both viewpoints) (ddof 0; final model refit on the whole training period). sD_test = the same over the test period.
sD_val[name] = out-of-sample scale: SD (ddof 0) of D̂ predicted for the validation-period team-matches (last 20%, both viewpoints) by the model fit on the fit period (first 80% of the training matches). These are the predictions of the original validation computation
  (ridge = fit on the fit period with the chosen α, standardization and PCA also from the fit period; rapm = pv refit for each validation date on the earlier training rows with the chosen λ and decay). The predictions themselves are in the cache as pred_val.
"""
import repo_paths as RP
import pickle
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

CACHE = Path(f"{RP.DATA}/pipe/recommend/baselines")
NAMES = ["vaepsum", "mins", "rapm", "linear", "linear_notrk"]
_TENSOR, _OBJ = {}, {}


def _tensor():
    """Sparse input tensor (rows sorted by player, date, match; same order as data.player_rows) → X (CSR float32), row dates, player → row range. Shared by A and B."""
    if not _TENSOR:
        M = pd.read_parquet(CACHE / "tensor_meta.parquet"); pid = M.player_id.to_numpy(np.int64)
        cut = np.flatnonzero(np.r_[True, pid[1:] != pid[:-1], True])
        _TENSOR.update(X=sparse.load_npz(CACHE / "tensor_csr.npz").tocsr(), day=M.day.to_numpy(np.int64),
                       span={int(pid[a]): (int(a), int(b)) for a, b in zip(cut[:-1], cut[1:])})
    return _TENSOR


def load(test):
    """test = 'A' | 'B' → Baselines object (read only once per process)."""
    if test not in _OBJ: _OBJ[test] = Baselines(test)
    return _OBJ[test]


class Baselines:
    def __init__(self, test):
        d = pickle.load(open(CACHE / f"{test}_fit.pkl", "rb"))
        assert d["hist_kind"] == "morning", f"{test}_fit.pkl은 아침 판 이력이 아니다: {d['hist_kind']}"
        self.test, self.names = test, list(NAMES)
        self.sD, self.sD_test = dict(d["sD"]), dict(d["sD_test"])
        self.sD_val = dict(d["sD_val"])
        self._games, self._hist, self._MU, self._HL, self._M0 = d["games"], d["hist"], d["MU"], d["HL"], d["M0"]
        self._roster, self._XI, self._F = d["roster"], d["XI"], d["FIT"]
        self._lamd = np.log(2) / self._HL
        f = self._F["rapm"]; self._rix = {int(q): j for j, q in enumerate(f["pids"])}
        for nm in ("linear", "linear_notrk"):                             # raw-space coefficients a and constant c0 (without clipping, D̂ = b0 + b_home·home + c0 + a·Δ)
            f = self._F[nm]; g = f["coef"][1:] / f["csd"]
            f["a"] = (g @ f["pca_comp"]) / f["sd"]
            f["c0"] = float(-(g * (f["pca_comp"] @ (f["mu"] / f["sd"] + f["pca_mean"]) + f["cmu"])).sum())
        self._sc, self._snap = {}, OrderedDict()

    # ── per match and player ──
    def _side(self, match_id, team_id):
        h, a, day, _ = self._games[int(match_id)]
        if int(team_id) == h: return 1.0, day
        if int(team_id) == a: return 0.0, day
        raise KeyError(f"경기 {match_id}에 팀 {team_id}가 없다(홈 {h}, 원정 {a})")

    def roster(self, match_id, team_id):
        """Squad of that team in that match (players.csv, unused substitutes included) = candidate players."""
        return list(self._roster[(int(match_id), int(team_id))])

    def xi(self, match_id, team_id):
        """The coach's starting eleven (labels26 lineups started; same order as in Table 2)."""
        return list(self._XI[(int(match_id), int(team_id))])

    def _score(self, kind, pid, day):
        """= table2_points.score_at ('morning' history). nan without history."""
        key = (kind, int(pid), int(day))
        if key not in self._sc:
            h = self._hist.get(int(pid)); v = np.nan
            if h is not None:
                d, vv, m = h; k = np.searchsorted(d, day, "left")
                if k > 0:
                    w = 2.0 ** (-(day - d[:k]) / self._HL)
                    v = float(((w * vv[:k]).sum() + self._M0 * self._MU) / ((w * m[:k]).sum() + self._M0) * 90.0) if kind == "vaepsum" else float((w * m[:k]).sum() / w.sum())
            self._sc[key] = v
        return self._sc[key]

    def _col(self, kind, xi, day):
        s = np.array([self._score(kind, q, day) for q in xi]); return 0.0 if np.isnan(s).all() else np.nansum(s) + np.isnan(s).sum() * np.nanmean(s)

    def _x(self, pid, day):
        """Player snapshot = 45-day decayed mean of the input-tensor rows before that date (float32, same computation as the original). None without history."""
        key = (int(pid), int(day))
        if key in self._snap: self._snap.move_to_end(key); return self._snap[key]
        T = _tensor(); ab = T["span"].get(int(pid)); v = None
        if ab is not None:
            a, b = ab; k = a + int(np.searchsorted(T["day"][a:b], day, "left"))
            if k > a:
                w = np.exp(-self._lamd * (day - T["day"][a:k])).astype(np.float32); v = (w[:, None] * T["X"][a:k].toarray()).sum(0) / w.sum()
        self._snap[key] = v
        if len(self._snap) > 2048: self._snap.popitem(last=False)
        return v

    def _sum(self, players, day):
        acc = np.zeros(_tensor()["X"].shape[1], np.float32)
        for q in players:
            v = self._x(q, day)
            if v is not None: acc += v
        return acc

    def _Zlin(self, name, xis, opp_xi, day):
        f = self._F[name]; So = self._sum(opp_xi, day)
        D = np.stack([self._sum(xi, day) - So for xi in xis]).astype(np.float64)[:, f["cols"]]
        return (D - f["mu"]) / f["sd"]

    @staticmethod
    def _lists(xis):
        xis = [[int(q) for q in xi] for xi in xis]
        return xis

    # ── public functions ──
    def predict(self, name, match_id, team_id, xis, opp_xi):
        """xis = list of elevens, opp_xi = the opponent's eleven → np.ndarray(len(xis)): D̂ from the viewpoint of team team_id (original formula, with clipping)."""
        assert len(xis) == 0 or not np.isscalar(xis[0]), "xis는 11명 목록들의 목록이다"
        home, day = self._side(match_id, team_id); xis = self._lists(xis); opp_xi = [int(q) for q in opp_xi]; f = self._F[name]
        if name in ("vaepsum", "mins"):
            col = np.array([self._col(name, xi, day) for xi in xis], float)
            return np.c_[np.full(len(xis), home), np.clip((col - f["mu"]) / f["sd"], -5, 5)] @ f["coef"] + f["intercept"]
        if name == "rapm":
            c, ix = f["coef"], self._rix; s = c[-1] * (1.0 if home == 1 else -1.0); so = sum(c[ix[q]] for q in opp_xi if q in ix)
            return np.array([s + sum(c[ix[q]] for q in xi if q in ix) - so for xi in xis], float)
        out = np.empty(len(xis))
        for a in range(0, len(xis), 256):
            Z = np.clip(self._Zlin(name, xis[a:a + 256], opp_xi, day), -5, 5)
            C = Z @ f["pca_comp"].T; C -= f["pca_mean"].reshape(1, -1) @ f["pca_comp"].T; C = (C - f["cmu"]) / f["csd"]   # = sklearn PCA.transform
            out[a:a + 256] = np.c_[np.full(len(C), home), C] @ f["coef"] + f["intercept"]
        return out

    def contrib(self, name, match_id, team_id, players):
        """First-order (additive) contribution of each player to D̂ (clipping ignored) → np.ndarray(len(players)). For players without history see the module docstring."""
        home, day = self._side(match_id, team_id); players = [int(q) for q in players]; f = self._F[name]
        if name in ("vaepsum", "mins"):
            c = f["coef"][1] * np.array([self._score(name, q, day) for q in players], float) / f["sd"]; miss = np.isnan(c)
            c[miss] = c[~miss].mean() if (~miss).any() else 0.0
            return c
        if name == "rapm":
            return np.array([f["coef"][self._rix[q]] if q in self._rix else 0.0 for q in players], float)
        cols, a = f["cols"], f["a"]
        return np.array([0.0 if v is None else float(a @ v[cols].astype(np.float64)) for v in (self._x(q, day) for q in players)], float)

    def const(self, name, match_id, team_id, opp_xi):
        """The part outside our players (intercept, home, standardization constant, opponent's eleven): without clipping, predict(xi) = const + Σ contrib(xi)."""
        home, day = self._side(match_id, team_id); f = self._F[name]
        if name in ("vaepsum", "mins"): return float(f["intercept"] + f["coef"][0] * home - f["coef"][1] * f["mu"] / f["sd"])
        opp = float(self.contrib(name, match_id, team_id, opp_xi).sum())
        if name == "rapm": return float(f["coef"][-1] * (1.0 if home == 1 else -1.0) - opp)
        return float(f["intercept"] + f["coef"][0] * home + f["c0"] - opp)

    def clipped(self, name, match_id, team_id, xis, opp_xi):
        """For each xi, whether the ±5 clipping applies (vaepsum, mins = the sum feature; linear = any column; rapm = always False)."""
        home, day = self._side(match_id, team_id); xis = self._lists(xis); f = self._F[name]
        if name in ("vaepsum", "mins"): return np.abs((np.array([self._col(name, xi, day) for xi in xis], float) - f["mu"]) / f["sd"]) > 5
        if name == "rapm": return np.zeros(len(xis), bool)
        return np.concatenate([(np.abs(self._Zlin(name, xis[a:a + 256], [int(q) for q in opp_xi], day)) > 5).any(1) for a in range(0, len(xis), 256)])

    def has_history(self, name, match_id, team_id, players):
        """For each player, whether a history exists (vaepsum, mins = squad history; rapm = rating; linear = tensor rows)."""
        home, day = self._side(match_id, team_id); players = [int(q) for q in players]
        if name in ("vaepsum", "mins"): return np.array([np.isfinite(self._score(name, q, day)) for q in players])
        if name == "rapm": return np.array([q in self._rix for q in players])
        return np.array([self._x(q, day) is not None for q in players])
