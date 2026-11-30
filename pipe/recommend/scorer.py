"""Scorer of the main model: predicted points difference D̂ for any eleven, phase cards, first-order contribution (Eq. 17).

Same computation as the pre-match mode of train_points.py (starting eleven, w = 1).
  log μ_A,φ = base_φ + Σ_j Fz_A,φ,j tw_φ,j + Σ_{p∈X_A} a_p,φ − Σ_{q∈X_B} d_q,φ (+ g_φ(X_A, X_B), only for runs with stage 2), clipped at 12 before the exponential.
  D̂_A = mean_seed [Σ_φ μ_A,φ − Σ_φ μ_B,φ]  (same value as model_pre in pred_test.parquet = seed-mean μ)
Player vector v_p = Σ_k (ω_k + α_k) e_k (the latest 96 matches before the target match date; one zero row if there is no history). e_k is precomputed by encode_tokens.py.
The team record Fz is rebuilt with the same files, transform and standardization as in train_points (team-matches of the fit matches).
"""
import copy
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from rcommon import PV3, ROOT_LAB, EXCL, OUT, MODELS
import train_points as TP
import labels as mlabels
from nets import SAB, PMA, seg_sum, seg_softmax

H = 16; K_HIST = 96


class Tail(nn.Module):
    """PointsNet without the match encoder (menc). Parameter names are kept so that the seed state_dict loads as is."""
    def __init__(self, nf=4):
        super().__init__()
        self.enc = nn.Module(); self.enc.dt = nn.Linear(1, H); self.enc.att = nn.Sequential(nn.Tanh(), nn.Linear(H, 1))
        self.head = nn.Linear(H, 10); self.base = nn.Parameter(torch.zeros(5)); self.tw = nn.Parameter(torch.zeros(5, nf))
        self.side = nn.Embedding(2, H); self.sabs = nn.ModuleList([SAB(H, 4, 0.2)]); self.pma = PMA(H, 4, 0.2)
        self.g = nn.Sequential(nn.Dropout(0.2), nn.Linear(H, H), nn.ReLU(), nn.Linear(H, 5))
        self.lam = math.log(2) / 45.0


def _run_args(d):
    """Dict of the run arguments from the first line of run.log."""
    line = open(d / "run.log").readline(); m = re.search(r"(\{.*\})", line); return eval(m.group(1))


class PointsModel:
    def __init__(self, test, model="prop"):
        self.test, self.model = test, model
        d = PV3 / MODELS[model].format(t=test); self.dir = d; res = json.load(open(d / "result.json")); args = _run_args(d)
        self.use_set = bool(res["ep2"] > 0); self.res = res
        assert args["team_terms"] == "team_terms_points_clear" and args["tt_own"] == "pp_" and args["tt_opp"] == "pc_" and args["tt_log"] and args["team_cols"] in ("full", "home")
        self.tc = [0, 1, 2, 3] if args["team_cols"] == "full" else [3]                # train_points TEAMCOLS: home = the home column only
        self.TOK = torch.as_tensor(np.load(OUT / "tokens" / f"tokens_{d.name}.npy"))            # [5, N + 1, 16]
        meta = pd.read_parquet(OUT / "tokens" / "meta.parquet"); self.N = len(meta); self.day = meta.day.to_numpy()
        order = np.lexsort((meta.match_id.to_numpy(), meta.day.to_numpy(), meta.player_id.to_numpy())); pid = meta.player_id.to_numpy()[order]   # same order as data.player_rows
        cut = np.flatnonzero(np.r_[True, pid[1:] != pid[:-1], True]); self.prow = {int(pid[a]): order[a:b] for a, b in zip(cut[:-1], cut[1:])}
        self.match_day = meta.drop_duplicates("match_id").set_index("match_id").day.to_dict()
        self.tails = []
        for s in range(5):
            sd = torch.load(d / f"seed{s}.pt", map_location="cpu"); sub = {k: v for k, v in sd.items() if not k.startswith("enc.menc")}
            t = Tail(len(self.tc)); t.load_state_dict(sub, strict=True); t.eval(); self.tails.append(t)
        self._team_terms(); self._vcache = {}

    def _team_terms(self):
        """Team-record standardization as in train_points → (match, team) → Fz [5, 4]."""
        class _PI: pass
        PIs = _PI(); PIs.match_day = self.match_day
        Pts = TP.load_points(str(ROOT_LAB), "points_clear"); excl = mlabels.read_match_list(str(EXCL))
        G, L, fit_m, val_m, te_m, _ = TP.team_matches(str(ROOT_LAB), self.test, excl, PIs, Pts)
        sp = json.load(open(self.dir / "splits.json")); assert [int(x) for x in sp["fit"]] == [int(x) for x in fit_m] and [int(x) for x in sp["val"]] == [int(x) for x in val_m] and [int(x) for x in sp["test"]] == [int(x) for x in te_m], "분할이 실행과 다르다"
        ms = fit_m + val_m + te_m; keys = [(m, int(G.loc[m, t])) for m in ms for t in ("home_team_id", "away_team_id")]
        T = TP.load_team_terms(str(ROOT_LAB), "team_terms_points_clear", "pp_", "pc_", True); Fr = TP.team_feats(T, keys).reshape(len(ms), 2, 5, 4)
        I_fit = np.arange(len(fit_m)); sc = TP.Scaler(Fr[I_fit].reshape(-1, 5, 4)); Fz = sc(Fr.reshape(-1, 5, 4)).reshape(len(ms), 2, 5, 4)
        self.Fz = {k: Fz.reshape(-1, 5, 4)[i] for i, k in enumerate(keys)}; self.splits = dict(fit=fit_m, val=val_m, test=te_m)

    def zlin(self, m, t):
        """[5 seeds, 5] linear term base + Fz·tw."""
        F = torch.as_tensor(self.Fz[(int(m), int(t))][:, self.tc], dtype=torch.float32)
        with torch.no_grad(): return torch.stack([tl.base + (F * tl.tw).sum(-1) for tl in self.tails]).double()

    def vecs(self, m, pids):
        """Player vectors v [5, n, 16] and heads [5, n, 10] (as of the date of target match m)."""
        dm = self.match_day[int(m)]; need = [p for p in pids if (int(m), int(p)) not in self._vcache]
        if need:
            rows, dts, seg = [], [], []
            for i, p in enumerate(need):
                rr = self.prow.get(int(p), np.zeros(0, np.int64)); rr = rr[self.day[rr] < dm][-K_HIST:]
                if len(rr) == 0: rr = np.array([self.N]); dt = np.zeros(1, np.float32)
                else: dt = (dm - self.day[rr]).astype(np.float32)
                rows.append(rr); dts.append(dt); seg.append(np.full(len(rr), i))
            rows = torch.as_tensor(np.concatenate(rows)); dt = torch.as_tensor(np.concatenate(dts)); seg = torch.as_tensor(np.concatenate(seg)); n = len(need)
            V, AB = [], []
            with torch.no_grad():
                for s, tl in enumerate(self.tails):
                    tok = self.TOK[s][rows]; w = torch.exp(-tl.lam * dt); w = w / seg_sum(w, seg, n).clamp(min=1e-6)[seg]
                    sc = seg_softmax(tl.enc.att(tok + tl.enc.dt(torch.log1p(dt).unsqueeze(-1))).squeeze(-1), seg, n)
                    v = seg_sum((w + sc).unsqueeze(-1) * tok, seg, n); V.append(v); AB.append(tl.head(v))
            V = torch.stack(V); AB = torch.stack(AB)
            for i, p in enumerate(need): self._vcache[(int(m), int(p))] = (V[:, i], AB[:, i])
        V = torch.stack([self._vcache[(int(m), int(p))][0] for p in pids], 1); AB = torch.stack([self._vcache[(int(m), int(p))][1] for p in pids], 1)
        return V, AB

    def case(self, m, t, o, pool, opp_xi, sD=1.0):
        return CaseScorer(self, m, t, o, pool, opp_xi, sD)


class CaseScorer:
    """Computes D̂ and cards for elevens chosen from the candidate squad pool of team t (the actual eleven of opponent o is fixed). Elevens are indices into pool [B, 11]."""
    def __init__(self, PM, m, t, o, pool, opp_xi, sD):
        self.PM, self.pool, self.sD = PM, list(pool), float(sD); self.idx = {p: i for i, p in enumerate(self.pool)}
        self.zA = PM.zlin(m, t); self.zB = PM.zlin(m, o)                                    # [5, 5]
        self.v, ab = PM.vecs(m, self.pool); self.a, self.d = ab[..., :5].double(), ab[..., 5:].double()   # [5, n, *]
        vo, abo = PM.vecs(m, list(opp_xi)); self.vo = vo; self.Ao = abo[..., :5].double().sum(1); self.Do = abo[..., 5:].double().sum(1)   # [5, 5]
        self.mu0A, self.mu0B = torch.exp(self.zA), torch.exp(self.zB)

    def _g(self, idx):
        """Set block [5, B, 5] in both directions (our attack, opponent attack). Zero for runs without stage 2."""
        B = idx.shape[0]
        if not self.PM.use_set: z = torch.zeros(5, B, 5, dtype=torch.float64); return z, z
        gA, gB = [], []
        with torch.no_grad():
            for s, tl in enumerate(self.PM.tails):
                e0, e1 = tl.side.weight[0], tl.side.weight[1]; vx = self.v[s][idx]; vo = self.vo[s].unsqueeze(0).expand(B, -1, -1)
                kb = torch.zeros(B, 22)
                for X_, out in ((torch.cat([vx + e0, vo + e1], 1), gA), (torch.cat([vo + e0, vx + e1], 1), gB)):
                    for sab in tl.sabs: X_ = sab(X_, kbias=kb)
                    out.append(tl.g(tl.pma(X_, kbias=kb)))
        return torch.stack(gA).double(), torch.stack(gB).double()

    def mu(self, idx):
        """idx [B, 11] → μ_A [5, B, 5], μ_B [5, B, 5]."""
        idx = torch.as_tensor(np.asarray(idx), dtype=torch.long)
        SA = self.a[:, idx].sum(2); SD = self.d[:, idx].sum(2); gA, gB = self._g(idx)
        zA = self.zA[:, None] + SA - self.Do[:, None] + gA; zB = self.zB[:, None] + self.Ao[:, None] - SD + gB
        return torch.exp(zA.clamp(max=12)), torch.exp(zB.clamp(max=12))

    def dhat(self, idx, chunk=4096):
        """D̂ [B] (seed mean, raw units)."""
        idx = np.asarray(idx); out = []
        for c0 in range(0, len(idx), chunk):
            mA, mB = self.mu(idx[c0:c0 + chunk]); out.append((mA.sum(-1) - mB.sum(-1)).mean(0).numpy())
        return np.concatenate(out)

    def card(self, idx_from, idx_to):
        """Phase card for the change of eleven idx_from → idx_to: Δμ_A,φ, Δμ_B,φ (seed means, two [5] arrays), ΔD̂."""
        mA0, mB0 = self.mu(np.asarray([idx_from])); mA1, mB1 = self.mu(np.asarray([idx_to]))
        dA = (mA1 - mA0).mean(0)[0].numpy(); dB = (mB1 - mB0).mean(0)[0].numpy()
        return dA, dB, float(dA.sum() - dB.sum())

    def contrib(self):
        """Eq. (17): per player (Σ_φ μ0_A,φ a_p,φ + Σ_φ μ0_B,φ d_p,φ) / s_D, μ0 = expected points with player ratings and set block at 0. Seed mean [n]."""
        c = (self.mu0A[:, None] * self.a).sum(-1) + (self.mu0B[:, None] * self.d).sum(-1)
        return (c.mean(0) / self.sD).numpy()

    def permuted(self, perm):
        """Shuffle null (Appendix C): a scorer with the player vectors shuffled within the squad. Player i gets the vector and heads of player perm[i] (the opponent is unchanged)."""
        c = copy.copy(self); perm = torch.as_tensor(np.asarray(perm), dtype=torch.long)
        c.v, c.a, c.d = self.v[:, perm], self.a[:, perm], self.d[:, perm]
        return c
