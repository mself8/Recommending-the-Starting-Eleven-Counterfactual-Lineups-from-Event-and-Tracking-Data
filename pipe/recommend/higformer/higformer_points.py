"""Copy of pipe/model/higformer_points.py (left unchanged) for the recommendation step. Retrains and saves the models used for the HIGFormer row of table 3
(T2 swap search, t2_swap.py).
Changes in this copy (the model and training code are unchanged)
  · --hp <json>: takes the setting chosen by the earlier grid run (hp in points_v3/hig_tuned/{A,B}_higformer.json) and skips the grid (tune)
  · --save <pt>: saves in one file, per seed, the state_dicts of the two stage-1 experts and of stage 2, the standardization values (ym, ys),
    the stage-1 embeddings Z (to rebuild the history index), plus the team graph, the team index and the graphs
  · --graphs-only / --graphs <pkl>: builds the graphs (reads the full SPADL) separately under the heavy-computation lock; training reads that pkl under the GPU lock
  · also logs the team-match R² per seed · the model-step code (mcommon, train_points, table2_points) is only imported from pipe/model
Original description
HIGFormer (Wang et al., KDD'25) baseline for table 2: a copy of our reimplementation from the earlier pipeline (the original is left unchanged),
with the target changed to the phase-points difference D (home − away team total), trained and evaluated on the same test A/B samples as the main model (splits.json).
Changes (vs. the original)
  · target: non-penalty xG difference -> points difference D (label set points_clear). Evaluation is the team-match R² (two perspectives per match, sign flipped for the away side)
  · matches: only the training (fit + validation) and test matches of the main-model run. The internal split is the same fit (first 80%) / validation (last 20%)
    as in the main model (the original used 85% / 15%)
  · data: SPADL actions and squads from a26_merged vaep_all (2021–26); player IDs follow the original's rule (pid_merge up to 2025; for 2026 the bridge, then the 2026 merge)
  · history graphs are also built from the same sample matches only · the starting eleven come from the same label lineups as the main model (lineups.parquet started)
  · T2 (recommendation) is not run
The model and training code (graphs, two-expert stage 1, MoE stage 2, team interaction, comparison Transformer, 5 seeds) is the same as the original.
Hyperparameters: the code defaults (PAT1 12, LR2 1e-3, WD2 1e-2, DROP2 0.3) are not the values used in the earlier pipeline's final runs. Those runs used
  PAT1 8 · LR2 3e-4 · WD2 1e-3 · DROP2 0.3, chosen with an internal validation grid on 2024.
  Here the same procedure and grid re-select the values for each test on our validation segment (last 20% of the training matches by date; tune()),
  and the final 5-seed run uses the chosen values.
  Grid = PAT1 {8, 12, 16} × LR2 {3e-4, 1e-3, 3e-3} × WD2 {1e-3, 1e-2, 1e-1} × DROP2 {0.1, 0.3, 0.5} (81 settings), scored by the mean validation R² over 2 seeds (home perspective);
  the team graph uses the fit part only, the stage-1 embeddings and history use the training matches only (no test matches).
python higformer_points.py --test A --root <label root> --out <dir> [--splits <splits.json>]
"""
from __future__ import annotations
import repo_paths as RP
import argparse, os, sys, json, math, time
from pathlib import Path
from collections import defaultdict
import numpy as np, pandas as pd, torch, torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(1, f"{RP.REPO}/pipe/model")   # copy: the model-step code is only imported
from mcommon import OUT, log
import train_points as TP
from table2_points import cid_fn, A26

DEV = "cuda" if torch.cuda.is_available() else "cpu"
SEEDS = int(os.environ.get("SEEDS", 5)); T_HIST = int(os.environ.get("THIST", 10)); D = 64; DO = 16; NF = 10; KE = 2; KEIG = 4
PAT1 = int(os.environ.get("PAT1", 12)); LR2 = float(os.environ.get("LR2", 1e-3)); WD2 = float(os.environ.get("WD2", 1e-2)); DROP2 = float(os.environ.get("DROP2", 0.3))   # code defaults of the original; in a run, tune() re-selects them for each test with the validation grid
GRP = {0: 0, 1: 1, 2: 2, 3: 2, 4: 2, 5: 2, 6: 2, 22: 2, 7: 3, 21: 3, 8: 4, 9: 5, 10: 6, 11: 7, 12: 7, 13: 7, 14: 8, 15: 8, 16: 8, 17: 8, 18: 9, 19: 9}
PASS = {0, 1, 2, 3, 4, 5, 6, 22}; DEF = {8, 9, 10, 18}
TRAINLOG = []   # per stage, expert and seed: learning rate, best epoch / epochs run, first-epoch and best validation MSE (standardized target units); for reporting (only this log is added to the original)


def build_graphs(root, ms, cache):
    """The same graphs as build_graphs of the original (22 starter nodes, counts of 10 key action types, pass and defence edges); only the target is the points difference D (home perspective)."""
    g = pd.read_csv(A26 / "vaep_all/games.csv"); g["game_date"] = pd.to_datetime(g.game_date); G = g.set_index("game_id"); cid = cid_fn()
    L = pd.read_parquet(Path(root) / "labels" / "lineups.parquet", columns=["match_id", "team_id", "player_id", "started"])          # starters = the same label lineups as the main model
    st = L[L.started.astype(bool)].groupby(["match_id", "team_id"]).player_id.apply(lambda s: [int(x) for x in s])
    Pts = TP.load_points(root, "points_clear").set_index(["match_id", "team_id"]); Tot = Pts[[f"y{k}" for k in range(5)]].sum(1)
    S = pd.read_parquet(A26 / "vaep_all/spadl_all.parquet", columns=["game_id", "period_id", "time_seconds", "action_id", "team_id", "player_id", "type_id", "result_id"]).dropna(subset=["player_id"])
    S = S[S.game_id.isin(ms)].sort_values(["game_id", "period_id", "time_seconds", "action_id"]); out = {}
    for gid, A in S.groupby("game_id", sort=False):
        gid = int(gid); r = G.loc[gid]; h, a = int(r.home_team_id), int(r.away_team_id); sea = int(r.season)
        nodes = list(st[(gid, h)]) + list(st[(gid, a)]); assert len(nodes) == 22; pos = {p: i for i, p in enumerate(nodes)}
        X = np.zeros((22, NF), np.float32); ep = defaultdict(float); ed = defaultdict(float)
        pid = np.array([cid(int(p), sea) for p in A.player_id]); tid = A.team_id.to_numpy(int); typ = A.type_id.to_numpy(int); res = A.result_id.to_numpy(int)
        for i in range(len(pid)):
            u = pos.get(int(pid[i]))
            if u is not None and int(typ[i]) in GRP: X[u, GRP[int(typ[i])]] += 1
            if i + 1 < len(pid) and int(typ[i]) in PASS and int(res[i]) == 1 and tid[i + 1] == tid[i]:
                v = pos.get(int(pid[i + 1]))
                if u is not None and v is not None and u != v: ep[(u, v)] += 1
            if i > 0 and int(typ[i]) in DEF and tid[i - 1] != tid[i]:
                v = pos.get(int(pid[i - 1]))
                if u is not None and v is not None: ed[(u, v)] += 1
        E = [(u, v, 0, c) for (u, v), c in ep.items()] + [(u, v, 1, c) for (u, v), c in ed.items()]
        out[gid] = dict(nodes=nodes, home=h, away=a, X=np.log1p(X), E=E, y=float(Tot[(gid, h)] - Tot[(gid, a)]), date=r.game_date, season=sea)
    assert set(ms) <= set(out), f"그래프가 없는 경기 {sorted(set(ms) - set(out))[:5]}"
    pd.to_pickle(out, cache); return out                                   # for the record only (never read back: the targets change with the labels, so the graphs are rebuilt every time)


def eig_ids(E, n=22, k=KEIG):
    A = np.zeros((n, n))
    for u, v, _, c in E: A[u, v] += c; A[v, u] += c
    d = A.sum(1); Dm = np.diag(1 / np.sqrt(np.maximum(d, 1e-6))); L = np.eye(n) - Dm @ A @ Dm
    w, V = np.linalg.eigh(L); return V[:, 1:k + 1].astype(np.float32)


def tensors(gs, keys, Emax=None):
    """Match list → padded tensors (X, ntype, eig, edge tokens, dense adjacency per type, y)"""
    B = len(keys); Emax = Emax or max(1, max(len(gs[k]["E"]) for k in keys))
    X = np.zeros((B, 22, NF), np.float32); P = np.zeros((B, 22, KEIG), np.float32); NT = np.zeros((B, 22), np.int64); NT[:, 11:] = 1
    EU = np.zeros((B, Emax), np.int64); EV = np.zeros((B, Emax), np.int64); ET = np.zeros((B, Emax), np.int64); EW = np.zeros((B, Emax), np.float32); EM = np.ones((B, Emax), bool)
    AD = np.zeros((B, KE, 22, 22), np.float32); y = np.zeros(B, np.float32)
    for b, k in enumerate(keys):
        d = gs[k]; X[b] = d["X"]; P[b] = d.get("eig") if d.get("eig") is not None else eig_ids(d["E"]); y[b] = d["y"]
        for j, (u, v, t, c) in enumerate(d["E"][:Emax]): EU[b, j] = u; EV[b, j] = v; ET[b, j] = t; EW[b, j] = math.log1p(c); EM[b, j] = False; AD[b, t, v, u] = math.log1p(c)   # message u→v: receiver v row
    T = lambda a: torch.as_tensor(a, device=DEV)  # noqa: E731
    return T(X), T(NT), T(P), T(EU), T(EV), T(ET), T(EW), T(EM), T(AD), T(y)


# ── Stage-1 experts ────────────────────────────────────────────────────────
class HeterTransformer(nn.Module):
    """TokenGT style: node tokens + edge tokens + class token, Laplacian identifiers and type embeddings."""
    def __init__(self, nf=NF, d=D, do=DO, layers=3, heads=4, drop=0.1):
        super().__init__(); self.xn = nn.Linear(nf, d); self.xe = nn.Linear(1, d); self.pid = nn.Linear(KEIG, d); self.tn = nn.Embedding(2, d); self.te = nn.Embedding(KE, d)
        self.cls = nn.Parameter(torch.zeros(1, 1, d)); nn.init.trunc_normal_(self.cls, std=.02)
        self.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, heads, 4 * d, drop, batch_first=True, norm_first=True), layers); self.out = nn.Linear(d, do); self.head = nn.Linear(d, 1)
    def forward(self, X, NT, P, EU, EV, ET, EW, EM, rand_sign=False):
        B = X.shape[0]; Pp = P * (torch.randint(0, 2, (B, 1, KEIG), device=P.device) * 2 - 1) if rand_sign else P; Pn = self.pid(Pp)
        hn = self.xn(X) + Pn + self.tn(NT); idx = lambda M: torch.gather(Pn, 1, M.unsqueeze(-1).expand(-1, -1, Pn.shape[-1]))  # noqa: E731
        he = self.xe(EW.unsqueeze(-1)) + idx(EU) - idx(EV) + self.te(ET)
        h = torch.cat([self.cls.expand(B, 1, -1), hn, he], 1); m = torch.cat([torch.zeros(B, 1 + 22, dtype=torch.bool, device=X.device), EM], 1)
        h = self.enc(h, src_key_padding_mask=m); return self.out(h[:, 1:23]), self.head(h[:, 0]).squeeze(-1)


class HeterGATLayer(nn.Module):
    def __init__(self, din, dout, heads=4):
        super().__init__(); self.W = nn.ModuleList([nn.Linear(din, dout, bias=False) for _ in range(KE)]); self.a1 = nn.ModuleList([nn.Linear(dout, heads, bias=False) for _ in range(KE)]); self.a2 = nn.ModuleList([nn.Linear(dout, heads, bias=False) for _ in range(KE)])
        self.wb = nn.Parameter(torch.zeros(KE, heads)); self.self = nn.Linear(din, dout); self.h = heads; self.dout = dout
    def forward(self, x, AD):
        out = self.self(x)
        for k in range(KE):
            h = self.W[k](x); s = self.a1[k](h).unsqueeze(2) + self.a2[k](h).unsqueeze(1)                        # (B,N,N,H): receiver i, sender j
            s = torch.nn.functional.leaky_relu(s, 0.2) + AD[:, k].unsqueeze(-1) * self.wb[k]; mask = AD[:, k] > 0
            s = s.masked_fill(~mask.unsqueeze(-1), -1e9); al = torch.softmax(s, 2) * mask.unsqueeze(-1)            # 0 if no neighbors
            hh = h.view(h.shape[0], h.shape[1], self.h, -1)                                                          # (B,N,H,d/H)
            out = out + torch.einsum("bijh,bjhc->bihc", al, hh).reshape(h.shape)
        return torch.nn.functional.elu(out)


class HeterGCN(nn.Module):
    def __init__(self, nf=NF, d=D, do=DO, layers=3):
        super().__init__(); self.inp = nn.Linear(nf, d); self.layers = nn.ModuleList([HeterGATLayer(d, d) for _ in range(layers)]); self.out = nn.Linear(d, do); self.head = nn.Linear(d, 1); self.drop = nn.Dropout(0.1)
    def forward(self, X, NT, AD):
        h = self.inp(X)
        for l in self.layers: h = self.drop(l(h, AD))
        return self.out(h), self.head(h.mean(1)).squeeze(-1)


def fit_stage1(gs, tr, va, seed):
    torch.manual_seed(seed); rng = np.random.default_rng(seed); Emax = max(len(gs[k]["E"]) for k in tr + va)
    ym = np.mean([gs[k]["y"] for k in tr]); ys = np.std([gs[k]["y"] for k in tr]) + 1e-6
    models = {}
    for name in ("glo", "loc"):
        hist = []                                                                                     # validation MSE per epoch, logged for reporting
        net = (HeterTransformer() if name == "glo" else HeterGCN()).to(DEV); opt = torch.optim.Adam(net.parameters(), lr=1e-3); best, state, pat = 1e9, None, 0
        VA = tensors(gs, va, Emax)
        for ep in range(60):
            net.train(); perm = rng.permutation(len(tr))
            for s in range(0, len(perm), 32):
                keys = [tr[i] for i in perm[s:s + 32]]; X, NT, P, EU, EV, ET, EW, EM, AD, y = tensors(gs, keys, Emax)
                _, pr = net(X, NT, P, EU, EV, ET, EW, EM, rand_sign=True) if name == "glo" else net(X, NT, AD)
                loss = ((pr - (y - ym) / ys) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()
            net.eval()
            with torch.no_grad():
                X, NT, P, EU, EV, ET, EW, EM, AD, y = VA; _, pr = net(X, NT, P, EU, EV, ET, EW, EM) if name == "glo" else net(X, NT, AD); v = ((pr - (y - ym) / ys) ** 2).mean().item()
            hist.append(v)
            if v < best - 1e-5: best, state, pat = v, {k_: t.clone() for k_, t in net.state_dict().items()}, 0
            else:
                pat += 1
                if pat >= PAT1: break
        net.load_state_dict(state); net.eval(); models[name] = net
        TRAINLOG.append(dict(stage=1, expert=name, seed=seed, lr=1e-3, ep_best=int(np.argmin(hist)) + 1, ep_run=len(hist), val_first=hist[0], val_best=float(min(hist))))
    return models


@torch.no_grad()
def embed_matches(gs, keys, models):
    """Per match (player → glo, loc embedding) — frozen stage-1 experts"""
    Z = {}; Emax = max(len(gs[k]["E"]) for k in keys)
    for s in range(0, len(keys), 64):
        kk = keys[s:s + 64]; X, NT, P, EU, EV, ET, EW, EM, AD, _ = tensors(gs, kk, Emax)
        zg, _ = models["glo"](X, NT, P, EU, EV, ET, EW, EM); zl, _ = models["loc"](X, NT, AD)
        for b, k in enumerate(kk): Z[k] = (zg[b].cpu().numpy(), zl[b].cpu().numpy())
    return Z


# ── Stage 2 ────────────────────────────────────────────────────────────────
class TeamNet(nn.Module):
    """Team Interaction Network: learned team embedding + GAT (1 layer) on the win-rate directed graph"""
    def __init__(self, nteam, d=D, do=DO):
        super().__init__(); self.emb = nn.Embedding(nteam + 1, d); self.W = nn.Linear(d, d, bias=False); self.a1 = nn.Linear(d, 1, bias=False); self.a2 = nn.Linear(d, 1, bias=False); self.wb = nn.Parameter(torch.zeros(1)); self.out = nn.Linear(d, do)
    def forward(self, AT):
        x = self.emb.weight; h = self.W(x); s = torch.nn.functional.leaky_relu(self.a1(h) + self.a2(h).T, 0.2) + AT * self.wb; s = s.masked_fill(AT <= 0, -1e9)
        al = torch.softmax(s, 1) * (AT > 0); return self.out(torch.nn.functional.elu(x + al @ h))


class Stage2(nn.Module):
    def __init__(self, nteam, d=32):
        super().__init__(); self.gate = nn.Sequential(nn.Linear(NF, 32), nn.ReLU(), nn.Linear(32, 2)); self.team = TeamNet(nteam); self.proj = nn.Linear(DO, d); self.tproj = nn.Linear(DO, d); self.side = nn.Embedding(2, d); self.miss = nn.Parameter(torch.zeros(DO))
        self.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 4 * d, DROP2, batch_first=True, norm_first=True), 1); self.mlp = nn.Sequential(nn.Dropout(DROP2), nn.Linear(d, d), nn.ReLU(), nn.Linear(d, 1))
    def forward(self, ZG, ZL, F, HAS, TI, AT, NT):
        w = torch.softmax(self.gate(F), -1); z = w[..., :1] * ZG + w[..., 1:] * ZL; z = torch.where(HAS.unsqueeze(-1), z, self.miss.expand_as(z))
        te = self.team(AT)[TI]                                                                                  # (B,22,DO)
        h = self.enc(self.proj(z) + self.tproj(te) + self.side(NT)); r = h[:, :11].mean(1); b = h[:, 11:].mean(1); return self.mlp(r - b).squeeze(-1)


def team_graph(gs, tr_keys, tid2i):
    n = len(tid2i) + 1; W = np.zeros((n, n)); C = np.zeros((n, n))
    for k in tr_keys:
        d = gs[k]; i, j = tid2i[d["home"]], tid2i[d["away"]]; C[i, j] += 1; C[j, i] += 1
        if d["y"] > 0: W[i, j] += 1
        elif d["y"] < 0: W[j, i] += 1
        else: W[i, j] += .5; W[j, i] += .5
    R = np.where(C > 0, W / np.maximum(C, 1), 0); AT = np.where(R > 0.5, R, 0.0); return torch.as_tensor(AT, dtype=torch.float32, device=DEV)


class HistIndex:
    """Per-player (date, match key) series → mean embedding and mean features over the previous T matches"""
    def __init__(self, gs, Z, keys):
        self.by = defaultdict(list); self.Z = Z; self.gs = gs
        for k in sorted(keys, key=lambda k: gs[k]["date"]):
            for i, p in enumerate(gs[k]["nodes"]): self.by[p].append((gs[k]["date"], k, i))
        self.dates = {p: np.array([d for d, _, _ in v], dtype="datetime64[ns]") for p, v in self.by.items()}
    def get(self, p, date):
        v = self.by.get(p)
        if not v: return None
        j = np.searchsorted(self.dates[p], np.datetime64(date), "left")
        if j == 0: return None
        sel = v[max(0, j - T_HIST):j]; zg = np.mean([self.Z[k][0][i] for _, k, i in sel if k in self.Z], 0); zl = np.mean([self.Z[k][1][i] for _, k, i in sel if k in self.Z], 0); f = np.mean([self.gs[k]["X"][i] for _, k, i in sel], 0)
        return zg, zl, f


def stage2_inputs(gs, keys, H, tid2i, lineup=None):
    B = len(keys); ZG = np.zeros((B, 22, DO), np.float32); ZL = np.zeros((B, 22, DO), np.float32); F = np.zeros((B, 22, NF), np.float32); HAS = np.zeros((B, 22), bool); TI = np.zeros((B, 22), np.int64); NT = np.zeros((B, 22), np.int64); NT[:, 11:] = 1; y = np.zeros(B, np.float32)
    for b, k in enumerate(keys):
        d = gs[k]; nodes = lineup[b] if lineup is not None else d["nodes"]; y[b] = d["y"]
        for i, p in enumerate(nodes):
            TI[b, i] = tid2i.get(d["home"] if i < 11 else d["away"], len(tid2i)); h = H.get(p, d["date"])
            if h is not None: ZG[b, i], ZL[b, i], F[b, i] = h; HAS[b, i] = True
    T = lambda a: torch.as_tensor(a, device=DEV)  # noqa: E731
    return T(ZG), T(ZL), T(F), T(HAS), T(TI), T(NT), T(y)


def fit_stage2(gs, tr, va, H, tid2i, AT, seed):
    torch.manual_seed(seed); rng = np.random.default_rng(seed); net = Stage2(len(tid2i)).to(DEV); opt = torch.optim.Adam(net.parameters(), lr=LR2, weight_decay=WD2)
    ym = np.mean([gs[k]["y"] for k in tr]); ys = np.std([gs[k]["y"] for k in tr]) + 1e-6; TR = stage2_inputs(gs, tr, H, tid2i); VA = stage2_inputs(gs, va, H, tid2i); best, state, pat = 1e9, None, 0; hist = []
    for ep in range(100):
        net.train(); perm = torch.as_tensor(rng.permutation(len(tr)), device=DEV)
        for s in range(0, len(perm), 64):
            b = perm[s:s + 64]; pr = net(TR[0][b], TR[1][b], TR[2][b], TR[3][b], TR[4][b], AT, TR[5][b]); loss = ((pr - (TR[6][b] - ym) / ys) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad(): v = ((net(VA[0], VA[1], VA[2], VA[3], VA[4], AT, VA[5]) - (VA[6] - ym) / ys) ** 2).mean().item()
        hist.append(v)
        if v < best - 1e-5: best, state, pat = v, {k_: t.clone() for k_, t in net.state_dict().items()}, 0
        else:
            pat += 1
            if pat >= 10: break
    net.load_state_dict(state); net.eval(); TRAINLOG.append(dict(stage=2, expert="moe", seed=seed, lr=LR2, ep_best=int(np.argmin(hist)) + 1, ep_run=len(hist), val_first=hist[0], val_best=float(min(hist))))
    return net, ym, ys


@torch.no_grad()
def predict(net, ym, ys, gs, keys, H, tid2i, AT, lineup=None):
    out = []
    for s in range(0, len(keys), 256):
        I = stage2_inputs(gs, keys[s:s + 256], H, tid2i, None if lineup is None else lineup[s:s + 256]); out.append((net(I[0], I[1], I[2], I[3], I[4], AT, I[5]) * ys + ym).cpu().numpy())
    return np.concatenate(out)


def r2(y, p): return 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()




def tune(gs, tr, va, tr_all, tid2i, fh):
    """Same procedure and grid as the tuning script of the earlier pipeline: chooses PAT1, LR2, WD2, DROP2 by the mean validation R² over 2 seeds (home perspective).
    The team graph uses the fit part (tr) only; the stage-1 embeddings and history use the training matches (tr_all) only.
    Sets the chosen values as the module values and returns (grid results, chosen values)."""
    global PAT1, LR2, WD2, DROP2
    import itertools
    AT = team_graph(gs, tr, tid2i); yva = np.array([gs[k]["y"] for k in va]); out, cache1, t0 = [], {}, time.time()
    for pat1 in (8, 12, 16):
        PAT1 = pat1
        for seed in range(2):
            m1 = fit_stage1(gs, tr, va, seed); Z = embed_matches(gs, tr_all, m1); cache1[(pat1, seed)] = HistIndex(gs, Z, tr_all)
        for lr2, wd2, dr2 in itertools.product((3e-4, 1e-3, 3e-3), (1e-3, 1e-2, 1e-1), (0.1, 0.3, 0.5)):
            LR2, WD2, DROP2 = lr2, wd2, dr2; P = np.zeros(len(va))
            for seed in range(2):
                Hx = cache1[(pat1, seed)]; net, ym, ys = fit_stage2(gs, tr, va, Hx, tid2i, AT, seed); P += predict(net, ym, ys, gs, va, Hx, tid2i, AT) / 2
            out.append(dict(PAT1=pat1, LR2=lr2, WD2=wd2, DROP2=dr2, val_r2=float(r2(yva, P))))
            log(f"  격자 PAT1 {pat1} · LR2 {lr2:g} · WD2 {wd2:g} · DROP2 {dr2:g} → 검증 R² {out[-1]['val_r2']:+.4f}", fh)
    best = max(out, key=lambda d: d["val_r2"]); PAT1, LR2, WD2, DROP2 = best["PAT1"], best["LR2"], best["WD2"], best["DROP2"]
    TRAINLOG.clear()                                                       # drop the grid training logs and keep only the final seed logs (the grid results are in out)
    log(f"격자 81개 끝({(time.time() - t0) / 60:.1f}분): 고른 값 PAT1 {PAT1} · LR2 {LR2:g} · WD2 {WD2:g} · DROP2 {DROP2:g} (검증 R² {best['val_r2']:+.4f})", fh)
    return out, best


def sd_cpu(net): return {k: t.detach().cpu().clone() for k, t in net.state_dict().items()}


def main():
    global PAT1, LR2, WD2, DROP2
    p = argparse.ArgumentParser(); p.add_argument("--test", choices=["A", "B"], required=True); p.add_argument("--root", required=True); p.add_argument("--out", required=True)
    p.add_argument("--splits", default="", help="표본(기본: points_v3/<시험>_full/splits.json, 본 모델과 같은 경기)")
    p.add_argument("--hp", default="", help="복사본: 고른 설정 JSON(아침 판 <시험>_higformer.json). 주면 격자를 건너뛴다")
    p.add_argument("--save", default="", help="복사본: 모형 묶음 저장 경로(.pt)")
    p.add_argument("--graphs", default="", help="복사본: --graphs-only로 만든 그래프 pkl(주면 새로 만들지 않는다)")
    p.add_argument("--graphs-only", action="store_true", help="복사본: 그래프만 만들고 끝낸다")
    a = p.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True); fh = open(out / f"higformer_{a.test}.log", "a"); T0 = time.time()
    sp = json.load(open(a.splits or (OUT / "points_v3" / f"{a.test}_full" / "splits.json"))); tr, va, te = [int(m) for m in sp["fit"]], [int(m) for m in sp["val"]], [int(m) for m in sp["test"]]; tr_all = tr + va
    if a.graphs: gs = pd.read_pickle(a.graphs); assert set(gs) == set(tr_all + te), "그래프 pkl의 경기가 표본과 다르다"
    else: gs = build_graphs(a.root, tr_all + te, out / f"higformer_graphs_{a.test}.pkl")
    if a.graphs_only: log(f"=== {time.strftime('%F %T')} 그래프만 · 시험 {a.test} · 경기 {len(gs)} → {out / f'higformer_graphs_{a.test}.pkl'} · {(time.time() - T0) / 60:.1f}분", fh); return
    teams = sorted({gs[k]["home"] for k in gs} | {gs[k]["away"] for k in gs}); tid2i = {t: i for i, t in enumerate(teams)}
    log(f"=== {time.strftime('%F %T')} HIGFormer · 시험 {a.test} · 적합 {len(tr)} · 검증 {len(va)} · 시험 {len(te)} · 팀 {len(teams)} · 장치 {DEV}", fh)
    if a.hp:
        hj = json.load(open(a.hp)); PAT1, LR2, WD2, DROP2 = int(hj["hp"]["PAT1"]), float(hj["hp"]["LR2"]), float(hj["hp"]["WD2"]), float(hj["hp"]["DROP2"]); grid, best = None, dict(val_r2=hj["hp_val_r2"])
        log(f"격자 없음: 고른 값 PAT1 {PAT1} · LR2 {LR2:g} · WD2 {WD2:g} · DROP2 {DROP2:g} ({a.hp}, 그때 검증 R² {best['val_r2']:+.4f})", fh)
    else: grid, best = tune(gs, tr, va, tr_all, tid2i, fh)
    AT = team_graph(gs, tr_all, tid2i); P = np.zeros(len(te)); yte = np.array([gs[k]["y"] for k in te]); saved = []
    for seed in range(SEEDS):
        m1 = fit_stage1(gs, tr, va, seed); Z = embed_matches(gs, tr_all + te, m1); H = HistIndex(gs, Z, tr_all + te)
        net, ym, ys = fit_stage2(gs, tr, va, H, tid2i, AT, seed); pr = predict(net, ym, ys, gs, te, H, tid2i, AT); P += pr / SEEDS
        log(f"  시드 {seed}: 경기 R² {r2(yte, pr):+.4f} · 팀-경기 R² {r2(np.r_[yte, -yte], np.r_[pr, -pr]):+.4f}", fh)
        if a.save: saved.append(dict(seed=seed, glo=sd_cpu(m1["glo"]), loc=sd_cpu(m1["loc"]), stage2=sd_cpu(net), ym=float(ym), ys=float(ys), Z=Z, pred_test=pr))
    yy = np.r_[yte, -yte]; pp = np.r_[P, -P]; log(f"HIGFormer 팀-경기 R²(D) {r2(yy, pp):+.4f} (경기 {len(te)}, 팀-경기 {len(yy)}) · {(time.time() - T0) / 60:.1f}분", fh)
    rows = [dict(match_id=k, team_id=gs[k]["home"], home=1.0, y=gs[k]["y"], higformer=float(pv)) for k, pv in zip(te, P)] + [dict(match_id=k, team_id=gs[k]["away"], home=0.0, y=-gs[k]["y"], higformer=-float(pv)) for k, pv in zip(te, P)]
    pd.DataFrame(rows).to_parquet(out / f"{a.test}_higformer.parquet", index=False)
    json.dump(dict(r2_D=r2(yy, pp), n_test=len(te), n_fit=len(tr), n_val=len(va), seeds=SEEDS, hp=dict(PAT1=PAT1, LR2=LR2, WD2=WD2, DROP2=DROP2), hp_val_r2=best["val_r2"], grid=grid, trainlog=TRAINLOG),
              open(out / f"{a.test}_higformer.json", "w"), ensure_ascii=False, indent=1)
    if a.save:                                                             # copy: everything needed for prediction (history index = HistIndex(gs, Z, hist_keys), team graph AT, team index tid2i)
        torch.save(dict(test=a.test, hp=dict(PAT1=PAT1, LR2=LR2, WD2=WD2, DROP2=DROP2), T_HIST=T_HIST, D=D, DO=DO, NF=NF, tid2i=tid2i, AT=AT.cpu().numpy(), fit=tr, val=va, test_keys=te,
                        hist_keys=tr_all + te, gs=gs, seeds=saved, pred_test=P, splits=a.splits, root=a.root, hp_from=a.hp), a.save)
        log(f"모형 저장 → {a.save}", fh)
    for d in TRAINLOG: log(f"  학습 기록: {d['stage']}단계 {d['expert']} 시드 {d['seed']} · 학습률 {d['lr']:g} · 최선 에폭 {d['ep_best']}/{d['ep_run']} · 검증 MSE {d['val_first']:.4f} → {d['val_best']:.4f}", fh)


if __name__ == "__main__":
    main()
