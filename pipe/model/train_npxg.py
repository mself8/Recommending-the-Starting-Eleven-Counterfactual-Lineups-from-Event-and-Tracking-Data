"""Team-match npxG-difference prediction in the setting of the earlier pipeline: compares two inputs (orig = the earlier pipeline's input, tensor = the new 72 rows)
× two heads (orig, mit) under the same training rules.

Setting (as in the earlier pipeline): train 2024 -> test 2025. Cases and targets are exactly those saved by the earlier pipeline's final run
(home and away perspectives per match, non-penalty xG difference; 2024: 840, 2025: 982 team-matches).
With `--common <tensor dir>`, only the matches in that tensor (tracking matches) are kept (a common sample for both inputs).

Heads
- orig : the head of the earlier pipeline. One player score s_p.
    ŷ = b(home) + Σ own starters s − Σ opponent starters s + g(own starters) − g(opponent starters) (set block, CROSS=0).
- mit : the mit formula (own perspective).
    ŷ = b0 + η·home + β_elo·Elo difference
        + Σ_φ es_own_φ × [β1_φ·sr_own_φ + β2_φ·stop_opp_φ + (Σ own starters att_φ − Σ opponent starters def_φ) + g_own_φ]
        − Σ_φ es_opp_φ × [β1_φ·sr_opp_φ + β2_φ·stop_own_φ + (Σ opponent starters att_φ − Σ own starters def_φ) + g_opp_φ]
  es = expected share (labels/exp_share_clear), sr, stop = team terms (sr_ and opp_stop_ in labels/team_terms_clear),
  att, def = player phase points (the 10 outputs of the points head),
  g = the 5 per-phase outputs of the set block over both teams' 22 players (attacking side 0, defending side 1).
  The linear part (b0, η, β_elo, β1, β2) starts from the least-squares fit of the same formula without the player terms and g;
  its prediction is also reported as a reference line (p_teampart).
Training rules (the same for every line): MSE loss; learning-rate grid {1e-4, 3e-4, 1e-3}, chosen by the validation MSE on the last 20% of the training segment
  by date (whole matches); early stopping (patience 10, at most 60 epochs); 2 stages (set block only in stage 2, starting from the stage-1 model trained
  on the first 80% = WARM_INNER); mean of 5 seeds; weight decay 5e-2; dropout 0.2; width 16; 4 heads; batches of 16 matches (32 team-matches).
Clean standardization: input X and the team terms (sr, stop, Elo difference) are standardized on the first 80% of the training matches;
  the expected share stays raw (a share), only its missing values are filled with the first-80% mean. No season dummies.
Every run also reports the home-intercept baseline (least squares on the training segment). Runs with the mit head also report, for reference,
  the least-squares prediction of only the linear part of the mit formula (no player terms, no g; equal to the initial values).
The new input uses only the slot summaries, without the zone-order convolution (PlayerInputs.zone_conv). The orig input keeps its 6-band directional convolution.
python train_npxg.py --input tensor --tensor-dir <tensor_v2> --head mit --common <tensor_v2> --out <dir>
"""
import repo_paths as RP
import argparse, json, math, os, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import LinearRegression
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mcommon import PIPE, PH5, log, HIST_K
import inputs, data, labels
from nets import MatchEncoder2, SAB, PMA, seg_sum, seg_softmax

TB = f"{RP.UPSTREAM}"
CASES = f"{TB}/t2425s/player_encoder_set_ssn2025-set1-cross0-H16-L1-none-full-stage2-days-warm-m64s16v5-s5.npz"   # cases, targets and predictions of the earlier pipeline's final run
GAMES = f"{TB}/t2425/vaep_view_real/games.csv"; PLAYERS = f"{TB}/t2425/vaep_view_real/players.csv"


def r2(y, p): return float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def load_cases(common_tensor_dir=None):
    """Cases of the earlier pipeline -> match table (home and away team, season, date, 2 targets) and starters."""
    z = np.load(CASES); g = pd.read_csv(GAMES); g["date"] = pd.to_datetime(g.game_date); gi = g.set_index("game_id")
    C = pd.DataFrame({"game_id": z["game_id"].astype(np.int64), "y": z["y"].astype(np.float64)})
    C["home"] = (C.groupby("game_id").cumcount() == 0).astype(int)          # cases come as home, then away for each match (build_sides of the earlier pipeline)
    G = C.pivot(index="game_id", columns="home", values="y").rename(columns={1: "y_home", 0: "y_away"}).reset_index()
    G = G.merge(g[["game_id", "season", "date", "home_team_id", "away_team_id"]], on="game_id").sort_values(["date", "game_id"]).reset_index(drop=True)
    assert np.allclose(G.y_home, -G.y_away), "홈·원정 정답이 부호만 다르지 않다"
    if common_tensor_dir:                                                  # common sample: only the matches in the new tensor
        ms = set(pd.concat([pd.read_parquet(Path(common_tensor_dir) / str(s) / "index.parquet", columns=["match_id"]) for s in (2024, 2025)]).match_id.astype(np.int64))
        G = G[G.game_id.isin(ms)].reset_index(drop=True)
    pl = pd.read_csv(PLAYERS); st = pl[pl.is_starter == True].groupby(["game_id", "team_id"]).player_id.apply(lambda s: [int(x) for x in s])   # noqa: E712
    return G, st


def team_feats(G, root, fit_games):
    """Per match [home team, away team] × (sr 5, stop 5, es 5) and the home-perspective Elo difference. sr and stop are standardized with both teams' values
    over the first 80% of matches (missing = 0), the Elo difference is only scaled using the values of both perspectives (mean 0), es stays raw (missing = first-80% mean)."""
    T = pd.read_parquet(Path(root) / "labels/team_terms_clear.parquet").set_index(["match_id", "team_id"])
    E = pd.read_parquet(Path(root) / "labels/exp_share_clear.parquet").set_index(["match_id", "team_id"])
    def get(df, cols, side):
        return df[cols].reindex(pd.MultiIndex.from_arrays([G.game_id, G[f"{side}_team_id"]])).to_numpy(np.float64)
    SR = np.stack([get(T, labels.TT_SUCC, s) for s in ("home", "away")], 1); ST = np.stack([get(T, labels.TT_STOP, s) for s in ("home", "away")], 1)
    ES = np.stack([get(E, labels.ES, s) for s in ("home", "away")], 1); ELO = get(T, [labels.TT_ELO], "home")[:, 0]
    f = G.game_id.isin(fit_games).to_numpy()
    def z(M):                                                              # standardize [match, 2, 5] (per phase, both sides pooled)
        mu = np.nanmean(M[f], (0, 1)); sd = np.nanstd(M[f], (0, 1)); sd = np.where(sd > 1e-9, sd, 1.0)
        return np.nan_to_num((M - mu) / sd, nan=0.0)
    esm = np.nanmean(ES[f], (0, 1)); ES = np.where(np.isnan(ES), esm, ES)
    e2 = np.concatenate([ELO[f], -ELO[f]]); es_ = np.nanstd(e2)              # statistics over both perspectives (+, −): the mean is 0, so only the scale is matched
    ELO = np.nan_to_num(ELO / (es_ if es_ > 1e-9 else 1.0))
    return dict(sr=z(SR).astype(np.float32), st=z(ST).astype(np.float32), es=ES.astype(np.float32), elo=ELO.astype(np.float32))


def mit_design(F):
    """Design matrix of the linear part of the mit formula (no player terms, no g): home perspective
    [1, home=1, Elo, per phase (es_A·sr_A − es_B·sr_B) 5, (es_A·stop_B→A − es_B·stop_A→B) 5].
    The away perspective has the opposite sign, except for the 1 and home=0. -> (X_home [match, 13], X_away)."""
    a = F["es"][:, 0] * F["sr"][:, 0] - F["es"][:, 1] * F["sr"][:, 1]; b = F["es"][:, 0] * F["st"][:, 0] - F["es"][:, 1] * F["st"][:, 1]
    n = len(a); one = np.ones((n, 1))
    Xh = np.hstack([one, one, F["elo"][:, None], a, b]); Xa = np.hstack([one, 0 * one, -F["elo"][:, None], -a, -b])
    return Xh, Xa


class Encoder(nn.Module):
    def __init__(self, PI, h, drop):
        super().__init__()
        self.menc = MatchEncoder2(PI.tidx, PI.sidx, PI.fam, h, drop, zconv=PI.zone_conv, zgraph=getattr(PI, "zone_graph", False)); self.dt = nn.Linear(1, h)
        self.att = nn.Sequential(nn.Tanh(), nn.Linear(h, 1)); self.lam = math.log(2) / 45.0

    def forward(self, Xg, b):
        tok = self.menc(Xg[b["rows"]]); dt, seg, n = b["dt"], b["seg"], b["n_tgt"]
        w = torch.exp(-self.lam * dt); w = w / seg_sum(w, seg, n).clamp(min=1e-6)[seg]
        sc = seg_softmax(self.att(tok + self.dt(torch.log1p(dt).unsqueeze(-1))).squeeze(-1), seg, n)
        return seg_sum((w + sc).unsqueeze(-1) * tok, seg, n)              # [n_matches × 22, h]; per match 11 home starters + 11 away starters


class ORIGHead(nn.Module):
    """Team head of SetNet (LANE=none, SET, CROSS=0) of the earlier pipeline. The only base term is home."""
    def __init__(self, PI, h=16, drop=0.2, heads=4):
        super().__init__()
        self.enc = Encoder(PI, h, drop); self.head = nn.Linear(h, 1); self.base = nn.Linear(1, 1)
        self.sabs = nn.ModuleList([SAB(h, heads, drop)]); self.pma = PMA(h, heads, drop); self.g = nn.Sequential(nn.Dropout(drop), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, 1))
        for lin in (self.head, self.g[-1], self.base): nn.init.zeros_(lin.weight); nn.init.zeros_(lin.bias)

    def lin_params(self): return list(self.base.parameters())
    def set_params(self): return [p for n_, p in self.named_parameters() if n_.startswith(("sabs", "pma", "g."))]

    def init_linear(self, w):                                              # w = (intercept, home coefficient)
        with torch.no_grad(): self.base.bias.fill_(w[0]); self.base.weight.fill_(w[1])

    def forward(self, Xg, b, use_set):
        v = self.enc(Xg, b); G = b["n_tgt"] // 22; s = self.head(v).view(G, 2, 11).sum(2); d = s[:, 0] - s[:, 1]
        if use_set:
            X_ = v.view(G * 2, 11, -1)
            for s_ in self.sabs: X_ = s_(X_)
            gg = self.g(self.pma(X_)).view(G, 2); d = d + gg[:, 0] - gg[:, 1]
        dev = v.device; hm = self.base(torch.ones(G, 1, device=dev)).squeeze(1); aw = self.base(torch.zeros(G, 1, device=dev)).squeeze(1)
        return torch.stack([hm + d, aw - d], 1)                           # [match, (home perspective, away perspective)]


class MITHead(nn.Module):
    """The mit formula. Linear-part coefficients lw = [b0, η, β_elo, β1 5, β2 5]."""
    def __init__(self, PI, h=16, drop=0.2, heads=4):
        super().__init__()
        self.enc = Encoder(PI, h, drop); self.head = nn.Linear(h, 10); self.lw = nn.Parameter(torch.zeros(13))
        self.side = nn.Embedding(2, h); self.sabs = nn.ModuleList([SAB(h, heads, drop)]); self.pma = PMA(h, heads, drop)
        self.g = nn.Sequential(nn.Dropout(drop), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, 5))
        for lin in (self.head, self.g[-1]): nn.init.zeros_(lin.weight); nn.init.zeros_(lin.bias)

    def lin_params(self): return [self.lw]
    def set_params(self): return [p for n_, p in self.named_parameters() if n_.startswith(("sabs", "pma", "g.", "side"))]

    def init_linear(self, w):
        with torch.no_grad(): self.lw.copy_(torch.as_tensor(w, dtype=torch.float32))

    def forward(self, Xg, b, use_set):
        v = self.enc(Xg, b); G = b["n_tgt"] // 22; sc = self.head(v).view(G, 2, 11, 10).sum(2)   # [match, side (home, away), 10]
        att, dfn = sc[..., :5], sc[..., 5:]
        pA = att[:, 0] - dfn[:, 1]; pB = att[:, 1] - dfn[:, 0]                   # home attack vs away defence, away attack vs home defence [match, 5]
        if use_set:
            V = v.view(G, 2, 11, -1); e = self.side.weight
            def g_(a_, d_):
                X_ = torch.cat([V[:, a_] + e[0], V[:, d_] + e[1]], 1)
                for s_ in self.sabs: X_ = s_(X_)
                return self.g(self.pma(X_))
            pA = pA + g_(0, 1); pB = pB + g_(1, 0)
        lw = self.lw; b1, b2 = lw[3:8], lw[8:13]
        bA = b1 * b["sr"][:, 0] + b2 * b["st"][:, 0] + pA; bB = b1 * b["sr"][:, 1] + b2 * b["st"][:, 1] + pB
        M = (b["es"][:, 0] * bA).sum(1) - (b["es"][:, 1] * bB).sum(1)
        hm = lw[0] + lw[1] + lw[2] * b["elo"] + M; aw = lw[0] - lw[2] * b["elo"] - M
        return torch.stack([hm, aw], 1)


def build(games, st, PI, gi, prow, K=HIST_K):
    """Per match, the history tokens of the 22 players (11 home starters + 11 away starters), up to the day before the target match, last 96 matches."""
    day = PI.meta.day.to_numpy(); out = []
    for gid, ht, at in games:
        dm = PI.match_day[gid]; rows, dts, seg = [], [], []
        for i, p in enumerate(list(st[(gid, ht)]) + list(st[(gid, at)])):
            r = prow.get(PI.pid_map.get(p, p), np.zeros(0, np.int64)); r = r[day[r] < dm][-K:]
            if len(r) == 0: r = np.array([-1]); d = np.zeros(1, np.float32)
            else: d = (dm - day[r]).astype(np.float32)
            rows.append(r); dts.append(d); seg.append(np.full(len(r), i))
        out.append(dict(rows=np.concatenate(rows), dt=np.concatenate(dts), seg=np.concatenate(seg)))
    return out


class Data:
    def __init__(self, S, Y, F, zr, dev):
        self.S, self.zr, self.dev = S, zr, dev; self.Y = torch.as_tensor(Y, dtype=torch.float32, device=dev)
        self.F = {k: torch.as_tensor(v, device=dev) for k, v in F.items()} if F else {}

    def batch(self, sel):
        rows, dts, segs = [], [], []
        for j, i in enumerate(sel):
            e = self.S[i]; r = e["rows"].copy(); r[r < 0] = self.zr; rows.append(r); dts.append(e["dt"]); segs.append(e["seg"] + 22 * j)
        b = dict(rows=torch.as_tensor(np.concatenate(rows)).to(self.dev), dt=torch.as_tensor(np.concatenate(dts)).to(self.dev), seg=torch.as_tensor(np.concatenate(segs)).to(self.dev), n_tgt=22 * len(sel))
        ix = torch.as_tensor(np.asarray(sel), device=self.dev)
        for k, v in self.F.items(): b[k] = v[ix]
        return b, self.Y[ix]


def fit(a, PI, Xg, D, tr, va, seed, stage, lr, lin_init, epochs=None, warm=None, fh=None, tag=""):
    """tr, va = match indices. -> (model, chosen epoch, lowest validation MSE, prediction function)."""
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    net = (MITHead if a.head == "mit" else ORIGHead)(PI, a.h, a.drop).to(D.dev); use_set = stage == 2
    if warm is not None: net.load_state_dict(warm)
    else: net.init_linear(lin_init)
    setp = {id(p) for p in net.set_params()}
    if stage == 2:
        for p in net.parameters(): p.requires_grad_(id(p) in setp)
        groups = [{"params": [p for p in net.parameters() if id(p) in setp], "lr": lr, "weight_decay": a.wd}]
    else:
        lin = net.lin_params(); lid = {id(p) for p in lin}
        groups = [{"params": lin, "lr": lr, "weight_decay": 0.0}, {"params": [p for p in net.parameters() if id(p) not in lid and id(p) not in setp], "lr": lr, "weight_decay": a.wd}]
    opt = torch.optim.AdamW(groups)
    def pred(ix):
        net.eval(); o = []
        with torch.no_grad():
            for s in range(0, len(ix), 64): b, _ = D.batch(ix[s:s + 64]); o.append(net(Xg, b, use_set))
        return torch.cat(o)
    def mse(ix): return float(((pred(ix) - D.Y[torch.as_tensor(ix, device=D.dev)]) ** 2).mean())
    best, best_ep, pat, state = np.inf, -1, 0, None
    if stage == 2 and va is not None: best = mse(va); state = {k: t.detach().clone() for k, t in net.state_dict().items()}   # the starting point (= stage 1) is also a candidate
    for ep in range(epochs or a.max_epochs):
        net.train(); perm = rng.permutation(tr)
        for s in range(0, len(perm), a.bm):
            b, yb = D.batch(perm[s:s + a.bm]); opt.zero_grad(); L = ((net(Xg, b, use_set) - yb) ** 2).mean(); L.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
        if va is None: continue
        v = mse(va)
        if v < best - 1e-6: best, best_ep, pat, state = v, ep, 0, {k: t.detach().clone() for k, t in net.state_dict().items()}
        else: pat += 1
        if fh is not None and (ep < 2 or ep % 10 == 9): log(f"  [{tag} 단계{stage} lr {lr:g}] ep {ep + 1} 검증 MSE {v:.4f} (최저 {best:.4f}, ep {best_ep + 1})", fh)
        if pat >= a.patience: break
    if state is not None: net.load_state_dict(state)
    return net, best_ep + 1, best, pred


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", choices=["orig", "tensor"], required=True); p.add_argument("--head", choices=["orig", "mit"], required=True)
    p.add_argument("--root", default=str(PIPE)); p.add_argument("--tensor-dir", default="")
    p.add_argument("--common", default="", help="공통 표본: 이 텐서 폴더에 있는 경기만 남긴다(빈 값이면 ORIG 사례 전체)")
    p.add_argument("--out", required=True); p.add_argument("--seeds", type=int, default=5); p.add_argument("--max-epochs", type=int, default=60); p.add_argument("--patience", type=int, default=10)
    p.add_argument("--lr-grid", default="1e-4,3e-4,1e-3"); p.add_argument("--wd", type=float, default=5e-2); p.add_argument("--drop", type=float, default=0.2); p.add_argument("--h", type=int, default=16)
    p.add_argument("--bm", type=int, default=16, help="배치 경기 수(16경기 = 32 팀-경기, ORIG 배치 32 사례)"); p.add_argument("--shuffle-labels", action="store_true")
    p.add_argument("--no-zone-conv", action="store_true", help="ORIG 입력에서도 띠 방향 합성곱을 끄고 칸 요약(percat)만 쓴다(입력 차이만 보기)")
    p.add_argument("--zone-graph", action="store_true", help="새 텐서 12구역에 맞닿은 구역 그래프 합성곱(앞·뒤·옆 + 자기, 잔차)을 쓴다. nets.ZONE12_REL")
    a = p.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True); fh = open(out / "run.log", "a"); T0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); torch.set_num_threads(4)
    log(f"=== {time.strftime('%F %T')} npxG 차 · 입력 {a.input} · 머리 {a.head} · {vars(a)}", fh)
    G, st = load_cases(a.common or None)
    PI = inputs.load_input(a.input, a.root, a.tensor_dir or None)
    if a.no_zone_conv: PI.zone_conv = False
    if a.zone_graph: assert a.input == "tensor", "--zone-graph 는 새 텐서 12구역용이다"; PI.zone_graph = True
    log(f"구역(띠) 방향 합성곱: {'씀' if PI.zone_conv else '안 씀(칸 요약만)'} · 12구역 이웃 그래프 합성곱: {'씀' if getattr(PI, 'zone_graph', False) else '안 씀'}", fh)
    ok = [g in PI.match_day and len(st.get((g, h_), [])) == 11 and len(st.get((g, a_), [])) == 11 for g, h_, a_ in zip(G.game_id, G.home_team_id, G.away_team_id)]
    G = G[ok].reset_index(drop=True)
    tr_g = G[G.season == 2024].game_id.tolist(); te_g = G[G.season == 2025].game_id.tolist(); cut = int(0.8 * len(tr_g)); fit_g, val_g = tr_g[:cut], tr_g[cut:]
    log(f"경기 {len(G)} · 학습 {len(tr_g)}(앞 {len(fit_g)} · 뒤 {len(val_g)}) · 시험 {len(te_g)}경기 = {2 * len(te_g)} 팀-경기 · 빠진 경기(입력 날짜·선발) {int(len(ok) - sum(ok))}", fh)
    gidx = {g: i for i, g in enumerate(G.game_id)}; ix = lambda gs: np.array([gidx[g] for g in gs])
    I_fit, I_val, I_tr, I_te = ix(fit_g), ix(val_g), ix(tr_g), ix(te_g)
    Y = G[["y_home", "y_away"]].to_numpy(np.float64)
    if a.shuffle_labels:                                                   # shuffle the training-segment targets by match (test targets unchanged)
        Y[I_tr] = Y[np.random.default_rng(12345).permutation(I_tr)]
    json.dump(dict(fit=fit_g, val=val_g, test=te_g, common=a.common, input=a.input, head=a.head), open(out / "splits.json", "w"))
    rows_fit = np.flatnonzero(PI.meta.match_id.isin(fit_g).to_numpy()); s1 = np.zeros(PI.X.shape[1]); s2 = np.zeros(PI.X.shape[1])   # input standardization (player-match rows of the first 80% of matches, the same chunked computation as train.py)
    for c0 in range(0, len(rows_fit), 4096):
        B_ = PI.X[rows_fit[c0:c0 + 4096]].astype(np.float64); s1 += B_.sum(0); s2 += (B_ ** 2).sum(0)
    mu = s1 / len(rows_fit); sd = np.sqrt(np.maximum(s2 / len(rows_fit) - mu ** 2, 0.0)).clip(1e-6); mu[PI.rawcols] = 0.0; sd[PI.rawcols] = 1.0
    mu32, sd32 = mu.astype(np.float32), sd.astype(np.float32); Xs = np.empty((len(PI.X) + 1, PI.X.shape[1]), np.float32); Xs[-1] = 0.0   # last row of zeros = no history
    for c0 in range(0, len(PI.X), 4096):
        c1 = min(c0 + 4096, len(PI.X)); Xs[c0:c1] = np.clip((PI.X[c0:c1] - mu32) / sd32, -5, 5)
    Xg = torch.as_tensor(Xs).to(dev); del Xs
    prow = data.player_rows(PI); S = build(list(zip(G.game_id, G.home_team_id, G.away_team_id)), st, PI, None, prow)
    F = team_feats(G, a.root, fit_g) if a.head == "mit" else None
    D = Data(S, Y, F, len(PI.X), dev); res = dict(input=a.input, head=a.head, common=bool(a.common), shuffle=a.shuffle_labels, zone_conv=bool(PI.zone_conv), zone_graph=bool(getattr(PI, "zone_graph", False)), n_train_matches=len(tr_g), n_test_matches=len(te_g))
    P = pd.DataFrame({"game_id": np.repeat(G.game_id.to_numpy()[I_te], 2), "home": np.tile([1, 0], len(I_te)), "y": Y[I_te].reshape(-1)})
    # baselines: home intercept (every run), linear part of the mit formula only (mit-head runs; the same least squares as the initial values)
    hfit = lambda I: LinearRegression().fit(np.tile([1.0, 0.0], len(I))[:, None], Y[I].reshape(-1))
    hm_tr = hfit(I_tr); P["p_home"] = hm_tr.predict(np.tile([1.0, 0.0], len(I_te))[:, None])
    if a.head == "mit":
        Xh, Xa = mit_design(F); Xc = lambda I: np.vstack([np.stack([Xh[i], Xa[i]]) for i in I])
        lf = LinearRegression(fit_intercept=False).fit(Xc(I_fit), Y[I_fit].reshape(-1)).coef_; lt = LinearRegression(fit_intercept=False).fit(Xc(I_tr), Y[I_tr].reshape(-1)).coef_
        P["p_teampart"] = Xc(I_te) @ lt; lin_fit, lin_tr = lf, lt; res["teampart_coef"] = dict(zip(["b0", "eta_home", "beta_elo"] + [f"beta1_{q}" for q in PH5] + [f"beta2_{q}" for q in PH5], map(float, lt)))
    else:
        hf = hfit(I_fit); lin_fit, lin_tr = (hf.intercept_, hf.coef_[0]), (hm_tr.intercept_, hm_tr.coef_[0])
    p0 = (Xc(I_val) @ lf) if a.head == "mit" else hf.predict(np.tile([1.0, 0.0], len(I_val))[:, None])   # starting point (player scores 0) = linear part only for mit, home intercept only for orig
    v0 = float(((p0 - Y[I_val].reshape(-1)) ** 2).mean())
    log(f"시작점(선수 점수 0: {'MIT 식의 선형 부분만' if a.head == 'mit' else '홈 절편만'}) 검증 MSE {v0:.4f}", fh)
    # selection: learning-rate grid (stage 1, first 80% -> last 20%) -> stage 2 (starting from the first-80% stage-1 model) -> 5 seeds on the whole training segment
    cand = []
    for lr in [float(x) for x in a.lr_grid.split(",")]:
        n_, e_, v_, _ = fit(a, PI, Xg, D, I_fit, I_val, 0, 1, lr, lin_fit, fh=fh, tag="선택"); cand.append((v_, lr, n_, e_))
    _, lr, n1, ep1 = min(cand, key=lambda c: c[0])
    _, ep2, v2, _ = fit(a, PI, Xg, D, I_fit, I_val, 0, 2, lr, lin_fit, warm=n1.state_dict(), fh=fh, tag="선택")
    log("학습률 선택(검증 MSE): " + " · ".join(f"{c[1]:g} → {c[0]:.4f}(ep {c[3]})" for c in cand) + f" ⇒ {lr:g} · 2단계 ep {ep2}" + (" (집합 블록 쓰지 않음: 검증 개선 없음)" if ep2 == 0 else ""), fh)
    preds = []
    for s in range(a.seeds):
        m1, _, _, pr1 = fit(a, PI, Xg, D, I_tr, None, s, 1, lr, lin_tr, epochs=ep1)
        pr = pr1
        if ep2 > 0: _, _, _, pr = fit(a, PI, Xg, D, I_tr, None, s, 2, lr, lin_tr, epochs=ep2, warm=m1.state_dict())
        preds.append(pr(I_te).cpu().numpy().reshape(-1))
    P["p_model"] = np.mean(preds, 0)
    for s, v in enumerate(preds): P[f"p_model_s{s}"] = v
    P.to_parquet(out / "pred_test.parquet", index=False)
    cols = [c for c in ("p_home", "p_teampart", "p_model") if c in P]
    res.update(lr=lr, lr_grid=[dict(lr=c[1], val_mse=c[0], ep1=c[3]) for c in cand], ep1=ep1, ep2=ep2, set_block_used=bool(ep2 > 0), n_test_cases=len(P), val_mse_start=v0, val_mse_stage2=v2,
               r2={c: r2(P.y.to_numpy(), P[c].to_numpy()) for c in cols + [f"p_model_s{s}" for s in range(a.seeds)]}, minutes=round((time.time() - T0) / 60, 1))
    json.dump(res, open(out / "result.json", "w"), ensure_ascii=False, indent=1)
    log("시험 R²: " + " · ".join(f"{c} {res['r2'][c]:+.4f}" for c in cols) + " · 시드별 " + " ".join(f"{res['r2'][f'p_model_s{s}']:+.3f}" for s in range(a.seeds)), fh)
    log(f"끝 {(time.time() - T0) / 60:.1f}분 → {out}", fh)


if __name__ == "__main__":
    main()
