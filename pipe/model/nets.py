"""Per-phase success-probability model.

The encoder and the set block are copied from the original implementation (the read-only original is not modified).
  - MatchEncoder2: player_encoder_cnn2.py of the original implementation. Only the code path of the final setting is kept (FAMMIX=1, ZONEMAP=0; CATGATE, MIXRANK, BANDPOOL and NOBAND off).
                   A 3-D tidx takes the input path of the earlier pipeline (the convolution along the back-to-front bands unchanged); a 4-D tidx (phase axis) takes the _forward_phase path.
                   For the new tensor the zone-order convolution is off (zconv=False) and only the per-channel summary (percat) is used.
  - History pooling (45-day decay + attention), SAB, PMA: player_encoder_set.py of the original implementation (SetNet.player, LANE=none, DTDAYS=1).
    The original padded each history to K=96; here the same formula is computed on histories of different lengths as they are (segment sums).
What changed are the outputs and the targets:
  logit(attempt in φ) = base_φ + Σ_{own on-pitch players} attack score_φ − Σ_{opponent on-pitch players} defence score_φ + team terms_φ + interaction_φ
  score head = Linear(h, 10) shared by all players (5 attack + 5 defence, initialized at 0)
  team terms_φ = w_φ · [past success rate_φ, opponent's past stop rate_φ, Elo difference, home] (standardized inputs, initialized at the B2 fit)
  interaction_φ = φ-th output of MLP(PMA(SAB({v_p + side}))) (5 outputs, last layer initialized at 0 → starts from the stage-1 model).
             The input is the 22 on-pitch players of both teams, with side 0 added to the attacking team and side 1 to the defending team (the sides swap for opponent attempts)
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# Adjacency of the 12-zone grid (5 lanes in the final quarter, lane boundaries at ±9.16 and ±20.16 m from the width centre). zone → neighbouring zones.
#   front = zones in the next quarter (attacking direction) that overlap in width, back = the reverse, side = adjacent zones in the same quarter
ZONE12_REL = {
    "앞": {0: [3], 1: [3], 2: [3], 3: [4, 5, 6], 4: [7, 8], 5: [8, 9, 10], 6: [10, 11]},
    "뒤": {3: [0, 1, 2], 4: [3], 5: [3], 6: [3], 7: [4], 8: [4, 5], 9: [5], 10: [5, 6], 11: [6]},
    "옆": {0: [1], 1: [0, 2], 2: [1], 4: [5], 5: [4, 6], 6: [5], 7: [8], 8: [7, 9], 9: [8, 10], 10: [9, 11], 11: [10]},
}


def zone12_mean_mats():
    """12×12 neighbour-mean matrix per relation (front, back, side; row = target zone, zero row if there is no neighbour). → [3, 12, 12]"""
    M = torch.zeros(len(ZONE12_REL), 12, 12)
    for r, rel in enumerate(ZONE12_REL.values()):
        for z, nb in rel.items(): M[r, z, nb] = 1.0 / len(nb)
    return M


class ZoneGraphConv(nn.Module):
    """Neighbour convolution over the 12 zones (--zone-graph). Input and output [N, F, 12].
    out[z] = W_self T[z] + b + Σ_rel W_rel · (mean of T over the neighbouring zones of that relation). Each relation has its own F×F weight.
    It extends the kernel-3 Conv1d of the earlier pipeline (back, self, front) to adjacent zones. A relation without neighbours gives 0 (like zero padding in a convolution)."""
    def __init__(self, nf):
        super().__init__()
        self.register_buffer("M", zone12_mean_mats()); self.self_ = nn.Linear(nf, nf)
        self.rel = nn.ModuleList([nn.Linear(nf, nf, bias=False) for _ in range(self.M.shape[0])])

    def forward(self, T):
        Tz = T.transpose(1, 2)                                                # [N, 12, F]
        out = self.self_(Tz)
        for r, lin in enumerate(self.rel): out = out + lin(torch.matmul(self.M[r], Tz))
        return out.transpose(1, 2)


class MatchEncoder2(nn.Module):
    def __init__(self, tidx, sidx, fam, h=16, drop=0.2, fw=8, zconv=True, zgraph=False):
        super().__init__()
        self.register_buffer("tidx", torch.as_tensor(tidx)); self.register_buffer("sidx", torch.as_tensor(sidx))
        NC, NB = tidx.shape[1], tidx.shape[2]; self.NF = int(tidx.shape[0])
        self.NP = tidx.shape[3] if tidx.ndim == 4 else 0                       # phase axis P (0 = 3-D tidx of the earlier pipeline)
        self.conv_x = nn.Conv1d(self.NF, self.NF, kernel_size=3, padding=1) if zconv else None   # zone-axis smoothing shared by the channels; off for the 12 zones of the new tensor, which do not form a single line
        if zgraph:                                                             # 12 zones of the new tensor: graph convolution over adjacent zones (in the same residual slot T + ReLU(conv(T)))
            assert NB == 12 and not zconv, "구역 그래프 합성곱은 12구역 입력에서 구역 순서 합성곱 대신 쓴다"
            self.conv_x = ZoneGraphConv(self.NF)
        self.percat = nn.Linear(self.NF * NB, 4)                               # shared by the channels, keeps the position
        self.fam = [(int(a), int(b)) for a, b in fam]                          # per-family mixing (FAMMIX)
        self.famlin = nn.ModuleList([nn.Linear((b - a) * 4, fw) for a, b in self.fam]); self.mix = nn.Linear(fw * len(self.fam), h)
        if self.NP:
            self.phb = nn.Parameter(torch.zeros(self.NP, len(self.fam), fw))   # per-phase bias of the family summaries
            self.phg = nn.Parameter(torch.ones(self.NP, h))                    # per-phase output gain
        self.slin = nn.Linear(len(sidx), h)
        self.out = nn.Sequential(nn.Dropout(drop), nn.Linear(2 * h, h))       # no LayerNorm (keeps the scale)

    def forward(self, X):
        if self.NP: return self._forward_phase(X)
        n = X.shape[0]; NC, NB = self.tidx.shape[1], self.tidx.shape[2]
        T = X[:, self.tidx].permute(0, 2, 1, 3).reshape(n * NC, self.NF, NB)
        if self.conv_x is not None: T = T + F.relu(self.conv_x(T))
        pc = F.relu(self.percat(T.reshape(n * NC, self.NF * NB))).reshape(n, NC, 4)
        ht = F.relu(self.mix(torch.cat([F.relu(l_(pc[:, a:b].reshape(n, (b - a) * 4))) for l_, (a, b) in zip(self.famlin, self.fam)], 1)))
        return self.out(torch.cat([ht, F.relu(self.slin(X[:, self.sidx]))], 1))

    def _forward_phase(self, X):
        n = X.shape[0]; NC, NB, NP = self.tidx.shape[1], self.tidx.shape[2], self.NP
        T = X[:, self.tidx].permute(0, 2, 4, 1, 3).reshape(n * NC * NP, self.NF, NB)      # item = (channel, phase)
        if self.conv_x is not None: T = T + F.relu(self.conv_x(T))
        pc = F.relu(self.percat(T.reshape(n * NC * NP, self.NF * NB))).reshape(n, NC, NP, 4).permute(0, 2, 1, 3)   # [n, P, C, 4]
        fz = torch.cat([F.relu(l_(pc[:, :, a:b].reshape(n, NP, (b - a) * 4)) + self.phb[:, j]) for j, (l_, (a, b)) in enumerate(zip(self.famlin, self.fam))], -1)
        ht = F.relu((self.mix(fz) * self.phg[None]).sum(1))
        return self.out(torch.cat([ht, F.relu(self.slin(X[:, self.sidx]))], 1))

    def phase_parts(self, X):
        """Phase-group test (combinations C and E): the per-phase mixing part mix(fz)·phg [n, P, h] and the scalar part relu(slin) [n, h].
        Group token = out(cat[relu(Σ_{P∈group} phase part), scalars]). If a group holds all 10 phases, the value equals _forward_phase."""
        n = X.shape[0]; NC, NB, NP = self.tidx.shape[1], self.tidx.shape[2], self.NP
        T = X[:, self.tidx].permute(0, 2, 4, 1, 3).reshape(n * NC * NP, self.NF, NB)
        if self.conv_x is not None: T = T + F.relu(self.conv_x(T))
        pc = F.relu(self.percat(T.reshape(n * NC * NP, self.NF * NB))).reshape(n, NC, NP, 4).permute(0, 2, 1, 3)
        fz = torch.cat([F.relu(l_(pc[:, :, a:b].reshape(n, NP, (b - a) * 4)) + self.phb[:, j]) for j, (l_, (a, b)) in enumerate(zip(self.famlin, self.fam))], -1)
        return self.mix(fz) * self.phg[None], F.relu(self.slin(X[:, self.sidx]))

    def forward_phases(self, X):
        """Per-phase player-vector test: the same computation as _forward_phase without the sum over phases, giving one token per phase → [n, P, h].
        The weights (percat, famlin, mix, slin, out) are shared by the phases; only the bias phb and the gain phg differ by phase."""
        n = X.shape[0]; NC, NB, NP = self.tidx.shape[1], self.tidx.shape[2], self.NP
        T = X[:, self.tidx].permute(0, 2, 4, 1, 3).reshape(n * NC * NP, self.NF, NB)
        if self.conv_x is not None: T = T + F.relu(self.conv_x(T))
        pc = F.relu(self.percat(T.reshape(n * NC * NP, self.NF * NB))).reshape(n, NC, NP, 4).permute(0, 2, 1, 3)
        fz = torch.cat([F.relu(l_(pc[:, :, a:b].reshape(n, NP, (b - a) * 4)) + self.phb[:, j]) for j, (l_, (a, b)) in enumerate(zip(self.famlin, self.fam))], -1)
        hp = F.relu(self.mix(fz) * self.phg[None])                                                # [n, P, h] (no sum over phases)
        sv = F.relu(self.slin(X[:, self.sidx]))[:, None].expand(-1, NP, -1)                       # the scalars (minutes, started, tracking available) are the same for every phase
        return self.out(torch.cat([hp, sv], -1))


class SAB(nn.Module):
    """Set Attention Block: X + MHA(X, X) → + rFF (Lee et al. 2019)."""
    def __init__(self, d, heads, drop):
        super().__init__()
        self.mha = nn.MultiheadAttention(d, heads, dropout=drop, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.ReLU(), nn.Dropout(drop), nn.Linear(2 * d, d))
        self.n1 = nn.LayerNorm(d); self.n2 = nn.LayerNorm(d)

    def forward(self, X, pad=None, kbias=None):
        """kbias [N, S]: value added to the key-side attention scores (log w_p in the phase-points model, −inf for empty positions). Used instead of pad when given."""
        if kbias is None: A, _ = self.mha(X, X, X, key_padding_mask=pad)
        else: A, _ = self.mha(X, X, X, attn_mask=key_bias_mask(kbias, X.shape[1], self.mha.num_heads))
        X = self.n1(X + A)
        return self.n2(X + self.ff(X))


class PMA(nn.Module):
    """Pooling by Multihead Attention: one learned seed summarizes the set."""
    def __init__(self, d, heads, drop):
        super().__init__()
        self.seed = nn.Parameter(torch.randn(1, 1, d) * 0.1); self.mha = nn.MultiheadAttention(d, heads, dropout=drop, batch_first=True); self.n = nn.LayerNorm(d)

    def forward(self, X, pad=None, kbias=None):
        S = self.seed.expand(X.shape[0], -1, -1)
        if kbias is None: A, _ = self.mha(S, X, X, key_padding_mask=pad)
        else: A, _ = self.mha(S, X, X, attn_mask=key_bias_mask(kbias, 1, self.mha.num_heads))
        return self.n(S + A).squeeze(1)


def key_bias_mask(kbias, L, heads):
    """[N, S] key-side additive values → MultiheadAttention attn_mask [N·heads, L, S] (batch first, head order n·heads + h)."""
    return kbias[:, None, :].expand(-1, L, -1).repeat_interleave(heads, dim=0)


def seg_sum(x, seg, n):
    return torch.zeros((n,) + x.shape[1:], dtype=x.dtype, device=x.device).index_add_(0, seg, x)


def seg_softmax(s, seg, n):
    mx = torch.full((n,), -1e30, dtype=s.dtype, device=s.device).scatter_reduce(0, seg, s, reduce="amax", include_self=True)
    e = torch.exp(s - mx[seg])
    return e / seg_sum(e, seg, n)[seg]


class PhaseNet(nn.Module):
    def __init__(self, tidx, sidx, fam, n_tf=4, h=16, drop=0.2, heads=4, layers=1, hl_days=45.0, setin="both", zconv=True, es_mult=False):
        super().__init__()
        self.menc = MatchEncoder2(tidx, sidx, fam, h, drop, zconv=zconv); self.dt = nn.Linear(1, h)
        self.att = nn.Sequential(nn.Tanh(), nn.Linear(h, 1))
        self.head = nn.Linear(h, 10)                                    # 5 attack scores + 5 defence scores
        self.base = nn.Parameter(torch.zeros(5)); self.tw = nn.Parameter(torch.zeros(5, n_tf))
        self.gam = nn.Parameter(torch.zeros(5)) if es_mult else None    # --exp-share team+player: sum of player scores × (1 + γ_φ · standardized expected share_φ), γ starts at 0
        self.lam = math.log(2) / hl_days                                # half-life 45 days (calendar)
        self.setin = setin                                              # both = 22 players of both teams + side embedding (attacking side 0, defending side 1; CROSS=1 in the earlier pipeline; default) · own = attacking team only (CROSS=0 in the earlier pipeline)
        self.side = nn.Embedding(2, h) if setin == "both" else None
        self.sabs = nn.ModuleList([SAB(h, heads, drop) for _ in range(layers)]); self.pma = PMA(h, heads, drop)
        self.g = nn.Sequential(nn.Dropout(drop), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, 5))
        for lin in (self.head, self.g[-1]): nn.init.zeros_(lin.weight); nn.init.zeros_(lin.bias)

    def set_params(self):
        return [p for n_, p in self.named_parameters() if n_.startswith(("sabs", "pma", "g.", "side"))]

    def embed(self, Xg, rows, dt, seg, n):
        """History tokens (rows, dt in days, seg = target player index) → player vector v [n, h]. Same formula as SetNet.player (LANE=none) of the original implementation."""
        tok = self.menc(Xg[rows])
        w = torch.exp(-self.lam * dt); w = w / seg_sum(w, seg, n).clamp(min=1e-6)[seg]
        sc = seg_softmax(self.att(tok + self.dt(torch.log1p(dt).unsqueeze(-1))).squeeze(-1), seg, n)
        return seg_sum((w + sc).unsqueeze(-1) * tok, seg, n)

    def forward(self, Xg, b, use_set):
        """b: batch dict (train.batch). → logit per group [G]."""
        v = self.embed(Xg, b["rows"], b["dt"], b["seg"], b["n_tgt"])
        s = self.head(v)                                                # [targets, 10]
        ph, G = b["ph"], b["ph"].shape[0]
        sa = seg_sum(s[b["ea_t"], ph[b["ea_g"]]], b["ea_g"], G)
        sb = seg_sum(s[b["eb_t"], 5 + ph[b["eb_g"]]], b["eb_g"], G)
        ps = sa - sb if self.gam is None else (1 + self.gam[ph] * b["feat"][:, 4]) * (sa - sb)   # multiplies both the own attack sum and the opponent's paired defence sum
        z = self.base[ph] + ps + (b["feat"] * self.tw[ph]).sum(1)
        if use_set: z = z + self.setterm(v, b)
        return z

    def setterm(self, v, b):
        G = b["ph"].shape[0]
        def pad(et, eg, pos, m):
            V = torch.zeros(G, m, v.shape[1], device=v.device); V[eg, pos] = v[et]
            P = torch.ones(G, m, dtype=torch.bool, device=v.device); P[eg, pos] = False
            return V, P
        Va, Pa = pad(b["ea_t"], b["ea_g"], b["ea_pos"], b["ma"])
        if self.setin == "both":
            Vb, Pb = pad(b["eb_t"], b["eb_g"], b["eb_pos"], b["mb"])
            Va = torch.cat([Va + self.side.weight[0], Vb + self.side.weight[1]], 1); Pa = torch.cat([Pa, Pb], 1)
        for s_ in self.sabs: Va = s_(Va, Pa)
        return self.g(self.pma(Va, Pa)).gather(1, b["ph"][:, None]).squeeze(1)
