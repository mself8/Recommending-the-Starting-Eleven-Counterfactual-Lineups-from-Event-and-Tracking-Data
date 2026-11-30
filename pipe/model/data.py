"""Attempt table → per-match computation structure → batches.

For each match
  - Target players: all on-pitch players of the match's attempts ∪ the starters of both teams. History of each player = the input rows of days
    before the match date (the most recent K) and the day gap dt.
    A player without history is read as a single all-zero row (same as the earlier pipeline; the same rule for training and test).
  - Groups (sets of attempts that receive the same probability)
      pitch: (attacking team, phase, own on-pitch player set, opponent on-pitch player set) — on-pitch mode, for training and checks
      pre  : (attacking team, phase), players = starters of both teams — main evaluation (pre-match mode)
    Each group has the success count ns, the failure count nf and the team terms [4]. Attempts in the same group share one logit,
    so their log loss is computed per group.
"""
import numpy as np
import torch
from mcommon import HIST_K


def player_rows(PI):
    """Input player_id → row numbers of that player (in date order)."""
    order = np.lexsort((PI.meta.match_id.to_numpy(), PI.meta.day.to_numpy(), PI.meta.player_id.to_numpy()))
    pid = PI.meta.player_id.to_numpy()[order]
    cut = np.flatnonzero(np.r_[True, pid[1:] != pid[:-1], True])
    return {int(pid[a]): order[a:b] for a, b in zip(cut[:-1], cut[1:])}


def _groups(team, ph, keys_a, keys_b, y, feat, loc):
    """Group key of each attempt → group arrays and the attempt → group index."""
    seen, uniq, first = {}, [], []; code = np.empty(len(team), np.int64)
    for i, k in enumerate(zip(team.tolist(), ph.tolist(), keys_a, keys_b)):
        c = seen.get(k)
        if c is None: c = seen[k] = len(uniq); uniq.append(k); first.append(i)
        code[i] = c
    G = len(uniq); first = np.array(first, np.int64)
    out = dict(ph=np.asarray(ph)[first].astype(np.int64), ns=np.bincount(code, weights=y, minlength=G).astype(np.float32),
               feat=feat[first].astype(np.float32), att_g=code.astype(np.int64))
    out["nf"] = (np.bincount(code, minlength=G) - out["ns"]).astype(np.float32)
    for side, j in (("a", 2), ("b", 3)):
        mem = [[loc[p] for p in u[j]] for u in uniq]
        sz = np.array([len(m) for m in mem]); out[f"e{side}_g"] = np.repeat(np.arange(G), sz)
        out[f"e{side}_t"] = np.array([x for m in mem for x in m], dtype=np.int64)
        out[f"e{side}_pos"] = np.concatenate([np.arange(k) for k in sz]) if G else np.zeros(0, np.int64)
        out[f"m{side}"] = int(sz.max()) if G else 0
        assert sz.min() > 0, "선수가 없는 칸"
    return out


def build(A, Fz, starters, PI, matches, prow=None, K=HIST_K):
    """A: attempt table (success and failure, columns ph and y), Fz: standardized team terms per attempt [n, 4] (row order of A), starters: (match, team) → list of starters.
    matches: the matches of this set (in date order). → list of per-match dicts."""
    prow = player_rows(PI) if prow is None else prow
    day = PI.meta.day.to_numpy(); pmap = PI.pid_map
    gi = A.groupby("match_id").indices
    S = []
    for m in matches:
        ii = gi[m]; Am = A.iloc[ii]; dm = PI.match_day[m]
        teams = list(dict.fromkeys(Am.team_id.tolist() + Am.opp_id.tolist()))
        opp = {int(t): int(o) for t, o in zip(Am.team_id, Am.opp_id)}
        ka = [tuple(sorted(int(p) for p in x)) for x in Am.on_pitch_team]; kb = [tuple(sorted(int(p) for p in x)) for x in Am.on_pitch_opp]
        st = {t: tuple(sorted(starters[(m, t)])) for t in teams}
        pl = sorted(set(p for k in ka + kb for p in k) | set(p for t in teams for p in st[t]))
        loc = {p: i for i, p in enumerate(pl)}
        rows, dts, seg, nh = [], [], [], 0
        for i, p in enumerate(pl):
            r = prow.get(pmap.get(p, p), np.zeros(0, np.int64)); r = r[day[r] < dm][-K:]
            if len(r) == 0: r = np.array([-1]); d = np.zeros(1, np.float32)      # no history → one zero row
            else: d = (dm - day[r]).astype(np.float32); nh += 1
            rows.append(r); dts.append(d); seg.append(np.full(len(r), i))
        e = dict(match_id=int(m), pid=np.array(pl, np.int64), n_tgt=len(pl), n_hist=nh, rows=np.concatenate(rows).astype(np.int64),
                 dt=np.concatenate(dts), seg=np.concatenate(seg).astype(np.int64), att=ii)
        team = Am.team_id.to_numpy(); ph = Am.ph.to_numpy(); y = Am.y.to_numpy().astype(np.float64); fz = Fz[ii]
        e["pitch"] = _groups(team, ph, ka, kb, y, fz, loc)
        e["pre"] = _groups(team, ph, [st[int(t)] for t in team], [st[opp[int(t)]] for t in team], y, fz, loc)
        S.append(e)
    return S


def batch(S, sel, mode, zero_row, dev):
    """List of match indices sel → dict of tensors. mode = pitch | pre."""
    out = {k: [] for k in ("rows", "dt", "seg", "ph", "ns", "nf", "feat", "ea_t", "ea_g", "ea_pos", "eb_t", "eb_g", "eb_pos")}
    to = go = 0; ma = mb = 0
    for i in sel:
        e = S[i]; g = e[mode]
        r = e["rows"].copy(); r[r < 0] = zero_row
        out["rows"].append(r); out["dt"].append(e["dt"]); out["seg"].append(e["seg"] + to)
        for k in ("ph", "ns", "nf", "feat", "ea_pos", "eb_pos"): out[k].append(g[k])
        out["ea_t"].append(g["ea_t"] + to); out["eb_t"].append(g["eb_t"] + to); out["ea_g"].append(g["ea_g"] + go); out["eb_g"].append(g["eb_g"] + go)
        to += e["n_tgt"]; go += len(g["ph"]); ma = max(ma, g["ma"]); mb = max(mb, g["mb"])
    b = {k: torch.as_tensor(np.concatenate(v)).to(dev) for k, v in out.items()}
    b["n_tgt"], b["ma"], b["mb"] = to, ma, mb
    return b
