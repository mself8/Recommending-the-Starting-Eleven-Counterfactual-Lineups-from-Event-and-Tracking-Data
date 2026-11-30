"""Recommender: Section 3.4 and Appendix B of the paper (Eqs. 12–17), ported from the recommender of the earlier pipeline.

J(X, cell; G) = D̂_A(X, X_B)/s_D − Σ_{p∈X∖GK} pen(p, cell(p)) − λ_dev dev(G, cell) − β_s prior(G) − κ max(0, n_foreign(X) − 4)
  pen(p, (k, l)) = β (linecost(q_p,k) − log Pr(l | l*_p)) + β_f max(0, k − argmax q_p)
  linecost(q) = Λ (q < θ0) · 0 (q ≥ θ) · −log q (otherwise); q is clipped from below at 1e-3 (QFLOOR)
  dev = Σ_slot ‖(Σ τ − μ)/σ‖² (typical slot profile per formation, falling back to the (line, lane, count) profile; players without τ are left out of the sum, as in the original)
  prior(G) = −log Pr_team(G) (context.py stores the log value for each case)
Search (Appendix B.6): stage 1, for each formation, the goalkeeper with the largest contribution + an assignment problem for the outfield slots (−contrib + pen);
  stage 2, keep the top K formations by stage-1 value + β_s log Pr − κ·(foreign-player excess);
  stage 3, for each remaining formation, a first-improvement local search on J (a bench player replaces a starter in the same slot, or two starters swap slots; at most 30 rounds; the goalkeeper stays as in stage 1).
  Search order and tie handling are as in the original code (slot-dict order; the incoming player goes to the end, the outgoing player to the end of the bench).
Scorer interface (per case): .pool, .idx, .sD, .dhat(idx[B, 11]) → D̂ in raw units, .contrib() → Eq. (17)/s_D [n]
"""# Copy of recsys.py that differs only in the foreign-player limit: limit = frn_rules.cap(match), and North Korean nationality is removed from the foreign set. Everything else is unchanged, character for character.
import frn_rules                                                              # noqa: E402

import math
from collections import defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment


def slots_of(G):
    s = []
    for k in range(5):
        for l in range(3): s += [(k, l)] * int(G[k, l])
    return s


class Objective:
    def __init__(self, r, cs, ctx, const, cache=None):
        self.r, self.cs, self.c = r, cs, const; self.LP = ctx["LP"]; self.MU, self.MUkn = ctx["MU"], ctx["MUkn"]; self.FRN = set(ctx["FRN"]) - frn_rules.NK; self.fcap = frn_rules.cap(r.match_id, r.season)   # [frn] limit for the match's league and season; North Korean nationality excluded
        self.gks = set(r.gks); self.pool = list(cs.pool); self.cache = {} if cache is None else cache   # D̂/s_D cache (independent of the constants, so grid settings may share it)
        self.ctb = np.asarray(cs.contrib(), float)                           # [n] (in s_D units)
        self.pen_cache = {}

    def qpen(self, qk):
        c = self.c; qk = max(float(qk), c["qfloor"])
        if qk < c["theta0"]: return c["Lam"]
        if c["theta"] > 0: return 0.0 if qk >= c["theta"] else -math.log(qk)
        return -math.log(qk)

    def pen(self, p, k, l):
        key = (p, k, l); v = self.pen_cache.get(key)
        if v is None:
            q = self.r.qmap.get(p); lp = self.LP[self.r.lane.get(p, 1)]; qk = float(q[k]) if q is not None else 0.2; mo = int(np.argmax(q)) if q is not None else 2
            v = self.c["beta"] * (self.qpen(qk) - lp[l]) + self.c["beta_f"] * max(0, k - mo); self.pen_cache[key] = v
        return v

    def dev(self, G, slot):
        if self.c["lam_dev"] == 0: return 0.0
        shape = tuple(np.asarray(G).ravel()); sums = defaultdict(lambda: np.zeros(3))
        for p, (k, l) in slot.items():
            v = self.r.tau.get(p)
            if v is not None: sums[(k, l)] += v
        d = 0.0
        for (k, l), s_ in sums.items():
            m = self.MU.get((shape, k, l)) or self.MUkn.get((k, l, int(G[k, l])))
            if m is None: continue
            z = (s_ - m[0]) / m[1]; d += float((z * z).sum())
        return d

    def nf(self, xi): return sum(1 for p in xi if p in self.FRN)

    def gain(self, xis):
        """D̂/s_D for a list of elevens → [B] (cached)."""
        keys = [frozenset(x) for x in xis]; need = [i for i, k in enumerate(keys) if k not in self.cache]
        if need:
            idx = np.array([[self.cs.idx[p] for p in xis[i]] for i in need]); v = self.cs.dhat(idx) / self.cs.sD
            for i, vv in zip(need, v): self.cache[keys[i]] = float(vv)
        return np.array([self.cache[k] for k in keys])

    def pri(self, G): return self.r.pri.get(tuple(np.asarray(G).ravel()), -6.0)

    def J_parts(self, G, xi, slot, gain=None):
        g = self.gain([xi])[0] if gain is None else gain
        pen = sum(self.pen(p, k, l) for p, (k, l) in slot.items()); dev = self.dev(G, slot); pri = self.pri(G); f = max(0, self.nf(xi) - self.fcap)
        return dict(gain=g, pen=pen, dev=self.c["lam_dev"] * dev, prior=-self.c["beta_s"] * pri, foreign=self.c["kappa"] * f)

    def J(self, G, xi, slot, gain=None):
        p = self.J_parts(G, xi, slot, gain); return p["gain"] - p["pen"] - p["dev"] - p["prior"] - p["foreign"]


def stage1(ob, G):
    """Goalkeeper with the largest contribution + assignment of the outfield slots (−contrib + pen). → (eleven, slot dict, stage-1 value = Σ contrib − Σ pen)."""
    pool, gks, ctb = ob.pool, ob.gks, ob.ctb; ix = {p: i for i, p in enumerate(pool)}
    gk_c = [p for p in pool if p in gks]; rec = [max(gk_c, key=lambda p: ctb[ix[p]])] if gk_c else []
    slots = slots_of(G); cand = [p for p in pool if p not in gks]
    if len(cand) < len(slots):
        xi = rec + sorted(cand, key=lambda p: -ctb[ix[p]])[:len(slots)]; return xi, {}, float(sum(ctb[ix[p]] for p in xi))
    cost = np.zeros((len(cand), len(slots)))
    for i, p in enumerate(cand):
        for j, (k, l) in enumerate(slots): cost[i, j] = -ctb[ix[p]] + ob.pen(p, k, l)
    ri, ci = linear_sum_assignment(cost); slot = {cand[i]: slots[j] for i, j in zip(ri, ci)}
    xi = rec + list(slot); v = float(sum(ctb[ix[p]] for p in xi) - sum(ob.pen(p, k, l) for p, (k, l) in slot.items()))
    return xi, slot, v


def local_search(ob, G, xi, slot, max_iter=30):
    if not slot: return xi, slot, ob.J(G, xi, slot), 0
    gk = [p for p in xi if p not in slot]; best = ob.J(G, xi, slot)
    bench = [p for p in ob.pool if p not in set(xi) and p not in ob.gks]; it = 0
    for it in range(1, max_iter + 1):
        improved = False; cur = dict(slot); items = list(cur.items())
        # a bench player replaces a starter in the same slot (first improvement); D̂ is computed in one batch
        cands = [(p_out, b) for p_out, _ in items for b in bench]
        if cands:
            xis = [gk + [b if q == p_out else q for q in cur] for p_out, b in cands]; gains = ob.gain(xis)
            gi = {c: g for c, g in zip(cands, gains)}
            for p_out, (k, l) in items:
                for b in bench:
                    s2 = dict(cur); del s2[p_out]; s2[b] = (k, l); x2 = gk + list(s2)
                    v = ob.J(G, x2, s2, gain=gi[(p_out, b)])
                    if v > best + 1e-9: best, slot, improved = v, s2, True; bench = [x for x in bench if x != b] + [p_out]; break
                if improved: break
        if improved: continue
        g0 = ob.gain([gk + list(cur)])[0]                                      # a slot swap keeps the same eleven, so D̂ is unchanged
        for a_ in range(len(items)):
            for b_ in range(a_ + 1, len(items)):
                (pa, ca), (pb, cb) = items[a_], items[b_]
                if ca == cb: continue
                s2 = dict(cur); s2[pa], s2[pb] = cb, ca; v = ob.J(G, gk + list(s2), s2, gain=g0)
                if v > best + 1e-9: best, slot, improved = v, s2, True; break
            if improved: break
        if not improved: break
    return gk + list(slot), slot, best, it


def recommend(r, cs, ctx, const, LIB, cache=None):
    """→ dict(rec, slot, G, J, parts, n_iter, stage-2 ranking). cache = D̂/s_D cache of the same scorer (optional)."""
    ob = Objective(r, cs, ctx, const, cache); pre = []
    for G in LIB:
        xi, slot, v = stage1(ob, G); pre.append((v + const["beta_s"] * ob.pri(G) - const["kappa"] * max(0, ob.nf(xi) - ob.fcap), G, xi, slot))
    pre.sort(key=lambda t: -t[0]); best = None
    for _, G, xi, slot in pre[:const["topk"]]:
        x2, s2, v, it = local_search(ob, G, xi, slot, const["max_iter"])
        if best is None or v > best["J"]: best = dict(rec=x2, slot=s2, G=np.asarray(G), J=v, n_iter=it)
    best["parts"] = ob.J_parts(best["G"], best["rec"], best["slot"]); best["ob"] = ob
    return best


def teambuilder(r, sc, LIB, tau_q=0.05, BIG=1e6):
    """TeamBuilder ILP baseline (solve_case of the original implementation): maximize the sum of scores with line eligibility (q_k > 0.05) enforced; formation = the library formation with the largest objective. sc = player → score."""
    gks = [p for p in r.gks if p in sc]; pool = [p for p in r.pool if p in sc]
    gk = max(gks, key=lambda p: sc[p]) if gks else None; of = [p for p in pool if p not in set(r.gks)]; best = None
    for G in LIB:
        need = np.asarray(G).sum(1)
        if need.sum() != 10 or len(of) < 10: continue
        slots = [k for k in range(5) for _ in range(int(need[k]))]; C = np.full((len(of), 10), BIG)
        for i, p in enumerate(of):
            q = r.qmap.get(p)
            for j, k in enumerate(slots):
                if q is not None and q[k] > tau_q: C[i, j] = -sc[p]
        ri, ci = linear_sum_assignment(C)
        if (C[ri, ci] >= BIG).any(): continue
        val = -C[ri, ci].sum()
        if best is None or val > best[0]: best = (val, [of[i] for i in ri], np.asarray(G))
    if best is None: return None
    return ([gk] + best[1] if gk is not None else best[1]), best[2]
