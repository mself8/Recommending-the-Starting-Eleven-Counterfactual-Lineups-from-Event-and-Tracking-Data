"""Label placement used by fig6_v6.py (same vectorised search as fig6_preview.py draw(), as a function)."""
import math

import numpy as np

import style as S


def seg_boxes(s, bx, pad=1.5):
    t = np.linspace(0, 1, 41)
    x = (s[0] + t * (s[2] - s[0]))[None, :]
    y = (s[1] + t * (s[3] - s[1]))[None, :]
    return ((x >= bx[:, [0]] - pad) & (x <= bx[:, [2]] + pad) & (y >= bx[:, [1]] - pad) & (y <= bx[:, [3]] + pad)).any(axis=1)


def segs_box(sg, b, pad=1.5):
    t = np.linspace(0, 1, 41)[None, :]
    x = sg[:, [0]] + t * (sg[:, [2]] - sg[:, [0]])
    y = sg[:, [1]] + t * (sg[:, [3]] - sg[:, [1]])
    return ((x >= b[0] - pad) & (x <= b[2] + pad) & (y >= b[1] - pad) & (y <= b[3] + pad)).any(axis=1)


def segs_cross(sg, u):
    def orient(ax, ay, bx, by, cx, cy):
        return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
    e, f, g, h = u
    a, b, c, d = sg[:, 0], sg[:, 1], sg[:, 2], sg[:, 3]
    return (orient(a, b, c, d, e, f) * orient(a, b, c, d, g, h) < 0) & (orient(e, f, g, h, a, b) * orient(e, f, g, h, c, d) < 0)


def place(D, labels, X, Y, rad, name, frame, xq, yq, n_orders=80, seed=11):
    """D: index player_id, columns x, y, minutes. Returns {pid: dict(lx, ly, anc, seg, cost)}."""
    L, T, R, B = frame
    pts = np.array([(X(r.x), Y(r.y), rad(r.minutes)) for r in D.itertuples()])
    pb = np.column_stack([pts[:, 0] - pts[:, 2] - 1.0, pts[:, 1] - pts[:, 2] - 1.0, pts[:, 0] + pts[:, 2] + 1.0, pts[:, 1] + pts[:, 2] + 1.0])
    TH = S.CAP_H * S.SIZE_S + 2.0
    dx, dy = np.meshgrid(np.arange(-96, 97, 2.0), np.arange(-70, 71, 2.0))
    dx, dy = dx.ravel(), dy.ravel()
    cand = {}
    for pid in labels:
        r = D.loc[pid]
        px, py, rr, w = X(r.x), Y(r.y), rad(r.minutes), S.text_width(name(pid), S.SIZE_S)
        right = dx >= 0
        lx, ly = px + dx, py + dy
        bx = np.column_stack([np.where(right, lx, lx - w), ly - TH / 2, np.where(right, lx + w, lx), ly + TH / 2])
        ok = ~((np.abs(dx) < rr + 3) & (np.abs(dy) < rr + TH / 2)) & (bx[:, 0] > L + 2) & (bx[:, 2] < R - 2) & (bx[:, 1] > T + 1) & (bx[:, 3] < B - 1)
        tx = np.where(right, bx[:, 0] - 1.0, bx[:, 2] + 1.0)
        dist = np.hypot(dx, dy)
        ang = np.arctan2(ly - py, tx - px)
        sg = np.column_stack([px + (rr + 0.8) * np.cos(ang), py + (rr + 0.8) * np.sin(ang), tx, ly])
        lead = dist > rr + 6
        ov, hit = np.zeros(len(dx)), np.zeros(len(dx))
        for q, e in zip(pts, pb):
            ov += np.maximum(0, np.minimum(bx[:, 2], e[2]) - np.maximum(bx[:, 0], e[0])) * np.maximum(0, np.minimum(bx[:, 3], e[3]) - np.maximum(bx[:, 1], e[1]))
            if abs(q[0] - px) < 1e-9 and abs(q[1] - py) < 1e-9:
                continue
            d = sg[:, 2:] - sg[:, :2]
            tt = np.clip(((q[0] - sg[:, 0]) * d[:, 0] + (q[1] - sg[:, 1]) * d[:, 1]) / (np.sum(d * d, axis=1) + 1e-9), 0, 1)
            hit += (np.hypot(sg[:, 0] + tt * d[:, 0] - q[0], sg[:, 1] + tt * d[:, 1] - q[1]) < q[2] + 0.6)
        cr = 6.0 * ((bx[:, 0] < xq) & (bx[:, 2] > xq)) + 6.0 * ((bx[:, 1] < yq) & (bx[:, 3] > yq))
        base = 0.3 * dist + 60 * ov + np.where(lead, 40 * hit + 0.4 * np.maximum(0, dist - 40), 0.0) + cr + np.where(ok, 0, 1e9)
        cand[pid] = dict(bx=bx, sg=sg, lead=lead, lx=lx, ly=ly, right=right, base=base)
    rng = np.random.default_rng(seed)
    best_total, best_plan = None, None
    for _ in range(n_orders):
        order = list(rng.permutation(len(labels)))
        plan, total = {}, 0.0
        for oi in order:
            pid = labels[oi]
            c = cand[pid]
            cost = c["base"].copy()
            for q in plan.values():
                e = q["box"]
                a = np.maximum(0, np.minimum(c["bx"][:, 2], e[2] + 4) - np.maximum(c["bx"][:, 0], e[0] - 4)) * np.maximum(0, np.minimum(c["bx"][:, 3], e[3] + 1.5) - np.maximum(c["bx"][:, 1], e[1] - 1.5))
                cost += 400 * a
                if q["seg"] is not None:
                    cost += 300 * seg_boxes(q["seg"], c["bx"])
                    cost += np.where(c["lead"], 300 * segs_cross(c["sg"], q["seg"]), 0.0)
                cost += np.where(c["lead"], 300 * segs_box(c["sg"], e), 0.0)
            i = int(np.argmin(cost))
            plan[pid] = dict(box=tuple(c["bx"][i]), seg=tuple(c["sg"][i]) if c["lead"][i] else None, lx=float(c["lx"][i]), ly=float(c["ly"][i]), anc="start" if c["right"][i] else "end", cost=float(cost[i]))
            total += float(cost[i])
            if best_total is not None and total >= best_total:
                break
        if len(plan) == len(labels) and (best_total is None or total < best_total):
            best_total, best_plan = total, plan
    return best_plan
