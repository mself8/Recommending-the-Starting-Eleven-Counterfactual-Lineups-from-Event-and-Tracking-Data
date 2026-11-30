"""G1 check, item 5: on the SkillCorner-aligned matches, build outcomes from the SkillCorner phases and compare them with the outcomes of our attempts.

SkillCorner side (player_possession rows of dynamic_events)
  Phase instances (phase_index) are grouped into the 5 classes (p5lib.MAP5, disruption excluded), and consecutive instances of the same team and the same class are merged into one segment.
  Segment outcome (our definition carried over to the SkillCorner fields):
    shot = lead_to_shot is true for at least one player possession in the segment (strict version: end_type == shot)
    lost = team_possession_loss_in_phase of the last instance
    next = current_team_in_possession_next_phase_type of the last instance, grouped into the 5 classes (none if it is not an attacking phase)
    success/failure/settled/recycled follow the same outcome table as attempts.py; the rest (not lost and same stage, or not defined) = other
  Time: Bepro time after the alignment (lag correction) → seconds within the period.
Comparison: each of our attempts is paired with the SkillCorner segment of the same team and class that overlaps it most in time.
python check_sc_outcomes.py [--variant raw|smooth] → <DATA_ROOT>/pipe/labels/check/sc_outcome_<variant>.csv
"""
import repo_paths as RP
import sys; sys.path.insert(0, f"{RP.REPO}/pipe/labels")
import argparse, os
import numpy as np, pandas as pd
from multiprocessing import Pool
import lablib as LB
L = LB.L
ATT = None


def sc_segments(g):
    F, P, S = L.pe.load_game(g)
    A = pd.read_parquet(f"{L.st.VAL}/align.parquet"); a = A[A.gid == g].set_index("period")
    d = pd.read_csv(a.dir.iloc[0] + "/dynamic_events.csv", low_memory=False)
    d = d[(d.event_type == "player_possession") & d.period.isin(a.index)].reset_index(drop=True)
    assert len(d) == len(S) and (d.phase_index.to_numpy() == S.phase_index.to_numpy()).all(), g
    S = S.assign(lts=d.lead_to_shot.fillna(False).astype(bool).to_numpy(), endshot=(d.end_type == "shot").to_numpy(),
                 loss=d.team_possession_loss_in_phase.fillna(False).astype(bool).to_numpy(), nxt=d.current_team_in_possession_next_phase_type.to_numpy())
    S = S[S.ph.isin(list(L.MAP5))].copy(); S["c"] = S.ph.map(L.MAP5)
    I = S.groupby("phase_index").agg(po=("po", "first"), team=("team", "first"), c=("c", "first"), t0=("t0", "min"), t1=("t1", "max"), lts=("lts", "any"),
                                     endshot=("endshot", "any"), loss=("loss", "last"), nxt=("nxt", "last")).reset_index().sort_values("phase_index")
    new = (I.team != I.team.shift()) | (I.c != I.c.shift()) | (I.po != I.po.shift())
    I["seg"] = new.cumsum()
    Sg = I.groupby("seg").agg(po=("po", "first"), team=("team", "first"), c=("c", "first"), t0=("t0", "min"), t1=("t1", "max"), lts=("lts", "any"), endshot=("endshot", "any"),
                              loss=("loss", "last"), nxt=("nxt", "last")).reset_index()
    nx = Sg.nxt.map(L.MAP5).fillna(-1).astype(int).to_numpy()
    out = []
    for r, n5 in zip(Sg.itertuples(), nx):
        for shot, tag in ((r.lts, "sc"), (r.endshot, "sc_strict")):
            c = r.c
            if shot: o = "success"
            elif c == 4: o = "failure"
            elif r.loss: o = "failure"
            elif (c, n5) in ((0, 1), (0, 2), (1, 2), (3, 2)): o = "success"
            elif (c, n5) in ((1, 0), (2, 0), (2, 1)): o = "recycled"
            elif c == 3 and n5 in (0, 1): o = "settled"
            else: o = "other"
            out.append((tag, o))
        Sg.loc[r.Index, "o_sc"] = out[-2][1]; Sg.loc[r.Index, "o_sc_strict"] = out[-1][1]; out = []
    Sg["t0r"] = Sg.t0 - np.where(Sg.po >= 1, LB.P2_START, 0.0); Sg["t1r"] = Sg.t1 - np.where(Sg.po >= 1, LB.P2_START, 0.0)
    return Sg


def one(g):
    try:
        Sg = sc_segments(g)
    except Exception as e:
        return pd.DataFrame(), f"{g} {type(e).__name__}: {e}"
    at = ATT[ATT.match_id == g]; rows = []
    for r in at.itertuples():
        c = Sg[(Sg.team == r.team_id) & (Sg.c == r.phase_code) & (Sg.po + 1 == r.period)]
        ov = np.minimum(c.t1r.to_numpy(), r.t_end) - np.maximum(c.t0r.to_numpy(), r.t_start)
        k = int(np.argmax(ov)) if len(c) else -1
        if k >= 0 and ov[k] > 0:
            rows.append(dict(attempt_id=r.attempt_id, match_id=g, phase_code=r.phase_code, ours=r.outcome, sc=c.o_sc.iloc[k], sc_strict=c.o_sc_strict.iloc[k], overlap=ov[k], dur=r.duration))
        else: rows.append(dict(attempt_id=r.attempt_id, match_id=g, phase_code=r.phase_code, ours=r.outcome, sc=None, sc_strict=None, overlap=0.0, dur=r.duration))
    return pd.DataFrame(rows), None


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--variant", default="raw"); ap.add_argument("--workers", type=int, default=8); ap.add_argument("--games", default=""); a = ap.parse_args()
    ATT = pd.read_parquet(f"{LB.OUT}/{ {'raw': 'attempts', 'smooth': 'attempts_smooth', 'merge': 'attempts_merge', 'clear': 'attempts_clear'}[a.variant] }.parquet",
                          columns=["attempt_id", "match_id", "team_id", "phase_code", "period", "t_start", "t_end", "duration", "outcome"])
    gids = sorted(set(L.G24) | set(L.G25) | set(L.G26)); ATT = ATT[ATT.match_id.isin(gids)]
    with Pool(min(a.workers, 16)) as p: R = p.map(one, gids, chunksize=2)
    D = pd.concat([r[0] for r in R], ignore_index=True); err = [r[1] for r in R if r[1]]
    os.makedirs(f"{LB.OUT}/check", exist_ok=True); D.to_csv(f"{LB.OUT}/check/sc_outcome_{a.variant}.csv", index=False)
    m = D.sc.notna(); print(f"{a.variant}: 정렬 {len(gids)}경기 · 시도 {len(D):,} · 스킬코너 토막과 짝 {m.mean():.3f} · 오류 {len(err)}"); [print(e) for e in err[:3]]
    for col in ("sc", "sc_strict"):
        b = D[m & D.ours.isin(["success", "failure"]) & D[col].isin(["success", "failure"])]
        print(f"[{col}] 둘 다 성공·실패인 짝 {len(b):,} · 일치 {float((b.ours == b[col]).mean()):.3f} · 페이즈별",
              {LB.PH_KO[k]: round(float((x.ours == x[col]).mean()), 3) for k, x in b.groupby("phase_code")})
    print(pd.crosstab(D[m].ours, D[m].sc, margins=True).to_string())
