"""Season-specific 12x8 Markov xT grids (value step).

Definition copied from `experiments/build_xt.py` of the earlier pipeline (Singh 2018 Markov xT) without changes:
  - SPADL actions, 105 x 68 m, away-team actions flipped so every team attacks +x
  - cell = clip(x/105*12) * 8 + clip(y/68*8), grid shape (12, 8) = [x bin, y bin]
  - MOVE = SPADL type ids {0..8, 21}, SHOT = {11, 12, 13}; transitions from successful moves only
  - xT = p_shot * p_goal + p_move * (T @ xT), 50 fixed iterations from zero
Only the fit set changes: games with season in [first, last] (season rule: grid for season s uses 2021..s-1).

Run (one season):  python xt_fit.py --target 2025
Writes <DATA_ROOT>/pipe/values/xt/xt_<target>.npy and xt_<target>_fit.json.
"""
from __future__ import annotations

import repo_paths as RP
import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

SPADL = f"{RP.UPSTREAM}/t2425_2026/vaep_all/spadl_all.parquet"
GAMES = f"{RP.UPSTREAM}/t2425_2026/vaep_all/games.csv"
OUT = Path(f"{RP.DATA}/pipe/values/xt")
NX, NY = 12, 8
MOVE = {0, 1, 2, 3, 4, 5, 6, 7, 8, 21}   # as in build_xt.py of the earlier pipeline (includes id 8 = foul, excludes 22 = goalkick)
SHOT = {11, 12, 13}
N_ITER = 50
FIRST_SEASON = 2021


def cell(x, y):
    return np.clip((x / 105.0 * NX).astype(int), 0, NX - 1) * NY + np.clip((y / 68.0 * NY).astype(int), 0, NY - 1)


def fit(sp: pd.DataFrame, home: dict) -> tuple[np.ndarray, dict]:
    """Same arithmetic as build_xt.main() of the earlier pipeline; returns the (12, 8) grid and fit statistics."""
    away = sp.team_id.to_numpy() != np.array([home.get(int(gg), -1) for gg in sp.game_id])
    sx = np.where(away, 105 - sp.start_x, sp.start_x); sy = np.where(away, 68 - sp.start_y, sp.start_y)
    ex = np.where(away, 105 - sp.end_x.fillna(sp.start_x), sp.end_x.fillna(sp.start_x))
    ey = np.where(away, 68 - sp.end_y.fillna(sp.start_y), sp.end_y.fillna(sp.start_y))
    cs, ce = cell(sx, sy), cell(ex, ey)
    ty = sp.type_id.to_numpy(int); ok = sp.result_id.to_numpy(int) == 1
    is_move, is_shot = np.isin(ty, list(MOVE)), np.isin(ty, list(SHOT))
    Z = NX * NY
    n_start = np.bincount(cs, minlength=Z).astype(float)
    n_shot = np.bincount(cs[is_shot], minlength=Z).astype(float)
    n_goal = np.bincount(cs[is_shot & ok], minlength=Z).astype(float)
    n_move = np.bincount(cs[is_move], minlength=Z).astype(float)
    T = np.zeros((Z, Z)); np.add.at(T, (cs[is_move & ok], ce[is_move & ok]), 1.0)
    T = T / np.maximum(T.sum(1, keepdims=True), 1)
    p_shot = n_shot / np.maximum(n_start, 1); p_goal = n_goal / np.maximum(n_shot, 1); p_move = n_move / np.maximum(n_start, 1)
    xt = np.zeros(Z); last_delta = np.nan
    for _ in range(N_ITER):
        new = p_shot * p_goal + p_move * (T @ xt)
        last_delta = float(np.abs(new - xt).max()); xt = new
    stats = dict(n_actions=int(len(sp)), n_move=int(is_move.sum()), n_move_success=int((is_move & ok).sum()),
                 n_shot=int(is_shot.sum()), n_goal=int((is_shot & ok).sum()),
                 empty_cells=int((n_start == 0).sum()), p_shot_max=float(p_shot.max()),
                 last_iter_max_change=last_delta)
    return xt.reshape(NX, NY), stats


def sha256(path: str, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=int, required=True, help="season whose matches will read this grid")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    first, last = FIRST_SEASON, a.target - 1
    g = pd.read_csv(GAMES)
    home = {int(r.game_id): int(r.home_team_id) for r in g.itertuples(index=False)}
    keep = g[(g.season >= first) & (g.season <= last)]
    sp = pd.read_parquet(SPADL, columns=["game_id", "action_id", "period_id", "time_seconds", "team_id", "start_x", "start_y",
                                         "end_x", "end_y", "type_id", "result_id"])
    sp = sp.dropna(subset=["team_id", "start_x", "start_y"]).copy(); sp["team_id"] = sp.team_id.astype(int)
    sp = sp[sp.game_id.astype(int).isin(set(keep.game_id.astype(int)))].copy()
    xt, st = fit(sp, home)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    np.save(out / f"xt_{a.target}.npy", xt)
    games_by = keep.groupby(["season", "competition_id"]).size()
    rec = dict(target_season=a.target, fit_seasons=[first, last],
               fit_games=int(keep.game_id.nunique()),
               fit_games_by_season_league={f"{s}_{'K1' if c == 587 else 'K2'}": int(n) for (s, c), n in games_by.items()},
               games_with_actions=int(sp.game_id.nunique()),
               grid_shape=[NX, NY], index="xt[i, j], i = clip(int(ax/105*12)), j = clip(int(ay/68*8)), team attacking +x (SPADL frame)",
               xt_min=float(xt.min()), xt_max=float(xt.max()), xt_mean=float(xt.mean()),
               definition="ORIG experiments/build_xt.py (Singh 2018 Markov xT), copied unchanged",
               move_type_ids=sorted(MOVE), shot_type_ids=sorted(SHOT), n_iter=N_ITER, **st,
               spadl=SPADL, spadl_sha256=sha256(SPADL), games=GAMES, games_sha256=sha256(GAMES),
               written=time.strftime("%Y-%m-%d %H:%M:%S"), code=os.path.abspath(__file__))
    (out / f"xt_{a.target}_fit.json").write_text(json.dumps(rec, indent=1, ensure_ascii=False))
    print(f"xt_{a.target}: fit {first}-{last}, {rec['fit_games']} games, {st['n_actions']:,} actions, "
          f"min {xt.min():.4f} max {xt.max():.4f}, last change {st['last_iter_max_change']:.2e}")


if __name__ == "__main__":
    main()
