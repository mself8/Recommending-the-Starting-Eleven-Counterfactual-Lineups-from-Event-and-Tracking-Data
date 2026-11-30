"""Match splits for the 7 exPressV2 fits (also serves as the manifest).

Protocol: 2024 matches = match-level 5-fold cross-fitting within 2024, 2025 matches = fit on 2024, 2026 matches = fit on 2024–25.
The 2024 folds are taken as is from the DEFCON fold file (splits/folds_2024.csv): the 168 matches aligned with SkillCorner use the y24 folds of the phase classifier (detect5/folds.csv); the other 272 matches
are assigned at random, balanced by league (seed 2024). The two value models (DEFCON and exPressV2) share the same 2024 folds.
For each fit the training pool is sorted by date: first 80% = training, last 20% = validation (early stopping). apply = the matches valued with that model.
Only matches with an input file (values/press/inputs/<season>/<mid>.npz) are included.
Usage: python splits.py [--pilot N_train]  -> values/press/splits/fits.json (+ a copy of folds_2024.csv)
"""
from __future__ import annotations
import repo_paths as RP
import argparse, json, os, sys
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build as B  # noqa: E402
import prs_lib as PL  # noqa: E402

DEF_FOLDS = Path(f"{RP.DATA}/pipe/defcon/splits/folds_2024.csv")


def match_date(league, season, mid):
    info = json.load(open(PL.match_dir(league, season, mid) / "info.json"))["data"]
    info = info[0] if isinstance(info, list) else info
    return str(info["match_start_time"])[:19]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--pilot", type=int, default=0); ap.add_argument("--out", default="")
    a = ap.parse_args()
    out = Path(a.out) if a.out else B.OUT / "splits"; out.mkdir(parents=True, exist_ok=True)
    ms = B.match_list([2024, 2025, 2026])
    M = pd.DataFrame([dict(season=s, league=lg, match_id=m) for s, lg, m, _ in ms])
    M["has_input"] = [(B.OUT / "inputs" / str(s) / f"{m}.npz").exists() for s, m in zip(M.season, M.match_id)]
    M["date"] = [match_date(lg, s, m) for lg, s, m in zip(M.league, M.season, M.match_id)]
    F = pd.read_csv(DEF_FOLDS)
    M = M.merge(F[["match_id", "fold", "fold_src"]], on="match_id", how="left")
    m24 = M[M.season == 2024]
    assert m24.fold.notna().all(), f"2024 경기 중 DEFCON 겹 파일에 없는 경기 {m24[m24.fold.isna()].match_id.tolist()[:5]}"
    F.to_csv(out / "folds_2024.csv", index=False)
    U = M[M.has_input].sort_values(["date", "match_id"])
    key = lambda d: [[int(s), int(m)] for s, m in zip(d.season, d.match_id)]

    def tv(pool):
        pool = pool.sort_values(["date", "match_id"]); k = int(round(len(pool) * 0.8))
        return key(pool.iloc[:k]), key(pool.iloc[k:])

    fits = {}
    if a.pilot:
        p24 = U[U.season == 2024]
        p24 = p24.iloc[np.linspace(0, len(p24) - 1, a.pilot + a.pilot // 4).round().astype(int)]
        tr, va = tv(p24)
        fits["pilot"] = dict(fit_seasons=[2024], train=tr, valid=va, apply=key(U[U.season == 2025]))
    else:
        u24 = U[U.season == 2024]
        for f in range(1, 6):
            tr, va = tv(u24[u24.fold != f])
            fits[f"f2024_{f}"] = dict(fit_seasons=[2024], train=tr, valid=va, apply=key(u24[u24.fold == f]))
        tr, va = tv(u24)
        fits["s2025"] = dict(fit_seasons=[2024], train=tr, valid=va, apply=key(U[U.season == 2025]))
        tr, va = tv(U[U.season.isin([2024, 2025])])
        fits["s2026"] = dict(fit_seasons=[2024, 2025], train=tr, valid=va, apply=key(U[U.season == 2026]))
        ap24 = sorted(m for f in range(1, 6) for _, m in fits[f"f2024_{f}"]["apply"])
        assert ap24 == sorted(u24.match_id.tolist()), "2024 겹 적용이 2024 전체와 다름"
    for k, v in fits.items():
        tm = {m for _, m in v["train"] + v["valid"]}
        assert not tm & {m for _, m in v["apply"]}, k
        seas = {s for s, _ in v["train"] + v["valid"]}
        assert seas <= set(v["fit_seasons"]), (k, seas)
        print(k, "train", len(v["train"]), "valid", len(v["valid"]), "apply", len(v["apply"]),
              "| valid dates", min(d for d in M.set_index("match_id").loc[[m for _, m in v["valid"]]].date), "→")
    name = "fits_pilot.json" if a.pilot else "fits.json"
    json.dump(fits, open(out / name, "w"), indent=0)
    M.to_csv(out / ("matches_pilot.csv" if a.pilot else "matches.csv"), index=False)
    print("missing inputs:", M[~M.has_input].groupby("season").size().to_dict())


if __name__ == "__main__":
    main()
