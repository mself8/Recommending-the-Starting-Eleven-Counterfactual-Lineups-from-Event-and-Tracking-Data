#!/usr/bin/env python
"""Match-level downstream steps for the new 2026 matches (K League 1 and 2) (ingest26).

The code of the other steps is not changed: their modules are imported and called as they are, and only the paths are switched inside this
process (environment variables and module globals). All outputs go to new locations under ingest26. The existing outputs (det26_m2425,
values/, labels/) are only read.
Path switch: t2425_2026 -> the merged view (a26_merged). The v1 tree (pitch sizes), the alignment table, vaep_all/players.csv and the xG of
ssac27_xg are read from the merged view.

  labels  phase_all.work of the label step (base labels: phase, frames, prob, pp) + phase_smooth.one (smooth, merge, clear)   -> OUT/labels/
          matches: the 90 new matches + existing matches for the check (--check)
  det     the same path as cls2425/prod26.py det (pipeline_v5.work, classifier retrained on the 2024–25 labels; not retrained here)
                                                                                                                         -> OUT/det26_m2425/
          matches: all 2026 matches with status ok in the merged alignment table (271 existing + new); the existing ones serve as a check
  po      values po_values extract (2026, the det output above) + finalize (the 2024 and 2025 raw files are copies of the existing files)
                                                                                                                         -> OUT/values/options/
  runs    values run_obso (2026, the det output above) + collect                                                       -> OUT/values/runs/
  gk      values gk_values (all seasons; merged v1 tree, match table and xG)                                            -> OUT/values/gk/
Run: python downstream26.py <step> [--workers 12]   (heavy steps run under the shared lock)
"""
import repo_paths as RP
import argparse, json, os, shutil, sys, time
from pathlib import Path

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"; sys.dont_write_bytecode = True
OUT = Path(os.environ.get("INGEST26_OUT", f"{RP.DATA}/pipe/ingest26"))
MERGED = Path(os.environ.get("INGEST26_MERGED", str(OUT / "a26_merged")))
TREE = MERGED / "raw-data-2026"
A26 = f"{RP.UPSTREAM}/t2425_2026"
os.environ.setdefault("NUMBA_CACHE_DIR", f"{RP.SCRATCH}/ingest26/numba_cache")


def patch_legacy():
    """Point PH_LEGACY and PH_EX to the merged view, and also switch the LEGACY global (pitch-size tree) of modules that are already imported."""
    os.environ["PH_LEGACY"] = str(TREE); os.environ["PH_EX"] = str(MERGED / "vaep_all")
    n = []
    for name, m in list(sys.modules.items()):
        v = getattr(m, "LEGACY", None)
        if v is not None and str(v).rstrip("/") == f"{A26}/raw-data-2026":
            m.LEGACY = Path(TREE) if isinstance(v, Path) else str(TREE); n.append(name)
    return n


def check_pitch():
    """Check that the pitch sizes of the new matches are read from the merged tree (the one 103×68 pitch)."""
    import pandas as pd
    import phase_rules as pr
    m = pd.read_csv(OUT / "games_2026_meta_new.csv")
    r = m[(m.ground_width != 105.0) | (m.ground_height != 68.0)].iloc[0]
    got = pr.pitch("K-LEAGUE1", 2026, int(r.game_id))
    assert got[:2] == (float(r.ground_width), float(r.ground_height)) and got[2], (r.game_id, got, pr.LEGACY)
    return dict(game_id=int(r.game_id), pitch=got[:2], module=pr.__file__)


def new_ids():
    return [int(x) for x in open(OUT / "new_ids.txt").read().split()]


def league_of(gid):
    return "K-LEAGUE1" if (Path(f"{RP.RAW}/new_raw/K-LEAGUE1/2026/match") / str(gid)).exists() else "K-LEAGUE2"


def excluded_ids():
    """Matches dropped at the tracking step: new matches that fail the completeness rule of the earlier pipeline + matches with shifted coordinates (default)."""
    out = set()
    for f in ("excluded_tracking_2026_new.json", "excluded_tracking_2026_shift.json"):
        if (OUT / f).exists(): out |= {int(g) for g in json.load(open(OUT / f))["match_ids"]}
    return out


# ───────────────────────── labels (per match) ─────────────────────────
def labels(workers, check_ids, only=()):
    sys.path.insert(0, f"{RP.REPO}/pipe/labels")
    import lablib as LB                                   # p5lib -> ssac_env (sets the A26 paths) -> modules of the earlier pipeline
    patched = patch_legacy()
    import phase_all as PA, phase_smooth as PS
    patched += patch_legacy(); pc = check_pitch()
    import pandas as pd
    from multiprocessing import Pool
    out = OUT / "labels"; out.mkdir(parents=True, exist_ok=True)
    ex = excluded_ids()
    ids = [g for g in dict.fromkeys(new_ids() + list(check_ids)) if g not in ex]
    if only: ids = [g for g in ids if g in set(only)]
    tasks = [(league_of(g), 2026, g, str(out)) for g in ids]
    n_chk = len([g for g in ids if g not in set(new_ids())])
    print(f"라벨: 경로 바꾼 모듈 {sorted(set(patched))} · 경기장 크기 확인 {pc} · 경기 {len(tasks)} (대조용 기존 {n_chk}, 뺀 경기 {sorted(ex)})", flush=True)
    t0 = time.time()
    with Pool(workers) as p: R = p.map(PA.work, tasks, chunksize=1)
    D = pd.DataFrame(R); D.to_csv(out / "phase_status.csv", index=False)
    print(f"기본 라벨 {time.time() - t0:.0f}s · 상태 {D.status.str.split(' ').str[0].value_counts().to_dict()}", flush=True)
    ok = [int(g) for g in D[D.status == "ok"].match_id]
    PS.OUT = str(out)                                      # phase_smooth reads frames, pp and prob from its module global OUT and writes below it
    for v in ("smooth", "merge", "clear"):
        PS.VARIANT = v; t1 = time.time()
        with Pool(workers) as p: r = p.map(PS.one, [(2026, g) for g in ok], chunksize=2)
        print(f"{v} {len(r)}경기 {time.time() - t1:.0f}s", flush=True)


# ───────────────────────── detection ─────────────────────────
def det(workers, only=()):
    import pandas as pd
    os.environ["PH_DIR"] = str(OUT / "det26_m2425")        # read when pipeline_v2 is imported (only the output location moves)
    sys.path.insert(0, f"{RP.REPO}/model/cls2425")
    import ssac_env                                        # TRK_OUT = cls2425/out (retrained classifier); sets the A26 paths
    patched = patch_legacy()
    import pipeline_v5 as P, v5lib
    patched += patch_legacy(); pc = check_pitch()
    from multiprocessing import Pool
    assert P.OUT == str(OUT / "det26_m2425") + "/sc_rep" and P.VAL.startswith(ssac_env.OUT), (P.OUT, P.VAL)
    st = pd.read_parquet(MERGED / "phase" / "align_games.parquet"); st = st[st.season.astype(float) == 2026]; ok = st[st.status == "ok"]
    if not v5lib._SEAS: v5lib.pitch_LW([])                 # first read the 2024–26 season table (alignment table of cls2425/out),
    v5lib._SEAS.update({int(r.game_id): (r.league, 2026) for r in ok.itertuples()})   # then add the new matches (as in run26_det.py)
    tasks = [(r.league, 2026, int(r.game_id)) for r in ok.itertuples()]
    if only: tasks = [t for t in tasks if t[2] in set(only)]
    print(f"검출: 경로 바꾼 모듈 {sorted(set(patched))} · 경기장 크기 확인 {pc} · 출력 {P.OUT} · 모형 {P.VAL} · 경기 {len(tasks)}", flush=True)
    t0 = time.time()
    with Pool(workers) as p: res = p.map(P.work, tasks, chunksize=1)
    S = pd.DataFrame([r[1] for r in res]); S.to_csv(OUT / "det26_m2425" / "match_status_v5.csv", index=False)
    print(f"검출 {len(tasks)}경기 {time.time() - t0:.0f}s · 상태 {S.status.str.split(' ').str[0].value_counts().to_dict()}", flush=True)


# ───────────────────────── values ─────────────────────────
def values_env():
    os.environ["PH_LEGACY"] = str(TREE)                    # env.py uses setdefault, so this value stays
    sys.path.insert(0, f"{RP.REPO}/pipe/values")
    import env
    env.ALIGN[2026] = str(MERGED / "phase" / "align_games.parquet")
    env.PLAYERS_CSV = str(MERGED / "vaep_all" / "players.csv")
    return env


def po(workers):
    env = values_env()
    import po_values as PV
    patched = patch_legacy()
    import load_v5, phase_rules as pr
    assert str(pr.LEGACY) == str(TREE) and load_v5.pr is pr, (pr.LEGACY, pr.__file__)
    out = OUT / "values" / "options"; out.mkdir(parents=True, exist_ok=True)
    for s in (2024, 2025):                                  # finalize reads the raw files of all three seasons -> copy the existing 2024 and 2025 raw files
        for f in (f"po_raw_{s}.parquet", f"po_raw_{s}_status.csv"):
            if not (out / f).exists(): shutil.copy2(f"{env.OUT}/options/{f}", out / f)
    evd = str(OUT / "det26_m2425" / "sc_rep" / "events_v5")
    print(f"선택지: 경로 바꾼 모듈 {patched} · 정렬표 {env.ALIGN[2026]} · 검출 {evd}", flush=True)
    PV.cmd_extract(argparse.Namespace(season=2026, workers=workers, limit=0, events=evd, out=str(out)))
    PV.cmd_finalize(argparse.Namespace(out=str(out)))


def runs(workers):
    env = values_env()
    import run_obso as RO
    patched = patch_legacy()
    import load_v5, phase_rules as pr
    assert str(pr.LEGACY) == str(TREE) and load_v5.pr is pr, (pr.LEGACY, pr.__file__)
    out = OUT / "values" / "runs"; out.mkdir(parents=True, exist_ok=True)
    evd = str(OUT / "det26_m2425" / "sc_rep" / "events_v5")
    print(f"런: 경로 바꾼 모듈 {patched} · 검출 {evd}", flush=True)
    for extra in ([], ["--collect"]):
        sys.argv = ["run_obso.py", "--season", "2026", "--workers", str(workers), "--events", evd, "--out", str(out)] + extra
        RO.main()


def gk(workers):
    env = values_env()
    env.A26 = str(MERGED)                                   # gk_values builds RAW1 and GAMES from env.A26 when it is imported
    import gk_values as G
    G.SHOT_XG = str(MERGED / "ssac27_xg" / "shot_xg.parquet")
    assert G.RAW1 == str(MERGED / "raw-data-2026") and G.GAMES == str(MERGED / "vaep_all" / "games.csv"), (G.RAW1, G.GAMES)
    out = OUT / "values" / "gk"; out.mkdir(parents=True, exist_ok=True)
    print(f"골키퍼: v1 트리 {G.RAW1} · 경기표 {G.GAMES} · xG {G.SHOT_XG}", flush=True)
    sys.argv = ["gk_values.py", "--workers", str(workers), "--out", str(out)]
    G.main()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("step", choices=["labels", "det", "po", "runs", "gk"])
    ap.add_argument("--workers", type=int, default=12); ap.add_argument("--check", default=""); ap.add_argument("--only", default="", help="시험용: 이 경기만")
    a = ap.parse_args(); only = [int(x) for x in a.only.split(",") if x]
    if a.step == "labels": labels(a.workers, [int(x) for x in a.check.split(",") if x], only)
    elif a.step == "det": det(a.workers, only)
    else: {"po": po, "runs": runs, "gk": gk}[a.step](a.workers)
