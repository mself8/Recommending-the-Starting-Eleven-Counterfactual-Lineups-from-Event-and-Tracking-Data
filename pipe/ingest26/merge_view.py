#!/usr/bin/env python
"""Existing 2026 outputs (t2425_2026, ssac27 xG) + outputs of the new matches (ingest26) -> a merged view folder (ingest26).

t2425_2026 is read-only, so nothing is merged in place. Instead a new folder DST with the same sub-structure is made.
  vaep_all/{games,players,teams}.csv · spadl_all.parquet · vaep_oof.parquet   existing rows + new rows (same columns and dtypes, duplicate-key check)
  raw-data-2026/                same structure as the existing tree. Per league, 2026/match = existing matches (links into the existing tree)
                                + new matches (links into the ingest26 tree); 2026/team.json, player/*.json and season.json merge the two
                                trees (for the same player the entry from the new matches wins, as when t2026_raw.finish_season overwrites
                                in match-number order). Everything else (2021–25, play-offs) is a link into the existing tree.
  pid_v2_canon_2026.json · pid_bridge_2026_tiers.csv · games_2026_meta.csv   existing + new
  phase/                        if ingest26/phase (tag-step results of the new matches) exists, it is merged with the parquet files of the same
                                name in the existing phase folder; otherwise a link to the existing phase. If ingest26/excluded_tracking_2026_shift.json
                                (matches with shifted coordinates) exists, those matches get status excluded_shift in the merged alignment table.
  other files and folders of t2425_2026   links to the existing ones
  ssac27_xg/{shot_xg,team_xg,team_npxg}.parquet   <DATA_ROOT>/xg + new (xg_new)
Downstream code only needs the A26 path (= <UPSTREAM_ROOT>/t2425_2026) to be replaced by DST.
Run: python merge_view.py [DST]   (default <DATA_ROOT>/pipe/ingest26/a26_merged; stops if it already exists)
"""
import repo_paths as RP
import json, os, sys
sys.dont_write_bytecode = True
from pathlib import Path
import pandas as pd

A26 = Path(f"{RP.UPSTREAM}/t2425_2026")
ING = Path(os.environ.get("INGEST26_OUT", f"{RP.DATA}/pipe/ingest26"))
XG = Path(f"{RP.DATA}/xg")


def cat(a, b, key, out):
    A = pd.read_parquet(a) if str(a).endswith(".parquet") else pd.read_csv(a)
    B = pd.read_parquet(b) if str(b).endswith(".parquet") else pd.read_csv(b)
    assert list(A.columns) == list(B.columns), (a, list(A.columns), list(B.columns))
    for c in A.columns:
        if str(A[c].dtype) != str(B[c].dtype) and not (A[c].isna().all() or B[c].isna().all()): B[c] = B[c].astype(A[c].dtype)
    C = pd.concat([A, B], ignore_index=True)
    if key: assert not C.duplicated(key).any(), (out, key)
    out.parent.mkdir(parents=True, exist_ok=True)
    (C.to_parquet(out, index=False) if str(out).endswith(".parquet") else C.to_csv(out, index=False))
    return len(A), len(B)


def link(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists() and not dst.is_symlink(): dst.symlink_to(src)


def merge_tree(dst):
    """Existing tree (t2425_2026) + new tree (ingest26) -> merged tree. Per league, 2026/match holds links; team.json, player/ and season.json are merged."""
    old = A26 / "raw-data-2026"; new = ING / "raw-data-2026"
    dst.mkdir(parents=True)
    LGS = ("KLEAGUE1", "KLEAGUE2")
    for x in old.iterdir():                                    # league.json, play-offs
        if x.name not in LGS: link(x.resolve() if x.is_symlink() else x, dst / x.name)
    counts = {}
    for L in LGS:
        k1 = dst / L; k1.mkdir()
        for x in (old / L).iterdir():
            if x.name not in ("2026", "season.json"): link(x.resolve() if x.is_symlink() else x, k1 / x.name)
        so = json.load(open(old / L / "season.json")); sn = json.load(open(new / L / "season.json"))
        sid = {r["id"]: r for r in sn["result"]}
        for r in so["result"]:
            if r["id"] in sid and r.get("team_ids") is not None: r["team_ids"] = sorted(set(r["team_ids"]) | set(sid[r["id"]].get("team_ids") or []))
        json.dump(so, open(k1 / "season.json", "w"), ensure_ascii=False)
        s26 = k1 / "2026"; (s26 / "match").mkdir(parents=True); (s26 / "player").mkdir()
        n_old = n_new = 0
        for d in sorted((old / L / "2026" / "match").iterdir()): link(d, s26 / "match" / d.name); n_old += 1
        nm = new / L / "2026" / "match"
        for d in sorted(nm.iterdir()) if nm.exists() else []:
            assert not (s26 / "match" / d.name).exists(), d.name
            link(d, s26 / "match" / d.name); n_new += 1
        to = {t["id"]: t for t in json.load(open(old / L / "2026" / "team.json"))["result"]}
        roster = {}
        for tree in (old, new):                                # match-number order = existing matches first, new ones later (they overwrite)
            pdir = tree / L / "2026" / "player"
            for f in sorted(pdir.glob("*.json")) if pdir.exists() else []:
                roster.setdefault(int(f.stem), {}).update({p["id"]: p for p in json.load(open(f))["result"]})
        tn = new / L / "2026" / "team.json"
        for t in (json.load(open(tn))["result"] if tn.exists() else []): to.setdefault(t["id"], t)
        for t, r in roster.items():
            json.dump({"result": list(r.values())}, open(s26 / "player" / f"{t}.json", "w"), ensure_ascii=False)
            if t in to: to[t]["player_ids"] = sorted(r)
        json.dump({"result": list(to.values())}, open(s26 / "team.json", "w"), ensure_ascii=False)
        counts[L] = (n_old, n_new)
    return counts


def main(dst):
    dst = Path(dst)
    if dst.exists(): sys.exit(f"{dst} 가 이미 있다. 지우지 않으니 다른 경로를 주거나 직접 확인할 것")
    dst.mkdir(parents=True)
    rep = {}
    va = dst / "vaep_all"
    for f, key in (("games.csv", ["game_id"]), ("players.csv", None), ("teams.csv", ["team_id"]), ("spadl_all.parquet", ["game_id", "action_id"]),
                   ("vaep_oof.parquet", ["game_id", "action_id"])):
        rep[f"vaep_all/{f}"] = cat(A26 / "vaep_all" / f, ING / "vaep_new" / f, key, va / f)
    P = pd.read_csv(va / "players.csv"); assert not P.duplicated(["game_id", "team_id", "player_id"]).any()
    for L, v in merge_tree(dst / "raw-data-2026").items(): rep[f"raw-data-2026 {L} 2026 (old, new)"] = v
    po = json.load(open(A26 / "pid_v2_canon_2026.json")); pn = json.load(open(ING / "pid_v2_canon_2026_new.json"))
    assert not set(po) & set(pn) and not set(po.values()) & set(pn.values())
    json.dump({**po, **pn}, open(dst / "pid_v2_canon_2026.json", "w")); rep["pid_v2_canon_2026.json"] = (len(po), len(pn))
    rep["pid_bridge_2026_tiers.csv"] = cat(A26 / "pid_bridge_2026_tiers.csv", ING / "pid_bridge_2026_tiers_new.csv", ["v2pid"], dst / "pid_bridge_2026_tiers.csv")
    T = pd.read_csv(dst / "pid_bridge_2026_tiers.csv"); assert T.canon.is_unique
    rep["games_2026_meta.csv"] = cat(A26 / "games_2026_meta.csv", ING / "games_2026_meta_new.csv", ["game_id"], dst / "games_2026_meta.csv")
    ph = ING / "phase"
    if ph.exists():
        (dst / "phase").mkdir()
        for f in sorted(ph.glob("*.parquet")):
            if (A26 / "phase" / f.name).exists():
                key = ["game_id", "action_id"] if f.name == "action_phase.parquet" else (["game_id"] if f.name == "align_games.parquet" else None)
                rep[f"phase/{f.name}"] = cat(A26 / "phase" / f.name, f, key, dst / "phase" / f.name)
        for x in (A26 / "phase").iterdir():
            link(x, dst / "phase" / x.name)
        sh = ING / "excluded_tracking_2026_shift.json"           # matches with shifted coordinates: dropped at the tracking step (default)
        if sh.exists() and (dst / "phase" / "align_games.parquet").exists() and not (dst / "phase" / "align_games.parquet").is_symlink():
            ids = set(json.load(open(sh))["match_ids"]); A = pd.read_parquet(dst / "phase" / "align_games.parquet")
            hit = A.game_id.isin(ids); A.loc[hit, "status"] = "excluded_shift"; A.to_parquet(dst / "phase" / "align_games.parquet", index=False)
            rep["phase/align_games.parquet status excluded_shift"] = sorted(int(g) for g in A.game_id[hit])
    else:
        rep["phase"] = "신규 경기 tag 결과 없음 → 기존 phase 링크(신규 경기는 align_games 에 없다)"
    for x in A26.iterdir():
        link(x, dst / x.name)
    xo = dst / "ssac27_xg"
    for f, key in (("shot_xg.parquet", None), ("team_xg.parquet", ["game_id", "team_id"]), ("team_npxg.parquet", ["game_id", "team_id"])):
        rep[f"ssac27_xg/{f}"] = cat(XG / f, ING / "xg_new" / f, key, xo / f)
    json.dump({k: (list(v) if isinstance(v, tuple) else v) for k, v in rep.items()}, open(dst / "merge_report.json", "w"), ensure_ascii=False, indent=1)
    for k, v in rep.items(): print(f"{k}: {v}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else str(ING / "a26_merged"))
