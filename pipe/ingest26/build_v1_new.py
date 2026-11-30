#!/usr/bin/env python
"""New 2026 matches (K League 1 and 2) -> event tree in the v1 format + player ID bridge (ingest26).

Calls the functions of the 2026 adapter of the earlier pipeline (experiments/t2026_raw.py) as they are, through its unchanged copy (orig/experiments/).
  match selection  the same conditions as t2026_raw.build() (info, lineup, event and sequence present, and is_analysis_finished)
  player IDs       t2026_raw.build_pid_bridge is rerun on the squads of all existing 2026 matches + the new matches.
                   The links of the existing v2 pids are compared with the existing file (t2425_2026/pid_bridge_2026_tiers.csv); where they
                   differ, the existing values are kept. Only new v2 pids take the new result (if the canonical pid collides with an existing
                   link, the new-player rule applies = the v2 pid as is, +9,000,000 if that collides with the 2021–25 id space).
  tree             t2026_raw.make_tree writes real files for the new matches only (2021–25 are links to the raw-data tree of the earlier
                   pipeline; same structure as the existing t2425_2026 tree).
Output (OUT = model_data/pipe/ingest26)
  raw-data-2026/                         v1-format tree (2026 = new matches only)
  pid_v2_canon_2026_new.json             new v2 pid -> canonical pid (non-identity entries only, same format as the existing pid_v2_canon_2026.json)
  pid_bridge_2026_tiers_new.csv          link tier of each new v2 pid (B0, B1, B2-T*, new, new+off)
  pid_bridge_2026_check.json             check that the existing links are reproduced
  games_2026_meta_new.csv                same columns as the existing games_2026_meta.csv
Run: python build_v1_new.py [--newraw <alternative new_raw root>]
"""
import repo_paths as RP
import argparse, collections, json, os, sys
sys.dont_write_bytecode = True
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = Path(os.environ.get("INGEST26_OUT", f"{RP.DATA}/pipe/ingest26"))   # changed for tests only
A26 = Path(f"{RP.UPSTREAM}/t2425_2026")
os.environ["T26_OUT"] = str(OUT)                      # OUT global of the copy (this wrapper does not call build(), but it is redirected to be safe)
sys.path.insert(0, str(HERE / "orig" / "experiments"))
import t2026_raw as R  # noqa: E402


def pick(games):
    """Same match conditions as t2026_raw.build()."""
    ok, drop = [], []
    for lg, gid, d, fin in games:
        need = all((d / f).exists() and (d / f).stat().st_size > 100 for f in ("info.json", "lineup.json", "event_data.json", "sequence_data.json"))
        info = R.jload(d / "info.json")["data"][0] if need else {}
        (ok if need and info.get("is_analysis_finished", False) else drop).append((lg, gid, d, fin))
    return ok, drop


def main(newraw=None):
    if newraw: R.NEW = Path(newraw)
    newids = {int(x) for x in open(OUT / "new_ids.txt").read().split()}
    ok, drop = pick(R.match_list(2026))
    old_meta = pd.read_csv(A26 / "games_2026_meta.csv"); old_ids = set(old_meta.game_id.astype(int))
    ok_old = [g for g in ok if g[1] in old_ids]; ok_new = [g for g in ok if g[1] in newids]
    print(f"2026 경기 폴더 사용 {len(ok)} (제외 {len(drop)}: {[g[1] for g in drop]}) · 기존 {len(ok_old)}/{len(old_ids)} · 신규 {len(ok_new)}/{len(newids)}", flush=True)
    assert {g[1] for g in ok_old} == old_ids, "기존 2026 경기 집합이 t2425_2026 과 다르다"
    assert len(ok_new) == len(newids), f"신규 경기 중 조건 미달 {sorted(newids - {g[1] for g in ok_new})}"

    # player IDs: run the same bridge on all squads, existing + new
    L26 = R.v2_lineup_rows([2026]); L26 = L26[L26.game_id.isin({g[1] for g in ok_old + ok_new})]
    pmap_all, T_all, gk_drop = R.build_pid_bridge(L26)
    T_old = pd.read_csv(A26 / "pid_bridge_2026_tiers.csv")
    old_map = dict(zip(T_old.v2pid.astype(int), T_old.canon.astype(int))); old_tier = dict(zip(T_old.v2pid.astype(int), T_old.tier))
    same = [p for p in old_map if pmap_all.get(p) == old_map[p]]
    changed = [dict(v2pid=int(p), old=int(old_map[p]), old_tier=old_tier[p], rerun=int(pmap_all[p]) if p in pmap_all else None,
                    rerun_tier=str(T_all.set_index("v2pid").tier.get(p))) for p in old_map if pmap_all.get(p) != old_map[p]]
    newp = sorted(set(L26[L26.game_id.isin(newids)].v2pid.astype(int)) - set(old_map))
    # new links issued earlier (first K League 1 batch) stay fixed: outputs were already produced with those IDs
    pf = OUT / "pid_bridge_2026_tiers_new.csv"
    prev = pd.read_csv(pf) if pf.exists() else pd.DataFrame(columns=["v2pid", "canon", "tier"])
    prev_map = dict(zip(prev.v2pid.astype(int), prev.canon.astype(int))); prev_tier = dict(zip(prev.v2pid.astype(int), prev.tier))
    final = {**old_map, **prev_map}; used = set(final.values()); conflicts = []; prev_rerun_diff = []
    Tn = T_all.set_index("v2pid")
    oldspace = set(pd.read_csv(R.MAINV / "players.csv", usecols=["player_id"]).player_id.astype(int)) | set(old_map.values())
    PMo = {int(k): int(v) for k, v in R.jload(R.MAINOUT / "pid_merge_old.json").items()}; oldspace |= set(PMo) | set(PMo.values())
    tiers = {}
    for p in newp:
        if p in prev_map:
            tiers[p] = prev_tier[p]
            if int(pmap_all[p]) != prev_map[p]: prev_rerun_diff.append(dict(v2pid=p, kept=prev_map[p], rerun=int(pmap_all[p]), rerun_tier=str(Tn.tier[p])))
            continue
        c = int(pmap_all[p]); t = str(Tn.tier[p])
        if c in used:                                        # collides with an existing link -> new-player rule
            c2 = p + R.OFF if p in oldspace else p; conflicts.append(dict(v2pid=p, rerun=c, rerun_tier=t, assigned=c2)); c = c2; t = "new+off" if p in oldspace else "new"
        final[p] = c; used.add(c); tiers[p] = t
    assert len(set(final.values())) == len(final), "정규 pid 중복"
    chk = dict(old_pids=len(old_map), old_same=len(same), old_changed=changed, prev_new_pids_kept=len(prev_map), prev_rerun_differs=prev_rerun_diff,
               new_pids=len(newp), new_tiers=dict(collections.Counter(tiers.values())),
               new_tiers_added=dict(collections.Counter(t for p, t in tiers.items() if p not in prev_map)),
               conflicts=conflicts, gk_mismatch_dropped=len(gk_drop), rerun_tiers_all=T_all.tier.value_counts().to_dict())
    R.jdump(chk, OUT / "pid_bridge_2026_check.json")
    print(f"[브릿지 대조] 기존 v2 pid {len(old_map)} 중 재실행과 같음 {len(same)} · 다름 {len(changed)} · 앞서 낸 신규 연결 고정 {len(prev_map)}(재실행과 다름 {len(prev_rerun_diff)}) · "
          f"신규 v2 pid {len(newp)} {chk['new_tiers']} · 이번에 더한 것 {chk['new_tiers_added']} · 겹침 {len(conflicts)}", flush=True)
    R.jdump({str(p): int(final[p]) for p in newp if final[p] != p}, OUT / "pid_v2_canon_2026_new.json")
    T_new = T_all[T_all.v2pid.isin(newp)].copy(); T_new["canon"] = T_new.v2pid.map(final); T_new["tier"] = T_new.v2pid.map(tiers)
    if len(prev):                                            # rows issued earlier keep their values (name columns included)
        T_new = pd.concat([prev[prev.v2pid.isin(newp)], T_new[~T_new.v2pid.isin(prev.v2pid)]], ignore_index=True)
    T_new.to_csv(OUT / "pid_bridge_2026_tiers_new.csv", index=False)

    # tree: real files for the new matches only
    names = R.names_for(set(final.values()))
    tree = OUT / "raw-data-2026"
    meta = R.make_tree(tree, 2026, ok_new, final, names)
    tk = pd.DataFrame([(gid, (R.NEW / lg / "2026" / "match" / str(gid) / "tracking.parquet").stat().st_size
                        if (R.NEW / lg / "2026" / "match" / str(gid) / "tracking.parquet").exists() else 0) for lg, gid, _, _ in ok_new],
                      columns=["game_id", "tracking_bytes"])
    meta = meta.merge(tk, on="game_id", how="left"); meta = meta[old_meta.columns.tolist()]
    meta.to_csv(OUT / "games_2026_meta_new.csv", index=False)
    print(f"트리 {tree} · 신규 경기 {len(meta)} · 경기장 크기 v1 근거 {meta.venue_dims_ok.mean():.3f} · 트래킹 파일 있음 {(meta.tracking_bytes > 0).sum()}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--newraw", default=None); a = ap.parse_args()
    main(a.newraw)
