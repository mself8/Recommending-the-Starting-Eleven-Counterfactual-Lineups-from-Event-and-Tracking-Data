#!/usr/bin/env python
"""After the upstream steps are rebuilt with the new K League 2 matches added, check that the part of the 90 new K League 1 matches equals the
values produced earlier from K League 1 alone.
Backup: k1_backup/ in the scratch folder (vaep_new, xg_new, player IDs, match table and v1 tree made from K League 1 alone).
Run: python check_k1_stable.py   (output OUT/k1_stable_check.json)
"""
import repo_paths as RP
import filecmp, json, os, sys
from pathlib import Path
import pandas as pd

OUT = Path(f"{RP.DATA}/pipe/ingest26")
B = Path(f"{RP.SCRATCH}/ingest26/k1_backup")
K1 = {int(x) for x in open(OUT / "new_ids_k1.txt").read().split()}


def eq(a, b, key):
    a = a.sort_values(key, kind="stable").reset_index(drop=True); b = b.sort_values(key, kind="stable").reset_index(drop=True)
    return bool(list(a.columns) == list(b.columns) and len(a) == len(b) and a.equals(b))


r = {}
for f, key in (("games.csv", ["game_id"]), ("players.csv", ["game_id", "team_id", "player_id"]), ("spadl_all.parquet", ["game_id", "action_id"]),
               ("vaep_oof.parquet", ["game_id", "action_id"])):
    rd = (lambda p: pd.read_parquet(p)) if f.endswith(".parquet") else (lambda p: pd.read_csv(p))
    A = rd(OUT / "vaep_new" / f); Bk = rd(B / "vaep_new" / f)
    r[f"vaep_new/{f}"] = eq(A[A.game_id.isin(K1)], Bk, key)
for f, key in (("shot_xg.parquet", ["game_id", "period_id", "minute", "player_id"]), ("team_xg.parquet", ["game_id", "team_id"]), ("team_npxg.parquet", ["game_id", "team_id"])):
    A = pd.read_parquet(OUT / "xg_new" / f); Bk = pd.read_parquet(B / "xg_new" / f)
    r[f"xg_new/{f}"] = eq(A[A.game_id.isin(K1)], Bk, key)
T = pd.read_csv(OUT / "pid_bridge_2026_tiers_new.csv"); Tb = pd.read_csv(B / "pid_bridge_2026_tiers_new.csv")
r["pid_bridge_2026_tiers_new.csv(앞 행)"] = eq(T[T.v2pid.isin(Tb.v2pid)], Tb, ["v2pid"])
J = json.load(open(OUT / "pid_v2_canon_2026_new.json")); Jb = json.load(open(B / "pid_v2_canon_2026_new.json"))
r["pid_v2_canon_2026_new.json(앞 항목)"] = all(J.get(k) == v for k, v in Jb.items())
M = pd.read_csv(OUT / "games_2026_meta_new.csv"); Mb = pd.read_csv(B / "games_2026_meta_new.csv")
r["games_2026_meta_new.csv"] = eq(M[M.game_id.isin(K1)], Mb, ["game_id"])
t = OUT / "raw-data-2026" / "KLEAGUE1" / "2026"; tb = B / "tree_k1_2026"
diff = []
for dp, _, fs in os.walk(tb):
    for fn in fs:
        rel = os.path.relpath(os.path.join(dp, fn), tb)
        if not (t / rel).exists() or not filecmp.cmp(t / rel, tb / rel, shallow=False): diff.append(rel)
r["v1 트리 KLEAGUE1/2026 파일"] = f"다른 파일 {len(diff)} {diff[:5]}"
for f in ("league.json",):
    r[f] = filecmp.cmp(OUT / "raw-data-2026" / f, B / f, shallow=False)
r["KLEAGUE1/season.json"] = filecmp.cmp(OUT / "raw-data-2026" / "KLEAGUE1" / "season.json", B / "season.json", shallow=False)
json.dump(r, open(OUT / "k1_stable_check.json", "w"), ensure_ascii=False, indent=1)
for k, v in r.items(): print(f"{k}: {v}")
ok = all(v is True for k, v in r.items() if isinstance(v, bool)) and r["v1 트리 KLEAGUE1/2026 파일"].startswith("다른 파일 0")
print("K리그1 부분 그대로" if ok else "K리그1 부분에 차이 있음")
sys.exit(0 if ok else 3)
