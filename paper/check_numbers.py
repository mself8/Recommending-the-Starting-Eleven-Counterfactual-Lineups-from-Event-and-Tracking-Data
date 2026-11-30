"""Compare every number of the paper with the value in the output file (or code line) that produces it.

paper/numbers.csv has one row per number printed in the paper:
  id, where (table / figure / section), paper (the number as printed), kind, step (see REPRODUCE.md), output, key, scale, note
  kind = result   value read from an output file of a step
         setting  value read from the code that sets it
         external not produced by the code (league rules, public records, citations); not checked
  output = data/<path under DATA_ROOT> or repo/<path under REPO_ROOT> (for a setting: the release file)
  key    = JSON           a/b/0/c        (keys and list positions)
           CSV / parquet  col=v&col2=w#column   (exactly one row must match; #column alone reads a one-row table)
           any text file  re:<regular expression with one group>  (the first match is used)
  scale  = factor applied to the value before the comparison (100 for a share printed as a percentage, -1 for a sign
           dropped in the text); empty = 1.
A number matches when it equals the value at the decimals printed in the paper (|value * scale - paper| <= half a unit
of the last printed digit); a bound written as <x or >x (e.g. "under a second" = <1) matches when the value is below / above x;
an approximate number written as ~x ("about 60%" = ~60) matches within half a unit of its last non-zero digit.
Text that is not a number (a date, a name) must be equal as a string.
python paper/check_numbers.py [--csv paper/numbers.csv] [--only <id prefix>] [-v]   (one line per row, then the totals)"""
import argparse
import csv
import json
import os
import re
from functools import lru_cache

import pandas as pd

import repo_paths as RP

NUM = re.compile(r"^[+\-]?\d[\d,]*(\.\d+)?$")


def parse_paper(s):
    t = s.strip().replace("−", "-").replace("–", "-").replace("%", "").replace("×", "").replace(",", "")
    t = t[1:] if t.startswith("+") else t
    if not NUM.match(t): return None, None
    return float(t), (len(t.split(".")[1]) if "." in t else 0)


def resolve(p):
    if p.startswith("data/"): return os.path.join(RP.DATA, p[5:])
    if p.startswith("repo/"): return os.path.join(RP.REPO, p[5:])
    raise ValueError(f"output must start with data/ or repo/: {p}")


@lru_cache(maxsize=None)
def load(path):
    if path.endswith(".json"): return json.load(open(path, encoding="utf-8"))
    if path.endswith(".csv"): return pd.read_csv(path, dtype=str, keep_default_na=False)
    if path.endswith(".parquet"): return pd.read_parquet(path).astype(str)
    raise ValueError("use a re: key for a text file")


def get(path, key):
    if key.startswith("re:"):
        m = re.search(key[3:], open(path, encoding="utf-8", errors="replace").read(), re.M)
        if not m: raise KeyError("no match")
        return m.group(1)
    obj = load(path)
    if isinstance(obj, pd.DataFrame):
        cond, col = key.split("#") if "#" in key else ("", key)
        D = obj
        for c in filter(None, cond.split("&")):
            k, v = c.split("=", 1); D = D[D[k] == v]
        if len(D) != 1: raise KeyError(f"{len(D)} rows match")
        return D[col].iloc[0]
    for k in key.split("/"):
        obj = obj[int(k)] if isinstance(obj, list) else obj[k]
    return obj


def check(row):
    if row["kind"] == "external": return "external", ""
    try:
        path = resolve(row["output"])
        if not os.path.exists(path): return "missing", path
        v = get(path, row["key"])
    except Exception as e:                                                   # noqa: BLE001  report and continue
        return "no key", f"{type(e).__name__}: {e}"
    bound = row["paper"].strip()[:1] if row["paper"].strip()[:1] in "<>~" else ""
    p, dec = parse_paper(row["paper"].strip().lstrip("<>~"))
    if p is None: return ("match", str(v)) if str(v).strip() == row["paper"].strip() else ("differ", str(v))
    try: x = float(str(v).replace(",", "").replace("\u2212", "-").strip("*% ")) * float(row.get("scale") or 1)
    except ValueError: return "differ", str(v)
    if bound == "~":                                                          # "about": half a unit of the last non-zero printed digit
        t = row["paper"].strip().lstrip("~").replace(",", "").rstrip("%"); z = len(t) - len(t.rstrip("0")) if "." not in t else 0
        return ("match" if abs(x - p) <= 0.5 * 10 ** (z if z else -dec) + 1e-9 else "differ"), f"{x:.6g}"
    if bound: return ("match" if (x < p if bound == "<" else x > p) else "differ"), f"{x:.6g}"
    return ("match" if abs(x - p) <= 0.5 * 10 ** -dec + 1e-9 else "differ"), f"{x:.6g}"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--csv", default=os.path.join(RP.REPO, "paper", "numbers.csv")); ap.add_argument("--only", default="")
    ap.add_argument("-v", action="store_true", help="print matching rows too"); a = ap.parse_args()
    rows = [r for r in csv.DictReader(open(a.csv, encoding="utf-8")) if r["id"].startswith(a.only)]
    tot = {}
    for r in rows:
        st, got = check(r); key = f"{r['kind']} {st}"; tot[key] = tot.get(key, 0) + 1
        if a.v or st not in ("match", "external"): print(f"{st:8s} {r['id']:12s} {r['where'][:40]:40s} paper {r['paper']:>10s}  got {got}")
    print(f"{len(rows)} numbers: " + ", ".join(f"{k} {v}" for k, v in sorted(tot.items())))


if __name__ == "__main__":
    main()
