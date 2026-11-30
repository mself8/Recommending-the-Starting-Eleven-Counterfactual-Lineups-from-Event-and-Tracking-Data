"""Correct point-mirrored ball coordinates (the affected matches are fixed and kept, not dropped).

The raw data <RAW_ROOT>/new_raw is not modified. Only corrected copies of the tracking files are written to <RAW_ROOT>/new_raw_patches/ball_flip_1119/ (same sub-paths).
  126358 (2024 K League 1) first half (period_order 0), 165462 (2025 K League 1) second half (period_order 1): the ball (player_id 0) coordinates were recorded point-mirrored relative to the player coordinates.
Transform: only the ball rows of that half get x' = 10000 − x, y' = 10000 − y (coordinates are integers on a 0-10000 scale of pitch length and width, so this is a point reflection about the pitch centre). All other rows stay as they are.
Check: non-ball rows and the ball rows of the other half equal the original, and the changed rows are exactly 10000 − original. File columns and format (schema, ZSTD, row groups of 1,048,576) are the same as the original.
Usage: python ball_flip.py write | check
"""
import repo_paths as RP
import hashlib, json, sys
from pathlib import Path
import numpy as np, pyarrow as pa, pyarrow.parquet as pq

RAW = Path(f"{RP.RAW}/new_raw")
PATCH = Path(f"{RP.RAW}/new_raw_patches/ball_flip_1119")
FIX = [("K-LEAGUE1", 2024, 126358, 0), ("K-LEAGUE1", 2025, 165462, 1)]   # (league, season, match, period_order to correct)
REL = lambda lg, s, g: Path(lg) / str(s) / "match" / str(g) / "tracking.parquet"


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""): h.update(b)
    return h.hexdigest()


def flipped(t, per):
    pid = t.column("player_id").to_numpy(); po = t.column("period_order").to_numpy()
    m = (pid == 0) & (po == per)
    cols = {}
    for c in ("x", "y"):
        assert t.column(c).null_count == 0, c
        v = t.column(c).to_numpy().copy(); v[m] = 10000 - v[m]; cols[c] = pa.array(v, pa.int32())
    for c, a in cols.items(): t = t.set_column(t.schema.get_field_index(c), t.schema.field(c), a)
    return t, m


def write():
    out = []
    for lg, s, g, per in FIX:
        src = RAW / REL(lg, s, g); dst = PATCH / REL(lg, s, g)
        assert not dst.exists(), f"이미 있음: {dst}"
        t = pq.read_table(src); t2, m = flipped(t, per)
        dst.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(t2, dst, compression="zstd", row_group_size=1048576)
        out.append(dict(match_id=g, league=lg, season=s, period_order=per, rows=t.num_rows, ball_rows_changed=int(m.sum()),
                        src=str(src), src_md5=md5(src), dst=str(dst), dst_md5=md5(dst)))
        print(out[-1], flush=True)
    json.dump(out, open(PATCH / "manifest.json", "w"), ensure_ascii=False, indent=1)


def check():
    res = []
    for lg, s, g, per in FIX:
        a = pq.read_table(RAW / REL(lg, s, g)); b = pq.read_table(PATCH / REL(lg, s, g))
        assert a.schema.equals(b.schema), "스키마 다름"
        pid = a.column("player_id").to_numpy(); po = a.column("period_order").to_numpy(); m = (pid == 0) & (po == per)
        same_other = {c: bool(a.column(c).equals(b.column(c))) for c in a.column_names if c not in ("x", "y")}
        r = dict(match_id=g, rows=a.num_rows, schema_same=True, other_cols_same=all(same_other.values()))
        for c in ("x", "y"):
            va, vb = a.column(c).to_numpy(), b.column(c).to_numpy()
            r[f"{c}_unchanged_rows_same"] = bool((va[~m] == vb[~m]).all())
            r[f"{c}_changed_rows_exact"] = bool((vb[m] == 10000 - va[m]).all())
        r["changed_rows"] = int(m.sum()); r["changed_rows_all_ball_in_period"] = int(((pid == 0) & (po == per)).sum()) == int(m.sum())
        r["other_period_ball_rows_same"] = bool((a.column("x").to_numpy()[(pid == 0) & (po != per)] == b.column("x").to_numpy()[(pid == 0) & (po != per)]).all())
        rg = pq.ParquetFile(PATCH / REL(lg, s, g)).metadata
        r["row_groups"] = [rg.row_group(i).num_rows for i in range(rg.num_row_groups)]
        res.append(r); print(r, flush=True)
    return res


if __name__ == "__main__":
    {"write": write, "check": check}[sys.argv[1]]()
