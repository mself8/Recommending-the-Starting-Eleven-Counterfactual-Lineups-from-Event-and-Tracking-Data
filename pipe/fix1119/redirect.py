"""Redirect tracking reads (fix1119). Works only inside the process that imports this module (and its child processes).

When the tracking.parquet of one of the two matches in new_raw is read, the corrected copy (same sub-path under <RAW_ROOT>/new_raw_patches/ball_flip_1119/) is read instead.
The code of the other steps and its path constants are not modified (same approach as the in-process path redirect of ingest26).
  - Only the path argument of pyarrow.parquet.read_table, ParquetFile and pandas.read_parquet is replaced. Other files and matches are read as they are.
  - Each redirect writes one line to HITS_LOG (time, process, original path, calling code location), to check that each step read the copy.
Usage: import redirect (before other modules) → redirect.install()
"""
import repo_paths as RP
import os, time, traceback
from pathlib import Path

RAW = Path(f"{RP.RAW}/new_raw")
PATCH = Path(f"{RP.RAW}/new_raw_patches/ball_flip_1119")
RELS = ["K-LEAGUE1/2024/match/126358/tracking.parquet", "K-LEAGUE1/2025/match/165462/tracking.parquet"]
MAP = {os.path.realpath(RAW / r): str(PATCH / r) for r in RELS}
HITS_LOG = os.environ.get("FIX1119_HITS_LOG", f"{RP.DATA}/pipe/fix1119/logs/redirect_hits.log")
_DONE = False


def _caller():
    for fr in reversed(traceback.extract_stack()[:-3]):
        if not any(k in fr.filename for k in ("redirect.py", "/pyarrow/", "/pandas/")):
            return f"{fr.filename}:{fr.lineno}"
    return "?"


def sub(src):
    if isinstance(src, (str, os.PathLike)):
        s = os.path.realpath(os.fspath(src))
        if s in MAP:
            with open(HITS_LOG, "a") as f:
                f.write(f"{time.strftime('%F %T')} pid={os.getpid()} {s} -> {MAP[s]} caller={_caller()}\n")
            return MAP[s]
    return src


def install():
    global _DONE
    if _DONE: return
    import pyarrow.parquet as pq, pandas as pd
    _rt, _pf, _rp = pq.read_table, pq.ParquetFile, pd.read_parquet

    def read_table(source, *a, **k): return _rt(sub(source), *a, **k)

    class ParquetFile(_pf):
        def __init__(self, source, *a, **k): super().__init__(sub(source), *a, **k)

    def read_parquet(path, *a, **k): return _rp(sub(path), *a, **k)

    pq.read_table, pq.ParquetFile, pd.read_parquet = read_table, ParquetFile, read_parquet
    _DONE = True


def hits(since=None):
    if not os.path.exists(HITS_LOG): return []
    return [l.rstrip("\n") for l in open(HITS_LOG) if since is None or l[:19] >= since]
