"""Build the links that let the recommendation code use the player auxiliary model (A_aux, B_aux of aux_tag.SRC). Only new folders are made;
the existing folders are only read.
1) model_data/pipe/model/points_v3_auxroot/{A,B}_aux: result.json, run.log, splits.json and pred_test.parquet are links; seed{0..4}.pt are
   copies without the auxiliary-head keys (ax_c, ax_g, ax_w), because scorer.Tail loads them strictly.
   The other runs (*_notrk, *_home) and root are links to the existing points_v3.
2) model_data/pipe/recommend_aux: cases, grid, nationality and formation are links to the existing recommend folder; tokens, units, logs and
   rec_aux are new folders (only tokens/meta.parquet is a link).
Run: python3 make_links.py
"""
import os

import torch

from aux_tag import ABL, MOD, NEWR, OLDM, OLDR, SRC, TAG
from aux_tag import ROOT_ as AUXROOT

def link(src, dst):
    if not (dst.exists() or dst.is_symlink()): os.symlink(src, dst)


AUXROOT.mkdir(exist_ok=True)
for t in ("A", "B"):
    d = AUXROOT / f"{t}_aux"; d.mkdir(exist_ok=True); s = SRC / f"{t}_aux"
    for f in ("result.json", "run.log", "splits.json", "pred_test.parquet", "root.txt"): link(s / f, d / f)
    for k in range(5):
        out = d / f"seed{k}.pt"
        if out.exists(): continue
        sd = torch.load(s / f"seed{k}.pt", map_location="cpu"); ax = sorted(x for x in sd if x.startswith("ax_")); assert ax == ["ax_c", "ax_g", "ax_w"], ax
        torch.save({a: b for a, b in sd.items() if not a.startswith("ax_")}, out)
    for k in range(5):                                                    # the remaining keys must be exactly those of the original
        a, b = torch.load(s / f"seed{k}.pt", map_location="cpu"), torch.load(d / f"seed{k}.pt", map_location="cpu"); assert set(a) - set(b) == {"ax_c", "ax_g", "ax_w"} and all(torch.equal(a[x], b[x]) for x in b)
    for m in ("notrk", "home"): link(OLDM / f"{t}_{m}", AUXROOT / f"{t}_{m}")
link(OLDM / "root", AUXROOT / "root")
for x in ("cases", "grid", "nationality", "formation", "orig"):
    link(OLDR / x, NEWR / x) if (NEWR.exists() or not NEWR.mkdir()) else None
for x in ("tokens", "units", "logs", "rec_part", "evalc"): (NEWR / x).mkdir(parents=True, exist_ok=True)
link(OLDR / "tokens" / "meta.parquet", NEWR / "tokens" / "meta.parquet")
print("auxroot:", sorted(p.name for p in AUXROOT.iterdir())); print(f"recommend_{TAG}:", sorted(p.name for p in NEWR.iterdir()))
# ---------------------------------------------------------------- version without the tracking rows: points_v3_aux_abl/{A,B}_notrk → auxroot/{A,B}_auxnotrk (same treatment)
for t in ("A", "B"):
    if not (ABL / f"{t}_notrk" / "result.json").exists(): print(f"{t}_notrk 아직 없음(나중에 다시 실행)"); continue
    d = AUXROOT / f"{t}_auxnotrk"; d.mkdir(exist_ok=True); s = ABL / f"{t}_notrk"
    for f in ("result.json", "run.log", "splits.json", "pred_test.parquet", "root.txt"): link(s / f, d / f)
    for k in range(5):
        out = d / f"seed{k}.pt"
        if not out.exists():
            sd = torch.load(s / f"seed{k}.pt", map_location="cpu"); torch.save({a: b for a, b in sd.items() if not a.startswith("ax_")}, out)
        a, b = torch.load(s / f"seed{k}.pt", map_location="cpu"), torch.load(d / f"seed{k}.pt", map_location="cpu"); assert set(a) - set(b) == {"ax_c", "ax_g", "ax_w"} and all(torch.equal(a[x], b[x]) for x in b)
if (AUXROOT / "A_auxnotrk").exists(): print("notrk 링크:", sorted(p.name for p in (AUXROOT / "A_auxnotrk").iterdir()))
