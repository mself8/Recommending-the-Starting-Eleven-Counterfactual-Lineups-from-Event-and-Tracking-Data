"""Make a copy of the label bundle code (labels_fix). Copies ingest26/labels_main, which built labels26, and changes only the path strings. The changed lines go to code_diff.txt."""
import repo_paths as RP
import subprocess
from pathlib import Path
SRC = Path(f"{RP.REPO}/pipe/ingest26/labels_main"); DST = Path(f"{RP.REPO}/pipe/fix1119/labels_fix")
REPL = [(f'"{RP.DATA}/pipe/labels26"', f'"{RP.DATA}/pipe/labels26_fix1119"'),
        (f'"{RP.REPO}/pipe/ingest26/labels_main"', f'"{RP.REPO}/pipe/fix1119/labels_fix"')]
with open(DST.parent / "code_diff.txt", "w") as log:
    for f in sorted(p.name for p in SRC.glob("*.py")):
        s = open(SRC / f).read(); t = s
        for a, b in REPL: t = t.replace(a, b)
        open(DST / f, "w").write(t)
        log.write(f"### {SRC / f} → {DST / f}\n" + subprocess.run(["diff", str(SRC / f), str(DST / f)], capture_output=True, text=True).stdout + "\n")
print(open(DST.parent / "code_diff.txt").read())
