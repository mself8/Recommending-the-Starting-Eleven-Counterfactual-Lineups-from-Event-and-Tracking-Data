"""Recompute the DEFCON values of the two matches whose ball coordinates were corrected (126358 first half, 165462 second half).
The models are not retrained. Original fits: 126358 = 2024 fold 2 (trial 12), 165462 = the 2025 fit (trial 25).
The tracking is read from the corrected copy via the redirect of pipe/fix1119 (code and path constants unchanged). Detections, labels and units use the *_fix1119 folders.
Outputs (existing files are not overwritten): <DATA_ROOT>/pipe/defcon/fix1119/{conv,features,scores,units,cells,deliver}
Usage: fix1119_rerun.py features | score | units | all
"""
import repo_paths as RP
import sys
sys.path.insert(0, f"{RP.REPO}/pipe/fix1119")
import redirect  # noqa: E402  before the other imports
redirect.install()

import json  # noqa: E402
import os  # noqa: E402
from pathlib import Path  # noqa: E402

D = Path(f"{RP.REPO}/pipe/defcon")
sys.path.insert(0, str(D))
MD = Path(f"{RP.DATA}")
FULL = MD / "pipe" / "defcon" / "full"
OUT = MD / "pipe" / "defcon" / "fix1119"
GAMES = {126358: dict(season=2024, league="K-LEAGUE1", fit="f2024_2", trial=12),
         165462: dict(season=2025, league="K-LEAGUE1", fit="s2025", trial=25)}


def features():
    import make_features as MF
    MF.COMPACT = True
    out = []
    for mid in GAMES:
        st = MF.process(mid, OUT / "conv", OUT, force=True)
        print(json.dumps(st), flush=True)
        out.append(st)
    json.dump(out, open(OUT / "features_status.json", "w"), indent=1)


def score():
    import ssac_score as S
    os.chdir(FULL / "run")                                    # where the saved/ folder of the models is
    out = []
    for mid, g in GAMES.items():
        T = f"{g['trial']:02d}"
        models = {k: f"{k}/{T}" for k in ("action_intent", "pass_success", "shot_blocking", "outcome_scoring", "outcome_conceding", "failure_receiver")}
        st = S.score_match(mid, models, OUT / "scores", OUT, "cpu")
        print(json.dumps(st), flush=True)
        out.append(st)
    json.dump(out, open(OUT / "score_status.json", "w"), indent=1)


def units():
    import make_units as MU
    MU.CONTACT = {2024: MD / "pipe" / "detect5_fix1119" / "events_v5", 2025: MD / "pipe" / "detect5_fix1119" / "events_v5",
                  2026: MU.CONTACT[2026]}
    MU.TUNITS = MD / "pipe" / "tensor26_fix1119" / "units"
    MU.TCFG.PHASE_DIR = MD / "pipe" / "labels26_fix1119" / "phase_clear"
    qa = []
    for mid, g in GAMES.items():
        q = MU.build(mid, g["league"], g["season"], OUT, g["fit"], write=True)
        q.update(contact_dir=str(MU.CONTACT[g["season"]]), phase_dir=str(MU.TCFG.PHASE_DIR), tunits=str(MU.TUNITS))
        print(json.dumps(q, default=str)[:600], flush=True)
        qa.append(q)
    with open(OUT / "units_qa.jsonl", "w") as f:
        for q in qa:
            f.write(json.dumps(q, default=str) + "\n")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    stage = sys.argv[1] if len(sys.argv) > 1 else "all"
    if stage in ("features", "all"):
        features()
    if stage in ("score", "all"):
        score()
    if stage in ("units", "all"):
        units()
