"""Converted matches -> DEFCON graph features and labels (calls the graph_feature functions of the original DEFCON implementation unchanged; that implementation must be obtained from its authors).

Differences from the original script (datatools/graph_feature.py __main__)
  - paths: <root>/features/... (the original code fixes data/ajax/features/...)
  - for every match, without a train/test split, it builds the pre- and post-action features, the blocked-action augmentation (for failure_receiver) and the shot augmentation (for shot_blocking).
    This is needed because 2024 uses 5-fold cross-fitting, so the same match is used both for training and for applying.
  - actions that start, are received or end in frames where a tracking gap of more than 1 s was filled (flags.bad_long, missing) are removed from the labels.
Run: python make_features.py --matches 126283 126284 ... [--workers 4]
"""
from __future__ import annotations

import repo_paths as RP
import argparse
import json
import os
import sys
import time
import traceback
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "defcon_src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from datatools.graph_feature import augment_blocked_actions, construct_graph_features  # noqa: E402
from datatools.match import Match  # noqa: E402

ROOT = Path(f"{RP.DATA}/pipe/defcon")
SUB = {
    "act": "features/action_graphs", "lab": "features/action_labels_disc_0.9", "post": "features/post_action_graphs",
    "aug": "features/augmented_graphs", "augl": "features/augmented_labels",
    "shot": "features/augmented_shot_graphs", "shotl": "features/augmented_shot_labels",
}


def load(mid, conv):
    """The conversion is redone in memory (so that the tracking is not written to file). Events, lineup, flags and QA are saved in conv."""
    import bepro_defcon as B
    lg = league_of(mid)
    ev, trk, lu, fl, qa, pinfo = B.convert_mem(lg, SEASON_OF[mid], mid)
    for sub in ("events", "lineup", "flags", "qa"):
        (conv / sub).mkdir(parents=True, exist_ok=True)
    ev.to_parquet(conv / "events" / f"{mid}.parquet")
    lu.to_parquet(conv / "lineup" / f"{mid}.parquet")
    if COMPACT:
        (fl.bad_long | fl.missing).rename("bad").to_frame().to_parquet(conv / "flags" / f"{mid}.parquet")
    else:
        fl.to_parquet(conv / "flags" / f"{mid}.parquet")
    json.dump(dict(qa, pinfo={str(k): v for k, v in pinfo.items()}), open(conv / "qa" / f"{mid}.json", "w"),
              ensure_ascii=False, indent=1, default=float)
    return ev, trk, lu, fl


SEASON_OF: dict = {}


def league_of(mid: int) -> str:
    import bepro_defcon as B
    for lg in ("K-LEAGUE1", "K-LEAGUE2"):
        for s in (2024, 2025, 2026):
            if (B.RAW / lg / str(s) / "match" / str(mid)).exists():
                SEASON_OF[mid] = s
                return lg
    raise FileNotFoundError(mid)


def bad_actions(match: Match, fl: pd.DataFrame) -> set:
    # tracking gaps (filled over more than 1 s, or player missing) + segments without a single live-ball frame (phase_id 0; the original code cannot build graphs for them)
    bad = (fl.bad_long | fl.missing).to_numpy() | (match.tracking["phase_id"].to_numpy() == 0)
    post = match.label_post_actions(match.actions)
    # the original graph function requires all on-pitch players of that segment to have coordinates in both frames (f−1, f) (assert); otherwise the action is removed.
    ok_frame = snapshot_checker(match)

    def incomplete(f):
        return not ok_frame(f)

    out = set()
    for i in post.index:
        for c in ("frame_id", "receive_frame_id", "end_frame_id"):
            f = post.at[i, c]
            if not pd.isna(f) and bad[int(f)]:
                out.add(int(i))
                break
        else:
            for c in ("frame_id", "end_frame_id"):
                f = post.at[i, c]
                if not pd.isna(f) and incomplete(int(f)):
                    out.add(int(i))
                    break
    return out


def snapshot_checker(match: Match):
    """Checks exactly the condition of calculate_event_features in the original code: snapshot = (f−1, f) within the same period, segment = phase_id of the first snapshot row,
    set of players with coordinates in both frames = on-pitch players of that segment (active_players). Otherwise the original code stops with a KeyError or assert."""
    tr = match.tracking
    ph = tr["phase_id"].to_numpy()
    per = tr["period_id"].to_numpy()
    X = {c[:-2]: tr[c].to_numpy() for c in tr.columns if c.endswith("_x") and c.startswith(("home_", "away_")) and "_goal" not in c}
    act = {k: set(match.phases.at[k, "active_players"]) for k in match.phases.index}

    def ok(f):
        rows = [f - 1, f] if f >= 1 and per[f - 1] == per[f] else [f]
        k = ph[rows[0]]
        if k == 0 or k not in act:
            return False
        have = {p_ for p_, v in X.items() if all(not np.isnan(v[r]) for r in rows)}
        return have == act[k]
    return ok


def filter_labels(labels: torch.Tensor, bad: set) -> torch.Tensor:
    keep = torch.tensor([int(i) not in bad for i in labels[:, 0].long().tolist()], dtype=torch.bool)
    return labels[keep]


COMPACT = False


def _save_graphs(obj, path):
    if COMPACT:
        from compact_graphs import pack
        obj = pack(obj)
    torch.save(obj, path)


def process(mid: int, conv: Path, root: Path, force=False) -> dict:
    t0 = time.time()
    done = root / SUB["shotl"] / f"{mid}.pt"
    if done.exists() and not force:
        return dict(match_id=mid, status="skip")
    for k in SUB.values():
        (root / k).mkdir(parents=True, exist_ok=True)
    ev, trk, lu, fl = load(mid, conv)
    st = dict(match_id=mid)

    m = Match(ev, trk, lu, action_type="all", include_goals=True)
    m.labels = m.construct_labels(discount_xg=True, gamma=0.9)
    bad = bad_actions(m, fl)
    n0 = m.labels.shape[0]
    m.labels = filter_labels(m.labels, bad)
    st.update(n_actions=len(m.actions), n_labels_raw=n0, n_labels=int(m.labels.shape[0]), n_bad=len(bad))
    torch.save(m.labels, root / SUB["lab"] / f"{mid}.pt")
    m.graph_features_0 = construct_graph_features(m, extend=True, post_action=False, verbose=False)
    _save_graphs(m.graph_features_0, root / SUB["act"] / f"{mid}.pt")
    m.graph_features_1 = construct_graph_features(m, extend=True, post_action=True, verbose=False)
    _save_graphs(m.graph_features_1, root / SUB["post"] / f"{mid}.pt")
    af, al = augment_blocked_actions(m)
    _save_graphs(af, root / SUB["aug"] / f"{mid}.pt")
    torch.save(al, root / SUB["augl"] / f"{mid}.pt")
    st.update(n_aug=int(al.shape[0]))

    s = Match(ev, trk, lu, action_type="shot_augment", include_goals=True)
    s.labels = s.construct_labels(discount_xg=True, gamma=0.9)
    sbad = set()
    badf = (fl.bad_long | fl.missing).to_numpy() | (s.tracking["phase_id"].to_numpy() == 0)   # also remove segments without a live-ball frame
    ok_s = snapshot_checker(s)
    for i in s.actions.index:
        f = s.actions.at[i, "frame_id"]
        if pd.isna(f):
            continue
        f = int(f)
        if badf[f] or not ok_s(f):
            sbad.add(int(i))
    s.labels = filter_labels(s.labels, sbad)
    s.graph_features_0 = construct_graph_features(s, extend=True, post_action=False, verbose=False)
    _save_graphs(s.graph_features_0, root / SUB["shot"] / f"{mid}.pt")
    torch.save(s.labels, done)
    st.update(n_shot_labels=int(s.labels.shape[0]), sec=round(time.time() - t0, 1), status="ok")
    return st


def run_one(args):
    mid, conv, root, force, compact = args
    global COMPACT
    COMPACT = compact
    try:
        return process(mid, Path(conv), Path(root), force)
    except Exception as e:  # if one match fails, the others still run
        return dict(match_id=mid, status="error", error=f"{type(e).__name__}: {e}", tb=traceback.format_exc()[-1500:])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--matches", type=int, nargs="+", required=True)
    ap.add_argument("--conv", default=str(ROOT / "conv"))
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--compact", action="store_true", help="그래프는 노드 특성만(compact_graphs.pack), 플래그는 bad 한 열만")
    ap.add_argument("--log", default=str(ROOT / "logs" / "features.jsonl"))
    a = ap.parse_args()
    Path(a.log).parent.mkdir(parents=True, exist_ok=True)
    jobs = [(m, a.conv, a.root, a.force, a.compact) for m in a.matches]
    torch.set_num_threads(1)
    if a.workers > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(a.workers) as ex:
            for r in ex.map(run_one, jobs):
                print(json.dumps(r, ensure_ascii=False)[:600], flush=True)
                open(a.log, "a").write(json.dumps(r, ensure_ascii=False) + "\n")
    else:
        for j in jobs:
            r = run_one(j)
            print(json.dumps(r, ensure_ascii=False)[:3000], flush=True)
            open(a.log, "a").write(json.dumps(r, ensure_ascii=False) + "\n")
