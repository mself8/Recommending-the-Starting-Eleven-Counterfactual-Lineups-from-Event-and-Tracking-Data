"""DEFCON scoring (flow of main.py in the original DEFCON implementation, which must be obtained from its authors) + saving the credit table before aggregation.

Differences from the original main.py
  - paths and model numbers are arguments. The working directory (CWD) is the run folder that contains saved/.
  - labels are those saved by make_features (actions in tracking gaps removed), and only actions that have a label, a pre-action graph and a post-action graph are kept.
    The original code assumes that these three action sets are equal (otherwise the lengths in estimate_epv do not match).
  - before aggregating with player_scores, the credit table (credits) and the per-action EPV table (epv) are saved.
Outputs: <out>/<match_id>_credits.parquet, _epv.parquet, _components/ (save_components of the original code)
"""
from __future__ import annotations

import repo_paths as RP
import argparse
import json
import os
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "defcon_src"))
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import compact_load  # noqa: E402
compact_load.install()

from datatools.defcon import DEFCON  # noqa: E402
from datatools.event_xg import EventXGModel  # noqa: E402
from datatools.match import Match  # noqa: E402
import bepro_defcon as B  # noqa: E402
from make_features import SUB, league_of, SEASON_OF  # noqa: E402

ROOT = Path(f"{RP.DATA}/pipe/defcon")


def _patch_posterior():
    """Make DEFCON use a copy of the original inference_gnn_posterior whose final column selection is non-strict (reindex).
    The original code assumes that every player in the tracking appears as a defender in some action. When actions in tracking gaps are removed,
    a player who played only in such an interval never appears, and a KeyError follows. Missing columns become NaN and are removed by the dropna right after, so the values are the same."""
    import inspect
    import datatools.defcon as dmod
    import inference as inf
    src = inspect.getsource(inf.inference_gnn_posterior)
    old = 'pd.concat(posteriors)[["index"] + home_players + away_players + ["out"]]'
    new = 'pd.concat(posteriors).reindex(columns=["index"] + home_players + away_players + ["out"])'
    old2 = 'pd.concat(posteriors)[["index"] + home_players + away_players]'
    new2 = 'pd.concat(posteriors).reindex(columns=["index"] + home_players + away_players)'
    assert old in src and old2 in src
    src = src.replace(old, new).replace(old2, new2)
    ns = dict(inf.__dict__)
    exec(compile(src, "<patched inference_gnn_posterior>", "exec"), ns)
    dmod.inference_gnn_posterior = ns["inference_gnn_posterior"]


_patch_posterior()


def build_match(mid: int, root: Path):
    lg = league_of(mid)
    ev, trk, lu, fl, qa, pinfo = B.convert_mem(lg, SEASON_OF[mid], mid)
    m = Match(ev, trk, lu, action_type="all", include_goals=True)
    m.construct_labels(discount_xg=True, gamma=0.9)          # to update intent_id and receiver_id of the actions
    m.labels = torch.load(root / SUB["lab"] / f"{mid}.pt", weights_only=False)
    m.graph_features_0 = torch.load(root / SUB["act"] / f"{mid}.pt", weights_only=False)
    m.graph_features_1 = torch.load(root / SUB["post"] / f"{mid}.pt", weights_only=False)
    m.actions = m.label_post_actions(m.actions)
    idx = m.labels[:, 0].long().numpy()
    ok = [int(i) for i, g0, g1 in zip(idx, m.graph_features_0, m.graph_features_1) if g0 is not None and g1 is not None]
    keep = m.actions.index.isin(ok) & m.actions["end_frame_id"].notna()
    st = dict(match_id=mid, n_actions_all=len(m.actions), n_labels=len(idx), n_scored=int(keep.sum()))
    m.actions = m.actions[keep].copy()
    return m, ev, trk, lu, fl, pinfo, st


def score_match(mid: int, models: dict, out: Path, root: Path, device: str) -> dict:
    t0 = time.time()
    m, ev, trk, lu, fl, pinfo, st = build_match(mid, root)
    xgm = EventXGModel(unblocked=True)
    xgm.train(data_path=str(HERE / "defcon_src" / "data" / "event_xg_train.csv"), verbose=False)
    d = DEFCON(m, shot_success="unblocked", event_xg_model=xgm, device=device,
               select_model_id=models["action_intent"], pass_success_model_id=models["pass_success"],
               shot_block_model_id=models["shot_blocking"], score_model_id=models["outcome_scoring"],
               concede_model_id=models["outcome_conceding"], posterior_model_id=models["failure_receiver"])
    d.estimate_components()
    d.save_components(str(out / "components"))
    d.epv = d.estimate_epv()
    d.credits = d.assign_credits()
    cr = d.credits.copy()
    for c in ("posterior", "team_credit", "option_resp", "weight", "player_credit"):
        cr[c] = pd.to_numeric(cr[c], errors="coerce")
    cr["index"] = cr["index"].astype(int)
    ep = d.epv.copy()
    a = d.actions
    ep["period_id"] = a["period_id"]
    ep["time_ms"] = a["time_ms"]
    ep["frame_id"] = a["frame_id"]
    ep["end_frame_id"] = a["end_frame_id"]
    ep["intent_id"] = a["intent_id"]
    ep["success"] = a["success"]
    ep["offside"] = a["offside"]
    ep["anomaly"] = a["anomaly"]
    ep["end_player_id"] = a["end_player_id"]
    ep["end_type"] = a["end_type"]
    # keep the on-ball share p of the intercepting or blocking player separately (success probability = b1 of that option; for shots 1 − block probability)
    p = []
    for i in ep.index:
        tgt = a.at[i, "intent_id"]
        p.append(float(d.success_probs_0.at[i, tgt]) if isinstance(tgt, str) and tgt in d.success_probs_0.columns and not pd.isna(d.success_probs_0.at[i, tgt]) else np.nan)
    ep["p_target"] = p
    ep["match_id"] = mid
    cr["match_id"] = mid
    # for the tensor: defender position (frame where the action starts; m, in the attacking direction of the opponent = the attacking team), seconds elapsed within the period, player ID
    trk = m.tracking
    fr = cr["index"].map(a["frame_id"]).astype(int).to_numpy()
    xs = np.array([trk.at[f, f"{d}_x"] if f"{d}_x" in trk.columns else np.nan for f, d in zip(fr, cr.defender)], dtype=float)
    ys = np.array([trk.at[f, f"{d}_y"] if f"{d}_y" in trk.columns else np.nan for f, d in zip(fr, cr.defender)], dtype=float)
    att_home = cr["index"].map(a["object_id"]).str.startswith("home").to_numpy()
    cr["def_ax"] = np.where(att_home, xs, B.L - xs)
    cr["def_ay"] = np.where(att_home, ys, B.W - ys)
    cr["period_id"] = cr["index"].map(a["period_id"]).astype(int)
    cr["t_sec"] = (cr["index"].map(a["time_ms"]) - 2_700_000 * (cr.period_id - 1)) / 1000.0
    cr["defender_pid"] = cr.defender.str.split("_").str[1].astype(int)
    cr["actor_pid"] = cr["index"].map(a["object_id"]).str.split("_").str[1].astype(int)
    out.mkdir(parents=True, exist_ok=True)
    cr.to_parquet(out / f"{mid}_credits.parquet")
    ep.to_parquet(out / f"{mid}_epv.parquet")
    st.update(n_credit_rows=len(cr), sec=round(time.time() - t0, 1))
    return st


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="saved/ 가 있는 run 폴더")
    ap.add_argument("--trial", type=int, default=0)
    ap.add_argument("--matches", type=int, nargs="+", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--skip_done", action="store_true")
    a = ap.parse_args()
    os.chdir(a.run)
    T = f"{a.trial:02d}"
    models = {k: f"{k}/{T}" for k in ("action_intent", "pass_success", "shot_blocking", "outcome_scoring", "outcome_conceding", "failure_receiver")}
    out = Path(a.out or Path(a.run) / "scores")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    for mid in a.matches:
        if a.skip_done and (out / f"{mid}_credits.parquet").exists():
            continue
        try:
            st = score_match(mid, models, out, Path(a.root), dev)
        except Exception as e:  # if one match fails, the others still run
            import traceback
            st = dict(match_id=mid, status="error", error=f"{type(e).__name__}: {e}", tb=traceback.format_exc()[-1200:])
        print(json.dumps(st, ensure_ascii=False), flush=True)
