"""
VAEP (Valuing Actions by Estimating Probabilities) pipeline — K-League / J-League

[Paper] Decroos et al., "Actions Speak Louder than Goals" (KDD 2019)
      https://dl.acm.org/doi/10.1145/3292500.3330758

[Overview]
  XGBoost learns how much each action in soccer (pass, shot, dribble, ...) changes the
  probability of 'scoring / conceding within 10 seconds', and this is turned into per-player contributions.

[K-League pipeline]
  Bepro raw JSON
    → BeproLoader (lib/datatools/loaders/bepro.py)
    → SPADL conversion (standard action format)
    → XGBoost features / labels
    → Leave-One-Season-Out OOF training
    → VAEP values (offensive / defensive / total)

[J-League pipeline]
  StatsBomb flat JSON (Statsbomb_J1_League.json, sb_matches.json)
    → flat → nested (StatsBomb event format)
    → SPADL conversion (lib/datatools/representation/spadl/statsbomb.py)
    → VAEP prediction with the model trained on all K-League data (cross-league application)
    → VAEP values
"""

import sys
import os, json
import warnings
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import roc_auc_score
from tqdm import tqdm

warnings.filterwarnings("ignore", category=FutureWarning)

# ---------------------------------------------------------------------------
# Add lib/ to sys.path so that the bundled library can be imported.
# The path is computed from __file__ so that lib/ is found wherever this file is run from.
# ---------------------------------------------------------------------------
_LIB = Path(__file__).parent / "lib"
if str(_LIB) not in sys.path:
    sys.path.insert(0, str(_LIB))

# Loader and SPADL conversion functions
from datatools.loaders.bepro import BeproLoader
from datatools.representation.spadl.bepro import convert_to_actions as bepro_convert_to_actions
from datatools.representation.spadl.statsbomb import convert_to_actions as sb_convert_to_actions
import datatools.representation.spadl as spadl
import datatools.vaep.spadl.features as fs   # VAEP feature functions
import datatools.vaep.spadl.labels as lab    # VAEP label functions

# ---------------------------------------------------------------------------
# VAEP feature functions (the 16 defaults of the socceraction paper)
#
# Each function maps a "game state" (current + previous N actions) to a feature DataFrame.
# Joined side by side with pd.concat they form the model input matrix X.
#
# e.g. fs.startlocation → 2 columns of (x, y) coordinates
#      fs.actiontype_onehot → action type as a one-hot vector
#      fs.goalscore → current score (2 columns: goals of the attacking team and of the defending team)
# ---------------------------------------------------------------------------
XFNS = [
    fs.actiontype,        # action type (integer code)
    fs.actiontype_onehot, # action type (one-hot vector)
    fs.bodypart,          # body part (foot/head etc., integer code)
    fs.bodypart_onehot,   # body part (one-hot)
    fs.result,            # action success/failure (integer code)
    fs.result_onehot,     # action result (one-hot)
    fs.goalscore,         # current score (attacking team, defending team)
    fs.startlocation,     # start coordinates (x, y)
    fs.endlocation,       # end coordinates (x, y)
    fs.movement,          # movement vector (dx, dy)
    fs.space_delta,       # change in space occupation (threat-space delta)
    fs.startpolar,        # polar coordinates of the start (distance and angle to goal)
    fs.endpolar,          # polar coordinates of the end
    fs.team,              # whether consecutive actions are by the same team
    fs.time_delta,        # time since the previous action (s)
    fs.speed,             # ball speed (estimated, m/s)
]

# Number of previous actions used to build a game state.
# Features are built from the context of 4 actions: the current one + the 3 before it.
NB_PREV_ACTIONS = 3


# ===========================================================================
# Data loading
# ===========================================================================

def build_loader(raw_data_dir: Path) -> BeproLoader:
    """
    Create a loader object that reads the Bepro raw JSON data.

    Parameters
    ----------
    raw_data_dir : Path
        Path of the raw-data/ folder.
        Layout: {competition}/{season}/match/{game_id}/event_data.json etc.

    Returns
    -------
    BeproLoader
        Data loader on the local file system.
    """
    return BeproLoader(getter="local", root=raw_data_dir)


def load_all_games(
    loader: BeproLoader,
    competition_names: list[str] = ("KLEAGUE1", "KLEAGUE2"),
) -> pd.DataFrame:
    """
    Load the match metadata of all seasons of the given competitions.

    BeproLoader organizes the data as a competition/season hierarchy.
    1. Get the list of all competitions
    2. Filter by the wanted competition names (KLEAGUE1, KLEAGUE2)
    3. Collect the matches of each (competition_id, season_id) pair
    4. Add the columns 'season' (year string) and 'competition_name' to the games DataFrame

    Parameters
    ----------
    loader : BeproLoader
    competition_names : list[str]
        Names of the competitions to load. Default: K League 1 and K League 2.

    Returns
    -------
    pd.DataFrame
        Columns: game_id, home_team_id, away_team_id, competition_id,
               season_id, season (year), competition_name
    """
    # Keep only the wanted competitions from the full list
    comps = loader.competitions()
    comps = comps[comps["competition_name"].isin(competition_names)]

    # Stack the match lists of every competition × season pair
    games = pd.concat(
        [loader.games(r.competition_id, r.season_id) for r in comps.itertuples()],
        ignore_index=True,
    )

    # Map (competition_id, season_id) → season year string
    # e.g. (587, 10) → "2024"
    season_map = comps.set_index(["competition_id", "season_id"])["season_name"].to_dict()
    comp_name_map = comps.set_index("competition_id")["competition_name"].to_dict()

    games["season"] = games.apply(
        lambda r: season_map.get((r.competition_id, r.season_id), "?"), axis=1
    )
    games["competition_name"] = games["competition_id"].map(comp_name_map)
    return games


# ===========================================================================
# SPADL conversion
# ===========================================================================

def convert_games_to_spadl(
    loader: BeproLoader,
    games: pd.DataFrame,
    verbose: bool = True,
) -> tuple[pd.DataFrame, dict]:
    """
    Convert the Bepro event data of all K-League matches to the SPADL format.

    SPADL (Soccer Player Action Description Language) is a format that standardizes
    soccer event data into actions. Each action contains:
      - action type (pass, shot, dribble, ...; 20 types)
      - start/end coordinates (standard pitch of 0-105 m × 0-68 m)
      - body part (foot, head, other)
      - result (success/failure)
      - time

    Matches whose conversion fails (incomplete data etc.) are recorded in an error list
    and removed from the returned games DataFrame.

    Parameters
    ----------
    loader : BeproLoader
    games : pd.DataFrame
        Return value of load_all_games().
    verbose : bool
        Whether to print progress.

    Returns
    -------
    tuple[pd.DataFrame, dict]
        - games: DataFrame with only the successfully converted matches
        - actions_dict: {game_id: SPADL actions DataFrame}
    """
    actions_dict: dict[int, pd.DataFrame] = {}
    errors: list[int] = []

    iterator = tqdm(list(games.itertuples()), desc="SPADL 변환") if verbose else games.itertuples()

    for game in iterator:
        try:
            # Load the Bepro event data and sequence data
            events = loader.events(game.game_id)
            seqs = loader.sequences(game.game_id)

            # Bepro events → SPADL actions
            # xy_fidelity_version=2: decimal coordinates (high precision)
            # shot_fidelity_version=2: includes shot details
            acts = bepro_convert_to_actions(
                events, seqs,
                home_team_id=game.home_team_id,
                xy_fidelity_version=2,
                shot_fidelity_version=2,
            )
            actions_dict[game.game_id] = acts

        except Exception as e:
            errors.append(game.game_id)
            if verbose:
                print(f"  ✗ game {game.game_id}: {e}")

    if errors and verbose:
        print(f"변환 실패: {len(errors)}경기")

    # Return without the failed matches
    return games[~games.game_id.isin(errors)].reset_index(drop=True), actions_dict


def load_players_and_teams(loader: BeproLoader, games: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load the player and team information of all matches and remove duplicates.

    The player and team information is part of each match's JSON, so it is requested
    match by match and then stacked. Teams are deduplicated by team_id; player rows are
    all kept (this keeps the record of the same player appearing in several matches).

    Parameters
    ----------
    loader : BeproLoader
    games : pd.DataFrame
        Matches that succeeded in convert_games_to_spadl().

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        - teams_df: team information (team_id, team_name, ...)
        - players_df: player information (player_id, player_name, team_id, ...)
    """
    teams, players = [], []
    for game in tqdm(list(games.itertuples()), desc="선수/팀 로드"):
        try:
            teams.append(loader.teams(game.game_id))
            players.append(loader.players(game.game_id))
        except Exception:
            pass  # skip matches with incomplete data

    teams_df = pd.concat(teams).drop_duplicates(subset="team_id").reset_index(drop=True)
    players_df = pd.concat(players).reset_index(drop=True)
    return teams_df, players_df


# ===========================================================================
# VAEP features / labels
# ===========================================================================

def _add_names(actions: pd.DataFrame) -> pd.DataFrame:
    """
    Add name columns next to the integer code columns of the SPADL actions.

    The enable_categorical option of XGBoost needs string/category types.
    e.g. type_id=1 → type_name="pass",  bodypart_id=0 → bodypart_name="foot"

    Parameters
    ----------
    actions : pd.DataFrame
        Action DataFrame in the SPADL format.

    Returns
    -------
    pd.DataFrame
        DataFrame with added type_name, bodypart_name, result_name columns.
    """
    return spadl.add_names(actions)


def compute_features(actions: pd.DataFrame, home_team_id: int) -> pd.DataFrame:
    """
    Compute the VAEP model input feature matrix from the SPADL actions of one match.

    [Steps]
    1. add_names: integer codes → names
    2. gamestates: group the current action with the previous N actions into a "game state"
       - the number of rows stays the same; each row gets the previous actions as added columns
    3. play_left_to_right: make every team attack from left to right, home or away
       - flipping the coordinates lets the model learn independently of direction
    4. call each function in XFNS and join the feature DataFrames side by side

    Parameters
    ----------
    actions : pd.DataFrame
        SPADL actions of one match.
    home_team_id : int
        Home team ID (used to unify the direction).

    Returns
    -------
    pd.DataFrame
        Rows = number of actions in the match, columns = total output columns of all feature functions.
    """
    named = _add_names(actions)

    # game state: context of the current action + the NB_PREV_ACTIONS actions before it
    gs = fs.gamestates(named, nb_prev_actions=NB_PREV_ACTIONS)

    # Always normalize the attacking direction to left → right (mirror the coordinates)
    gs = fs.play_left_to_right(gs, home_team_id=home_team_id)

    # Join the outputs of all feature functions column-wise into the final feature matrix
    return pd.concat([fn(gs) for fn in XFNS], axis=1)


def compute_labels(actions: pd.DataFrame) -> pd.DataFrame:
    """
    Compute the VAEP model training labels from the SPADL actions of one match.

    [Label definitions]
    - scores_by_seconds:  1 if the team scores within 10 seconds after the action, else 0
    - concedes_by_seconds: 1 if the team concedes within 10 seconds after the action, else 0

    XGBoost binary classifiers trained on these two labels predict the
    'scoring probability' and the 'conceding probability' at each action.

    Parameters
    ----------
    actions : pd.DataFrame
        SPADL actions of one match (before add_names).

    Returns
    -------
    pd.DataFrame
        Columns: scores_by_seconds, concedes_by_seconds
        Values: 0 or 1 (binary labels)
    """
    named = _add_names(actions)
    scores = lab.scores_by_seconds(named)    # scoring label
    concedes = lab.concedes_by_seconds(named)  # conceding label
    return pd.concat([scores, concedes], axis=1)


# ===========================================================================
# OOF (out-of-fold) VAEP training and prediction
# ===========================================================================

def _train_xgb(X_train: pd.DataFrame, y_train: pd.Series) -> xgb.XGBClassifier:
    """
    Train an XGBoost binary classifier for the VAEP probabilities.

    [Why these hyperparameters]
    - n_estimators=100: set conservatively to avoid overfitting
    - max_depth=4: medium complexity; deeper trees overfit noise
    - learning_rate=0.1: a standard learning rate
    - enable_categorical=True: handles the pandas Categorical types of the feature matrix
      (XGBoost handles nominal variables such as the action type directly, without one-hot)

    Parameters
    ----------
    X_train : pd.DataFrame
        Output of compute_features(). Training feature matrix.
    y_train : pd.Series
        One column of compute_labels(). Binary labels (0/1).

    Returns
    -------
    xgb.XGBClassifier
        Trained model. predict_proba() gives the probabilities.
    """
    model = xgb.XGBClassifier(
        n_estimators=100,
        max_depth=4,
        learning_rate=0.1,
        eval_metric="logloss",
        enable_categorical=True,  # direct support for pandas Categorical columns
        random_state=42,
        n_jobs=-1,  # use all CPU cores
    )
    model.fit(X_train, y_train)
    return model


NFOLD_FIRST = 4          # number of within-season folds for the first season


def _fit_fold(feats, labels, action_rows, train_ids, test_ids, tag, all_preds, fold_metrics):
    """One fold: fit the scoring and conceding models on the training matches and predict the probabilities of the test matches."""
    X_train = pd.concat([feats[g] for g in train_ids])
    y_s = pd.concat([labels[g]["scores_by_seconds"] for g in train_ids])
    y_c = pd.concat([labels[g]["concedes_by_seconds"] for g in train_ids])
    X_test = pd.concat([feats[g] for g in test_ids])
    y_s_te = pd.concat([labels[g]["scores_by_seconds"] for g in test_ids])
    y_c_te = pd.concat([labels[g]["concedes_by_seconds"] for g in test_ids])
    print(f"\n[fold {tag}] train={len(train_ids)}경기, test={len(test_ids)}경기", flush=True)
    m_s = _train_xgb(X_train, y_s); m_c = _train_xgb(X_train, y_c)
    p_s = m_s.predict_proba(X_test)[:, 1]; p_c = m_c.predict_proba(X_test)[:, 1]
    auc_s = roc_auc_score(y_s_te, p_s); auc_c = roc_auc_score(y_c_te, p_c)
    print(f"  AUC scores: {auc_s:.4f}, AUC concedes: {auc_c:.4f}", flush=True)
    fold_metrics.append({"season": tag, "auc_scores": auc_s, "auc_concedes": auc_c, "n_test": len(test_ids)})
    ta = pd.concat([action_rows[g] for g in test_ids]).reset_index(drop=True)
    ta["p_scores"] = p_s; ta["p_concedes"] = p_c
    all_preds.append(ta)


def run_oof_vaep(
    games: pd.DataFrame,
    actions_dict: dict,
    output_dir: Path,
    seasons: Optional[list] = None,
) -> pd.DataFrame:
    """
    Compute unbiased VAEP values for all seasons with Leave-One-Season-Out OOF.

    [Why OOF is needed]
    A model that is trained on a season and then predicts the same season reflects
    the patterns it has learned and is 'optimistically biased'. OOF uses each season in turn
    as the test set and predicts it with a model trained only on the other seasons, so the
    evaluation is fair across all seasons.

    [Steps of each fold]
    1. Split: this season = test set, other seasons = training set
    2. Train an XGBoost scoring model and conceding model on the training set
    3. Apply both models to the test set → P(score), P(concede) per action
    4. Record the AUC (checks model quality)
    5. Store the predictions → turned into VAEP values in the next step

    [Overall result]
    Joining the predictions of all folds gives unbiased VAEP over all seasons.
    Saved to vaep_oof.parquet at the end.

    Parameters
    ----------
    games : pd.DataFrame
        Contains the columns game_id, season, home_team_id.
    actions_dict : dict
        {game_id: SPADL DataFrame}, the return value of convert_games_to_spadl().
    output_dir : Path
        Folder for the output files.
    seasons : list, optional
        Seasons used as folds. If None, taken from games.

    Returns
    -------
    pd.DataFrame
        Columns: game_id, action_id, player_id, team_id, ...
              p_scores, p_concedes, offensive_value, defensive_value, vaep_value
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    if seasons is None:
        seasons = sorted(games["season"].unique())

    # -----------------------------------------------------------------------
    # Precompute all features/labels (once, before the OOF loop)
    # Storing the features and labels of each match in a dict keyed by game_id
    # lets each fold split them quickly with pd.concat instead of recomputing them.
    # -----------------------------------------------------------------------
    print("Feature/label 계산 중...")
    feats: dict[int, pd.DataFrame] = {}      # {game_id: feature DataFrame}
    labels: dict[int, pd.DataFrame] = {}     # {game_id: label DataFrame}
    action_rows: dict[int, pd.DataFrame] = {} # {game_id: raw action meta DataFrame}

    for game in tqdm(list(games.itertuples()), desc="Feature 계산"):
        gid = game.game_id
        if gid not in actions_dict:
            continue
        acts = actions_dict[gid]
        try:
            feats[gid] = compute_features(acts, game.home_team_id)
            labels[gid] = compute_labels(acts)
            # Keep only the meta columns needed to assign the VAEP values (saves memory)
            action_rows[gid] = acts[
                ["game_id", "action_id", "period_id", "time_seconds",
                 "team_id", "player_id", "type_id", "result_id"]
            ].copy()
        except Exception as e:
            print(f"  ✗ feature {gid}: {e}")

    # -----------------------------------------------------------------------
    # OOF loop: repeat the train/test split for each season
    # -----------------------------------------------------------------------
    all_preds: list[pd.DataFrame] = []
    fold_metrics: list[dict] = []

    # FORWARD=1 (default): action values are also trained **only on data from before that season**.
    # With Leave-One-Season-Out the 2024 VAEP would be built after seeing 2025 and 2026:
    # leakage on the input side rather than the label side, but still a breach of the protocol. The earliest
    # season has no earlier season, so it uses match-level K-fold within that season only (it still never sees the future).
    FORWARD = os.environ.get("VAEP_FORWARD", "1") == "1"
    print(f"학습 분할: {'전방 전용 (시즌 s 는 s 이전만)' if FORWARD else 'Leave-One-Season-Out'}", flush=True)

    for season in seasons:
        test_ids = set(games[games["season"] == season]["game_id"]) & set(feats.keys())
        if FORWARD:
            train_ids = set(games[games["season"] < season]["game_id"]) & set(feats.keys())
        else:
            train_ids = set(games[games["season"] != season]["game_id"]) & set(feats.keys())

        if not test_ids:
            print(f"  [skip] season {season}: test=0"); continue

        if FORWARD and not train_ids:
            # First season: within-season folds by match (there is no earlier season)
            print(f"\n[fold {season}] 앞선 시즌 없음 → 시즌 내부 {NFOLD_FIRST}폴드", flush=True)
            gl = sorted(test_ids); rng = np.random.default_rng(0); rng.shuffle(gl)
            for k in range(NFOLD_FIRST):
                te = set(gl[k::NFOLD_FIRST]); tr = set(gl) - te
                if not te or not tr: continue
                _fit_fold(feats, labels, action_rows, tr, te, f"{season}-{k}", all_preds, fold_metrics)
            continue
        if not train_ids:
            print(f"  [skip] season {season}: train=0"); continue

        # Join the train/test feature and label matrices
        _fit_fold(feats, labels, action_rows, train_ids, test_ids, season, all_preds, fold_metrics)

    # -----------------------------------------------------------------------
    # Join the predictions of all folds, compute the VAEP values and save them
    # -----------------------------------------------------------------------
    print("\nVAEP 값 계산 중...")
    combined = pd.concat(all_preds, ignore_index=True)
    combined = _compute_vaep_values(combined)

    combined.to_parquet(output_dir / "vaep_oof.parquet", index=False)
    with open(output_dir / "vaep_oof_metrics.json", "w") as f:
        metrics = {
            "folds": fold_metrics,
            "mean_auc_scores": np.mean([m["auc_scores"] for m in fold_metrics]),
            "mean_auc_concedes": np.mean([m["auc_concedes"] for m in fold_metrics]),
        }
        json.dump(metrics, f, indent=2)

    print(f"\n✓ 완료: {len(combined):,}개 액션 VAEP 계산됨")
    print(f"  Mean AUC scores:   {metrics['mean_auc_scores']:.4f}")
    print(f"  Mean AUC concedes: {metrics['mean_auc_concedes']:.4f}")
    return combined


_SHOT_TYPES = {11, 12, 13}      # SPADL: shot, shot_penalty, shot_freekick
_RESULT_OWNGOAL = 3
# Dead-ball restarts: actions that restart play after the ball left the pitch or play stopped for a foul.
#   2 throw_in / 3 fk_crossed / 4 fk_short / 5 corner_crossed
#   6 corner_short / 12 shot_penalty / 13 shot_freekick / 22 goalkick
# The game state at this point does not continue the previous in-play state. Setting the value
# to 0, however, would also erase the value of a 'well-delivered corner', so the baseline is
# *the base value of the dead-ball situation itself*: the mean probability per (type × start zone). This way
#   · the player taking the restart does not receive the value of a situation they did not create
#     (an opponent attack that was cleared),
#   · and only the quality of the delivery (was it played well into the danger area) becomes their value.
_RESTART_TYPES = {2, 3, 4, 5, 6, 12, 13, 22}
_RESTART_ZX, _RESTART_ZY = 6, 3      # baseline grid (6 along x × 3 along y)


def _restart_baseline(df: pd.DataFrame) -> pd.DataFrame:
    """Baseline probability of dead-ball restart actions: the mean per (type × start zone).

    It does not depend on the previous in-play action, so the value of a dangerous opponent
    attack that ended in a dead ball is not wrongly credited to the player taking the restart.
    """
    m = df["type_id"].isin(_RESTART_TYPES)
    out = pd.DataFrame(index=df.index, columns=["b_scores", "b_concedes"],
                       dtype=float)
    if not m.any():
        return out
    if "start_x" not in df.columns or "start_y" not in df.columns:
        # Without coordinates the baseline uses the type only (less precise but safe)
        key = df.loc[m, "type_id"].astype(int)
        for col, src in (("b_scores", "p_scores"), ("b_concedes", "p_concedes")):
            out.loc[m, col] = df.loc[m, src].groupby(key).transform("mean").values
        return out
    sx = df.loc[m, "start_x"].fillna(105.0 / 2)
    sy = df.loc[m, "start_y"].fillna(68.0 / 2)
    zx = np.clip((sx / 105.0 * _RESTART_ZX).astype(int), 0, _RESTART_ZX - 1)
    zy = np.clip((sy / 68.0 * _RESTART_ZY).astype(int), 0, _RESTART_ZY - 1)
    key = df.loc[m, "type_id"].astype(int) * 100 + zx * 10 + zy
    for col, src in (("b_scores", "p_scores"), ("b_concedes", "p_concedes")):
        out.loc[m, col] = df.loc[m, src].groupby(key).transform("mean").values
    return out


def _compute_vaep_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Turn the predicted probabilities (p_scores, p_concedes) into VAEP values.

    [Formula of the socceraction paper]
    For the change of game state S_{a-1} → S_a caused by action a:

      V_off(a) = P_score(S_a)   − P_score(S_{a-1})
                 ← how much the scoring probability went up

      V_def(a) = P_concede(S_{a-1}) − P_concede(S_a)
                 ← how much the conceding probability went down

      V(a)     = V_off(a) + V_def(a)
                 ← sum of the offensive and defensive contributions

    Examples:
      - shot right before a goal: scoring probability 0.01→0.60 → V_off = +0.59 (very high)
      - unforced bad pass: conceding probability 0.01→0.15 → V_def = -0.14 (negative)
      - ordinary square pass: tiny change in probability → V ≈ 0

    [Implementation note]
    shift() must be applied separately within each match (game_id).
    Shifting the whole DataFrame across match boundaries would make the prev of a
    match's first action the last action of the previous match.

    Parameters
    ----------
    df : pd.DataFrame
        Contains the columns p_scores, p_concedes. Several matches mixed together.

    Returns
    -------
    pd.DataFrame
        With added offensive_value, defensive_value, vaep_value columns.
    """
    baseline = _restart_baseline(df)
    parts = []
    for gid, gdf in df.groupby("game_id"):
        base = baseline.loc[gdf.index]
        # Sort by time within the match (by half, then time)
        _order = gdf.sort_values(["period_id", "time_seconds"]).index
        base = base.loc[_order].reset_index(drop=True)
        gdf = gdf.loc[_order].reset_index(drop=True)

        # 'Previous' probability of each action: shift(1) moves the values one row down
        # The first action of a match has no previous one, so fill with 0 (kick-off state = probability 0)
        prev_p_scores = gdf["p_scores"].shift(1).fillna(0)
        prev_p_concedes = gdf["p_concedes"].shift(1).fillna(0)

        # [Possession-change correction, as in the socceraction formula]
        # If the previous action is by the other team, that team's P(scores) = the current team's P(concedes)
        # (same game state, opposite point of view), so the previous probabilities must be swapped.
        # Without this, defensive actions that win the ball (tackle, interception, clearance) always
        # sit at a change of possession and get a wrongly negative defensive_value.
        same_team = (gdf["team_id"] == gdf["team_id"].shift(1)).fillna(False)
        prev_off = prev_p_scores.where(same_team, prev_p_concedes)
        prev_def = prev_p_concedes.where(same_team, prev_p_scores)

        # [Game-state break correction]
        # A goal or a period boundary starts a new game state, so the previous state must not be carried over.
        # Without this, prev_def = prev_p_scores ≈ 1.0 at the kick-off right after a goal, and
        # **the team that conceded gets defensive_value +1.0 for every goal**. Measured: 87% of the total
        # defensive_value came from actions right after goals; as a result the defensive_value of the losing team
        # exactly cancelled the offensive_value of the winning team, and the team total VAEP
        # difference was uncorrelated with the goal difference (r=+0.07).
        is_goal = (gdf["type_id"].isin(_SHOT_TYPES) & (gdf["result_id"] == 1)) \
            | (gdf["result_id"] == _RESULT_OWNGOAL)
        # Goal or period boundary: full break → value 0
        hard = (is_goal.shift(1).fillna(False)
                | (gdf["period_id"] != gdf["period_id"].shift(1)).fillna(True))
        prev_off = prev_off.where(~hard, gdf["p_scores"])
        prev_def = prev_def.where(~hard, gdf["p_concedes"])
        # Dead-ball restart: the base value of the situation is the reference instead of the previous in-play state
        rs = gdf["type_id"].isin(_RESTART_TYPES)
        prev_off = prev_off.where(~rs, base["b_scores"])
        prev_def = prev_def.where(~rs, base["b_concedes"])

        gdf["offensive_value"] = gdf["p_scores"] - prev_off
        gdf["defensive_value"] = prev_def - gdf["p_concedes"]
        gdf["vaep_value"] = gdf["offensive_value"] + gdf["defensive_value"]
        parts.append(gdf)

    return pd.concat(parts, ignore_index=True)


# ===========================================================================
# J-League data loading and SPADL conversion
# ===========================================================================

# Action prefixes handled when _build_extra builds the nested per-event dict from the StatsBomb flat JSON.
# Dot-notation columns that start with one of these prefixes go into that dict.
# e.g. "pass.outcome.name" → nested["pass"]["outcome"]["name"]
_SB_ACTION_PREFIXES = {
    "pass", "carry", "dribble", "duel", "clearance", "shot",
    "goalkeeper", "foul_committed", "foul_won", "ball_recovery",
    "ball_receipt", "interception", "substitution", "injury_stoppage",
    "50_50", "miscontrol", "block", "bad_behaviour", "player_off", "tactics",
}

# Rename StatsBomb flat columns → output columns of StatsBombLoader.events()
_SB_RENAME = {
    "id":                        "event_id",
    "match_id":                  "game_id",
    "period":                    "period_id",
    "type.id":                   "type_id",
    "type.name":                 "type_name",
    "possession_team.id":        "possession_team_id",
    "possession_team.name":      "possession_team_name",
    "play_pattern.id":           "play_pattern_id",
    "play_pattern.name":         "play_pattern_name",
    "team.id":                   "team_id",
    "team.name":                 "team_name",
    "player.id":                 "player_id",
    "player.name":               "player_name",
    "position.id":               "position_id",
    "position.name":             "position_name",
}


def load_jleague_games(raw_data_dir: Path) -> pd.DataFrame:
    """
    Load the J-League 2024 match metadata.

    The StatsBomb J1 League data stores the information of all matches in one file,
    sb_matches.json, in flat form (dot-notation columns).
    This function returns it with the standard column names of the VAEP pipeline.

    Parameters
    ----------
    raw_data_dir : Path
        Path of the raw-data/ folder. It must contain a J-league1/ folder.

    Returns
    -------
    pd.DataFrame
        Columns: game_id, home_team_id, away_team_id, season, competition_name
    """
    path = raw_data_dir / "J-league1" / "sb_matches.json"
    matches = pd.read_json(path)
    matches = matches.rename(columns={
        "match_id":                     "game_id",
        "home_team.home_team_id":       "home_team_id",
        "home_team.home_team_name":     "home_team_name",
        "away_team.away_team_id":       "away_team_id",
        "away_team.away_team_name":     "away_team_name",
        "season.season_name":           "season",
        "competition.competition_name": "competition_name",
    })
    matches["season"] = matches["season"].astype(str)
    return matches[["game_id", "home_team_id", "home_team_name",
                    "away_team_id", "away_team_name", "season", "competition_name"]]


def _build_extra(row: pd.Series) -> dict:
    """
    Restore the nested per-event dict of a StatsBomb event from the flat dot-notation columns.

    StatsBombLoader.events() parses the nested JSON and stores the per-action details
    in a dict column. The J-League data, however, is already flattened
    (e.g. "pass.outcome.name", "shot.body_part.name"), so the columns must be split at
    the dots and rebuilt into nested dicts for the StatsBomb SPADL conversion
    to work correctly.

    Examples:
      "pass.outcome.name" = "Complete"
        → nested["pass"]["outcome"]["name"] = "Complete"
      "shot.body_part.id" = 40
        → nested["shot"]["body_part"]["id"] = 40

    Parameters
    ----------
    row : pd.Series
        One row of the flat events DataFrame.

    Returns
    -------
    dict
        The same nested structure as the dict column of per-action details in the StatsBombLoader.events() output.
    """
    extra: dict = {}
    for col, val in row.items():
        # Columns without a dot (type.id, period, ...) are not included
        if "." not in str(col):
            continue
        # Only columns whose prefix is in _SB_ACTION_PREFIXES are kept
        prefix = col.split(".")[0]
        if prefix not in _SB_ACTION_PREFIXES:
            continue
        # Skip None / NaN / empty lists
        # pd.read_json turns JSON null into None (object) or float NaN depending on the column type
        if val is None:
            continue
        if isinstance(val, float) and pd.isna(val):
            continue
        if isinstance(val, list) and len(val) == 0:
            continue
        # Create nested dicts along the dot path
        parts = col.split(".")
        d = extra
        for k in parts[:-1]:
            d = d.setdefault(k, {})
        d[parts[-1]] = val
    return extra


def _flat_to_sb_events(flat_events: pd.DataFrame, game_id: int) -> pd.DataFrame:
    """
    Convert flat StatsBomb JSON rows to the output format of StatsBombLoader.events().

    The StatsBomb SPADL conversion function (sb_convert_to_actions) expects the standard
    column structure returned by StatsBombLoader. This function converts the flat J-League
    events to that format:
      1. rename columns (type.id → type_id etc.)
      2. convert timestamp to timedelta
      3. restore the nested per-event dict (calls _build_extra)

    Parameters
    ----------
    flat_events : pd.DataFrame
        Full load of Statsbomb_J1_League.json.
    game_id : int
        ID of the match to process.

    Returns
    -------
    pd.DataFrame
        The same column structure as StatsBombLoader.events().
    """
    # Keep only this match, then normalize the column names
    e = flat_events[flat_events["match_id"] == game_id].copy()
    e = e.rename(columns=_SB_RENAME)

    # Convert timestamp to timedelta (required inside convert_to_actions)
    e["timestamp"] = pd.to_timedelta(e["timestamp"])

    # related_events: NaN → empty list
    e["related_events"] = e["related_events"].apply(
        lambda d: d if isinstance(d, list) else []
    )

    # Normalize the bool columns
    e["under_pressure"] = e["under_pressure"].fillna(False).astype(bool)
    if "counterpress" not in e.columns:
        e["counterpress"] = False
    e["counterpress"] = e["counterpress"].fillna(False).astype(bool)

    # Clean location: invalid coordinates from JSON parsing (e.g. ['null']) → None
    # A valid coordinate is a list of length 2 of the form [float, float].
    def _clean_loc(v):
        if isinstance(v, list) and len(v) == 2:
            try:
                float(v[0]); float(v[1])
                return v
            except (TypeError, ValueError):
                pass
        return None
    e["location"] = e["location"].apply(_clean_loc)

    # Restore the nested per-event dict (per row: dot-notation columns → nested dict)
    e["extra"] = e.apply(_build_extra, axis=1)

    return e


def load_jleague_events(raw_data_dir: Path) -> pd.DataFrame:
    """
    Load the events of all J-League 2024 matches from a single flat JSON file.

    The StatsBomb J1 League events are not split into files per match;
    all matches (380 matches, ~1.25 million rows) are stored in one JSON file.
    convert_jleague_to_spadl() groups this DataFrame by game_id.

    Parameters
    ----------
    raw_data_dir : Path

    Returns
    -------
    pd.DataFrame
        ~1,257,772 rows; the match_id column identifies the match.
    """
    path = raw_data_dir / "J-league1" / "Statsbomb_J1_League.json"
    print(f"J-League 이벤트 로딩 중: {path}")
    # convert_dates=False: the 'timestamp' column has the form "00:00:00.000" (time within the match),
    # so pandas must not parse it as a date.
    return pd.read_json(path, convert_dates=False)


def convert_jleague_to_spadl(
    games: pd.DataFrame,
    all_events: pd.DataFrame,
    verbose: bool = True,
) -> tuple[pd.DataFrame, dict]:
    """
    Convert J-League match events to the SPADL format.

    [Steps]
    1. Group the flat events by match ID (grouped in advance for speed)
    2. For each match, restore the StatsBomb format with _flat_to_sb_events()
    3. Call sb_convert_to_actions() (the StatsBomb SPADL conversion)
    4. Remove matches whose conversion failed from games

    It has the same return format as convert_games_to_spadl() for the K-League,
    so compute_features / compute_labels can be reused as they are.

    Parameters
    ----------
    games : pd.DataFrame
        Return value of load_jleague_games().
    all_events : pd.DataFrame
        Return value of load_jleague_events() (flat events of all matches).
    verbose : bool

    Returns
    -------
    tuple[pd.DataFrame, dict]
        - games: DataFrame with only the successfully converted matches
        - actions_dict: {game_id: SPADL actions DataFrame}
    """
    # Group the flat events by match in advance (avoids repeated filtering in the loop)
    grouped = {gid: grp for gid, grp in all_events.groupby("match_id")}

    # Dummy sequences DataFrame required by the StatsBomb SPADL conversion
    # (the function takes sequences as an argument but does not use it)
    def _dummy_seqs(game_id: int) -> pd.DataFrame:
        return pd.DataFrame({
            "game_id":   [game_id, game_id],
            "period_id": [1, 2],
            "team_id":   [float("nan"), float("nan")],
            "start_time": [float("nan"), float("nan")],
            "end_time":   [float("nan"), float("nan")],
            "event_ids":  [[], []],
        })

    actions_dict: dict[int, pd.DataFrame] = {}
    errors: list[int] = []
    iterator = tqdm(list(games.itertuples()), desc="J-League SPADL 변환") if verbose else games.itertuples()

    for game in iterator:
        gid = game.game_id
        if gid not in grouped:
            errors.append(gid)
            continue
        try:
            events = _flat_to_sb_events(grouped[gid], gid)
            acts = sb_convert_to_actions(
                events,
                _dummy_seqs(gid),
                home_team_id=game.home_team_id,
                xy_fidelity_version=2,
                shot_fidelity_version=2,
            )
            actions_dict[gid] = acts
        except Exception as e:
            errors.append(gid)
            if verbose:
                print(f"  ✗ game {gid}: {e}")

    if errors and verbose:
        print(f"변환 실패: {len(errors)}경기")
    return games[~games.game_id.isin(errors)].reset_index(drop=True), actions_dict


def run_jleague_vaep(
    kleague_games: pd.DataFrame,
    kleague_actions_dict: dict,
    jleague_games: pd.DataFrame,
    jleague_actions_dict: dict,
    output_dir: Path,
) -> pd.DataFrame:
    """
    Train the model on all K-League data and apply VAEP to the J-League.

    [Why cross-league VAEP]
    The J-League data has a single season (2024), so OOF is not possible.
    Instead, all K-League seasons (2021-2025) are the training data, and the J-League
    is treated as the test set for predicting the scoring/conceding probabilities.
    This evaluates the J-League on the K-League scale of "action value".

    [Note] Differences in playing style between the leagues may cause a distribution shift,
    but for league-level comparisons this is an acceptable assumption.

    Parameters
    ----------
    kleague_games : pd.DataFrame
        K-League match meta (contains game_id, home_team_id, season).
    kleague_actions_dict : dict
        {game_id: SPADL DataFrame}, all K-League seasons.
    jleague_games : pd.DataFrame
        J-League match meta.
    jleague_actions_dict : dict
        {game_id: SPADL DataFrame}, J-League 2024.
    output_dir : Path
        Output path.

    Returns
    -------
    pd.DataFrame
        VAEP values per J-League action (with offensive_value, defensive_value, vaep_value).
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    # -----------------------------------------------------------------------
    # Features/labels of all K-League seasons (training data)
    # -----------------------------------------------------------------------
    print("K-League feature/label 계산 중 (학습용)...")
    kl_feats, kl_labels = {}, {}
    for game in tqdm(list(kleague_games.itertuples()), desc="K-League Feature"):
        gid = game.game_id
        if gid not in kleague_actions_dict:
            continue
        acts = kleague_actions_dict[gid]
        try:
            kl_feats[gid] = compute_features(acts, game.home_team_id)
            kl_labels[gid] = compute_labels(acts)
        except Exception as e:
            print(f"  ✗ feature {gid}: {e}")

    X_train = pd.concat(kl_feats.values())
    y_scores_train = pd.concat([v["scores_by_seconds"] for v in kl_labels.values()])
    y_concedes_train = pd.concat([v["concedes_by_seconds"] for v in kl_labels.values()])

    print(f"\nK-League 학습 데이터: {len(X_train):,}개 액션")

    # Train the scoring model and the conceding model
    print("XGBoost 학습 중 (득점 모델)...")
    model_scores = _train_xgb(X_train, y_scores_train)
    print("XGBoost 학습 중 (실점 모델)...")
    model_concedes = _train_xgb(X_train, y_concedes_train)

    # -----------------------------------------------------------------------
    # J-League features and VAEP prediction
    # -----------------------------------------------------------------------
    print("\nJ-League feature 계산 및 VAEP 예측 중...")
    jl_feats, jl_action_rows = {}, {}
    for game in tqdm(list(jleague_games.itertuples()), desc="J-League Feature"):
        gid = game.game_id
        if gid not in jleague_actions_dict:
            continue
        acts = jleague_actions_dict[gid]
        try:
            jl_feats[gid] = compute_features(acts, game.home_team_id)
            jl_action_rows[gid] = acts[
                ["game_id", "action_id", "period_id", "time_seconds",
                 "team_id", "player_id", "type_id", "result_id"]
            ].copy()
        except Exception as e:
            print(f"  ✗ J-League feature {gid}: {e}")

    X_test = pd.concat(jl_feats.values())
    p_scores = model_scores.predict_proba(X_test)[:, 1]
    p_concedes = model_concedes.predict_proba(X_test)[:, 1]

    # Join the predictions with the action meta information
    test_acts = pd.concat(jl_action_rows.values()).reset_index(drop=True)
    test_acts["p_scores"] = p_scores
    test_acts["p_concedes"] = p_concedes

    # Compute the VAEP values (shift per match)
    result = _compute_vaep_values(test_acts)
    result.to_parquet(output_dir / "vaep_jleague.parquet", index=False)

    print(f"\n✓ 완료: {len(result):,}개 J-League 액션 VAEP 계산됨")
    print(f"  VAEP 범위: {result['vaep_value'].min():.4f} ~ {result['vaep_value'].max():.4f}")
    return result
