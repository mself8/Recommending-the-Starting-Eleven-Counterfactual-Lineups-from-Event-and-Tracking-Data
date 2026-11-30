"""Path and hyperparameter constants used across the earlier pipeline.

Editing this one file changes training, evaluation and graph building everywhere.
"""

from pathlib import Path

# ── Directory paths ──────────────────────────────────────────────────────────────
# __file__ = pipe/ingest26/orig/gnn/config.py, so .parent.parent = pipe/ingest26/orig/
GNN_ROOT = Path(__file__).resolve().parent.parent

# K-League raw JSON data (layout KLEAGUE1/{season}/match/{game_id}/)
# Tree of the 2026 adapter (2021-25 are symbolic links, 2026 holds real files). A superset of the old raw-data.
RAW_DATA_DIR = GNN_ROOT / "raw-data-2026"

# Location of the outputs of run_vaep.py
#   - vaep_oof.parquet : VAEP values of all matches (offensive/defensive contribution per action)
#   - games.csv        : match metadata (game_id, home/away_team_id, result, ...)
import os as _os
VAEP_OUTPUT_DIR = Path(_os.environ.get("VAEP_OUTPUT_DIR", str(GNN_ROOT / "vaep" / "output")))   # t2425: only the steps that need the real data of all seasons (VAEP, xG, feature chain) override this with the original path

# Folder of the HeteroData .pt files saved by build_dataset.py
# The 48-D feature graphs go to a separate folder (the old 276-D graphs/ folder is kept)
GRAPHS_DIR = GNN_ROOT / "outputs" / "graphs_48d"

# Folder of the model weights saved whenever training reaches a new best val_loss
CHECKPOINTS_DIR = GNN_ROOT / "outputs" / "checkpoints"

# Folder of the evaluation JSON files (AUC, LogLoss, Brier, ECE, ...)
METRICS_DIR = GNN_ROOT / "outputs" / "metrics"


# ── K-League competition IDs ───────────────────────────────────────────────────────
# Numeric competition_id values used in the Bepro data
K1_COMPETITION_ID = 587   # K League 1 (first division)
K2_COMPETITION_ID = 588   # K League 2 (second division)

# Competitions this pipeline processes (excludes outside data such as the J League)
VALID_COMPETITION_IDS = {K1_COMPETITION_ID, K2_COMPETITION_ID}

# Seasons used (in the 5-fold LOSO split each season is the test set once)
SEASONS = [2021, 2022, 2023, 2024, 2025]


# ── Graph feature dimensions ───────────────────────────────────────────────────────────
# Number of pitch zones (kept in sync with zones.py). ZONES=30 gives a uniform 6×5 grid; the default is 12.
import os as _os
NUM_ZONES = 30 if _os.environ.get("ZONES") == "30" else 12

# Action types defined by the SPADL standard (as in vaep/lib/.../spadl/config.py)
# Each action maps to a type_id from 0 to 22
ACTION_TYPES = [
    "pass",              # 0: pass
    "cross",             # 1: cross
    "throw_in",          # 2: throw-in
    "freekick_crossed",  # 3: crossed free kick
    "freekick_short",    # 4: short free kick
    "corner_crossed",    # 5: crossed corner kick
    "corner_short",      # 6: short corner kick
    "take_on",           # 7: take-on (attempt to dribble past an opponent)
    "foul",              # 8: foul
    "tackle",            # 9: tackle
    "interception",      # 10: interception
    "shot",              # 11: shot
    "shot_penalty",      # 12: penalty kick
    "shot_freekick",     # 13: free-kick shot
    "keeper_save",       # 14: goalkeeper save
    "keeper_claim",      # 15: goalkeeper claim
    "keeper_punch",      # 16: goalkeeper punch
    "keeper_pick_up",    # 17: goalkeeper pick-up
    "clearance",         # 18: clearance
    "bad_touch",         # 19: bad touch (failed ball control)
    "non_action",        # 20: non-action (bookkeeping only)
    "dribble",           # 21: dribble
    "goalkick",          # 22: goal kick
]
NUM_ACTION_TYPES = len(ACTION_TYPES)   # 23

# Node feature dimension: redefined in the action-group section below (48-D)

# Edge feature dimension: 12 slots, one per zone (B-scheme, see zones.py)
# B-scheme: the VAEP of the source player is added to the start zone, the VAEP of the target player to the end zone
EDGE_DIM = NUM_ZONES   # 12


# ── Action groups (feature compression 276-D -> 48-D) ─────────────────────────────────────────
# Sum the 23 action types into 4 semantic groups -> less sparsity
GROUP_MAP: dict[int, list[int]] = {
    0: [0, 1, 2, 3, 4, 5, 6, 22],    # passing/distribution: pass,cross,throw_in,freekick_*,corner_*,goalkick
    1: [11, 12, 13],                   # shooting: shot,shot_penalty,shot_freekick
    2: [8, 9, 10, 14, 15, 16, 18],    # defending: foul,tackle,interception,keeper_*,clearance
    3: [7, 19, 21],                    # ball carrying: take_on,bad_touch,dribble
    # Removed: 17 (keeper_pick_up, 0%), 20 (non_action, 0%), not present in the data
}
NUM_GROUPS = 4

# Node feature dimension: action groups (4) × zones (12) = 48-D  (was 276-D)
NODE_DIM = NUM_GROUPS * NUM_ZONES   # 4 × 12 = 48


# ── GNN hyperparameters ─────────────────────────────────────────────────────────
HIDDEN_CHANNELS = 64   # node embedding dimension
NUM_LAYERS = 2         # number of GNN convolution layers
NUM_HEADS = 4          # number of attention heads
DROPOUT = 0.3          # dropout rate

# Optimizer
LR = 1e-3              # Adam learning rate
WEIGHT_DECAY = 1e-4    # L2 regularization coefficient

# Training control
MAX_EPOCHS = 100       # maximum number of epochs
PATIENCE = 15          # epochs without val_loss improvement before early stopping
BATCH_SIZE = 32        # graphs per batch (passed to the DataLoader)
