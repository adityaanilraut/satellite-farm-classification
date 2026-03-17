"""Central configuration for the farm classification pipeline."""

from pathlib import Path

# ── Paths ──────────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = PROJECT_ROOT          # class folders live at project root
METADATA_CSV = DATA_DIR / "metadata.csv"
FEATURES_PKL = DATA_DIR / "features.pkl"
RESULTS_DIR = PROJECT_ROOT / "experiments" / "results"

# ── Class mapping ──────────────────────────────────────────────────────────────
CLASS_NAMES = ["Alfalfa", "Almond", "Uncultivated AG"]
CLASS_TO_IDX = {name: idx for idx, name in enumerate(CLASS_NAMES)}
NUM_CLASSES = len(CLASS_NAMES)

# ── Feature extraction ─────────────────────────────────────────────────────────
BLACK_THRESHOLD = 10          # pixels with all channels <= this are "black" mask
HIST_BINS = 8                 # histogram bins per channel (0-255)
TEXTURE_KERNEL = 3            # local-variance kernel size
NUM_MONTHS = 12               # calendar months Jan-Dec
PERCENTILES = [10, 25, 50, 75, 90]

# Per-image feature count (computed in features.py, kept here for reference):
#   color stats: 3ch × 10 = 30  (mean,std,median,min,max + 5 percentiles)
#   histogram:   3ch × 8  = 24
#   coverage:    1
#   color ratios: 2
#   texture:     3
#   TOTAL = 60
FEATURES_PER_MONTH = 60

# ── Splitting ──────────────────────────────────────────────────────────────────
N_FOLDS = 5
RANDOM_SEED = 42

# ── Baseline models ────────────────────────────────────────────────────────────
RF_N_ESTIMATORS = 500
HISTGBM_MAX_ITER = 300
HISTGBM_MAX_DEPTH = 6
HISTGBM_LEARNING_RATE = 0.05

# ── Sequence models (GRU / 1D-CNN) ────────────────────────────────────────────
SEQ_HIDDEN = 64
SEQ_LAYERS = 1
SEQ_DROPOUT = 0.3
SEQ_LR = 1e-3
SEQ_WEIGHT_DECAY = 1e-4
SEQ_BATCH_SIZE = 64
SEQ_EPOCHS = 150
SEQ_PATIENCE = 15

# ── CNN + GRU (optional) ──────────────────────────────────────────────────────
CNN_IMG_SIZE = 32             # resize target (square, aspect-ratio padded)
CNN_CHANNELS = [16, 32]
CNN_EMBED_DIM = 512           # flattened after adaptive pool 4×4×32
