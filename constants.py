"""
constants.py — Shared constants for the V3 RL Optimal Execution Pipeline.

V3 changes from V2:
- Wall-time episode horizons (W in seconds) replace event-count horizons
- Discrete 11-level action space (shares ∈ {0, 10, ..., 100}) replaces clipped Gaussian
- Reward scaled down 100× (per-step rewards are O($1), policy needs gradients O(0.01))
- Asymmetric dropout retained but the critic dropout moved between layers, not after
- Per-ticker micro-price beta calibration (no more MSFT beta on SPY)
"""
from pathlib import Path
from dataclasses import dataclass, field
from typing import List

# ==========================================
# 1. DIRECTORY STRUCTURE
# ==========================================
BASE_DIR = Path("/local/data/nko930/Thesis")
DATA_DIR = BASE_DIR / "data" / "XNAS-20260415-7MEUQ4XQXX"
PROCESSED_DIR = BASE_DIR / "data" / "Processed_Tensors_V2"  # raw V2 parquets
INDEX_DIR_V3 = BASE_DIR / "models" / "lob_index_v3"          # NEW: BallTree + memmaps
WEIGHTS_DIR_V3 = BASE_DIR / "models" / "referee_weights_v3"  # NEW: per-ticker betas
AGENT_DIR_V3 = BASE_DIR / "models" / "ppo_agents_v3"
RESULTS_DIR = BASE_DIR / "results"
TB_DIR = BASE_DIR / "tensorboard_logs"

for _d in [INDEX_DIR_V3, WEIGHTS_DIR_V3, AGENT_DIR_V3, RESULTS_DIR, TB_DIR]:
    _d.mkdir(parents=True, exist_ok=True)

# ==========================================
# 2. CANONICAL V2 FEATURE COLUMNS (unchanged from V2)
# ==========================================
GEOM_COLS: List[str] = []
for i in range(10):
    GEOM_COLS.extend([
        f"geom_bid_dist_{i:02d}",
        f"geom_bid_weight_{i:02d}",
        f"geom_ask_dist_{i:02d}",
        f"geom_ask_weight_{i:02d}",
    ])

OFI_COLS: List[str] = [f"ofi_z_{i:02d}" for i in range(10)]

AUX_COLS: List[str] = [
    "time_sin", "time_cos",
    "toxicity_TI", "norm_intensity",
    "v_market_sell", "v_market_buy",
    "v_total_ask", "v_total_bid",
    "delta_event_time_sec",
]

V2_FEATURE_COLS: List[str] = GEOM_COLS + OFI_COLS + AUX_COLS

# Agent-state features appended at runtime
AGENT_STATE_COLS: List[str] = ["norm_inventory", "norm_time_progress"]

OBS_DIM: int = len(V2_FEATURE_COLS) + len(AGENT_STATE_COLS)   # 61
LOB_DIM: int = len(V2_FEATURE_COLS)                            # 59
GEOM_DIM: int = len(GEOM_COLS)                                 # 40
OFI_DIM: int = len(OFI_COLS)                                   # 10

# Indices into the 59-dim LOB vector for fast slicing
GEOM_SLICE = slice(0, GEOM_DIM)
OFI_SLICE = slice(GEOM_DIM, GEOM_DIM + OFI_DIM)
AUX_SLICE = slice(GEOM_DIM + OFI_DIM, LOB_DIM)
V_TOTAL_BID_IDX = LOB_DIM - 2   # "v_total_bid" — second-to-last aux feature
V_TOTAL_ASK_IDX = LOB_DIM - 3   # "v_total_ask"

ALL_FEATURE_NAMES: List[str] = V2_FEATURE_COLS + AGENT_STATE_COLS

# Columns in the raw parquet that are NOT in V2_FEATURE_COLS but we need.
# Note: the V2 parquet pipeline stored Databento's `ts_event` as a polars
# Datetime column under the name "datetime". The builder converts it to
# int64 nanoseconds before writing to the master_ts_event.npy memmap.
TIMESTAMP_PARQUET_COL: str = "datetime"
EXTRA_PARQUET_COLS: List[str] = ["mid_price", TIMESTAMP_PARQUET_COL]

# ==========================================
# 3. DATASET SPLITS
# ==========================================
@dataclass
class DatasetSplits:
    train_tickers: List[str] = field(default_factory=lambda: ["MSFT", "ASML", "CRM"])
    oos_peer_tickers: List[str] = field(default_factory=lambda: ["ORCL", "SAP"])
    oos_regime_tickers: List[str] = field(default_factory=lambda: ["SPY"])
    # Data spans 2026-01-16 → 2026-04-14
    # Train: 2026-01-16 → 2026-03-15 (≈ 2 months)
    # Test (temporal): 2026-03-16 → 2026-04-14 (≈ 1 month)
    train_end_date: str = "20260315"
    test_start_date: str = "20260316"

SPLITS = DatasetSplits()

# ==========================================
# 4. EXECUTION PROBLEM PARAMETERS
# ==========================================
DEFAULT_INITIAL_INVENTORY: int = 1000   # shares to liquidate

# Discrete action space: action ∈ {0, 1, ..., 10} → shares ∈ {0, 2, ..., 20}
# Rationale: max 20 shares/step with X_0=1000 means random-policy episodes are
# ~100 events (~2 sec at MSFT event rate). This gives the agent ~100 decisions
# per episode (vs ~22 with the old max=100) — enough learning signal — and the
# delay-cost vs impact-cost tradeoff becomes non-trivial. See thesis §3.4.
N_DISCRETE_ACTIONS: int = 11
SHARES_PER_ACTION_LEVEL: int = 2
MAX_SHARES_PER_STEP: int = (N_DISCRETE_ACTIONS - 1) * SHARES_PER_ACTION_LEVEL  # 20

# Wall-time horizons in SECONDS (replaces event-count T)
# These map to the original 100/250/400/650/900/1200 event horizons,
# calibrated to the median MSFT event rate (~20 events/sec).
WALL_TIME_HORIZONS_SEC: List[int] = [
    30,    # ~30s  : very short execution window
    120,   # 2 min : short window
    300,   # 5 min : standard intraday
    600,   # 10 min
    1800,  # 30 min
    3600,  # 1 hour
]

# Reward scaling. With X_0=1000 shares at $400 mid, monetary rewards are O($1-$100).
# Divide by 100 to bring per-step gradient signal to O(0.01-1.0).
REWARD_SCALE: float = 1e-2

# Walk-the-book parameters
MAX_LOB_LEVELS: int = 10              # match the data: MBP-10
TERMINAL_OVERFLOW_KAPPA_FRAC: float = 1.0  # κ = V^bid_total * this fraction

# ==========================================
# 5. MICRO-PRICE REFEREE CALIBRATION
# ==========================================
# Horizon currently set to 5 events. We tested horizon=1 (Cont/Kukanov/
# Stoikov 2014 motivation) and found R² is WORSE at h=1 than at h=5, because
# most consecutive events have Δmid=0 — the target distribution at h=1 is
# mostly a spike at zero. h=5 lets the OFI signal manifest. Run
# `python microprice_grid_search.py --all-tickers` for the full grid; update
# this constant based on the empirical best horizon per ticker.
RIDGE_HORIZON_STEPS: int = 5
RIDGE_LAMBDAS: List[float] = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]
RIDGE_CV_FOLDS: int = 5

# ==========================================
# 6. KD-/BALL-TREE PARAMETERS
# ==========================================
KNN_K_NEIGHBORS: int = 8              # query k, then sample uniformly
KNN_TREE_LEAF_SIZE: int = 40
KNN_METRIC: str = "mahalanobis"       # was "euclidean" in V2
KNN_MIN_VALID_DISTANCE_PCT: float = 99.5  # sanity threshold

# Cap on the number of rows used to BUILD the BallTree. For very large
# tickers (SPY: 633M rows → 101 GB of geometry alone), constructing a tree
# on all rows demands ~3-4× the input data in peak RAM (input + partition
# copies + joblib compression buffer) which exceeds even a 256 GB node.
# Capping at 100M is safe (≤ 16 GB input) and the KNN density at this
# scale is already orders of magnitude more than any episode needs.
# We save an index-map so tree-indices can be translated back to indices
# into the full master arrays for chronological-successor lookup.
BALLTREE_MAX_ROWS: int = 5_000_000

# ==========================================
# 7. PPO HYPERPARAMETER DEFAULTS
# ==========================================
DEFAULT_HYPERPARAMS = {
    "learning_rate":  3e-4,
    "n_steps":        4096,    # was 2048; longer rollouts reduce GAE variance under gamma=1
    "batch_size":     256,
    "n_epochs":       10,
    "gamma":          1.0,     # MUST be 1.0 — undiscounted IS
    "gae_lambda":     0.97,    # raised from 0.95 to pair with gamma=1
    "clip_range":     0.2,
    "ent_coef":       1e-3,    # Small bonus to escape near-uniform initial policy.
                               # Set to 0.0 for a "cold" diagnostic run; use 1e-3
                               # to 5e-3 once you've confirmed reward signal is clean.
    "vf_coef":        0.5,
    "max_grad_norm":  0.5,
    "weight_decay":   1e-4,
    "dropout_actor":  0.10,
    "dropout_critic": 0.20,    # moved between hidden layers
    "features_dim":   128,
}

# ==========================================
# 8. TRAINING DEFAULTS
# ==========================================
TARGET_TOTAL_STEPS: int = 10_000_000
SEEDS: List[int] = [42, 101, 777]
WANDB_PROJECT: str = "optimal-execution-thesis-v3"