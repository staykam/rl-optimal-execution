"""
knn_weighted_comparison.py — Weighted Lp KNN comparison for iterating on
per-feature weights in the LOB shape-matching problem.

Tests four metrics on the same set of N_QUERIES depleted query states:

    1. Plain Euclidean (w = 1 everywhere)            - baseline
    2. Weighted L2:   sqrt(Σ wᵢ (xᵢ - yᵢ)²)          - "stretched Euclidean"
    3. Weighted L1:   Σ wᵢ |xᵢ - yᵢ|                 - robust, weighted Manhattan
    4. Weighted L∞:   max_i wᵢ |xᵢ - yᵢ|             - worst-case feature gap

All implemented by pre-scaling features (weighted Lp on raw geometry
= unweighted Lp on rescaled geometry, by definition of weighted Lp).

Weight schema
-------------
Weights are provided as a JSON dict mapping feature names to non-negative
floats. Missing features default to 1.0. Default config emphasizes top-of-book
features and the agent-relevant volume/distance pairs; see DEFAULT_WEIGHTS.

Usage
-----
    # Use built-in DEFAULT_WEIGHTS:
    python knn_weighted_comparison.py --ticker MSFT \\
        --n-ref 1000000 --n-queries 1000 --test-v 50

    # Use custom weights from JSON:
    python knn_weighted_comparison.py --ticker MSFT \\
        --weights-json my_weights.json --n-queries 1000

Output
------
    /local/data/nko930/Thesis/results/knn_weighted_<ticker>.csv  : aggregate metrics
    /local/data/nko930/Thesis/results/knn_weighted_visual_<ticker>.png : 5 visual examples
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).parent))
from constants import (
    RESULTS_DIR, INDEX_DIR_V3, GEOM_DIM, ALL_FEATURE_NAMES,
)
from data_loader_v3 import TickerArrays
from optimal_execution_env_v3 import MatchingEngineV3


# ============================================================
#  DEFAULT WEIGHT CONFIG
#  Higher weight = forced tighter match on this feature
#  All weights >= 1.0 by convention (never compress below baseline)
# ============================================================
DEFAULT_WEIGHTS = {
    # ---- Top of book (levels 0-1): mostly relevant for execution ----
    "geom_bid_dist_00": 2.5, "geom_bid_weight_00": 2.5,
    "geom_ask_dist_00": 2.5, "geom_ask_weight_00": 2.5,
    "geom_bid_dist_01": 2.0, "geom_bid_weight_01": 2.0,
    "geom_ask_dist_01": 2.0, "geom_ask_weight_01": 2.0,

    # ---- Mid-depth (levels 2-5): meaningful for medium-size trades ----
    "geom_bid_dist_02": 1.5, "geom_bid_weight_02": 1.5,
    "geom_ask_dist_02": 1.5, "geom_ask_weight_02": 1.5,
    "geom_bid_dist_03": 1.3, "geom_bid_weight_03": 1.3,
    "geom_ask_dist_03": 1.3, "geom_ask_weight_03": 1.3,
    "geom_bid_dist_04": 1.2, "geom_bid_weight_04": 1.2,
    "geom_ask_dist_04": 1.2, "geom_ask_weight_04": 1.2,
    "geom_bid_dist_05": 1.1, "geom_bid_weight_05": 1.1,
    "geom_ask_dist_05": 1.1, "geom_ask_weight_05": 1.1,

    # ---- Deep levels (6-9): rarely consumed; default baseline weight ----
    "geom_bid_dist_06": 1.0, "geom_bid_weight_06": 1.0,
    "geom_ask_dist_06": 1.0, "geom_ask_weight_06": 1.0,
    "geom_bid_dist_07": 1.0, "geom_bid_weight_07": 1.0,
    "geom_ask_dist_07": 1.0, "geom_ask_weight_07": 1.0,
    "geom_bid_dist_08": 1.0, "geom_bid_weight_08": 1.0,
    "geom_ask_dist_08": 1.0, "geom_ask_weight_08": 1.0,
    "geom_bid_dist_09": 1.0, "geom_bid_weight_09": 1.0,
    "geom_ask_dist_09": 1.0, "geom_ask_weight_09": 1.0,
}


def resolve_weights(custom: Dict[str, float] = None) -> np.ndarray:
    """
    Build a 40-d weight vector for the geometry features in canonical stride-4 order.
    GEOM_COLS = [bid_dist_00, bid_weight_00, ask_dist_00, ask_weight_00,
                 bid_dist_01, ...] etc, 40 entries.
    """
    weights_dict = dict(DEFAULT_WEIGHTS)
    if custom:
        weights_dict.update(custom)
    geom_names = ALL_FEATURE_NAMES[:GEOM_DIM]
    w = np.array([weights_dict.get(n, 1.0) for n in geom_names], dtype=np.float32)
    return w


# ============================================================
#  WEIGHTED Lp QUERY HELPERS  (uses feature pre-scaling trick)
# ============================================================
def weighted_l_p_via_prescaling(
    ref: np.ndarray, queries: np.ndarray,
    w: np.ndarray, p: float,
) -> Tuple[np.ndarray, float]:
    """
    Weighted Lp KNN by pre-scaling: weighted Lp on x is the same as unweighted Lp
    on rescaled space. Returns (neighbor_indices, time_ms_per_query).
    """
    # The pre-scaling factor per feature i for weighted Lp:
    #   d_w_Lp = (Σ w_i |x_i - y_i|^p)^(1/p)
    #         = (Σ |w_i^(1/p) (x_i - y_i)|^p)^(1/p)
    #         = unweighted Lp on rescaled x' = x · w^(1/p)
    if p == np.inf:
        scale = w  # weighted Chebyshev: x' = w · x
    else:
        scale = w ** (1.0 / p)
    ref_scaled = ref * scale
    queries_scaled = queries * scale

    from sklearn.neighbors import NearestNeighbors
    if p == np.inf:
        metric, p_arg = "chebyshev", None
    elif p == 1.0:
        metric, p_arg = "manhattan", None
    elif p == 2.0:
        metric, p_arg = "euclidean", None
    else:
        metric, p_arg = "minkowski", p

    if p_arg is None:
        nn = NearestNeighbors(n_neighbors=1, metric=metric, algorithm="brute")
    else:
        nn = NearestNeighbors(n_neighbors=1, metric=metric, p=p_arg, algorithm="brute")
    nn.fit(ref_scaled)
    t0 = time.perf_counter()
    _, idx = nn.kneighbors(queries_scaled)
    wall = (time.perf_counter() - t0) / len(queries) * 1000
    return idx.ravel().astype(np.int64), wall


# ============================================================
#  METRICS
# ============================================================
BID_W_IDX = np.arange(1, GEOM_DIM, 4)
ASK_W_IDX = np.arange(3, GEOM_DIM, 4)


def _renormalize_bid_profile(geom: np.ndarray) -> np.ndarray:
    """Extract and renormalize the bid-weight profile to a discrete distribution."""
    w = geom[BID_W_IDX].astype(np.float64)
    s = w.sum()
    if s > 1e-9:
        return w / s
    return w


def bid_weight_correlation(query_geom: np.ndarray, neighbor_geom: np.ndarray) -> float:
    """Pearson correlation between renormalized bid-weight profiles."""
    w_q = _renormalize_bid_profile(query_geom)
    w_n = _renormalize_bid_profile(neighbor_geom)
    if np.std(w_q) < 1e-9 or np.std(w_n) < 1e-9:
        return np.nan
    return float(np.corrcoef(w_q, w_n)[0, 1])


def bid_weight_spearman(query_geom: np.ndarray, neighbor_geom: np.ndarray) -> float:
    """Spearman rank correlation: do the bid levels rank in the same order by weight?"""
    from scipy.stats import spearmanr
    w_q = _renormalize_bid_profile(query_geom)
    w_n = _renormalize_bid_profile(neighbor_geom)
    if np.std(w_q) < 1e-9 or np.std(w_n) < 1e-9:
        return np.nan
    rho, _ = spearmanr(w_q, w_n)
    return float(rho) if not np.isnan(rho) else np.nan


def bid_profile_l1(query_geom: np.ndarray, neighbor_geom: np.ndarray) -> float:
    """
    L1 distance between renormalized bid-weight profiles.
    Sum over levels of |p_query[i] - p_neighbor[i]|.
    Interpretable as 'total probability mass mismatched', bounded in [0, 2].
    """
    w_q = _renormalize_bid_profile(query_geom)
    w_n = _renormalize_bid_profile(neighbor_geom)
    return float(np.sum(np.abs(w_q - w_n)))


def top_level_match(query_geom: np.ndarray, neighbor_geom: np.ndarray) -> int:
    """
    Binary: does the level with maximum bid weight match between query and neighbor?
    Returns 1 if argmax matches, 0 otherwise.
    """
    w_q = query_geom[BID_W_IDX]
    w_n = neighbor_geom[BID_W_IDX]
    return int(np.argmax(w_q) == np.argmax(w_n))


# ============================================================
#  DRIVER
# ============================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ticker", default="MSFT")
    ap.add_argument("--n-ref", type=int, default=1_000_000)
    ap.add_argument("--n-queries", type=int, default=1000)
    ap.add_argument("--test-v", type=int, default=50)
    ap.add_argument("--weights-json", type=str, default=None,
                    help="Optional JSON file with custom weights override.")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-csv", type=str, default=None)
    args = ap.parse_args()

    # Load custom weights if provided
    custom = None
    if args.weights_json:
        with open(args.weights_json) as f:
            custom = json.load(f)
        print(f"Loaded custom weights from {args.weights_json}")
    w = resolve_weights(custom)
    print(f"\nWeight vector (40-d): mean={w.mean():.2f}, max={w.max():.2f}, "
          f"min={w.min():.2f}")

    # Load and sample
    arrays = TickerArrays.load(args.ticker)
    rng = np.random.default_rng(args.seed)
    all_idx = rng.permutation(arrays.n_rows - 1)
    ref_idx = np.sort(all_idx[:args.n_ref])
    ref_geom = np.asarray(arrays.geometry[ref_idx], dtype=np.float32)

    # Build query depleted states
    matching = MatchingEngineV3()
    query_idx_pool = all_idx[args.n_ref:args.n_ref + args.n_queries * 4]
    query_indices: List[int] = []
    depleted: List[np.ndarray] = []
    for qi in query_idx_pool:
        v_bid = float(arrays.bid_volumes[qi])
        if v_bid <= 0: continue
        mid = float(arrays.mids[qi])
        geom = np.asarray(arrays.geometry[qi], dtype=np.float32).copy()
        d, _, _, _ = matching.walk_book(geom, mid, v_bid, args.test_v)
        query_indices.append(int(qi))
        depleted.append(d.astype(np.float32))
        if len(depleted) >= args.n_queries: break
    Q = np.stack(depleted, axis=0)
    print(f"Built {len(Q)} depleted query states")

    # Run all four methods
    methods = {
        "Plain Euclidean (w=1)":    (np.ones(GEOM_DIM, dtype=np.float32), 2.0),
        "Weighted L2 (configured)": (w, 2.0),
        "Weighted L1 (configured)": (w, 1.0),
        "Weighted L∞ (configured)": (w, np.inf),
    }

    results = {}
    for name, (weights, p) in methods.items():
        print(f"\n  Running {name} ...")
        nn_idx, t_ms = weighted_l_p_via_prescaling(ref_geom, Q, weights, p)
        results[name] = (nn_idx, t_ms)
        print(f"        per-query: {t_ms:.2f} ms")

    # Compute headline metrics
    print(f"\n{'='*120}")
    print(f"  Weighted Lp KNN Comparison — {args.ticker}")
    print(f"{'='*120}")
    print(f"  {'Method':<28s} "
          f"{'Pearson r':>10s} {'p10':>8s} "
          f"{'Spearman':>10s} {'L1 prof':>10s} "
          f"{'TopLvl%':>8s} {'|Δmid|bp':>10s} {'ms':>8s}")
    print("  " + "-" * 110)

    # Per-feature deviation tracking: shape (n_queries, GEOM_DIM) per method
    per_feature_dev = {name: np.zeros((len(Q), GEOM_DIM), dtype=np.float32)
                       for name in methods.keys()}

    rows = []
    for name, (nn_idx, t_ms) in results.items():
        bws, sps, l1s, tls, mids, bvs = [], [], [], [], [], []
        for q_local, ref_local in enumerate(nn_idx):
            ref_master = int(ref_idx[ref_local])
            q_master = query_indices[q_local]
            ngeo = np.asarray(arrays.geometry[ref_master], dtype=np.float32)

            # Profile-similarity metrics (all on bid-weight profile)
            bc = bid_weight_correlation(Q[q_local], ngeo)
            if not np.isnan(bc): bws.append(bc)
            sp = bid_weight_spearman(Q[q_local], ngeo)
            if not np.isnan(sp): sps.append(sp)
            l1s.append(bid_profile_l1(Q[q_local], ngeo))
            tls.append(top_level_match(Q[q_local], ngeo))

            # Market-context metrics
            mq, mn = float(arrays.mids[q_master]), float(arrays.mids[ref_master])
            if mq > 0: mids.append(abs(mn - mq) / mq * 1e4)
            vbq = float(arrays.bid_volumes[q_master])
            vbn = float(arrays.bid_volumes[ref_master])
            bvs.append(vbn / max(vbq, 1.0))

            # Per-feature absolute deviation (for the deviation analysis)
            per_feature_dev[name][q_local] = np.abs(Q[q_local] - ngeo)

        r = {
            "method": name,
            "bid_w_corr_median":      float(np.median(bws)),
            "bid_w_corr_p10":         float(np.percentile(bws, 10)),
            "bid_w_corr_p90":         float(np.percentile(bws, 90)),
            "bid_w_spearman_median":  float(np.median(sps)),
            "bid_profile_l1_median":  float(np.median(l1s)),
            "top_level_match_rate":   float(np.mean(tls)),
            "abs_mid_bp_median":      float(np.median(mids)),
            "bid_vol_ratio":          float(np.median(bvs)),
            "query_time_ms":          float(t_ms),
        }
        rows.append(r)
        print(f"  {r['method']:<28s} "
              f"{r['bid_w_corr_median']:>+10.3f} {r['bid_w_corr_p10']:>+8.3f} "
              f"{r['bid_w_spearman_median']:>+10.3f} "
              f"{r['bid_profile_l1_median']:>10.3f} "
              f"{r['top_level_match_rate']*100:>7.1f}% "
              f"{r['abs_mid_bp_median']:>10.0f} "
              f"{r['query_time_ms']:>8.2f}")

    winner_idx = int(np.argmax([r['bid_w_corr_median'] for r in rows]))
    print("  " + "-" * 110)
    print(f"  → BEST on Pearson r (bid-w corr): {rows[winner_idx]['method']} "
          f"(r = {rows[winner_idx]['bid_w_corr_median']:+.3f})")
    print(f"  Metric interpretations:")
    print(f"    Pearson r  : linear shape similarity, ±1 = perfect, 0 = uncorrelated")
    print(f"    Spearman   : rank-order similarity, robust to outlier levels")
    print(f"    L1 prof    : total probability mass mismatched, in [0, 2]; 0 = identical")
    print(f"    TopLvl%    : fraction of queries where the argmax bid level matches")

    df = pl.DataFrame(rows)
    out_csv = args.out_csv or str(RESULTS_DIR / f"knn_weighted_{args.ticker}.csv")
    df.write_csv(out_csv)
    print(f"\n  ✓ Wrote summary metrics → {out_csv}")

    # ============================================================
    #  PER-FEATURE DEVIATION ANALYSIS
    #  For each method, summarize the distribution of |x_query - x_neighbor|
    #  across all queries, per feature. This identifies WHICH features each
    #  norm matches well vs poorly, for the thesis discussion.
    # ============================================================
    print(f"\n  Generating per-feature deviation analysis...")
    geom_feature_names = ALL_FEATURE_NAMES[:GEOM_DIM]
    feature_rows = []
    for method_name, dev_matrix in per_feature_dev.items():
        # dev_matrix: shape (n_queries, GEOM_DIM)
        for f_idx in range(GEOM_DIM):
            col = dev_matrix[:, f_idx]
            feature_rows.append({
                "method":          method_name,
                "feature":         geom_feature_names[f_idx],
                "feature_index":   f_idx,
                "median_abs_dev":  float(np.median(col)),
                "p25_abs_dev":     float(np.percentile(col, 25)),
                "p75_abs_dev":     float(np.percentile(col, 75)),
                "p95_abs_dev":     float(np.percentile(col, 95)),
                "mean_abs_dev":    float(np.mean(col)),
            })
    pf_df = pl.DataFrame(feature_rows)
    pf_csv = out_csv.replace(".csv", "_per_feature.csv")
    pf_df.write_csv(pf_csv)
    print(f"  ✓ Wrote per-feature deviations → {pf_csv}")

    # Aggregated per-feature-TYPE summary: helpful one-liner for the thesis
    print(f"\n  Median absolute deviation summarized by feature group:")
    print(f"  {'Method':<28s} {'bid_dist':>10s} {'bid_w':>10s} {'ask_dist':>10s} {'ask_w':>10s}")
    print("  " + "-" * 80)
    bd_idx = np.arange(0, GEOM_DIM, 4)   # bid_dist_00..09
    bw_idx = np.arange(1, GEOM_DIM, 4)   # bid_weight_00..09
    ad_idx = np.arange(2, GEOM_DIM, 4)   # ask_dist_00..09
    aw_idx = np.arange(3, GEOM_DIM, 4)   # ask_weight_00..09
    for method_name, dev_matrix in per_feature_dev.items():
        bd_med = float(np.median(dev_matrix[:, bd_idx]))
        bw_med = float(np.median(dev_matrix[:, bw_idx]))
        ad_med = float(np.median(dev_matrix[:, ad_idx]))
        aw_med = float(np.median(dev_matrix[:, aw_idx]))
        print(f"  {method_name:<28s} {bd_med:>10.4f} {bw_med:>10.4f} "
              f"{ad_med:>10.4f} {aw_med:>10.4f}")

    # ============================================================
    #  PER-FEATURE DEVIATION PLOT
    # ============================================================
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("  (matplotlib not available; skipping plot)")
        return

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    feature_groups = [
        ("Bid distances (bp from mid)",         bd_idx, "bid_dist"),
        ("Bid weights (vol share)",             bw_idx, "bid_w"),
        ("Ask distances (bp from mid)",         ad_idx, "ask_dist"),
        ("Ask weights (vol share)",             aw_idx, "ask_w"),
    ]
    colors = {
        "Plain Euclidean (w=1)":    "#1f77b4",
        "Weighted L2 (configured)": "#2ca02c",
        "Weighted L1 (configured)": "#d62728",
        "Weighted L∞ (configured)": "#9467bd",
    }

    for ax, (title, idxs, _) in zip(axes.flat, feature_groups):
        levels = np.arange(10)
        for method_name, dev_matrix in per_feature_dev.items():
            med = np.median(dev_matrix[:, idxs], axis=0)
            p25 = np.percentile(dev_matrix[:, idxs], 25, axis=0)
            p75 = np.percentile(dev_matrix[:, idxs], 75, axis=0)
            color = colors.get(method_name, "gray")
            ax.plot(levels, med, marker="o", color=color, label=method_name, lw=1.5)
            ax.fill_between(levels, p25, p75, color=color, alpha=0.15)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("LOB level (0 = top of book, 9 = deepest)")
        ax.set_ylabel("|x_query - x_neighbour|  (median, p25-p75 shaded)")
        ax.set_xticks(levels)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, loc="best")

    plt.suptitle(
        f"Per-Feature Deviation by Search Norm — {args.ticker}\n"
        f"Lower = chosen neighbour matches query more closely on that feature/level",
        fontsize=11,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    pf_plot = out_csv.replace(".csv", "_per_feature.png")
    plt.savefig(pf_plot, dpi=130)
    plt.close()
    print(f"  ✓ Wrote per-feature plot → {pf_plot}")

    # Visual examples
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return
    print(f"\n  Generating visual comparison...")
    pick = rng.choice(len(Q), size=min(5, len(Q)), replace=False)
    fig, axes = plt.subplots(len(pick), 1 + len(methods),
                             figsize=(2.5 * (1 + len(methods)), 2.0 * len(pick)),
                             sharey=True)
    if len(pick) == 1: axes = axes.reshape(1, -1)
    levels = np.arange(10)

    def _plot_geom(ax, g, title=""):
        bw = g[BID_W_IDX]; aw = g[ASK_W_IDX]
        if bw.sum() > 1e-9: bw = bw / bw.sum()
        if aw.sum() > 1e-9: aw = aw / aw.sum()
        ax.barh(levels, -bw, color="#2ca02c", height=0.7)
        ax.barh(levels, aw, color="#d62728", height=0.7)
        ax.axvline(0, color="black", lw=0.5)
        ax.set_xlim(-0.4, 0.4)
        ax.set_title(title, fontsize=8)
        ax.tick_params(labelsize=6)

    for row_i, q_local in enumerate(pick):
        _plot_geom(axes[row_i, 0], Q[q_local], title=f"Query (depleted)")
        for col_i, (name, (nn_idx, _)) in enumerate(results.items(), start=1):
            ref_master = int(ref_idx[nn_idx[q_local]])
            ngeo = np.asarray(arrays.geometry[ref_master], dtype=np.float32)
            _plot_geom(axes[row_i, col_i], ngeo, title=name.replace(" (configured)", ""))

    plt.suptitle(f"Weighted Lp KNN Comparison — {args.ticker}", fontsize=10)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plot_out = out_csv.replace(".csv", "_visual.png")
    plt.savefig(plot_out, dpi=130)
    plt.close()
    print(f"  ✓ Visual saved to {plot_out}")


if __name__ == "__main__":
    main()