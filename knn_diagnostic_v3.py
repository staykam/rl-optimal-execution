"""knn_diagnostic_v3.py — KNN-LOB simulator quality verification.

CRITICAL CHANGE vs previous versions
------------------------------------
The old `_build_depleted` had its own copy of the depletion logic with the
wrong stride (stride-2 instead of stride-4). The geometry layout is

    [bid_dist_00, bid_weight_00, ask_dist_00, ask_weight_00,
     bid_dist_01, bid_weight_01, ask_dist_01, ask_weight_01, ...]

so bid weights live at positions 1, 5, 9, ... (stride 4 per level). Using
stride 2 mixed ask and bid features and produced a corrupted query vector,
which made FAISS return apparently-random neighbors — and gave the false
impression that the engine itself was broken.

This rewrite calls `MatchingEngineV3.walk_book(...)` DIRECTLY so the
diagnostic and the env can never drift out of sync again.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import polars as pl

import constants as C
from data_loader_v3 import TickerArrays, EpisodeSamplerV3
from optimal_execution_env_v3 import LOBIndexEngineV3, MatchingEngineV3


def run_diagnostic(
    ticker: str,
    n_samples: int = 10_000,
    test_v: int = 50,
    wall_time_seconds: float = 300.0,
    seed: int = 42,
) -> pl.DataFrame:
    arrays = TickerArrays.load(ticker)
    sampler = EpisodeSamplerV3(arrays, wall_time_seconds=wall_time_seconds)
    knn = LOBIndexEngineV3(ticker, arrays=arrays, sampler=sampler)
    matching = MatchingEngineV3()
    rng = np.random.default_rng(seed)

    n_rows = arrays.n_rows
    query_idx = rng.choice(n_rows - 100, size=n_samples, replace=False)
    query_idx = np.sort(query_idx)

    # Bid-weight indices: [1, 5, 9, ..., 37] (stride 4)
    BID_W_IDX = np.arange(1, C.GEOM_DIM, 4)

    rec = {
        "query_idx":         np.zeros(n_samples, dtype=np.int64),
        "neighbor_idx":      np.zeros(n_samples, dtype=np.int64),
        "maha_dist":         np.zeros(n_samples, dtype=np.float32),
        "maha_random":       np.zeros(n_samples, dtype=np.float32),
        "bid_vol_query":     np.zeros(n_samples, dtype=np.float32),
        "bid_vol_neighbor":  np.zeros(n_samples, dtype=np.float32),
        "mid_query":         np.zeros(n_samples, dtype=np.float64),
        "mid_neighbor":      np.zeros(n_samples, dtype=np.float64),
        "abs_mid_change_bp": np.zeros(n_samples, dtype=np.float32),
        "dt_ns":             np.zeros(n_samples, dtype=np.int64),
        "geom_corr":         np.zeros(n_samples, dtype=np.float32),
    }

    random_idx = rng.choice(n_rows, size=n_samples, replace=False)

    for i, q in enumerate(query_idx):
        geom_t = np.asarray(arrays.geometry[q], dtype=np.float32)
        v_bid_t = float(arrays.bid_volumes[q])
        mid_t = float(arrays.mids[q])
        ts_t = int(arrays.ts_event[q])

        if v_bid_t <= 0:
            continue

        # USE THE ENV'S MATCHING ENGINE DIRECTLY — guarantees consistency.
        depleted, _slip, _dist_bps = matching.walk_book(
            geom=geom_t.copy(), mid=mid_t, total_bid_vol=v_bid_t, v_t=test_v,
        )

        # Whitened query (FAISS uses Euclidean on whitened space)
        if knn.whiten_L is not None:
            query_w = (depleted @ knn.whiten_L).astype(np.float32)
        else:
            query_w = depleted.astype(np.float32)
        query_w = np.ascontiguousarray(query_w.reshape(1, -1))
        D, I = knn.index.search(query_w, 1)
        nb_tree = int(I[0, 0])
        nb = int(knn.arrays.balltree_index_map[nb_tree])

        if nb == q:
            _, I2 = knn.index.search(query_w, 2)
            nb_tree = int(I2[0, 1])
            nb = int(knn.arrays.balltree_index_map[nb_tree])

        geom_nb = np.asarray(arrays.geometry[nb], dtype=np.float32)
        v_bid_nb = float(arrays.bid_volumes[nb])
        mid_nb = float(arrays.mids[nb])
        ts_nb = int(arrays.ts_event[nb])

        # Random-baseline Mahalanobis distance
        rand_q = random_idx[i]
        geom_rand = np.asarray(arrays.geometry[rand_q], dtype=np.float32)
        if knn.whiten_L is not None:
            diff_rand_w = (depleted - geom_rand) @ knn.whiten_L
        else:
            diff_rand_w = depleted - geom_rand
        d_rand = float(np.linalg.norm(diff_rand_w))

        rec["query_idx"][i]         = q
        rec["neighbor_idx"][i]      = nb
        rec["maha_dist"][i]         = float(np.sqrt(max(D[0, 0], 0.0)))
        rec["maha_random"][i]       = d_rand
        rec["bid_vol_query"][i]     = v_bid_t
        rec["bid_vol_neighbor"][i]  = v_bid_nb
        rec["mid_query"][i]         = mid_t
        rec["mid_neighbor"][i]      = mid_nb
        rec["abs_mid_change_bp"][i] = abs(mid_nb - mid_t) / mid_t * 1e4
        rec["dt_ns"][i]             = ts_nb - ts_t

        # Bid-weight profile correlation (STRIDE 4)
        w_q  = depleted[BID_W_IDX]
        w_nb = geom_nb[BID_W_IDX]
        # Renormalize to compare PROFILE SHAPE, not absolute mass
        if w_q.sum()  > 1e-9: w_q  = w_q  / w_q.sum()
        if w_nb.sum() > 1e-9: w_nb = w_nb / w_nb.sum()
        if np.std(w_q) > 1e-9 and np.std(w_nb) > 1e-9:
            rec["geom_corr"][i] = float(np.corrcoef(w_q, w_nb)[0, 1])

    df = pl.DataFrame(rec)

    # ===== Thesis-ready summary =====
    print(f"\n=== KNN-LOB Diagnostic — {ticker} (n={n_samples}, test_v={test_v}) ===\n")
    def _pct(arr, q): return float(np.percentile(arr, q))

    md = df["maha_dist"].to_numpy()
    mr = df["maha_random"].to_numpy()
    print(f"  Mahalanobis (depleted → KNN-1):"
          f"   median = {np.median(md):.3f},  p95 = {_pct(md,95):.3f}")
    print(f"  Mahalanobis (depleted → random):"
          f" median = {np.median(mr):.3f},  p95 = {_pct(mr,95):.3f}")
    print(f"  Ratio of medians (random / KNN): {np.median(mr)/max(np.median(md),1e-9):.2f}×"
          f"   ← KNN should be >> 1× closer than chance\n")

    bv_q = df["bid_vol_query"].to_numpy()
    bv_n = df["bid_vol_neighbor"].to_numpy()
    bv_ratio = bv_n / np.maximum(bv_q, 1.0)
    print(f"  Total bid volume ratio (neighbor / query):"
          f"  median = {np.median(bv_ratio):.3f}  (1.0 = identical)")
    print(f"    p10 = {_pct(bv_ratio,10):.3f},  p90 = {_pct(bv_ratio,90):.3f}\n")

    mc = df["abs_mid_change_bp"].to_numpy()
    print(f"  |Δmid| (bp): median = {np.median(mc):.3f},  p95 = {_pct(mc,95):.3f}\n")

    dt_us = df["dt_ns"].to_numpy() / 1e3
    print(f"  Event-time gap (μs):"
          f"  median = {np.median(dt_us):,.0f},  p95 = {_pct(dt_us,95):,.0f}")
    pct_intraday = float(np.mean(np.abs(dt_us) < 30 * 60 * 1e6)) * 100
    print(f"  {pct_intraday:.1f}% of neighbors within 30 minutes\n")

    gc = df["geom_corr"].to_numpy()
    gc_valid = gc[~np.isnan(gc)]
    if len(gc_valid):
        print(f"  Bid-weight profile corr (depleted vs neighbor):"
              f"  median = {np.median(gc_valid):.3f},  p10 = {_pct(gc_valid,10):.3f}\n")

    return df


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ticker", required=True)
    p.add_argument("--n-samples", type=int, default=10_000)
    p.add_argument("--test-v", type=int, default=50)
    p.add_argument("--out-csv", type=str, default=None)
    args = p.parse_args()

    df = run_diagnostic(args.ticker, args.n_samples, args.test_v)
    if args.out_csv:
        df.write_csv(args.out_csv)
        print(f"  ✓ Wrote per-sample diagnostics to {args.out_csv}")
