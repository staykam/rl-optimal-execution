"""
descriptive_stats.py — Per-ticker microstructure descriptive statistics for
the thesis Data section.

Computes, per ticker, the statistics that support the regime-coherent
interpretation of the results:
  - Mean mid-price (price level / tick regime)
  - Mean BBO spread in basis points
  - Mean top-of-book depth (level 0 bid+ask size)
  - Mean total depth across 10 levels
  - Event intensity (events per second)
  - Realized volatility of mid returns (annualized, rough)
  - Number of observations

The script AUTO-DETECTS the LOB column schema by regex, since processed V2
parquets may store raw price/size levels under various naming conventions.
If detection fails for a given quantity, it prints the available columns so
the schema can be specified manually via the CONFIG block below.

Usage
-----
    python descriptive_stats.py --out-csv ~/claude/results_export/descriptive_stats.csv
    python descriptive_stats.py --tickers MSFT ASML CRM ORCL SAP SPY --sample-files 5
"""
from __future__ import annotations

import sys
import re
import argparse
from pathlib import Path
from typing import List, Optional, Dict

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).parent))
from constants import PROCESSED_DIR, SPLITS

# ----------------------------------------------------------------------
# CONFIG — edit these if auto-detection fails for your schema
# ----------------------------------------------------------------------
COL_MID = "mid_price"          # mid-price column
COL_TS_CANDIDATES = ["ts_event", "ts_recv", "timestamp", "ts", "time"]
# Regex patterns for level-indexed LOB columns. {i} is the level index.
BID_PX_PATTERNS = [r"bid_px_0*(\d+)", r"bid_price_0*(\d+)", r"bp_0*(\d+)"]
ASK_PX_PATTERNS = [r"ask_px_0*(\d+)", r"ask_price_0*(\d+)", r"ap_0*(\d+)"]
BID_SZ_PATTERNS = [r"bid_sz_0*(\d+)", r"bid_size_0*(\d+)", r"bs_0*(\d+)"]
ASK_SZ_PATTERNS = [r"ask_sz_0*(\d+)", r"ask_size_0*(\d+)", r"as_0*(\d+)"]


def _match_level_cols(columns: List[str], patterns: List[str]) -> Dict[int, str]:
    """Return {level_index: column_name} for the first pattern that matches."""
    for pat in patterns:
        rgx = re.compile(f"^{pat}$")
        found = {}
        for c in columns:
            m = rgx.match(c)
            if m:
                found[int(m.group(1))] = c
        if found:
            return dict(sorted(found.items()))
    return {}


def _detect_ts_col(columns: List[str]) -> Optional[str]:
    for cand in COL_TS_CANDIDATES:
        if cand in columns:
            return cand
    return None


def _files_for_ticker(ticker: str, is_train: bool, sample_files: int) -> List[Path]:
    if is_train:
        files = sorted(PROCESSED_DIR.glob(f"TRAIN_{ticker}_*_V2.parquet"))
    else:
        files = sorted(PROCESSED_DIR.glob(f"*_{ticker}_*_V2.parquet"))
    if not files:
        # Fall back to any file containing the ticker
        files = sorted(PROCESSED_DIR.glob(f"*{ticker}*.parquet"))
    if sample_files and len(files) > sample_files:
        # Evenly spaced sample across the date range
        idx = np.linspace(0, len(files) - 1, sample_files, dtype=int)
        files = [files[i] for i in idx]
    return files


def compute_ticker_stats(ticker: str, is_train: bool, sample_files: int) -> Optional[dict]:
    files = _files_for_ticker(ticker, is_train, sample_files)
    if not files:
        print(f"  [{ticker}] No parquet files found; skipping.")
        return None

    print(f"  [{ticker}] Using {len(files)} sample files")

    # Peek at schema from first file
    head = pl.read_parquet(files[0], n_rows=5)
    cols = head.columns
    bid_px = _match_level_cols(cols, BID_PX_PATTERNS)
    ask_px = _match_level_cols(cols, ASK_PX_PATTERNS)
    bid_sz = _match_level_cols(cols, BID_SZ_PATTERNS)
    ask_sz = _match_level_cols(cols, ASK_SZ_PATTERNS)
    ts_col = _detect_ts_col(cols)

    has_l0_px = (0 in bid_px) and (0 in ask_px)
    has_l0_sz = (0 in bid_sz) and (0 in ask_sz)
    has_mid = COL_MID in cols

    if not (has_l0_px or has_mid):
        print(f"  [{ticker}] Could not detect price columns. Available columns:")
        print(f"    {cols}")
        return None

    spreads_bp, l0_depths, total_depths, mids = [], [], [], []
    n_rows_total = 0
    time_span_s_total = 0.0

    needed = []
    if has_mid: needed.append(COL_MID)
    if has_l0_px: needed += [bid_px[0], ask_px[0]]
    if has_l0_sz: needed += [bid_sz[0], ask_sz[0]]
    depth_cols = [bid_sz[i] for i in bid_sz] + [ask_sz[i] for i in ask_sz]
    needed += [c for c in depth_cols if c not in needed]
    if ts_col: needed.append(ts_col)
    needed = list(dict.fromkeys(needed))  # dedupe, keep order

    for f in files:
        df = pl.read_parquet(f, columns=[c for c in needed if c in cols])
        n = df.height
        n_rows_total += n

        if has_mid:
            m = df.select(COL_MID).to_numpy().flatten().astype(np.float64)
        else:
            bp = df.select(bid_px[0]).to_numpy().flatten().astype(np.float64)
            ap = df.select(ask_px[0]).to_numpy().flatten().astype(np.float64)
            m = 0.5 * (bp + ap)
        mids.append(m)

        if has_l0_px:
            bp = df.select(bid_px[0]).to_numpy().flatten().astype(np.float64)
            ap = df.select(ask_px[0]).to_numpy().flatten().astype(np.float64)
            mm = 0.5 * (bp + ap)
            valid = mm > 0
            spreads_bp.append((ap[valid] - bp[valid]) / mm[valid] * 1e4)

        if has_l0_sz:
            b0 = df.select(bid_sz[0]).to_numpy().flatten().astype(np.float64)
            a0 = df.select(ask_sz[0]).to_numpy().flatten().astype(np.float64)
            l0_depths.append(b0 + a0)

        if depth_cols:
            dsum = np.zeros(n, dtype=np.float64)
            for c in depth_cols:
                if c in df.columns:
                    dsum += df.select(c).to_numpy().flatten().astype(np.float64)
            total_depths.append(dsum)

        # Event intensity from timestamps
        if ts_col and ts_col in df.columns:
            ts = df.select(ts_col).to_numpy().flatten()
            try:
                ts_f = ts.astype("datetime64[ns]").astype(np.int64) / 1e9
                span = float(ts_f[-1] - ts_f[0])
                if span > 0:
                    time_span_s_total += span
            except (ValueError, TypeError):
                ts_f = ts.astype(np.float64)
                span = float(ts_f[-1] - ts_f[0])
                # Heuristic: if values look like nanoseconds, convert
                if span > 1e12:
                    span /= 1e9
                if span > 0:
                    time_span_s_total += span

    mids_all = np.concatenate(mids)
    mid_returns = np.diff(np.log(mids_all[mids_all > 0]))
    realized_vol = float(np.std(mid_returns)) if len(mid_returns) > 1 else float("nan")

    stats = {
        "ticker": ticker,
        "is_train_ticker": is_train,
        "n_observations": int(n_rows_total),
        "mean_mid_price": float(np.mean(mids_all)),
        "mean_spread_bp": float(np.mean(np.concatenate(spreads_bp))) if spreads_bp else None,
        "mean_l0_depth": float(np.mean(np.concatenate(l0_depths))) if l0_depths else None,
        "mean_total_depth": float(np.mean(np.concatenate(total_depths))) if total_depths else None,
        "events_per_sec": (float(n_rows_total / time_span_s_total)
                           if time_span_s_total > 0 else None),
        "realized_vol_per_event": realized_vol,
    }
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tickers", nargs="+",
                    default=list(SPLITS.train_tickers)
                            + list(SPLITS.oos_peer_tickers)
                            + list(SPLITS.oos_regime_tickers))
    ap.add_argument("--sample-files", type=int, default=5,
                    help="Number of files to sample per ticker (evenly spaced).")
    ap.add_argument("--out-csv", type=str,
                    default="descriptive_stats.csv")
    args = ap.parse_args()

    train_set = set(SPLITS.train_tickers)
    rows = []
    print("=" * 60)
    print("PER-TICKER MICROSTRUCTURE DESCRIPTIVE STATISTICS")
    print("=" * 60)
    for t in args.tickers:
        print(f"\n→ {t}")
        s = compute_ticker_stats(t, is_train=(t in train_set),
                                 sample_files=args.sample_files)
        if s is not None:
            rows.append(s)

    if not rows:
        print("\nNo statistics computed. Check the schema detection above.")
        return

    df = pl.DataFrame(rows)
    df.write_csv(args.out_csv)
    print(f"\n✓ Wrote {args.out_csv}\n")

    # Pretty print
    print(f"  {'Ticker':<7s} {'Price':>9s} {'Spread bp':>10s} {'L0 depth':>10s} "
          f"{'Tot depth':>10s} {'Evt/s':>9s} {'RV/evt':>10s}")
    print("  " + "-" * 76)
    for s in rows:
        def fmt(x, f):
            return f"{x:{f}}" if x is not None else " " * 9 + "n/a"[:0] + "n/a"
        print(f"  {s['ticker']:<7s} "
              f"{s['mean_mid_price']:>9.2f} "
              f"{(s['mean_spread_bp'] if s['mean_spread_bp'] else float('nan')):>10.2f} "
              f"{(s['mean_l0_depth'] if s['mean_l0_depth'] else float('nan')):>10.0f} "
              f"{(s['mean_total_depth'] if s['mean_total_depth'] else float('nan')):>10.0f} "
              f"{(s['events_per_sec'] if s['events_per_sec'] else float('nan')):>9.1f} "
              f"{(s['realized_vol_per_event'] if s['realized_vol_per_event'] else float('nan')):>10.2e}")


if __name__ == "__main__":
    main()
