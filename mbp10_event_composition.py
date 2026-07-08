#!/usr/bin/env python3
"""
mbp10_event_composition.py — Event-type composition of Databento MBP-10 data.

Quantifies what fraction of order-book *events* are limit-order adds, cancels,
and modifies versus actual trades, supporting the thesis claim that at
single-event resolution the overwhelming majority of MBP-10 messages rewrite
resting liquidity without moving the mid.

Databento MBP-10 `action` codes (single char):
    'A' Add | 'C' Cancel | 'M' Modify | 'T' Trade | 'F' Fill
    'R' Clear/Reset | 'N' None/Status

BEFORE RUNNING - check these against your files:
  1. DATA_DIR / FILE_GLOB: where your exported MBP-10 files live and their type.
  2. ACTION_COL: the column holding the action char. In raw Databento MBP-10
     exports this is 'action'. If your processed pipeline renamed it, set it.
  3. instrument_from_path(): must recover the ticker from your filenames.
"""

import glob
import os
import sys
import pandas as pd

# ----------------------------------------------------------------------
# CONFIG -- EDIT FOR YOUR ENVIRONMENT
# ----------------------------------------------------------------------
# Point this at wherever your exported MBP-10 parquet/csv files live on the
# server. Two common locations on your box -- uncomment/adjust the right one:
DATA_DIR = "/local/data/nko930/Thesis/data"     # <-- EDIT to your raw/processed data dir
FILE_GLOB = "*.parquet"                          # or "*.csv"
ACTION_COL = "action"                            # raw Databento MBP-10 = 'action'

ACTION_LABELS = {
    "A": "Add", "C": "Cancel", "M": "Modify",
    "T": "Trade", "F": "Fill", "R": "Clear", "N": "Status",
}
TRADE_CODES = {"T", "F"}
QUOTE_UPDATE_CODES = {"A", "C", "M"}


def instrument_from_path(path: str) -> str:
    """Recover the ticker from a filename. EDIT to match your naming scheme.
    Handles 'MSFT_2026-01-16.parquet' -> 'MSFT' and 'MSFT.parquet' -> 'MSFT'."""
    base = os.path.basename(path)
    for sep in ("_", "."):
        if sep in base:
            return base.split(sep)[0].upper()
    return base.upper()


def read_one(path: str) -> pd.DataFrame:
    if path.endswith(".parquet"):
        try:
            return pd.read_parquet(path, columns=[ACTION_COL])
        except Exception:
            df = pd.read_parquet(path)
            if ACTION_COL not in df.columns:
                raise KeyError(
                    f"Column '{ACTION_COL}' not in {os.path.basename(path)}. "
                    f"Available: {list(df.columns)[:20]}"
                )
            return df[[ACTION_COL]]
    elif path.endswith(".csv"):
        return pd.read_csv(path, usecols=[ACTION_COL])
    else:
        raise ValueError(f"Unsupported file type: {path}")


def summarise(counts: pd.Series) -> dict:
    total = int(counts.sum())
    by_label = {}
    for code, n in counts.items():
        label = ACTION_LABELS.get(str(code), f"Other({code})")
        by_label[label] = by_label.get(label, 0) + int(n)
    trades = int(sum(int(n) for c, n in counts.items() if str(c) in TRADE_CODES))
    quote_updates = int(sum(int(n) for c, n in counts.items()
                            if str(c) in QUOTE_UPDATE_CODES))
    return {
        "total_events": total,
        "trade_events": trades,
        "quote_update_events": quote_updates,
        "pct_trades": 100.0 * trades / total if total else float("nan"),
        "pct_quote_updates": 100.0 * quote_updates / total if total else float("nan"),
        "by_label": by_label,
    }


def main():
    paths = sorted(glob.glob(os.path.join(DATA_DIR, FILE_GLOB)))
    if not paths:
        print(f"No files matched {os.path.join(DATA_DIR, FILE_GLOB)}", file=sys.stderr)
        print("Edit DATA_DIR / FILE_GLOB at the top of the script.", file=sys.stderr)
        sys.exit(1)

    per_instrument_counts = {}   # ticker -> accumulated Series of raw action counts
    pooled = None

    for p in paths:
        tkr = instrument_from_path(p)
        try:
            df = read_one(p)
        except Exception as e:
            print(f"  skipping {p}: {e}", file=sys.stderr)
            continue
        c = df[ACTION_COL].astype(str).value_counts()

        # FIXED accumulation: add to existing, or initialise. The previous
        # version double-counted the first file of each ticker.
        if tkr in per_instrument_counts:
            per_instrument_counts[tkr] = per_instrument_counts[tkr].add(c, fill_value=0)
        else:
            per_instrument_counts[tkr] = c.copy()

        pooled = c.copy() if pooled is None else pooled.add(c, fill_value=0)
        print(f"  read {os.path.basename(p)}  ({int(c.sum()):,} events)")

    print("\n" + "=" * 70)
    print("PER-INSTRUMENT EVENT COMPOSITION")
    print("=" * 70)
    rows = []
    for tkr in sorted(per_instrument_counts):
        s = summarise(per_instrument_counts[tkr])
        rows.append((tkr, s))
        print(f"\n{tkr}:")
        print(f"  total events         : {s['total_events']:,}")
        print(f"  trades (T/F)         : {s['trade_events']:,}  ({s['pct_trades']:.2f}%)")
        print(f"  quote updates (A/C/M): {s['quote_update_events']:,}  ({s['pct_quote_updates']:.2f}%)")
        print(f"  breakdown by action  : {s['by_label']}")

    print("\n" + "=" * 70)
    print("POOLED ACROSS ALL INSTRUMENTS")
    print("=" * 70)
    sp = summarise(pooled)
    print(f"  total events         : {sp['total_events']:,}")
    print(f"  trades (T/F)         : {sp['trade_events']:,}  ({sp['pct_trades']:.2f}%)")
    print(f"  quote updates (A/C/M): {sp['quote_update_events']:,}  ({sp['pct_quote_updates']:.2f}%)")
    print(f"  breakdown by action  : {sp['by_label']}")

    out = []
    for tkr, s in rows:
        d = {"ticker": tkr, "total_events": s["total_events"],
             "trade_events": s["trade_events"], "pct_trades": s["pct_trades"],
             "quote_update_events": s["quote_update_events"],
             "pct_quote_updates": s["pct_quote_updates"]}
        d.update(s["by_label"])
        out.append(d)
    d = {"ticker": "POOLED", "total_events": sp["total_events"],
         "trade_events": sp["trade_events"], "pct_trades": sp["pct_trades"],
         "quote_update_events": sp["quote_update_events"],
         "pct_quote_updates": sp["pct_quote_updates"]}
    d.update(sp["by_label"])
    out.append(d)

    out_path = os.path.join(os.path.expanduser("~"), "claude",
                            "results_export", "event_composition.csv")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    pd.DataFrame(out).to_csv(out_path, index=False)
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
