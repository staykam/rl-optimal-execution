"""
microprice_calibrator.py — Per-ticker Ridge calibration of the micro-price referee.

Mathematical setup
------------------
We model the k-step-ahead mid-price change as a linear function of multi-level
standardized order flow imbalance:

    ΔP_{t+k} = Σ_{i=0}^{9} β_i · OFI^z_{i,t} + ε_t                          (Eq. 3.1)

with ε_t ~ N(0, σ²) and OFI^z standardized via a rolling z-score (already
in the V2 parquets). The closed-form Ridge estimator is

    β̂ = (Xᵀ X + λ I)⁻¹ Xᵀ y                                                 (Eq. 3.1')

where the L2 penalty λ shrinks correlated coefficients toward zero. We
select λ by k-fold cross-validation, minimizing OOS MSE.

Then the micro-price referee at run time is

    P^μ_t = P^mid_t + Σ_i β̂_i · OFI^z_{i,t}                                  (Eq. 3.2)

Why Ridge specifically
----------------------
The 10 OFI features are highly multicollinear (queue dynamics at adjacent
book levels are correlated). OLS gives unstable β̂ with high variance. Ridge
has a Bayesian interpretation as imposing β_i ~ N(0, λ⁻¹) priors, which
stabilizes coefficient estimates and improves OOS MSE — typically by 20-50%
for LOB-feature regressions (cf. Cont, Kukanov, Stoikov 2014).

Train/test discipline
---------------------
For each ticker we fit β̂ on the TRAIN portion of the data (per the splits
in constants.SPLITS). For the cross-asset OOS tickers (ORCL, SAP, SPY), we
fit β̂ on the first 80% of their available data and never use the last 20%
for calibration — the policy never sees this data either, so the OOS
evaluation is honest.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Tuple, List, Optional
import argparse

import numpy as np
import polars as pl
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

sys.path.insert(0, str(Path(__file__).parent))
from constants import (
    PROCESSED_DIR, WEIGHTS_DIR_V3, OFI_COLS, SPLITS,
    RIDGE_HORIZON_STEPS, RIDGE_LAMBDAS, RIDGE_CV_FOLDS,
)


def _load_train_data_for_ticker(
    ticker: str,
    is_train_ticker: bool,
    horizon: int = RIDGE_HORIZON_STEPS,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load OFI features and forward ΔP for one ticker.

    For train tickers (MSFT, ASML, CRM): use files matching TRAIN_<ticker>_*.parquet
    For OOS tickers (ORCL, SAP, SPY):    use the first 80% of all available files
                                          (file split is chronological because
                                          file names contain dates and we sort them).
    """
    if is_train_ticker:
        files = sorted(PROCESSED_DIR.glob(f"TRAIN_{ticker}_*_V2.parquet"))
    else:
        all_files = sorted(PROCESSED_DIR.glob(f"*_{ticker}_*_V2.parquet"))
        # First 80% chronologically
        cutoff = int(len(all_files) * 0.8)
        files = all_files[:cutoff]

    if not files:
        raise FileNotFoundError(f"No parquets found for {ticker}")

    print(f"  [{ticker}] Loading {len(files)} files for calibration...")

    X_chunks: List[np.ndarray] = []
    y_chunks: List[np.ndarray] = []

    for f in files:
        # Stream each file lazily — never load full dataset in memory
        df = pl.read_parquet(f, columns=OFI_COLS + ["mid_price"])
        ofi = df.select(OFI_COLS).to_numpy().astype(np.float32)
        mid = df.select("mid_price").to_numpy().flatten().astype(np.float32)

        if len(mid) <= horizon:
            continue

        # Target: ΔP from t to t+horizon, within the SAME file
        # (avoids overnight jumps because each file = one trading session)
        delta_p = mid[horizon:] - mid[:-horizon]
        X = ofi[:-horizon]

        X_chunks.append(X)
        y_chunks.append(delta_p)
        del df, ofi, mid  # free per-file memory

    X = np.concatenate(X_chunks, axis=0)
    y = np.concatenate(y_chunks, axis=0)
    print(f"  [{ticker}] Calibration matrix: X={X.shape}, y={y.shape}")
    return X, y


def calibrate_ridge_for_ticker(
    ticker: str,
    is_train_ticker: bool,
    save_dir: Path = WEIGHTS_DIR_V3,
    horizon: int = RIDGE_HORIZON_STEPS,
    lambdas: List[float] = RIDGE_LAMBDAS,
    cv_folds: int = RIDGE_CV_FOLDS,
) -> dict:
    """
    Fit Ridge with CV-selected λ for one ticker. Save β̂ and metadata.

    Returns a dict with the calibration summary for logging.
    """
    X, y = _load_train_data_for_ticker(ticker, is_train_ticker, horizon)

    # 5-fold CV across the lambda grid
    kf = KFold(n_splits=cv_folds, shuffle=True, random_state=42)
    cv_mse: dict[float, float] = {}

    for lam in lambdas:
        fold_mses: List[float] = []
        for train_idx, val_idx in kf.split(X):
            model = Ridge(alpha=lam, fit_intercept=False)
            model.fit(X[train_idx], y[train_idx])
            pred = model.predict(X[val_idx])
            fold_mses.append(float(np.mean((pred - y[val_idx]) ** 2)))
        cv_mse[lam] = float(np.mean(fold_mses))

    best_lambda = min(cv_mse, key=cv_mse.get)
    print(
        f"  [{ticker}] CV MSE: " +
        ", ".join(f"λ={k:.0e}→{v:.3e}" for k, v in cv_mse.items()) +
        f"  → best λ={best_lambda:.0e}"
    )

    # Final fit on ALL calibration data with best λ
    final_model = Ridge(alpha=best_lambda, fit_intercept=False)
    final_model.fit(X, y)
    beta = final_model.coef_.astype(np.float32)

    # Diagnostics
    y_pred = final_model.predict(X)
    in_sample_r2 = 1.0 - np.var(y - y_pred) / max(np.var(y), 1e-12)

    # Persist
    save_dir.mkdir(parents=True, exist_ok=True)
    np.save(save_dir / f"beta_{ticker}.npy", beta)
    np.save(save_dir / f"lambda_{ticker}.npy", np.array([best_lambda], dtype=np.float32))

    summary = {
        "ticker": ticker,
        "horizon_steps": horizon,
        "n_samples": int(X.shape[0]),
        "best_lambda": float(best_lambda),
        "cv_mse": cv_mse,
        "in_sample_r2": float(in_sample_r2),
        "beta_norm": float(np.linalg.norm(beta)),
    }
    print(f"  [{ticker}] β̂ ‖·‖₂ = {summary['beta_norm']:.4e},  R² = {in_sample_r2:.4f}")
    return summary


def calibrate_all() -> List[dict]:
    """Calibrate β̂ for every ticker in SPLITS."""
    summaries: List[dict] = []

    print("=" * 60)
    print("MICRO-PRICE RIDGE CALIBRATION (V3)")
    print("=" * 60)

    all_tickers = (
        [(t, True) for t in SPLITS.train_tickers]
        + [(t, False) for t in SPLITS.oos_peer_tickers]
        + [(t, False) for t in SPLITS.oos_regime_tickers]
    )

    for ticker, is_train in all_tickers:
        print(f"\n→ {ticker} (train_ticker={is_train})")
        try:
            s = calibrate_ridge_for_ticker(ticker, is_train_ticker=is_train)
            summaries.append(s)
        except FileNotFoundError as e:
            print(f"  SKIP: {e}")

    # Persist summary
    import json
    summary_path = WEIGHTS_DIR_V3 / "calibration_summary.json"
    with open(summary_path, "w") as f:
        json.dump(
            [{k: v for k, v in s.items() if k != "cv_mse"} for s in summaries],
            f, indent=2
        )
    print(f"\n✓ Summary saved to {summary_path}")

    return summaries


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ticker", default=None, help="Single ticker, or all if omitted")
    args = p.parse_args()

    if args.ticker:
        is_train = args.ticker in SPLITS.train_tickers
        calibrate_ridge_for_ticker(args.ticker, is_train_ticker=is_train)
    else:
        calibrate_all()
