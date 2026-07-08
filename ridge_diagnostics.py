"""
ridge_diagnostics.py — Full diagnostic toolkit for the micro-price referee.

Produces a thesis-ready diagnostic report for the Ridge referee calibration:

1. COEFFICIENTS
   - Point estimates β̂_i for each of the 10 OFI levels
   - Bootstrap 95% confidence intervals (block bootstrap to respect temporal
     dependence in event-stream data)
   - Variance inflation factors (VIF) to quantify multicollinearity — this
     is precisely why we use Ridge rather than OLS

2. RESIDUAL ANALYSIS
   - Residuals vs fitted values (heteroscedasticity)
   - Residual histogram with normal overlay (distributional assumption)
   - Q-Q plot against normal (tail behaviour)
   - Lag-1 autocorrelation + Durbin-Watson statistic
   - Breusch-Pagan test for heteroscedasticity

3. HORIZON SCAN
   - R² CV across horizons {1, 2, 5, 10, 20, 50, 100} for the chosen ticker
   - Identifies the OFI-signal decay shoulder empirically

4. INTERPRETATION
   - Each β̂_i is the marginal contribution of OFI at level i to the
     next-h-step Δmid forecast (cf. Cont, Kukanov & Stoikov 2014, Eq. 7).
   - Sign and magnitude per level tells us where the predictive content sits:
     β̂_0 > β̂_5 means top-of-book OFI carries more information than deep-book.

The script writes a multi-panel PNG figure and a JSON report.

Usage:
    python ridge_diagnostics.py --ticker MSFT --horizon 5 \\
        --out-png ridge_diag_msft.png --out-json ridge_diag_msft.json
"""
from __future__ import annotations

import sys
import json
import argparse
from pathlib import Path
from typing import List, Tuple, Dict

import numpy as np
import polars as pl
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.linear_model import Ridge

sys.path.insert(0, str(Path(__file__).parent))
from constants import (
    PROCESSED_DIR, WEIGHTS_DIR_V3, OFI_COLS,
    RIDGE_LAMBDAS, SPLITS,
)


# ----------------------------------------------------------------------
# 1. Data loading
# ----------------------------------------------------------------------
def load_calibration_data(
    ticker: str,
    is_train_ticker: bool,
    horizon: int,
    max_rows: int = 5_000_000,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Load (X, y) for Ridge: X is OFI features, y is Δmid at horizon h."""
    if is_train_ticker:
        files = sorted(PROCESSED_DIR.glob(f"TRAIN_{ticker}_*_V2.parquet"))
    else:
        all_files = sorted(PROCESSED_DIR.glob(f"*_{ticker}_*_V2.parquet"))
        cutoff = int(len(all_files) * 0.8)
        files = all_files[:cutoff]

    if not files:
        raise FileNotFoundError(f"No parquets for {ticker}")

    X_chunks, y_chunks = [], []
    for f in files:
        df = pl.read_parquet(f, columns=OFI_COLS + ["mid_price"])
        ofi = df.select(OFI_COLS).to_numpy().astype(np.float32)
        mid = df.select("mid_price").to_numpy().flatten().astype(np.float32)
        if len(mid) <= horizon:
            continue
        # Target: Δmid from t to t+horizon, computed WITHIN one parquet (≡ one
        # trading session). This is critical: cross-file targets would inject
        # overnight gaps and bias the calibration.
        y_chunks.append(mid[horizon:] - mid[:-horizon])
        X_chunks.append(ofi[:-horizon])

    X = np.concatenate(X_chunks, axis=0)
    y = np.concatenate(y_chunks)

    if len(y) > max_rows:
        rng = np.random.default_rng(seed)
        # Random subsample but keep INDICES SORTED so the autocorrelation
        # diagnostics still see a representative temporal structure.
        keep = np.sort(rng.choice(len(y), size=max_rows, replace=False))
        X, y = X[keep], y[keep]

    return X, y


# ----------------------------------------------------------------------
# 2. Variance inflation factors
# ----------------------------------------------------------------------
def compute_vif(X: np.ndarray, feature_names: List[str]) -> Dict[str, float]:
    """VIF_j = 1 / (1 - R²_j) where R²_j is from regressing X_j on the others.

    VIF > 10 indicates serious multicollinearity (Belsley/Kuh/Welsch 1980).
    We expect VIF >> 10 here, which justifies Ridge over OLS.
    """
    vifs = {}
    for j, name in enumerate(feature_names):
        Xj = X[:, j]
        X_others = np.delete(X, j, axis=1)
        # Closed-form OLS: β̂ = (X'X)⁻¹ X'y
        XtX = X_others.T @ X_others
        Xty = X_others.T @ Xj
        try:
            beta = np.linalg.solve(XtX + 1e-9 * np.eye(XtX.shape[0]), Xty)
            pred = X_others @ beta
            ss_res = float(np.sum((Xj - pred) ** 2))
            ss_tot = float(np.sum((Xj - Xj.mean()) ** 2))
            r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
            vifs[name] = float(1.0 / max(1e-9, 1.0 - r2))
        except np.linalg.LinAlgError:
            vifs[name] = float("nan")
    return vifs


# ----------------------------------------------------------------------
# 3. Block bootstrap for β̂ confidence intervals
# ----------------------------------------------------------------------
def block_bootstrap_betas(
    X: np.ndarray,
    y: np.ndarray,
    lam: float,
    n_boot: int = 200,
    block_size: int = 1000,
    seed: int = 42,
) -> np.ndarray:
    """Resample contiguous blocks of (X, y) to respect temporal dependence,
    fit Ridge on each resample, return (n_boot, p) array of β̂ estimates.

    Block bootstrap is appropriate here because event-stream OFI is highly
    autocorrelated within short windows; iid bootstrap underestimates
    standard errors. cf. Künsch 1989 ('The Jackknife and the Bootstrap
    for General Stationary Observations').
    """
    rng = np.random.default_rng(seed)
    n, p = X.shape
    n_blocks = n // block_size
    betas = np.zeros((n_boot, p), dtype=np.float32)

    for b in range(n_boot):
        # Sample n_blocks block START positions with replacement
        starts = rng.integers(0, n - block_size, size=n_blocks)
        idx = np.concatenate([np.arange(s, s + block_size) for s in starts])
        Xb, yb = X[idx], y[idx]
        model = Ridge(alpha=lam, fit_intercept=False)
        model.fit(Xb, yb)
        betas[b] = model.coef_

    return betas


# ----------------------------------------------------------------------
# 4. Heteroscedasticity & autocorrelation tests
# ----------------------------------------------------------------------
def durbin_watson(resid: np.ndarray) -> float:
    """DW ∈ [0, 4]. DW = 2 → no autocorrelation. DW < 2 → positive autocorr."""
    d = np.diff(resid)
    return float(np.sum(d ** 2) / max(np.sum(resid ** 2), 1e-12))


def breusch_pagan(X: np.ndarray, resid: np.ndarray) -> Tuple[float, float]:
    """Breusch-Pagan test. H0: homoscedasticity.

    Regress squared residuals on X; the test statistic is n × R² which is
    χ²(p) under H0. Returns (statistic, p_value).
    """
    sq_res = resid ** 2
    n, p = X.shape
    # Regress sq_res on X
    XtX = X.T @ X + 1e-9 * np.eye(p)
    beta = np.linalg.solve(XtX, X.T @ sq_res)
    pred = X @ beta
    ss_res = float(np.sum((sq_res - pred) ** 2))
    ss_tot = float(np.sum((sq_res - sq_res.mean()) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
    stat = n * r2
    pval = 1.0 - stats.chi2.cdf(stat, df=p)
    return float(stat), float(pval)


# ----------------------------------------------------------------------
# 5. Horizon scan (Ridge R² across h)
# ----------------------------------------------------------------------
def horizon_scan(
    ticker: str, is_train_ticker: bool,
    horizons: List[int] = [1, 2, 5, 10, 20, 50, 100],
    lam: float = 1.0,
    max_rows: int = 2_000_000,
) -> Dict[int, float]:
    """For each h, fit Ridge and report R²."""
    out = {}
    for h in horizons:
        X, y = load_calibration_data(ticker, is_train_ticker, h, max_rows=max_rows)
        n_train = int(0.8 * len(y))
        model = Ridge(alpha=lam, fit_intercept=False)
        model.fit(X[:n_train], y[:n_train])
        pred = model.predict(X[n_train:])
        ss_res = float(np.mean((y[n_train:] - pred) ** 2))
        ss_tot = float(np.var(y[n_train:])) + 1e-12
        out[h] = 1.0 - ss_res / ss_tot
    return out


# ----------------------------------------------------------------------
# 6. Main report
# ----------------------------------------------------------------------
def run_full_diagnostics(
    ticker: str,
    horizon: int,
    lam: float,
    is_train_ticker: bool,
    max_rows: int = 5_000_000,
    out_png: str = "ridge_diag.png",
    out_json: str = "ridge_diag.json",
):
    print(f"\n=== Ridge Diagnostics — {ticker} (h={horizon}, λ={lam}) ===\n")

    # ---- Load data ----
    X, y = load_calibration_data(ticker, is_train_ticker, horizon, max_rows=max_rows)
    n, p = X.shape
    print(f"  N = {n:,}  features = {p}\n")

    # ---- Fit ----
    model = Ridge(alpha=lam, fit_intercept=False)
    model.fit(X, y)
    beta = model.coef_
    pred = model.predict(X)
    resid = y - pred
    r2_in = 1.0 - float(np.var(resid)) / max(float(np.var(y)), 1e-12)
    print(f"  In-sample R² = {r2_in:.6f}")
    print(f"  Residual SD = {np.std(resid):.4e},  σ(y) = {np.std(y):.4e}\n")

    # ---- VIF ----
    print("  Computing VIFs (multicollinearity)...")
    vifs = compute_vif(X, OFI_COLS)
    print("    Top 3 VIFs:")
    for k, v in sorted(vifs.items(), key=lambda kv: -kv[1])[:3]:
        print(f"      {k}: {v:.2f}")
    print()

    # ---- Bootstrap CIs ----
    print("  Block bootstrapping β̂ (200 reps, block_size=1000)...")
    boot_betas = block_bootstrap_betas(X, y, lam, n_boot=200, block_size=1000)
    ci_lo = np.percentile(boot_betas, 2.5, axis=0)
    ci_hi = np.percentile(boot_betas, 97.5, axis=0)
    ci_zero = (ci_lo <= 0) & (ci_hi >= 0)  # CI straddles zero → not significant
    n_sig = int((~ci_zero).sum())
    print(f"    {n_sig}/{p} coefficients have 95% CI excluding zero\n")

    # ---- Assumption checks ----
    dw = durbin_watson(resid)
    bp_stat, bp_pval = breusch_pagan(X, resid)
    skew = float(stats.skew(resid))
    kurt = float(stats.kurtosis(resid, fisher=True))  # excess kurtosis

    print(f"  Residual diagnostics:")
    print(f"    Durbin-Watson  = {dw:.4f}  (2.0 = no autocorr, <2 = pos autocorr)")
    print(f"    Breusch-Pagan  = {bp_stat:.2f}  (p = {bp_pval:.2e})")
    print(f"    Skewness       = {skew:+.3f}")
    print(f"    Excess kurtosis= {kurt:+.3f}  (0 = normal; high = fat tails)\n")

    # ---- Horizon scan ----
    print("  Horizon R² scan...")
    h_scan = horizon_scan(ticker, is_train_ticker)
    for h, r2 in h_scan.items():
        marker = " ←" if h == horizon else ""
        print(f"    h={h:3d}  R²_OOS = {r2:+.6f}{marker}")
    print()

    # ---- Figure ----
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    fig.suptitle(f"Ridge referee diagnostics — {ticker}, h={horizon}, λ={lam}",
                 fontsize=14)

    # 1) Coefficients with CIs
    ax = axes[0, 0]
    levels = np.arange(p)
    ax.errorbar(levels, beta, yerr=[beta - ci_lo, ci_hi - beta],
                fmt="o", capsize=4, color="steelblue")
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xticks(levels)
    ax.set_xticklabels([f"L{i}" for i in range(p)], rotation=45)
    ax.set_title("β̂ with 95% block-bootstrap CI")
    ax.set_xlabel("OFI level")
    ax.set_ylabel("β̂")

    # 2) Residuals vs fitted
    ax = axes[0, 1]
    sample = np.random.default_rng(0).choice(len(resid), size=min(50_000, len(resid)),
                                              replace=False)
    ax.scatter(pred[sample], resid[sample], s=2, alpha=0.3, color="steelblue")
    ax.axhline(0, color="k", lw=0.5)
    ax.set_title(f"Residuals vs fitted  (BP p = {bp_pval:.2e})")
    ax.set_xlabel("ŷ")
    ax.set_ylabel("residual")

    # 3) Residual histogram + normal overlay
    ax = axes[0, 2]
    ax.hist(resid[sample], bins=80, density=True, color="steelblue",
            alpha=0.6, edgecolor="white")
    xs = np.linspace(resid.min(), resid.max(), 200)
    ax.plot(xs, stats.norm.pdf(xs, 0, np.std(resid)), "r-", lw=1.5,
            label="N(0, σ̂)")
    ax.set_title(f"Residual distribution  (excess kurt = {kurt:+.2f})")
    ax.legend()

    # 4) Q-Q plot
    ax = axes[1, 0]
    stats.probplot(resid[sample], dist="norm", plot=ax)
    ax.get_lines()[0].set_markersize(2)
    ax.get_lines()[0].set_alpha(0.3)
    ax.set_title("Q-Q plot (residuals vs normal)")

    # 5) Horizon R² scan
    ax = axes[1, 1]
    hs = list(h_scan.keys())
    rs = [h_scan[h] for h in hs]
    ax.plot(hs, rs, "o-", color="steelblue")
    ax.set_xscale("log")
    ax.axvline(horizon, color="r", linestyle="--", alpha=0.5,
               label=f"chosen h={horizon}")
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xlabel("horizon (events)")
    ax.set_ylabel("R²_OOS")
    ax.set_title("Horizon scan")
    ax.legend()

    # 6) VIF bars
    ax = axes[1, 2]
    vif_vals = [vifs[c] for c in OFI_COLS]
    ax.bar(levels, vif_vals, color="steelblue")
    ax.axhline(10, color="r", linestyle="--", alpha=0.5, label="VIF=10 threshold")
    ax.set_xticks(levels)
    ax.set_xticklabels([f"L{i}" for i in range(p)], rotation=45)
    ax.set_ylabel("VIF")
    ax.set_title("Variance Inflation Factors")
    ax.legend()

    plt.tight_layout(rect=[0, 0, 1, 0.97])
    plt.savefig(out_png, dpi=120, bbox_inches="tight")
    print(f"  ✓ Figure → {out_png}")

    # ---- JSON report ----
    report = {
        "ticker": ticker,
        "horizon": horizon,
        "lambda": lam,
        "n_samples": int(n),
        "r2_in_sample": float(r2_in),
        "beta": [float(b) for b in beta],
        "ci_lo_95": [float(b) for b in ci_lo],
        "ci_hi_95": [float(b) for b in ci_hi],
        "n_significant_coeffs": n_sig,
        "vifs": {k: float(v) for k, v in vifs.items()},
        "durbin_watson": float(dw),
        "breusch_pagan_stat": float(bp_stat),
        "breusch_pagan_pval": float(bp_pval),
        "residual_skewness": float(skew),
        "residual_excess_kurtosis": float(kurt),
        "horizon_scan_r2": {str(k): float(v) for k, v in h_scan.items()},
    }
    with open(out_json, "w") as f:
        json.dump(report, f, indent=2)
    print(f"  ✓ Report → {out_json}\n")
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ticker", required=True)
    p.add_argument("--horizon", type=int, default=5)
    p.add_argument("--lam", type=float, default=1.0)
    p.add_argument("--max-rows", type=int, default=5_000_000)
    p.add_argument("--out-png", type=str, default="ridge_diag.png")
    p.add_argument("--out-json", type=str, default="ridge_diag.json")
    args = p.parse_args()

    is_train = args.ticker in SPLITS.train_tickers
    run_full_diagnostics(
        args.ticker, args.horizon, args.lam, is_train,
        max_rows=args.max_rows,
        out_png=args.out_png, out_json=args.out_json,
    )