"""
evaluate_oos_v3.py — Triple-paired OOS evaluation: PPO vs TWAP vs Almgren-Chriss.

Three regimes:
  1. Temporal OOS:    same tickers (MSFT, ASML, CRM), held-out test month
  2. Cross-asset OOS: unseen peers (ORCL, SAP) — uses per-ticker β and KNN
  3. Regime OOS:      SPY ETF — uses per-ticker β and KNN

Paired evaluation
-----------------
For each episode:
  1. Reset env with a specific seed → records initial_idx
  2. Run PPO; record metrics
  3. Reset env with the SAME seed AND options={"forced_start_idx": initial_idx}
  4. Run TWAP; record metrics
  5. Reset again with same seed and forced_start_idx
  6. Run AC; record metrics

Because each agent triggers different KNN paths after their first trade, the
paths diverge — but they ALL start from the same initial LOB state, so the
benchmark is well-defined. We freeze the env RNG at episode start for each
agent to make the KNN draws reproducible within a single agent's run.
"""
from __future__ import annotations

import sys
import json
import argparse
from pathlib import Path
from typing import Dict, List, Tuple
from dataclasses import dataclass, field

import numpy as np
import polars as pl

from stable_baselines3 import PPO

sys.path.insert(0, str(Path(__file__).parent))
from constants import (
    RESULTS_DIR, SPLITS, DEFAULT_INITIAL_INVENTORY, WALL_TIME_HORIZONS_SEC,
)
from optimal_execution_env_v3 import (
    OptimalExecutionEnvV3, make_env, TWAPAgentV3, AlmgrenChrissAgentV3,
)


# ============================================================
@dataclass
class EpisodeResult:
    total_is: float = 0.0
    final_inventory: int = 0
    terminal_penalty_hit: bool = False
    steps: int = 0
    actions: List[int] = field(default_factory=list)
    inventory_traj: List[int] = field(default_factory=list)
    elapsed_traj: List[float] = field(default_factory=list)


@dataclass
class RegimeResults:
    regime: str
    ticker: str
    wall_seconds: float
    n_episodes: int
    ppo: List[EpisodeResult] = field(default_factory=list)
    twap: List[EpisodeResult] = field(default_factory=list)
    ac: List[EpisodeResult] = field(default_factory=list)

    def summary_row(self) -> dict:
        def stats(results: List[EpisodeResult]) -> Tuple[float, float, float]:
            is_arr = np.array([r.total_is for r in results])
            tp_rate = float(np.mean([r.terminal_penalty_hit for r in results]))
            return float(is_arr.mean()), float(is_arr.std()), tp_rate

        ppo_m, ppo_s, ppo_tp = stats(self.ppo)
        twap_m, twap_s, twap_tp = stats(self.twap)
        ac_m, ac_s, ac_tp = stats(self.ac)

        def improvement(baseline_mean: float) -> float:
            if baseline_mean == 0:
                return 0.0
            return (baseline_mean - ppo_m) / abs(baseline_mean) * 100

        return {
            "regime": self.regime,
            "ticker": self.ticker,
            "wall_seconds": self.wall_seconds,
            "n": self.n_episodes,
            "ppo_mean_is": ppo_m, "ppo_std_is": ppo_s, "ppo_tp_rate": ppo_tp,
            "twap_mean_is": twap_m, "twap_std_is": twap_s, "twap_tp_rate": twap_tp,
            "ac_mean_is": ac_m, "ac_std_is": ac_s, "ac_tp_rate": ac_tp,
            "ppo_vs_twap_pct": improvement(twap_m),
            "ppo_vs_ac_pct": improvement(ac_m),
        }


# ============================================================
def _run_one_agent(
    env: OptimalExecutionEnvV3,
    agent,
    is_ppo: bool,
    forced_start_idx: int,
    seed: int,
) -> EpisodeResult:
    """Run one agent through one episode starting at forced_start_idx."""
    obs, _ = env.reset(seed=seed, options={"forced_start_idx": forced_start_idx})
    result = EpisodeResult()
    result.inventory_traj.append(env.inventory)
    result.elapsed_traj.append(0.0)
    done = False
    while not done:
        if is_ppo:
            action, _ = agent.predict(obs, deterministic=True)
            action = int(np.asarray(action).item())
        else:
            action = agent.predict_action(env)
        obs, _, term, trunc, info = env.step(action)
        done = term or trunc
        result.total_is += float(info["implementation_shortfall_step"])
        result.actions.append(int(action))
        result.inventory_traj.append(int(info["inventory"]))
        elapsed_s = env.elapsed_ns / 1e9
        result.elapsed_traj.append(elapsed_s)
        if info.get("terminal_penalty_applied"):
            result.terminal_penalty_hit = True
    result.final_inventory = env.inventory
    result.steps = len(result.actions)
    return result


def evaluate_regime(
    model_path: str,
    regime: str,
    ticker: str,
    wall_seconds: float,
    n_episodes: int = 100,
    knn_ticker_override: str = None,
    referee_ticker_override: str = None,
    ac_lambda: float = 1e-6,
) -> RegimeResults:
    """
    Run paired PPO/TWAP/AC evaluation on one ticker.

    For cross-asset / regime OOS, pass knn_ticker_override and
    referee_ticker_override to specify which ticker's BallTree and
    referee-β to use. The default (None) uses the eval ticker's own.
    """
    print(f"\n--- {regime} {ticker} (W={wall_seconds}s, N={n_episodes}) ---")

    is_train_ticker = ticker in SPLITS.train_tickers
    env = make_env(
        ticker=ticker,
        wall_time_seconds=wall_seconds,
        is_train=False if is_train_ticker else True,  # OOS sessions
        test_start_date=SPLITS.test_start_date if is_train_ticker else None,
        train_end_date=SPLITS.train_end_date if not is_train_ticker else None,
        knn_ticker_override=knn_ticker_override,
        referee_ticker_override=referee_ticker_override,
        rng_seed=0,  # base seed, overridden per-episode
    )

    ppo_model = PPO.load(model_path)
    twap = TWAPAgentV3(
        initial_inventory=DEFAULT_INITIAL_INVENTORY,
        wall_time_seconds=wall_seconds,
    )
    # Per-ticker σ, η for AC — estimate from data
    sigma, eta = _estimate_ac_params(env)
    ac = AlmgrenChrissAgentV3(
        initial_inventory=DEFAULT_INITIAL_INVENTORY,
        wall_time_seconds=wall_seconds,
        risk_aversion=ac_lambda,
        sigma=sigma,
        eta=eta,
    )

    results = RegimeResults(
        regime=regime, ticker=ticker,
        wall_seconds=wall_seconds, n_episodes=n_episodes,
    )

    for ep in range(n_episodes):
        seed = 10_000 + ep
        # Sample initial idx via PPO's reset, then force the same on TWAP/AC
        obs, info = env.reset(seed=seed)
        initial_idx = int(info["initial_idx"])

        ppo_res = _run_one_agent(env, ppo_model, True, initial_idx, seed)
        twap_res = _run_one_agent(env, twap, False, initial_idx, seed)
        ac_res = _run_one_agent(env, ac, False, initial_idx, seed)

        results.ppo.append(ppo_res)
        results.twap.append(twap_res)
        results.ac.append(ac_res)

        if (ep + 1) % 20 == 0:
            row = results.summary_row()
            print(
                f"  ep {ep+1}/{n_episodes}  "
                f"PPO {row['ppo_mean_is']:>8.2f} | "
                f"TWAP {row['twap_mean_is']:>8.2f} | "
                f"AC {row['ac_mean_is']:>8.2f} | "
                f"Δvs TWAP {row['ppo_vs_twap_pct']:+5.1f}%"
            )

    row = results.summary_row()
    print(
        f"  ✓ Done: PPO {row['ppo_mean_is']:.2f}±{row['ppo_std_is']:.2f}, "
        f"TWAP {row['twap_mean_is']:.2f}±{row['twap_std_is']:.2f}, "
        f"AC {row['ac_mean_is']:.2f}±{row['ac_std_is']:.2f}"
    )
    return results


def _estimate_ac_params(env: OptimalExecutionEnvV3) -> Tuple[float, float]:
    """
    Estimate Almgren-Chriss σ (vol of mid-price) and η (impact coefficient)
    from a sample of the data, in per-second units.
    """
    n = min(50_000, env.arrays.n_rows - 100)
    rng = np.random.default_rng(42)
    idx = np.sort(rng.choice(env.arrays.n_rows - 100, size=n, replace=False))
    mids = np.asarray(env.arrays.mids[idx], dtype=np.float64)
    ts = np.asarray(env.arrays.ts_event[idx], dtype=np.int64)
    dt_s = np.diff(ts) / 1e9
    dt_s = np.where(dt_s > 0, dt_s, 1.0)
    rets = np.diff(mids) / mids[:-1]
    # Per-second vol via dt-scaled returns
    sigma = float(np.std(rets / np.sqrt(dt_s)))
    # η: rough estimate as median bid-spread distance scaled
    vbids = np.asarray(env.arrays.bid_volumes[idx], dtype=np.float64)
    vbids = vbids[vbids > 0]
    eta = float(1.0 / (np.median(vbids) + 1.0)) if len(vbids) else 0.01
    return max(sigma, 1e-6), max(eta, 1e-6)


# ============================================================
def evaluate_all(
    model_path: str,
    wall_seconds: float = 300.0,
    n_episodes: int = 100,
) -> Dict[str, RegimeResults]:
    """Run full OOS suite."""
    all_results: Dict[str, RegimeResults] = {}

    # 1. Temporal OOS
    for t in SPLITS.train_tickers:
        key = f"temporal_{t}"
        all_results[key] = evaluate_regime(
            model_path=model_path,
            regime="Temporal OOS", ticker=t,
            wall_seconds=wall_seconds, n_episodes=n_episodes,
        )

    # 2. Cross-asset OOS
    for t in SPLITS.oos_peer_tickers:
        key = f"cross_{t}"
        all_results[key] = evaluate_regime(
            model_path=model_path,
            regime="Cross-Asset OOS", ticker=t,
            wall_seconds=wall_seconds, n_episodes=n_episodes,
            # Use t's OWN BallTree and β (we built indices for OOS tickers too)
            knn_ticker_override=None,
            referee_ticker_override=None,
        )

    # 3. Regime OOS (SPY)
    for t in SPLITS.oos_regime_tickers:
        key = f"regime_{t}"
        all_results[key] = evaluate_regime(
            model_path=model_path,
            regime="Regime OOS", ticker=t,
            wall_seconds=wall_seconds, n_episodes=n_episodes,
        )

    _save_summary(all_results, model_path, wall_seconds)
    return all_results


def _save_summary(
    results: Dict[str, RegimeResults],
    model_path: str,
    wall_seconds: float,
) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    rows = [res.summary_row() for res in results.values()]
    df = pl.DataFrame(rows)
    out = RESULTS_DIR / f"oos_v3_W{int(wall_seconds)}.csv"
    df.write_csv(out)
    print(f"\n✓ Summary → {out}")

    # Also save per-episode JSON for plotting
    detailed = {
        key: {
            "summary": res.summary_row(),
            "ppo_is": [r.total_is for r in res.ppo],
            "twap_is": [r.total_is for r in res.twap],
            "ac_is": [r.total_is for r in res.ac],
            "ppo_actions": [r.actions for r in res.ppo[:20]],  # truncate
        }
        for key, res in results.items()
    }
    with open(RESULTS_DIR / f"oos_v3_W{int(wall_seconds)}_detailed.json", "w") as f:
        json.dump(detailed, f, indent=2, default=str)

    print(f"\n{'Regime':<25} {'Ticker':<6} {'PPO IS':>10} {'TWAP IS':>10} "
          f"{'AC IS':>10} {'ΔTWAP':>8} {'ΔAC':>8}")
    print("-" * 90)
    for r in rows:
        print(
            f"{r['regime']:<25} {r['ticker']:<6} "
            f"{r['ppo_mean_is']:>10.2f} {r['twap_mean_is']:>10.2f} "
            f"{r['ac_mean_is']:>10.2f} "
            f"{r['ppo_vs_twap_pct']:>+7.1f}% {r['ppo_vs_ac_pct']:>+7.1f}%"
        )


def evaluate_horizon_sweep(
    model_path: str,
    ticker: str = "MSFT",
    horizons: List[int] = None,
    n_episodes: int = 50,
) -> List[dict]:
    """Sweep over wall-time horizons for one ticker, e.g. for thesis Figure."""
    if horizons is None:
        horizons = WALL_TIME_HORIZONS_SEC

    is_train_ticker = ticker in SPLITS.train_tickers
    regime = "Temporal OOS" if is_train_ticker else "Cross-Asset OOS"

    sweep: List[dict] = []
    for W in horizons:
        try:
            res = evaluate_regime(
                model_path=model_path,
                regime=regime, ticker=ticker,
                wall_seconds=W, n_episodes=n_episodes,
            )
            sweep.append(res.summary_row())
        except Exception as e:
            print(f"  !! W={W}s failed: {e}")

    out = RESULTS_DIR / f"horizon_sweep_{ticker}.csv"
    pl.DataFrame(sweep).write_csv(out)
    print(f"\n✓ Sweep → {out}")
    return sweep


# ============================================================
if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model-path", required=True)
    p.add_argument("--mode", choices=["full", "sweep", "single"], default="full")
    p.add_argument("--wall-seconds", type=float, default=300.0)
    p.add_argument("--n-episodes", type=int, default=100)
    p.add_argument("--ticker", default="MSFT")
    args = p.parse_args()

    if args.mode == "full":
        evaluate_all(args.model_path, args.wall_seconds, args.n_episodes)
    elif args.mode == "sweep":
        evaluate_horizon_sweep(args.model_path, args.ticker, n_episodes=args.n_episodes)
    elif args.mode == "single":
        is_train = args.ticker in SPLITS.train_tickers
        evaluate_regime(
            model_path=args.model_path,
            regime="Temporal OOS" if is_train else "Cross-Asset OOS",
            ticker=args.ticker,
            wall_seconds=args.wall_seconds,
            n_episodes=args.n_episodes,
        )