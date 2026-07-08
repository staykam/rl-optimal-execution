"""
evaluate_inventory_trajectories.py — Compare how the PPO agent and the TWAP
benchmark draw down inventory over the execution horizon, and overlay the
top-of-book spread so the relationship between the agent's pace and market
microstructure is visible. This is the right-hand panel of thesis Figure 5.

V3.2 changes
------------
- USES THE REAL TWAPAgentV3 from optimal_execution_env_v3 (CEIL discretisation),
  the same benchmark as the OOS results table. The previous homegrown TWAP used
  round(), reintroducing the banker's-rounding-to-zero bug the env author had
  already fixed, which would have made this figure's TWAP disagree with Table 4.
- WIRED to the real env via make_env (no NotImplementedError stubs).
- PAIRED comparison: PPO and TWAP envs are reset with the SAME per-episode seed,
  so both face the identical starting book (sec:test_design protocol).

Observation layout (verified against optimal_execution_env_v3._build_obs):
  - remaining-inventory fraction = obs[-2]   (obs[LOB_DIM]   = inventory / X_0)
  - remaining-time fraction       = obs[-1]   (obs[LOB_DIM+1] = elapsed / W)
  - spread proxy (geom units)     = obs[0] + obs[2]

Usage
-----
    export SEED101=/local/data/nko930/Thesis/models/.../PPO_..._s101_..._Final
    python evaluate_inventory_trajectories.py \
        --model-path $SEED101 --ticker CRM --n-episodes 20 \
        --out-dir ~/claude/results_export/
"""
from __future__ import annotations

import sys, argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent))
from stable_baselines3 import PPO
from constants import SPLITS, DEFAULT_INITIAL_INVENTORY
from optimal_execution_env_v3 import make_env, TWAPAgentV3

INV_IDX, TIME_IDX = -2, -1          # obs positions of inventory & time fractions
BID_D0_IDX, ASK_D0_IDX = 0, 2       # obs positions of L0 bid/ask distances


def build_env(ticker: str, wall_seconds: float):
    """Fresh evaluation env for `ticker`, matching the OOS harness exactly."""
    is_train_ticker = ticker in SPLITS.train_tickers
    return make_env(
        ticker=ticker, wall_time_seconds=wall_seconds,
        is_train=False if is_train_ticker else True,
        test_start_date=SPLITS.test_start_date if is_train_ticker else None,
        train_end_date=SPLITS.train_end_date if not is_train_ticker else None,
        rng_seed=0,
    )


def run_episode(env, policy_fn, seed: int):
    """Run one episode from a fixed seed; return inventory fraction + spread proxy.

    policy_fn receives the env (not just obs) so it can drive either the PPO
    model (reads obs) or TWAPAgentV3 (reads env.elapsed_ns / env.inventory).
    """
    obs, _ = env.reset(seed=seed)
    inv, spread = [], []
    done = False
    while not done:
        inv.append(float(obs[INV_IDX]))
        spread.append(float(obs[BID_D0_IDX] + obs[ASK_D0_IDX]))
        action = policy_fn(env, obs)
        obs, _, term, trunc, _ = env.step(action)
        done = term or trunc
    inv.append(float(obs[INV_IDX]))
    spread.append(spread[-1] if spread else np.nan)
    return np.asarray(inv), np.asarray(spread)


def resample(curve, n=100):
    """Resample a variable-length step curve onto a common 0..1 progress grid."""
    if len(curve) < 2:
        return np.full(n, np.nan)
    x = np.linspace(0, 1, len(curve))
    return np.interp(np.linspace(0, 1, n), x, curve)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--ticker", required=True)
    ap.add_argument("--n-episodes", type=int, default=20)
    ap.add_argument("--grid", type=int, default=100)
    ap.add_argument("--wall-seconds", type=float, default=300.0)
    ap.add_argument("--out-dir", default=".")
    a = ap.parse_args()

    model = PPO.load(a.model_path)
    # PPO policy: env-aware signature, but only reads obs.
    ppo_policy = lambda env, o: int(np.asarray(
        model.predict(o, deterministic=True)[0]).item())
    # TWAP policy: the REAL benchmark, reads the env state directly.
    twap_agent = TWAPAgentV3(initial_inventory=DEFAULT_INITIAL_INVENTORY,
                             wall_time_seconds=a.wall_seconds)
    twap_policy = lambda env, o: twap_agent.predict_action(env)

    ppo_inv, twap_inv, spreads = [], [], []
    for ep in range(a.n_episodes):
        seed = 20_000 + ep                        # SAME seed for both -> paired start
        env_p = build_env(a.ticker, a.wall_seconds)
        inv_p, spr = run_episode(env_p, ppo_policy, seed)
        env_t = build_env(a.ticker, a.wall_seconds)
        inv_t, _ = run_episode(env_t, twap_policy, seed)
        ppo_inv.append(resample(inv_p, a.grid))
        twap_inv.append(resample(inv_t, a.grid))
        spreads.append(resample(spr, a.grid))
        print(f"  ep {ep+1}/{a.n_episodes}  PPO end-inv={inv_p[-1]:.3f}  "
              f"TWAP end-inv={inv_t[-1]:.3f}")

    ppo_inv = np.nanmean(np.vstack(ppo_inv), axis=0)
    twap_inv = np.nanmean(np.vstack(twap_inv), axis=0)
    spread_m = np.nanmean(np.vstack(spreads), axis=0)
    x = np.linspace(0, 1, a.grid)

    fig, ax1 = plt.subplots(figsize=(9, 5))
    ax1.plot(x, ppo_inv, label="PPO inventory", color="#2E5E8C", lw=2)
    ax1.plot(x, twap_inv, label="TWAP inventory", color="#D08770", lw=2, ls="--")
    ax1.plot(x, 1 - x, color="grey", lw=1, ls=":", label="Linear schedule")
    ax1.set_xlabel("Episode progress (fraction of horizon)")
    ax1.set_ylabel("Remaining inventory fraction")
    ax1.set_ylim(-0.02, 1.02)
    ax2 = ax1.twinx()
    ax2.plot(x, spread_m, color="#4F8A63", lw=1, alpha=0.5)
    ax2.set_ylabel("Mean L0 spread proxy (geom units)", color="#4F8A63")
    ax2.tick_params(axis="y", labelcolor="#4F8A63")
    ax1.set_title(f"{a.ticker}: inventory drawdown, PPO vs TWAP "
                  f"(mean of {a.n_episodes} paired episodes)")
    lines, labels = ax1.get_legend_handles_labels()
    ax1.legend(lines, labels, loc="upper right")
    fig.tight_layout()
    out_dir = Path(a.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"inventory_trajectory_{a.ticker}.png"
    fig.savefig(out, dpi=150)
    print(f"\n  wrote {out}")


if __name__ == "__main__":
    main()