"""
evaluate_action_distribution.py — Report the trained policy's ACTION DISTRIBUTION
on out-of-sample episodes: the frequency of each discrete action a0..a10, the wait
fraction (a0), and the mean clip. This is the eval-time distribution that the thesis
'mechanism' subsection (sec:res_mechanism) cites, as opposed to the noisy
training-time wandb action frequencies.

V3.1 change: in addition to printing the pooled distribution, this now SAVES the
publication figure (fig_action_distribution.png) directly from the OOS-eval counts,
so Figure 5 in the thesis is sourced from evaluation, not from the W&B training
metric. Pass --out-dir to control where the PNG is written.

Mirrors the env API of evaluate_latency_sweep.py / evaluate_oos_v3.py.

Usage
-----
    export SEED101=/local/data/nko930/Thesis/models/.../PPO_..._s101_..._Final
    python evaluate_action_distribution.py \
        --model-path $SEED101 --tickers MSFT CRM ORCL --n-episodes 100 \
        --out-dir ~/claude/results_export/
"""
from __future__ import annotations

import sys, argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from stable_baselines3 import PPO

sys.path.insert(0, str(Path(__file__).parent))
from constants import SPLITS
from optimal_execution_env_v3 import make_env

N_ACTIONS = 11


def build_env(ticker, wall_seconds):
    is_train_ticker = ticker in SPLITS.train_tickers
    return make_env(
        ticker=ticker, wall_time_seconds=wall_seconds,
        is_train=False if is_train_ticker else True,
        test_start_date=SPLITS.test_start_date if is_train_ticker else None,
        train_end_date=SPLITS.train_end_date if not is_train_ticker else None,
        rng_seed=0,
    )


def save_distribution_figure(freqs: np.ndarray, out_path: Path,
                             n_episodes: int, tickers: list[str]):
    """Render the pooled OOS action distribution as the thesis Figure 5 (left)."""
    fig, ax = plt.subplots(figsize=(7, 4.2))
    idx = np.arange(N_ACTIONS)
    bars = ax.bar(idx, freqs, color="#2E5E8C", edgecolor="white", width=0.8)
    bars[0].set_color("#D08770")  # highlight the wait action a0
    ax.set_xticks(idx)
    ax.set_xticklabels([f"$a_{{{i}}}$" for i in range(N_ACTIONS)])
    ax.set_xlabel("action (sell $2a$ shares; $a_0$ = wait)")
    ax.set_ylabel("frequency over out-of-sample evaluation")
    ax.set_title("Action distribution of the converged policy (seed 101)", fontsize=11)
    ax.grid(axis="y", alpha=0.25, lw=0.5)
    if freqs[0] > 0:
        ax.annotate(f"wait = {freqs[0]*100:.0f}%",
                    xy=(0, freqs[0]), xytext=(1.5, freqs[0]),
                    fontsize=10, va="center",
                    arrowprops=dict(arrowstyle="->", color="#D08770"))
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"\n  wrote {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--tickers", nargs="+", default=["MSFT", "CRM", "ORCL"])
    ap.add_argument("--n-episodes", type=int, default=100)
    ap.add_argument("--wall-seconds", type=float, default=300.0)
    ap.add_argument("--out-dir", default=".",
                    help="directory to write fig_action_distribution.png")
    a = ap.parse_args()

    model = PPO.load(a.model_path)
    overall = np.zeros(N_ACTIONS, dtype=np.int64)

    print(f"{'Ticker':<7}{'wait a0':>9}{'mean clip':>11}{'n_steps':>9}")
    print("-" * 36)
    for ticker in a.tickers:
        counts = np.zeros(N_ACTIONS, dtype=np.int64)
        for ep in range(a.n_episodes):
            env = build_env(ticker, a.wall_seconds)
            obs, _ = env.reset(seed=20_000 + ep)
            done = False
            while not done:
                action = int(np.asarray(model.predict(obs, deterministic=True)[0]).item())
                if 0 <= action < N_ACTIONS:
                    counts[action] += 1
                obs, _, term, trunc, _ = env.step(action)
                done = term or trunc
        overall += counts
        tot = counts.sum()
        if tot:
            freqs = counts / tot
            mean_clip = float(np.dot(np.arange(N_ACTIONS), freqs)) * 2.0  # 2*a shares
            print(f"{ticker:<7}{freqs[0]*100:>8.1f}%{mean_clip:>11.2f}{tot:>9}")

    tot = overall.sum()
    freqs = overall / tot
    print("\n=== Pooled action distribution (all tickers) ===")
    for i in range(N_ACTIONS):
        bar = "#" * int(round(freqs[i] * 100))
        print(f"  a{i:<2} ({2*i:>2} sh): {freqs[i]*100:5.1f}%  {bar}")
    print(f"\n  WAIT FRACTION (a0) = {freqs[0]*100:.1f}%")
    print(f"  single-clip (a1)   = {freqs[1]*100:.1f}%")
    print(f"  max-clip (a10)     = {freqs[10]*100:.1f}%")
    print(f"  mean clip          = {np.dot(np.arange(N_ACTIONS), freqs)*2.0:.2f} shares")

    # --- NEW: also emit the LaTeX-ready vector and the publication PNG ---
    print("\n  pooled freq vector (a0..a10), 4 dp:")
    print("   ", np.array2string(freqs, precision=4, separator=", ",
                                 max_line_width=120))
    out_dir = Path(a.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    save_distribution_figure(freqs, out_dir / "fig_action_distribution.png",
                             a.n_episodes, a.tickers)


if __name__ == "__main__":
    main()