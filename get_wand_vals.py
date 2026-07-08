#!/usr/bin/env python3
"""
make_thesis_figures.py — Pull W&B training history and build the two missing
thesis figures locally (W&B has no direct download), saving publication-ready PNGs.

FIGURES PRODUCED
  fig_training_convergence.png   -> Figure 4 (training behaviour across seeds)
  fig_action_distribution.png    -> Figure 5 left  (action histogram, converged policy)

NOTE on Figure 5 right (inventory trajectories): those are per-episode evaluation
paths, NOT a W&B training metric. They come from your evaluate_oos_v3 trajectory
dump, not from scan_history. A loader stub is provided at the bottom; point it at
your dumped CSV/npz. Do NOT use the smooth inventory_trajectory_*.png of unknown
provenance.

USAGE
  pip install wandb pandas matplotlib numpy --break-system-packages
  python make_thesis_figures.py
Edit RUN_PATHS below: one W&B run per seed. You gave one run id; add the other two.
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

# ----------------------------------------------------------------------
# CONFIG — one run path per seed. You provided seed-? run s2mj4mm2; fill the rest.
# Path format: "entity/project/run_id"
# ----------------------------------------------------------------------
ENTITY_PROJECT = "hardrien-hebert-vrije-universiteit-amsterdam/optimal-execution-thesis-v3"
RUN_PATHS = {
    42:  f"{ENTITY_PROJECT}/pcgfslnq",   # seed 42  (confirmed)
    101: f"{ENTITY_PROJECT}/s2mj4mm2",   # seed 101 (confirmed; the converged policy)
    777: f"{ENTITY_PROJECT}/60d83fo8",   # seed 777 (confirmed)
}

# Colour per seed; seed 101 (the foregrounded converged policy) gets the strong colour.
SEED_STYLE = {
    101: dict(color="#2E5E8C", lw=1.8, zorder=3, label="seed 101 (converged)"),
    42:  dict(color="#B0B0B0", lw=1.2, zorder=2, label="seed 42"),
    777: dict(color="#D08770", lw=1.2, zorder=2, label="seed 777"),
}

# W&B metric keys (exactly as you listed them)
# NOTE: _step is W&B's logged update index, NOT environment steps. Each run
# consumes 5e6 environment steps total, but _step counts logging events. The
# x-axis is therefore labelled "update step"; do not rescale it to millions of
# environment steps (that mislabels the axis). If you log a true env-step counter
# (e.g. "global_step" or "time/total_timesteps"), set K_STEP to that instead and
# flip USE_ENV_STEP_AXIS to True.
K_STEP   = "_step"
USE_ENV_STEP_AXIS = False  # True only if K_STEP is a genuine environment-step counter
K_IS     = "finance/episodic_implementation_shortfall"
K_TP     = "finance/terminal_penalty_applied"
K_VLOSS  = "train/value_loss"
K_EXPVAR = "train/explained_variance"
K_ENT    = "train/entropy_loss"
K_AMEAN  = "actions/mean"
K_AFREQ  = [f"actions/freq_a{i}" for i in range(10)]  # a0..a9 (zero-indexed keys)

TRAIN_KEYS = [K_STEP, K_IS, K_TP, K_VLOSS, K_EXPVAR, K_ENT, K_AMEAN] + K_AFREQ


def fetch_run_history(run_path, keys):
    """Pull full history for the given keys from one W&B run."""
    import wandb
    api = wandb.Api(timeout=120)
    run = api.run(run_path)
    # scan_history streams all logged rows without the 500-row sampling cap of run.history()
    rows = list(run.scan_history(keys=keys))
    df = pd.DataFrame(rows)
    return df


def _smooth(y, frac=0.0):
    """Light EWMA smoothing for noisy training curves; frac=0 disables."""
    if frac <= 0 or len(y) < 5:
        return y
    span = max(1, int(len(y) * frac))
    return pd.Series(y).ewm(span=span, adjust=False).mean().to_numpy()


# ======================================================================
# FIGURE 4 — training convergence across seeds (2x2 panel)
# ======================================================================
def figure_training_convergence(histories, out="fig_training_convergence.png"):
    """histories: dict seed -> DataFrame from fetch_run_history."""
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
    panels = [
        (axes[0, 0], K_IS,     "Episodic implementation shortfall", True,  0.02),
        (axes[0, 1], K_VLOSS,  "Critic value loss",                 True,  0.02),
        (axes[1, 0], K_EXPVAR, "Critic explained variance",         False, 0.02),
        (axes[1, 1], K_TP,     "Terminal-penalty rate",             False, 0.02),
    ]
    for ax, key, title, logy, sf in panels:
        for seed, df in histories.items():
            if df is None or key not in df.columns:
                continue
            d = df[[K_STEP, key]].dropna()
            if d.empty:
                continue
            x = d[K_STEP].to_numpy()
            y = _smooth(d[key].to_numpy(), frac=sf)
            ax.plot(x, y, **SEED_STYLE.get(seed, {}))
        ax.set_title(title, fontsize=11)
        if USE_ENV_STEP_AXIS:
            ax.set_xlabel("environment steps")
            ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v/1e6:.0f}M"))
        else:
            ax.set_xlabel("logged update step")
        if logy:
            ax.set_yscale("log")
        ax.grid(alpha=0.25, lw=0.5)
    # one shared legend
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 1.02), fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {out}")


# ======================================================================
# FIGURE 5 LEFT — action distribution of the converged policy
# ======================================================================
def figure_action_distribution(hist_101, out="fig_action_distribution.png",
                               final_frac=0.1):
    """Average action frequencies over the final `final_frac` of training
    (the converged regime) for seed 101. Uses actions/freq_a{i}."""
    if hist_101 is None:
        print("  [skip] no seed-101 history")
        return
    df = hist_101
    have = [k for k in K_AFREQ if k in df.columns]
    if not have:
        print("  [skip] no actions/freq_a* keys present; check key names")
        return
    n = len(df)
    tail = df.iloc[int(n * (1 - final_frac)):]
    freqs = [tail[k].dropna().mean() if k in tail else np.nan for k in K_AFREQ]
    freqs = np.array(freqs, dtype=float)
    freqs = freqs / np.nansum(freqs)  # normalise to a distribution

    fig, ax = plt.subplots(figsize=(7, 4.2))
    idx = np.arange(len(freqs))
    bars = ax.bar(idx, freqs, color="#2E5E8C", edgecolor="white", width=0.8)
    # highlight the wait action (a0)
    bars[0].set_color("#D08770")
    ax.set_xticks(idx)
    ax.set_xticklabels([f"$a_{{{i}}}$" for i in range(len(freqs))])
    ax.set_xlabel("action (sell $2a$ shares; $a_0$ = wait)")
    ax.set_ylabel("frequency over converged evaluation")
    ax.set_title("Action distribution of the converged policy (seed 101)", fontsize=11)
    ax.grid(axis="y", alpha=0.25, lw=0.5)
    if not np.isnan(freqs[0]):
        ax.annotate(f"wait = {freqs[0]*100:.0f}%",
                    xy=(0, freqs[0]), xytext=(1.5, freqs[0]),
                    fontsize=10, va="center",
                    arrowprops=dict(arrowstyle="->", color="#D08770"))
    fig.tight_layout()
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {out}")


# ======================================================================
# FIGURE 5 RIGHT — inventory trajectories (NOT from W&B; from eval dump)
# ======================================================================
def figure_inventory_trajectories(traj_csv, out="fig_inventory_trajectories.png"):
    """
    Plot remaining-inventory paths X_t/X_0 vs elapsed trading time for a few
    representative paired episodes (PPO steps vs TWAP diagonal).

    traj_csv must contain, per row: episode_id, t_seconds, ppo_inventory,
    twap_inventory  (adapt the column names to your evaluate_oos_v3 dump).
    """
    try:
        df = pd.read_csv(traj_csv)
    except Exception as e:
        print(f"  [skip] inventory trajectories: {e}")
        print("         point traj_csv at your evaluate_oos_v3 trajectory dump.")
        return
    fig, ax = plt.subplots(figsize=(7, 4.2))
    X0 = df.get("X0", pd.Series([1000])).iloc[0]
    for ep, g in df.groupby("episode_id"):
        ax.plot(g["t_seconds"], g["ppo_inventory"]/X0, color="#2E5E8C",
                lw=1.0, alpha=0.7)
    # TWAP reference line (linear decay)
    W = df["t_seconds"].max()
    ax.plot([0, W], [1, 0], color="#888888", lw=1.5, ls="--", label="TWAP (linear)")
    ax.set_xlabel("elapsed trading time (s)")
    ax.set_ylabel("remaining inventory $X_t/X_0$")
    ax.set_title("Inventory trajectories: PPO (steps) vs TWAP", fontsize=11)
    ax.legend(frameon=False)
    ax.grid(alpha=0.25, lw=0.5)
    fig.tight_layout()
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {out}")


if __name__ == "__main__":
    print("Fetching W&B histories...")
    histories = {}
    for seed, path in RUN_PATHS.items():
        if "REPLACE" in path:
            print(f"  [skip seed {seed}] fill in the run id")
            histories[seed] = None
            continue
        try:
            histories[seed] = fetch_run_history(path, TRAIN_KEYS)
            print(f"  seed {seed}: {len(histories[seed])} rows")
        except Exception as e:
            print(f"  [seed {seed}] fetch failed: {e}")
            histories[seed] = None

    print("Building figures...")
    figure_training_convergence(histories)
    figure_action_distribution(histories.get(101))
    # figure_inventory_trajectories("oos_v3_trajectory_dump.csv")  # uncomment + path
    print("Done. Move the PNGs into your Overleaf project's figures/ folder.")