#!/usr/bin/env python3
"""
paired_inference.py — Sign test and bootstrap CI on the paired PPO-vs-TWAP
out-of-sample results, computed from the per-episode JSON that
evaluate_oos_v3.py already wrote. No model re-run required.

For each instrument cell it reports:
  - n paired episodes
  - k = number of episodes where PPO beat TWAP (lower IS)
  - sign-test two-sided p-value under H0: P(PPO wins) = 0.5  (binomial)
  - mean paired difference d_i = IS_TWAP_i - IS_PPO_i  (positive => PPO better)
  - 95% bootstrap CI on that mean difference (percentile method)
  - median paired difference (tail-robust companion to the mean)

Why these two tests
-------------------
The sign test asks whether PPO beats TWAP *per episode, consistently*, and is
immune to the heavy tails that dominate the means (a blow-up counts as one loss,
not a thousand). The bootstrap CI quantifies *how large* the mean advantage is
with distribution-free uncertainty. Together they upgrade "the mean was lower on
all three seeds" to "PPO beats TWAP on k of n paired episodes, p < ...".

Caveat to state in the thesis: episodes are paired across agents but may not be
fully independent across episodes, so p-values are indicative.

Usage
-----
    python paired_inference.py \
        --json /local/data/nko930/Thesis/results/oos_v3_W300_detailed.json \
        --seed-label "seed 101"

If your detailed JSON stores only the seed-101 arrays, the --seed-label flag is
cosmetic. If it stores multiple seeds, point --json at the seed-101 file or edit
KEY_PPO/KEY_TWAP below to match your JSON's field names.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

# Field names inside each per-regime block of the detailed JSON.
# evaluate_oos_v3.py wrote: detailed[key] = {"summary":..., "ppo_is":[...],
#   "twap_is":[...], "ac_is":[...], "ppo_actions":[...]}
KEY_PPO = "ppo_is"
KEY_TWAP = "twap_is"


def analyse_cell(name: str, ppo: np.ndarray, twap: np.ndarray,
                 n_boot: int = 10000, seed: int = 0) -> dict:
    # Pair lengths defensively (they should already match).
    m = min(len(ppo), len(twap))
    ppo = np.asarray(ppo[:m], dtype=float)
    twap = np.asarray(twap[:m], dtype=float)
    d = twap - ppo                      # positive => PPO better (lower IS)

    # Drop any non-finite pairs (a failed episode that logged inf/nan).
    finite = np.isfinite(d)
    n_dropped = int((~finite).sum())
    d = d[finite]
    n = len(d)
    if n == 0:
        return {"name": name, "n": 0, "note": "no finite pairs"}

    # --- Sign test ---
    # Wins = strictly positive differences. Ties (exactly 0) are excluded from
    # the binomial, the standard handling for a sign test.
    wins = int((d > 0).sum())
    losses = int((d < 0).sum())
    ties = int((d == 0).sum())
    n_eff = wins + losses
    if n_eff > 0:
        bt = stats.binomtest(wins, n_eff, 0.5, alternative="two-sided")
        p_sign = bt.pvalue
    else:
        p_sign = float("nan")

    # --- Bootstrap CI on the mean paired difference ---
    rng = np.random.default_rng(seed)
    boot_means = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boot_means[b] = d[idx].mean()
    ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])

    return {
        "name": name,
        "n": n,
        "n_dropped": n_dropped,
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "win_rate": wins / n_eff if n_eff else float("nan"),
        "p_sign": p_sign,
        "mean_diff": float(d.mean()),
        "median_diff": float(np.median(d)),
        "ci_lo": float(ci_lo),
        "ci_hi": float(ci_hi),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True, help="path to oos_v3_W*_detailed.json")
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0, help="bootstrap RNG seed")
    ap.add_argument("--seed-label", default="", help="cosmetic, for the header")
    args = ap.parse_args()

    path = Path(args.json)
    if not path.exists():
        print(f"File not found: {path}", file=sys.stderr)
        sys.exit(1)

    with open(path) as f:
        detailed = json.load(f)

    hdr = f"  PAIRED PPO-vs-TWAP INFERENCE"
    if args.seed_label:
        hdr += f"  ({args.seed_label})"
    print("=" * 78)
    print(hdr)
    print("=" * 78)
    print(f"  source: {path.name}")
    print(f"  bootstrap resamples: {args.n_boot:,}")
    print()

    results = []
    for key in detailed:
        block = detailed[key]
        if KEY_PPO not in block or KEY_TWAP not in block:
            continue
        ppo = block[KEY_PPO]
        twap = block[KEY_TWAP]
        if not ppo or not twap:
            continue
        r = analyse_cell(key, ppo, twap, n_boot=args.n_boot, seed=args.seed)
        results.append(r)

    if not results:
        print("No cells with both ppo_is and twap_is arrays were found.")
        print("Check KEY_PPO / KEY_TWAP against your JSON's field names.")
        sys.exit(1)

    # Pretty table
    print(f"  {'Cell':<18}{'n':>5}{'wins':>6}{'win%':>7}{'p(sign)':>11}"
          f"{'mean dx':>11}{'95% CI':>22}{'median':>10}")
    print("  " + "-" * 88)
    for r in results:
        if r.get("n", 0) == 0:
            print(f"  {r['name']:<18}{'--':>5}  (no finite pairs)")
            continue
        ci = f"[{r['ci_lo']:>8.2f},{r['ci_hi']:>8.2f}]"
        psig = f"{r['p_sign']:.2e}" if np.isfinite(r["p_sign"]) else "n/a"
        star = ""
        if np.isfinite(r["p_sign"]):
            if r["p_sign"] < 0.001:
                star = " ***"
            elif r["p_sign"] < 0.01:
                star = " **"
            elif r["p_sign"] < 0.05:
                star = " *"
        print(f"  {r['name']:<18}{r['n']:>5}{r['wins']:>6}"
              f"{100*r['win_rate']:>6.1f}%{psig:>11}"
              f"{r['mean_diff']:>11.2f}{ci:>22}{r['median_diff']:>10.2f}{star}")
        if r["n_dropped"]:
            print(f"  {'':<18}(dropped {r['n_dropped']} non-finite pair(s))")

    print("\n  Significance: *** p<0.001, ** p<0.01, * p<0.05 (two-sided sign test).")
    print("  Positive mean dx / CI entirely above 0 => PPO beats TWAP on the mean.")
    print("  win% well above 50 with small p(sign) => PPO beats TWAP per episode,")
    print("  not merely on average. CIs are percentile bootstrap, distribution-free.")
    print("\n  NOTE for the write-up: episodes are paired across agents but may not")
    print("  be fully independent across episodes; read p-values as indicative.")


if __name__ == "__main__":
    main()
