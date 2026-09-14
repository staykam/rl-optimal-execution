# Optimal Execution via Reinforcement Learning
**MSc Thesis -- Quantitative Finance (Honours), VU Amsterdam - Supervisor: Dr. Albert Menkveld**

**Goal:** minimise implementation shortfall when executing large institutional orders, using RL over high-frequency limit-order-book data.

**Premise / hypothesis:** an agent that learns its own market impact from the book can beat static schedules (TWAP / Almgren-Chriss) -- the open questions are under which order-book regimes, and through what mechanism.

**Status:** complete -- MSc thesis (Quantitative Finance, Honours), VU Amsterdam. Full pipeline included in this repo.

Can a reinforcement-learning agent execute large institutional orders more cheaply than TWAP?
Sometimes -- and *where* is the whole story. A PPO agent cuts implementation shortfall versus
TWAP by roughly **25-70%** on moderate-liquidity stocks (MSFT ~69%, CRM ~50%, ORCL ~25% -- the
last an instrument it never saw in training), merely **matches** the benchmark on the ultra-liquid
SPY, and **loses** on wide-spread names (ASML, SAP). The edge is regime-specific, not universal.

```mermaid
flowchart LR
    LOB[Databento LOB data<br/>parquet - polars - memory-mapped] --> FE[Feature engineering<br/>book imbalance - depth - micro-price]
    FE --> SIM[KNNR-LOB simulator]
    SIM --> PPO[PPO agent]
    PPO --> EVAL[Evaluation vs TWAP<br/>micro-price referee]
    EVAL --> AUD[Audit: where does it win,<br/>and why?]
```

## What the study actually finds
- **The edge lives or dies on simulator calibration.** The agent's advantage depends entirely on getting the nearest-neighbour (KNNR) similarity metric right: a careless metric silently corrupts the very market impact the agent is meant to learn, and no training curve reveals it. Auditing and repairing retrieval (weighted L1 vs a Mahalanobis metric) is the first-order result.
- **It works in a specific liquidity regime.** Wins on moderate-liquidity single names, matches on the ultra-deep SPY, loses on wide-spread Euronext names -- and transfers to an unseen instrument (ORCL) that shares its training microstructure.
- **The edge is sub-second.** As imposed latency rises from 0 to 5s the advantage erodes, turning unprofitable by ~1 second -- locating it in sub-second book dynamics.
- **It is not disguised price prediction.** Grading against the micro-price instead of the mid leaves the result unchanged; the linear order-flow forecast channel is empty (R^2 ~= 0) and the network ranks its flow inputs last.
- **Mechanism -- selective passivity.** The policy holds inventory above the linear schedule and releases it in a late burst, attending to the touch and the deep-book depth. This regime-dependent discretion pays where books replenish and becomes tail risk under illiquidity -- so it is *not* a fixed pacing rule.

## Method notes
- **Simulator:** KNNR-based LOB simulator for counterfactual fills; micro-price referee to avoid rewarding spread-capture artifacts.
- **Robustness:** temporal OOS splits, unseen-ticker generalization, latency and market-stress probes, and a paired significance protocol.
- **Engineering:** LOB data at this scale doesn't fit in RAM as CSVs -- the pipeline uses **polars over memory-mapped parquet** throughout.

## Code in this repository
The full pipeline is included here:

| File | Role |
|------|------|
| `data_loader_v3.py` | Load and prepare LOB data (polars over memory-mapped parquet) |
| `mbp10_event_composition.py` | MBP-10 order-book event composition |
| `lob_feature_extractor.py` | Book imbalance, depth, micro-price and related features |
| `optimal_execution_env_v3.py` | RL execution environment |
| `faiss_rerank_engine_v3.py` | KNNR-LOB simulator / counterfactual fills |
| `microprice_calibrator.py` | Micro-price referee calibration |
| `train_agent_v3.py` | PPO agent training |
| `evaluate_oos_v3.py`, `evaluate_action_distribution.py`, `evaluate_inventory_trajectories.py` | Out-of-sample evaluation vs TWAP |
| `env_case_audit.py`, `knn_diagnostic_v3.py`, `knn_weighted_comparison.py`, `ridge_diagnostics.py` | Auditing where and why the policy wins |
| `paired_inference.py` | Paired statistical inference / significance testing vs TWAP |
| `aggregate_seeds.py`, `descriptive_stats.py`, `latency_wrapper.py`, `get_wand_vals.py`, `constants.py` | Multi-seed aggregation, stats, latency wrapper, W&B export, shared constants |

## Data availability
Databento market data is licensed and **not redistributed** here. The pipeline is written
to run against your own Databento LOB extract; the loader documents the exact fields and
format expected.
