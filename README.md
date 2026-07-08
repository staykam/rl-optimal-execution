# Optimal Execution via Reinforcement Learning
**MSc Thesis — Quantitative Finance (Honours), VU Amsterdam · Supervisor: Dr. Albert Menkveld**

Can a reinforcement-learning agent execute large institutional orders more cheaply than TWAP? Yes — by roughly **50% lower implementation shortfall** on moderate-liquidity stocks (CRM, ORCL, MSFT), on temporal out-of-sample tests **and on tickers the model never saw**.

```mermaid
flowchart LR
    LOB[Databento LOB data<br/>parquet · polars · memory-mapped] --> FE[Feature engineering<br/>book imbalance · depth · micro-price]
    FE --> SIM[KNNR-LOB simulator]
    SIM --> PPO[PPO agent]
    PPO --> EVAL[Evaluation vs TWAP<br/>micro-price referee]
    EVAL --> AUD[Audit: where does it win,<br/>and why?]
```

## The honest headline finding
The agent's edge does **not** come from clever liquidity prediction. Auditing the network layers and feature attributions shows the policy is **primarily a pacing rule** — inventory and time-remaining dominate — with limited, selective liquidity timing via attention to top-of-book and deep LOB levels. The sophisticated model won by rediscovering a simple structure. That result shaped how I think about model complexity everywhere else (see [systematic-trading-system](../../systematic-trading-system)).

## Method notes
- **Simulator:** KNNR-based LOB simulator for counterfactual fills; micro-price referee to avoid rewarding spread-capture artifacts.
- **Robustness:** temporal OOS splits, unseen-ticker generalization, sensitivity analysis on features and clustering metrics.
- **Engineering:** LOB data at this scale doesn't fit in RAM as CSVs — the pipeline uses **polars over memory-mapped parquet** throughout.

## Data & code availability
Databento market data is licensed and **not redistributed** here. Code publication is pending a data-license and university-policy review — until then this repo carries the write-up and key figures; code available on request.
