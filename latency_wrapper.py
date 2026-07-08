"""
latency_wrapper.py — Adds execution latency to OptimalExecutionEnvV3 for H3.

Physical model
--------------
When the agent decides to trade v_t shares at time t (observing state s_t),
the order takes `latency_ns` nanoseconds to reach the exchange. During this
"in-transit" window the market state evolves freely (other participants trade,
the book replenishes / depletes, the mid drifts). The order then executes
against whatever state the exchange holds at time t + latency_ns.

Hypothesis H3 (from thesis §4):
    The performance delta between PPO and TWAP decays exponentially as
    latency_ns increases, because the agent's microstructural signals (OFI,
    geometry) lose predictive value over the latency horizon.

Implementation
--------------
Wrap the base env. On step(a):
  - If a == 0 (WAIT) OR latency_ns == 0: pass through to env.step(a) as-is.
  - If a > 0 (TRADE) AND latency_ns > 0:
        1. Issue chained inner WAIT steps until env.elapsed_ns has advanced
           by at least latency_ns relative to the call entry. Accumulate
           reward and check for early termination.
        2. Then issue env.step(a) — the trade executes against the post-
           latency state.
        3. Total reward returned = sum of inner-step rewards.

We never charge slippage during the latency window (those are just wait
steps in the inner env), but the agent IS exposed to:
  - Any session-bridge that occurs during the wait window
  - Any natural price drift between observed s_t and post-latency state
  - The KNN destination that follows the eventual trade

This means at large latency, the agent is effectively trading "blind" w.r.t.
the state vector at decision time — exactly the H3 condition.

Limitations / caveats
---------------------
- The agent's POLICY still observes s_t at decision time (it cannot see the
  post-latency state). Reward is computed against the post-latency execution.
- If the latency window crosses a session terminal, the env's bridge logic
  fires automatically inside the inner waits.
- If the agent's trade arrives after wall-time W has elapsed, the inner
  waits terminate the episode before the trade is ever issued — this is the
  RIGHT physical behavior (the order missed the window).

Usage
-----
    from optimal_execution_env_v3 import make_env
    from latency_wrapper import LatencyWrapper

    base_env = make_env(ticker="MSFT", wall_time_seconds=300.0, is_train=False)
    env = LatencyWrapper(base_env, latency_ns=500_000_000)   # 500 ms latency
"""
from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np
import gymnasium as gym


class LatencyWrapper(gym.Wrapper):
    def __init__(self, env: gym.Env, latency_ns: int = 0):
        super().__init__(env)
        self.latency_ns = int(latency_ns)
        if self.latency_ns < 0:
            raise ValueError(f"latency_ns must be >= 0, got {latency_ns}")

    def reset(self, **kwargs):
        return self.env.reset(**kwargs)

    def step(self, action) -> Tuple[Any, float, bool, bool, Dict]:
        a = int(np.asarray(action).item()) if hasattr(action, "item") else int(action)

        # WAIT or zero-latency: no-op wrapper, pass through
        if a == 0 or self.latency_ns == 0:
            return self.env.step(action)

        # TRADE under non-zero latency — chain inner waits until clock advances
        base_env = self.env
        # If `env` is itself a Monitor or another wrapper, peel down to find the
        # OptimalExecutionEnvV3 with `elapsed_ns`. gymnasium guarantees
        # .unwrapped is the bottom env.
        unw = base_env.unwrapped
        start_elapsed = int(unw.elapsed_ns)
        target_elapsed = start_elapsed + self.latency_ns

        cumulative_reward = 0.0
        last_info: Dict[str, Any] = {}
        last_obs = None
        last_term = False
        last_trunc = False
        n_inner_waits = 0

        while int(unw.elapsed_ns) < target_elapsed:
            last_obs, r, last_term, last_trunc, last_info = self.env.step(0)
            cumulative_reward += float(r)
            n_inner_waits += 1
            if last_term or last_trunc:
                # Episode ended before our latency window closed → the order
                # was never sent. Return immediately.
                last_info = dict(last_info)
                last_info["latency_ns"] = self.latency_ns
                last_info["latency_inner_waits"] = n_inner_waits
                last_info["latency_trade_issued"] = False
                return last_obs, cumulative_reward, last_term, last_trunc, last_info

        # Latency window elapsed — now execute the trade
        obs, r, term, trunc, info = self.env.step(action)
        cumulative_reward += float(r)
        info = dict(info)
        info["latency_ns"] = self.latency_ns
        info["latency_inner_waits"] = n_inner_waits
        info["latency_trade_issued"] = True
        return obs, cumulative_reward, term, trunc, info
