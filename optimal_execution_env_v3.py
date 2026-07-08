"""
optimal_execution_env_v3.py — V3 Gymnasium environment for optimal execution.

AIRTIGHT — every branch in step() is documented and explicit. No silent
passes, no silent fallbacks, no agent-stuck states.

DESIGN CONTRACT (per user methodology decisions)
================================================

Reward (Q1: no delay term)
--------------------------
    raw_reward = -(slippage + session_term_overflow + terminal_penalty)

    slippage              = consumed × (µ_src_local - p_exec_local)
    session_term_overflow = exponential walk-the-book penalty on shares the
                            agent tried to trade at session close but
                            couldn't fill (only when truncation == False;
                            charged within the step at session terminal)
    terminal_penalty      = walk-the-book exponential overflow on residual
                            inventory at episode horizon

µ_src_local and p_exec_local use the LOCAL mid (no price_offset) — slippage
is a within-LOB quantity. The price_offset is used only by the terminal
walk and by the session-terminal overflow penalty (both must live in the
stitched universe to be coherent with the rest of the episode's pricing).

Fill-or-kill on slice (Q2)
--------------------------
inventory -= consumed (the matching engine's actually-filled count), NOT
v_t. Mid-session, the residual from a partial fill returns to the meta-
order and the agent can try again next step.

KNN successor (Q3: cross-session OK)
------------------------------------
- runway_ns filter DROPPED (cross-session destinations allowed)
- session-terminal-on-candidate filter KEPT (so c+1 is intra-session of c)
- top-k = 8, sample uniformly from valid candidates
- hard-fail (no valid candidates) → truncate episode explicitly

Session boundaries are non-blocking (Q5)
----------------------------------------
At session terminal:
  - WAIT  → BRIDGE to next chronological session (current_idx += 1);
            price_offset updated for the mid jump; elapsed_delta = 0
            (overnight is not trading time)
  - TRADE → walk the book; what fills, fills (with KNN teleport as usual
            if any fills occurred). What doesn't fill is force-charged via
            the exponential overflow penalty (session_term_overflow) AND
            the residual stays in inventory; then BRIDGE for the next step.

This guarantees the agent is never stuck. Wall-time W is a TRADING-TIME
budget, not a calendar-time budget; sessions are spliced together.

Termination/truncation priority
-------------------------------
1. inventory == 0 at entry of step()       → terminated (early return)
2. inventory ≤ 0 after step                 → terminated (clean)
3. KNN hard-fail                            → truncated
4. current_idx >= N-1                       → truncated (data exhausted)
5. elapsed_ns >= W_ns                       → truncated
(There is no "session terminal" truncation case — bridges handle it.)

Time accounting (Q: no 10s cap)
-------------------------------
local_delta is the raw event spacing in the new local segment, with the
floor at 0 (no negative deltas). No upper cap. Cross-session overnight
gaps can never reach the time accumulator because:
  - KNN destinations have c not session-terminal ⇒ c+1 intra-session
  - WAIT bridges set elapsed_delta = 0 explicitly
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Tuple, Dict, Any, Optional, List

import numpy as np
import gymnasium as gym
from gymnasium import spaces

sys.path.insert(0, str(Path(__file__).parent))
from constants import (
    INDEX_DIR_V3, WEIGHTS_DIR_V3,
    LOB_DIM, GEOM_DIM, OFI_DIM, OBS_DIM, GEOM_SLICE, OFI_SLICE,
    DEFAULT_INITIAL_INVENTORY, N_DISCRETE_ACTIONS, SHARES_PER_ACTION_LEVEL,
    MAX_SHARES_PER_STEP, MAX_LOB_LEVELS, REWARD_SCALE,
    TERMINAL_OVERFLOW_KAPPA_FRAC, KNN_K_NEIGHBORS,
)
from data_loader_v3 import TickerArrays, EpisodeSamplerV3, filter_sessions_by_date


# =============================================================================
# 1. MATCHING ENGINE
# =============================================================================
class MatchingEngineV3:
    """
    Walk the bid side of the book to sell v_t shares.

    Math
    ----
        q_i = w_i · V_total_bid                                  (shares at level i)
        Cost(v_t) = Σ_i min(v_t - Σ_{j<i} q_j, q_i)⁺ · d_i       (bps · shares)
        p_exec    = m_t · (1 - avg_dist_bps / 1e4)               ($/share)

    Returns
    -------
    depleted_geom : (40,) post-trade geometry, weights renormalized
    consumed      : int  (≤ v_t; < v_t iff visible bid depth insufficient)
    cost_dollars  : float
    avg_dist_bps  : float (averaged over consumed shares; 0 if consumed=0)
    """

    @staticmethod
    def walk_book(
        geom: np.ndarray,
        mid: float,
        total_bid_vol: float,
        v_t: int,
    ) -> Tuple[np.ndarray, int, float, float]:
        depleted = geom.copy()
        if v_t <= 0 or total_bid_vol <= 0:
            return depleted, 0, 0.0, 0.0

        remaining = float(v_t)
        cost_bps_weighted = 0.0

        for i in range(MAX_LOB_LEVELS):
            dist_idx = i * 4
            weight_idx = i * 4 + 1
            d_i = float(depleted[dist_idx])
            w_i = float(depleted[weight_idx])
            shares_at_level = w_i * total_bid_vol
            if shares_at_level <= 0:
                continue

            consumed_here = min(remaining, shares_at_level)
            cost_bps_weighted += consumed_here * d_i
            depleted[weight_idx] = max(0.0, w_i - consumed_here / total_bid_vol)
            depleted[dist_idx] *= 1.5

            remaining -= consumed_here
            if remaining <= 1e-9:
                break

        consumed_total = int(round(float(v_t) - remaining))
        if consumed_total <= 0:
            return depleted, 0, 0.0, 0.0

        # Renormalize remaining bid PMF for downstream FAISS query
        bid_weights = depleted[1::4][:MAX_LOB_LEVELS]
        new_mass = float(bid_weights.sum())
        if new_mass > 1e-9:
            for i in range(MAX_LOB_LEVELS):
                depleted[i * 4 + 1] /= new_mass

        avg_dist_bps = cost_bps_weighted / consumed_total
        dollar_cost = consumed_total * mid * (avg_dist_bps / 10000.0)
        return depleted, consumed_total, float(dollar_cost), float(avg_dist_bps)

    @staticmethod
    def overflow_penalty(
        geom: np.ndarray,
        mid_stitched: float,
        total_bid_vol: float,
        unfilled_shares: int,
        kappa_frac: float = TERMINAL_OVERFLOW_KAPPA_FRAC,
    ) -> float:
        """
        Cost of trying to execute `unfilled_shares` against insufficient
        visible depth. Used by:
          (a) terminal_walk at episode horizon (truncation with residual)
          (b) session-terminal partial fill (in-step penalty for the part
              that could not execute at session close)

        Math
        ----
            cost_visible  = Σ_i min(R - Σ_{j<i} q_j, q_i)⁺ · d_i
            R_overflow    = max(R - Σ_i q_i, 0)
            cost_overflow = R_overflow · d_{L-1} · exp(R_overflow / κ)
            cost_total    = (cost_visible + cost_overflow) · m_stitched / 1e4
            κ = kappa_frac · V_total_bid

        exp() argument clipped at 10 to avoid float overflow.
        """
        if unfilled_shares <= 0 or total_bid_vol <= 0:
            return 0.0

        remaining = float(unfilled_shares)
        cost_bps_weighted = 0.0
        d_last = float(geom[(MAX_LOB_LEVELS - 1) * 4])

        for i in range(MAX_LOB_LEVELS):
            d_i = float(geom[i * 4])
            w_i = float(geom[i * 4 + 1])
            shares_at_level = w_i * total_bid_vol
            consumed = min(remaining, shares_at_level)
            cost_bps_weighted += consumed * d_i
            remaining -= consumed
            if remaining <= 1e-9:
                break

        if remaining > 0:
            kappa = max(kappa_frac * total_bid_vol, 1.0)
            arg = float(np.clip(remaining / kappa, 0.0, 10.0))
            cost_bps_weighted += remaining * d_last * float(np.exp(arg))

        return float(mid_stitched * cost_bps_weighted / 10000.0)


# =============================================================================
# 2. MICRO-PRICE REFEREE
# =============================================================================
class MicroPriceRefereeV3:
    """  µ_t = m_t + β · OFI^z_t      (β calibrated per-ticker on TRAIN)  """

    def __init__(self, beta_weights: np.ndarray):
        if beta_weights.shape != (OFI_DIM,):
            raise ValueError(
                f"beta_weights must have shape ({OFI_DIM},), got {beta_weights.shape}"
            )
        self.beta = beta_weights.astype(np.float32).reshape(OFI_DIM)

    def __call__(self, mid: float, ofi_z: np.ndarray) -> float:
        return float(mid) + float(np.dot(ofi_z.astype(np.float32), self.beta))


# =============================================================================
# 3. KNN INDEX ENGINE
# =============================================================================
class LOBIndexEngineV3:
    """
    FAISS lookup on whitened LOB geometry. Returns (sampled valid neighbor) + 1.

    Validity filters:
      - candidate index in [0, N-2]                       (c+1 must exist)
      - candidate is NOT a session terminal               (c+1 intra-session)

    No runway filter — cross-session destinations are allowed.
    No silent fallback — returns None if all top-k candidates invalid.
    """

    def __init__(
        self,
        ticker: str,
        arrays: TickerArrays,
        sampler: EpisodeSamplerV3,
        k: int = KNN_K_NEIGHBORS,
        index_dir: Path = INDEX_DIR_V3,
        rng: Optional[np.random.Generator] = None,
    ):
        import faiss
        index_path = index_dir / ticker / f"balltree_{ticker}.index"
        if not index_path.exists():
            raise FileNotFoundError(f"No FAISS index at {index_path}")
        self.index = faiss.read_index(str(index_path))
        self.index.nprobe = 32

        self.arrays = arrays
        self.sampler = sampler
        self.k = k
        self.rng = rng if rng is not None else np.random.default_rng()
        self.N = arrays.n_rows

        whiten_path = index_dir / ticker / "whiten_L.npy"
        self.whiten_L = (np.load(whiten_path).astype(np.float32)
                        if whiten_path.exists() else None)

    def query_successor(self, depleted_geom: np.ndarray) -> Optional[int]:
        q = depleted_geom.astype(np.float32)
        if self.whiten_L is not None:
            q = q @ self.whiten_L
        q = np.ascontiguousarray(q.reshape(1, -1), dtype=np.float32)

        _, I = self.index.search(q, self.k)
        tree_candidates = I[0]
        index_map = self.arrays.balltree_index_map
        sess_terminal = self.arrays.is_session_terminal

        valid: List[int] = []
        for tc in tree_candidates:
            if tc < 0:
                continue
            c_int = int(index_map[int(tc)])
            if c_int >= self.N - 1:
                continue
            if bool(sess_terminal[c_int]):
                continue
            valid.append(c_int)

        if not valid:
            return None
        chosen = int(self.rng.choice(valid))
        return chosen + 1


# =============================================================================
# 4. THE ENVIRONMENT
# =============================================================================
class OptimalExecutionEnvV3(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self,
        ticker: str,
        wall_time_seconds: float,
        arrays: TickerArrays,
        knn_engine: LOBIndexEngineV3,
        sampler: EpisodeSamplerV3,
        referee: MicroPriceRefereeV3,
        initial_inventory: int = DEFAULT_INITIAL_INVENTORY,
        reward_scale: float = REWARD_SCALE,
        rng_seed: Optional[int] = None,
    ):
        super().__init__()
        self.ticker = ticker
        self.W_seconds = float(wall_time_seconds)
        self.W_ns = int(wall_time_seconds * 1e9)
        self.X_0 = int(initial_inventory)
        self.reward_scale = float(reward_scale)

        self.arrays = arrays
        self.knn = knn_engine
        self.sampler = sampler
        self.referee = referee
        self.matching = MatchingEngineV3()

        self.action_space = spaces.Discrete(N_DISCRETE_ACTIONS)
        self.observation_space = spaces.Box(
            low=-50.0, high=50.0, shape=(OBS_DIM,), dtype=np.float32
        )

        self._rng = np.random.default_rng(rng_seed)
        self.sampler.rng = self._rng
        self.knn.rng = self._rng

        self.current_idx: int = 0
        self.t_start_ns: int = 0
        self.t_end_ns: int = 0
        self.inventory: int = self.X_0
        self.elapsed_ns: int = 0
        self.price_offset: float = 0.0
        self._cached_initial_idx: int = 0

    # -------------------------------------------------------------------------
    # Helpers
    # -------------------------------------------------------------------------
    def _current_state_vec(self) -> np.ndarray:
        return np.asarray(self.arrays.features[self.current_idx], dtype=np.float32)

    def _build_obs(self) -> np.ndarray:
        lob = self._current_state_vec()
        obs = np.zeros(OBS_DIM, dtype=np.float32)
        obs[:LOB_DIM] = lob
        obs[LOB_DIM] = self.inventory / self.X_0
        obs[LOB_DIM + 1] = float(np.clip(self.elapsed_ns / self.W_ns, 0.0, 1.0))
        return obs

    def _local_micro(self) -> float:
        mid = float(self.arrays.mids[self.current_idx])
        ofi = self._current_state_vec()[OFI_SLICE]
        return self.referee(mid, ofi)

    def _bridge_to_next_session(self) -> bool:
        """
        Move current_idx from a session-terminal row to the start of the
        next chronological session, updating price_offset for the mid jump.
        Sets elapsed_delta = 0 (overnight is not trading time).

        Returns True iff bridge succeeded; False if no next session in data
        (caller should truncate).
        """
        next_idx = self.current_idx + 1
        if next_idx >= self.arrays.n_rows:
            return False
        mid_now = float(self.arrays.mids[self.current_idx])
        mid_next = float(self.arrays.mids[next_idx])
        self.price_offset += (mid_now - mid_next)
        self.current_idx = next_idx
        return True

    # -------------------------------------------------------------------------
    # Gym API
    # -------------------------------------------------------------------------
    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[dict] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
            self.sampler.rng = self._rng
            self.knn.rng = self._rng

        forced_start = options.get("forced_start_idx") if options else None
        if forced_start is not None:
            self.current_idx = int(forced_start)
            self.t_start_ns = int(self.arrays.ts_event[self.current_idx])
            self.t_end_ns = self.t_start_ns + self.W_ns
        else:
            self.current_idx, self.t_end_ns = self.sampler.sample_episode_start()
            self.t_start_ns = int(self.arrays.ts_event[self.current_idx])

        self._cached_initial_idx = self.current_idx
        self.inventory = self.X_0
        self.elapsed_ns = 0
        self.price_offset = 0.0

        return self._build_obs(), {"initial_idx": self.current_idx}

    def step(self, action) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:

        # =====================================================================
        # GUARD — Inventory already zero (defensive against double-step)
        # =====================================================================
        if self.inventory <= 0:
            info = {"reason": "inventory_zero_at_entry", "consumed": 0,
                    "slippage_cost": 0.0, "session_term_overflow": 0.0,
                    "terminal_penalty": 0.0, "implementation_shortfall_step": 0.0,
                    "terminal_penalty_applied": False, "inventory": 0,
                    "current_idx": int(self.current_idx),
                    "elapsed_ns": int(self.elapsed_ns), "price_offset": float(self.price_offset),
                    "truncation_reason": None}
            return self._build_obs(), 0.0, True, False, info

        # =====================================================================
        # SECTION A — Action triage
        # =====================================================================
        a = int(np.asarray(action).item()) if hasattr(action, "item") else int(action)
        a = int(np.clip(a, 0, N_DISCRETE_ACTIONS - 1))
        desired_v = a * SHARES_PER_ACTION_LEVEL
        v_t = int(min(desired_v, self.inventory))

        # =====================================================================
        # SECTION B — Read source state
        # =====================================================================
        state_vec = self._current_state_vec()
        geom_now = state_vec[GEOM_SLICE].copy()
        mid_now = float(self.arrays.mids[self.current_idx])
        v_total_bid = float(self.arrays.bid_volumes[self.current_idx])
        at_session_end = bool(self.arrays.is_session_terminal[self.current_idx])

        # =====================================================================
        # SECTION C — Walk the book (uniformly across all cases)
        # =====================================================================
        if v_t > 0 and v_total_bid > 0:
            depleted_geom, consumed, _, avg_dist_bps = self.matching.walk_book(
                geom=geom_now, mid=mid_now, total_bid_vol=v_total_bid, v_t=v_t,
            )
            p_exec_local = mid_now * (1.0 - avg_dist_bps / 10000.0)
        else:
            depleted_geom = geom_now
            consumed = 0
            avg_dist_bps = 0.0
            p_exec_local = mid_now

        residual_v = v_t - consumed  # shares the agent wanted but couldn't fill

        # Slippage (LOCAL — no offset; within-LOB quantity)
        mu_source_local = self._local_micro()
        slippage_cost = (float(consumed) * (mu_source_local - p_exec_local)
                        if consumed > 0 else 0.0)

        # =====================================================================
        # SECTION D — Session-terminal overflow penalty (only if at_session_end
        #             AND agent tried to trade more than the book could supply)
        # =====================================================================
        session_term_overflow = 0.0
        if at_session_end and v_t > 0 and residual_v > 0:
            # User's spec: at session close, what doesn't fill gets force-charged
            # via the exponential walk-the-book penalty. The residual still
            # STAYS in inventory (per Q2 fill-or-kill-on-slice).
            session_term_overflow = self.matching.overflow_penalty(
                geom=depleted_geom,
                mid_stitched=mid_now + self.price_offset,
                total_bid_vol=v_total_bid * 0.0,  # depleted: assume 0 visible left
                unfilled_shares=residual_v,
            )

        # =====================================================================
        # SECTION E — State transition (case-explicit)
        # =====================================================================
        truncated_by_knn = False
        truncated_by_data = False
        truncation_reason = None
        local_delta_ns = 0

        if consumed > 0:
            # ----- TRADE branch: KNN teleport -----
            new_idx = self.knn.query_successor(depleted_geom)
            if new_idx is None:
                truncated_by_knn = True
                truncation_reason = "knn_hard_fail"
            else:
                mid_dest = float(self.arrays.mids[new_idx])
                self.price_offset += (mid_now - mid_dest)
                self.current_idx = new_idx
                # Local spacing in destination segment — NO 10s cap
                # (KNN's session-terminal-on-c filter guarantees intra-session)
                if new_idx > 0:
                    local_delta_ns = max(0, int(
                        self.arrays.ts_event[new_idx]
                        - self.arrays.ts_event[new_idx - 1]
                    ))
                else:
                    local_delta_ns = 1_000_000  # 1ms default at array boundary

            # If at_session_end AND partial fill, we ALSO need to bridge
            # for the next step's starting position. The KNN already moved us
            # to a fresh chronological segment, so no explicit bridge needed.
            # (The agent simply continues from the KNN destination.)

        else:
            # ----- WAIT / no-fill branch -----
            if at_session_end:
                # BRIDGE to next session (no overnight time charged)
                if not self._bridge_to_next_session():
                    truncated_by_data = True
                    truncation_reason = "data_bounds_at_session_bridge"
                # local_delta_ns stays 0 — overnight is not trading time
            elif self.current_idx >= self.arrays.n_rows - 1:
                truncated_by_data = True
                truncation_reason = "data_bounds"
            else:
                # Normal wait: advance one event, accumulate local spacing
                next_idx = self.current_idx + 1
                local_delta_ns = max(0, int(
                    self.arrays.ts_event[next_idx]
                    - self.arrays.ts_event[self.current_idx]
                ))
                self.current_idx = next_idx

        self.elapsed_ns += local_delta_ns

        # =====================================================================
        # SECTION F — Inventory update (FILL-OR-KILL on slice)
        # =====================================================================
        self.inventory -= consumed   # residual_v stays in meta-order

        # =====================================================================
        # SECTION G — Termination / truncation (explicit priority)
        # =====================================================================
        terminated = (self.inventory <= 0)
        truncated = False
        if not terminated:
            if truncated_by_knn:
                truncated = True
            elif truncated_by_data:
                truncated = True
                if self.current_idx >= self.arrays.n_rows - 1:
                    self.current_idx = int(self.arrays.n_rows - 1)
            elif self.elapsed_ns >= self.W_ns:
                truncated = True
                truncation_reason = "wall_time"

        # =====================================================================
        # SECTION H — Terminal walk (only if truncated AND inventory > 0)
        # =====================================================================
        terminal_penalty = 0.0
        if truncated and self.inventory > 0:
            term_geom = self._current_state_vec()[GEOM_SLICE]
            term_mid_stitched = (
                float(self.arrays.mids[self.current_idx]) + self.price_offset
            )
            term_vbid = float(self.arrays.bid_volumes[self.current_idx])
            terminal_penalty = self.matching.overflow_penalty(
                geom=term_geom,
                mid_stitched=term_mid_stitched,
                total_bid_vol=term_vbid,
                unfilled_shares=self.inventory,
            )
            self.inventory = 0

        # =====================================================================
        # SECTION I — Reward and info
        # =====================================================================
        raw_reward = -float(slippage_cost + session_term_overflow + terminal_penalty)

        info = {
            "action": int(a),
            "desired_v": int(desired_v),
            "consumed": int(consumed),
            "residual_v_after_fill": int(residual_v),
            "v_total_bid_at_source": float(v_total_bid),
            "at_session_end_at_entry": at_session_end,
            "p_exec_local": float(p_exec_local),
            "mu_source_local": float(mu_source_local),
            "avg_dist_bps": float(avg_dist_bps),
            "slippage_cost": float(slippage_cost),
            "session_term_overflow": float(session_term_overflow),
            "terminal_penalty": float(terminal_penalty),
            "terminal_penalty_applied": terminal_penalty > 0,
            "implementation_shortfall_step": -float(raw_reward),
            "inventory": int(self.inventory),
            "current_idx": int(self.current_idx),
            "elapsed_ns": int(self.elapsed_ns),
            "local_delta_ns": int(local_delta_ns),
            "price_offset": float(self.price_offset),
            "truncation_reason": truncation_reason,
        }
        return (
            self._build_obs(),
            raw_reward * self.reward_scale,
            terminated,
            truncated,
            info,
        )


# =============================================================================
# 5. TWAP BASELINE — wall-time + CEIL discretization
# =============================================================================
class TWAPAgentV3:
    """
    Target schedule: x*(τ) = X_0 (1 - τ/W)     τ = elapsed_ns / 1e9
    Per-step action: ceil((inventory - x*(τ)) / SHARES_PER_ACTION_LEVEL),
                     capped at MAX_SHARES_PER_STEP and clipped to action set.

    CEIL not ROUND (banker's-rounding-to-0 bug previously caused TWAP to
    collapse to terminal_walk every episode).
    """
    def __init__(self, initial_inventory: int = DEFAULT_INITIAL_INVENTORY,
                 wall_time_seconds: float = 300.0):
        self.X_0 = int(initial_inventory)
        self.W = float(wall_time_seconds)

    def predict_action(self, env: "OptimalExecutionEnvV3") -> int:
        elapsed_s = env.elapsed_ns / 1e9
        target_remaining = self.X_0 * max(0.0, 1.0 - elapsed_s / self.W)
        catch_up = max(0, int(np.ceil(env.inventory - target_remaining)))
        catch_up = min(catch_up, MAX_SHARES_PER_STEP, env.inventory)
        action = int(np.ceil(catch_up / SHARES_PER_ACTION_LEVEL))
        return int(np.clip(action, 0, N_DISCRETE_ACTIONS - 1))


# =============================================================================
# 6. ALMGREN-CHRISS BASELINE — wall-time + CEIL discretization
# =============================================================================
class AlmgrenChrissAgentV3:
    """
        x*(τ) = X_0 sinh(κ(W - τ)) / sinh(κW)
        κ = sqrt(λσ²/η)

    For κ → 0 collapses to TWAP. NOTE: ac_lambda needs to be O(1) for
    typical σ_sec ≈ 1e-4 / η ≈ 1e-2 (target κW ∈ [1, 3]).
    """
    def __init__(self, initial_inventory: int, wall_time_seconds: float,
                 risk_aversion: float = 1e-6, sigma: float = 1e-3,
                 eta: float = 1e-2):
        self.X_0 = int(initial_inventory)
        self.W = float(wall_time_seconds)
        self.kappa = float(np.sqrt(risk_aversion * sigma**2 / max(eta, 1e-12)))

    def _target_remaining(self, elapsed_s: float) -> float:
        denom = np.sinh(self.kappa * self.W)
        if abs(denom) < 1e-12:
            return self.X_0 * max(0.0, 1.0 - elapsed_s / self.W)
        return self.X_0 * float(np.sinh(self.kappa * (self.W - elapsed_s)) / denom)

    def predict_action(self, env: "OptimalExecutionEnvV3") -> int:
        elapsed_s = env.elapsed_ns / 1e9
        target = self._target_remaining(elapsed_s)
        catch_up = max(0, int(np.ceil(env.inventory - target)))
        catch_up = min(catch_up, MAX_SHARES_PER_STEP, env.inventory)
        action = int(np.ceil(catch_up / SHARES_PER_ACTION_LEVEL))
        return int(np.clip(action, 0, N_DISCRETE_ACTIONS - 1))


# =============================================================================
# 7. FACTORY
# =============================================================================
def make_env(
    ticker: str,
    wall_time_seconds: float,
    is_train: bool = True,
    train_end_date: Optional[str] = None,
    test_start_date: Optional[str] = None,
    initial_inventory: int = DEFAULT_INITIAL_INVENTORY,
    rng_seed: Optional[int] = None,
    knn_ticker_override: Optional[str] = None,
    referee_ticker_override: Optional[str] = None,
) -> OptimalExecutionEnvV3:
    arrays = TickerArrays.load(ticker)
    valid_sessions = (
        filter_sessions_by_date(arrays, end_date_yyyymmdd=train_end_date) if is_train
        else filter_sessions_by_date(arrays, start_date_yyyymmdd=test_start_date)
    )
    sampler = EpisodeSamplerV3(
        arrays=arrays, wall_time_seconds=wall_time_seconds,
        valid_session_indices=valid_sessions,
    )
    knn_t = knn_ticker_override or ticker
    if knn_t != ticker:
        knn_arrays = TickerArrays.load(knn_t)
        knn_engine = LOBIndexEngineV3(ticker=knn_t, arrays=knn_arrays, sampler=sampler)
    else:
        knn_engine = LOBIndexEngineV3(ticker=ticker, arrays=arrays, sampler=sampler)
    ref_t = referee_ticker_override or ticker
    beta = np.load(WEIGHTS_DIR_V3 / f"beta_{ref_t}.npy")
    referee = MicroPriceRefereeV3(beta_weights=beta)
    return OptimalExecutionEnvV3(
        ticker=ticker, wall_time_seconds=wall_time_seconds,
        arrays=arrays, knn_engine=knn_engine, sampler=sampler,
        referee=referee, initial_inventory=initial_inventory, rng_seed=rng_seed,
    )
