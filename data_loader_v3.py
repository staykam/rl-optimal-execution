"""
data_loader_v3.py — Memory-efficient, wall-time-aware episode loader.

The V2 loader called pl.read_parquet() on every env.reset(), which (a)
caused OOMs on SPY and (b) burned thousands of seconds of disk I/O over a
10M-step training run. V3 loads memmap'd .npy files ONCE at __init__ and
samples episodes by computing array indices — no further disk reads.

Episode sampling protocol
-------------------------
An episode is defined as: starting at wall-clock timestamp t_0, the agent
liquidates X_0 shares within W seconds.

  1. Pick a random session (with TRAIN/TEST gating).
  2. Within that session, pick a random row k_0 such that the wall-clock
     timestamp at k_0 leaves at least W seconds before the session ends.
     This guarantees the full episode horizon fits within ONE trading
     session — no overnight gaps possible.
  3. Return k_0 to the env, which then walks forward using the master
     arrays (memmap'd) until either inventory hits 0 or wall-time elapses.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional, Tuple, List
from dataclasses import dataclass

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from constants import (
    INDEX_DIR_V3, SPLITS, LOB_DIM, GEOM_DIM,
)


@dataclass
class TickerArrays:
    """In-memory references to the per-ticker memmap arrays."""
    features: np.memmap         # (N, 59)
    geometry: np.memmap         # (N, 40)
    mids: np.memmap             # (N,)
    bid_volumes: np.memmap      # (N,)
    ask_volumes: np.memmap      # (N,)
    ts_event: np.memmap         # (N,) int64 nanoseconds
    is_session_terminal: np.memmap  # (N,) bool
    session_starts: np.ndarray  # (S,) int64
    sigma_inv: np.ndarray       # (40, 40)
    balltree_index_map: np.ndarray  # (M,) int64 — map tree_idx → master_idx
    n_rows: int

    @classmethod
    def load(cls, ticker: str, index_dir: Path = INDEX_DIR_V3) -> "TickerArrays":
        d = index_dir / ticker
        if not d.exists():
            raise FileNotFoundError(
                f"No V3 index for {ticker} at {d}. Run build_lob_index_v3.py first."
            )

        features = np.load(d / "master_features.npy", mmap_mode="r")
        geometry = np.load(d / "master_geometry.npy", mmap_mode="r")
        mids = np.load(d / "master_mids.npy", mmap_mode="r")
        bid_volumes = np.load(d / "master_bid_volumes.npy", mmap_mode="r")
        ask_volumes = np.load(d / "master_ask_volumes.npy", mmap_mode="r")
        ts_event = np.load(d / "master_ts_event.npy", mmap_mode="r")
        is_session_terminal = np.load(d / "is_session_terminal.npy", mmap_mode="r")
        session_starts = np.load(d / "session_start_indices.npy")
        sigma_inv = np.load(d / "sigma_inv_geometry.npy")

        # Backward compatibility: index map was added for SPY-scale builds.
        # If absent (tickers built before subsampling was introduced), assume
        # the tree was built on the full geometry → identity mapping.
        index_map_path = d / "balltree_index_map.npy"
        if index_map_path.exists():
            balltree_index_map = np.load(index_map_path)
        else:
            balltree_index_map = np.arange(int(features.shape[0]), dtype=np.int64)

        return cls(
            features=features,
            geometry=geometry,
            mids=mids,
            bid_volumes=bid_volumes,
            ask_volumes=ask_volumes,
            ts_event=ts_event,
            is_session_terminal=is_session_terminal,
            session_starts=session_starts,
            sigma_inv=sigma_inv,
            balltree_index_map=balltree_index_map,
            n_rows=int(features.shape[0]),
        )


class EpisodeSamplerV3:
    """
    Picks valid episode start indices respecting:
        - wall-time horizon W
        - train/test gating (by date if needed)
        - session boundaries (episode must fit inside one session)

    Train/test gating
    -----------------
    For temporal OOS, sessions are split by date. We pass a list of
    `valid_session_starts` to the sampler at init; only these are eligible
    for episode sampling. The KNN successor logic in the env can still hop
    to ANY row in the master arrays (including test rows) because the
    successor's role is to model market response, not to confine policy
    learning.
    """

    def __init__(
        self,
        arrays: TickerArrays,
        wall_time_seconds: float,
        valid_session_indices: Optional[List[int]] = None,
        rng: Optional[np.random.Generator] = None,
    ):
        self.arrays = arrays
        self.W_ns = int(wall_time_seconds * 1e9)
        self.rng = rng if rng is not None else np.random.default_rng()

        # Compute, for each session, the (start, end) row indices and the
        # latest row k_max from which an episode of W seconds can start.
        starts = arrays.session_starts
        N = arrays.n_rows
        ends = np.concatenate([starts[1:], [N]])  # exclusive ends

        if valid_session_indices is None:
            valid_session_indices = list(range(len(starts)))

        valid_starts: List[int] = []
        valid_kmax: List[int] = []

        for s_idx in valid_session_indices:
            s = int(starts[s_idx])
            e = int(ends[s_idx])
            session_end_ns = int(arrays.ts_event[e - 1])
            # Find the largest k in [s, e-1] such that
            # ts_event[k] + W_ns <= session_end_ns.
            # i.e. ts_event[k] <= session_end_ns - W_ns.
            cutoff_ns = session_end_ns - self.W_ns
            ts_slice = arrays.ts_event[s:e]
            # ts_slice is monotone non-decreasing; use searchsorted
            k_max_offset = int(np.searchsorted(ts_slice, cutoff_ns, side="right")) - 1
            if k_max_offset < 0:
                # session is shorter than W; skip
                continue
            valid_starts.append(s)
            valid_kmax.append(s + k_max_offset)

        if not valid_starts:
            raise ValueError(
                f"No session can host an episode of {wall_time_seconds}s "
                f"(all sessions too short)."
            )

        self._session_starts = np.array(valid_starts, dtype=np.int64)
        self._session_kmaxes = np.array(valid_kmax, dtype=np.int64)
        self.n_valid_sessions = len(valid_starts)

    def sample_episode_start(self) -> Tuple[int, int]:
        """
        Returns (k_0, t_end_ns):
            k_0: row index where the episode begins
            t_end_ns: absolute timestamp when the episode horizon ends
        """
        i = int(self.rng.integers(0, self.n_valid_sessions))
        s = int(self._session_starts[i])
        k_max = int(self._session_kmaxes[i])
        k_0 = int(self.rng.integers(s, k_max + 1))
        t_0_ns = int(self.arrays.ts_event[k_0])
        t_end_ns = t_0_ns + self.W_ns
        return k_0, t_end_ns

    def find_session_terminal_after(self, k: int) -> int:
        """
        Return the row index of the next session-terminal row at or after k.
        Used to clamp KNN successors that would otherwise jump overnight.
        """
        # Sessions are contiguous and end at session_starts[i+1] - 1.
        # We find the next start strictly after k and subtract 1.
        idx = int(np.searchsorted(self.arrays.session_starts, k, side="right"))
        if idx >= len(self.arrays.session_starts):
            # k is in the last session — terminal is last row
            return int(self.arrays.n_rows - 1)
        return int(self.arrays.session_starts[idx] - 1)


def filter_sessions_by_date(
    arrays: TickerArrays,
    start_date_yyyymmdd: Optional[str] = None,
    end_date_yyyymmdd: Optional[str] = None,
) -> List[int]:
    """
    Return the list of session indices whose dates lie in [start, end].

    Date strings are "YYYYMMDD". Either bound may be None (open-ended).
    The date of session s is derived from ts_event[session_starts[s]].
    """
    import datetime as dt

    def parse_d(s: Optional[str]) -> Optional[int]:
        if s is None:
            return None
        return int(dt.datetime.strptime(s, "%Y%m%d").timestamp() * 1e9)

    lo_ns = parse_d(start_date_yyyymmdd)
    hi_ns = parse_d(end_date_yyyymmdd)
    # End-of-day for hi: add 24h
    if hi_ns is not None:
        hi_ns += int(86400 * 1e9)

    out: List[int] = []
    for i, s in enumerate(arrays.session_starts):
        ts = int(arrays.ts_event[int(s)])
        if lo_ns is not None and ts < lo_ns:
            continue
        if hi_ns is not None and ts >= hi_ns:
            continue
        out.append(i)
    return out