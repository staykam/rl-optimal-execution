"""
faiss_rerank_engine_v3.py — Hybrid FAISS coarse + weighted L1 rerank engine.

Drop-in replacement for the BallTreeIndexEngineV3 / LOBIndexEngineV3 class.
Same constructor signature, same query_successor() interface, much faster.

Two-stage retrieval
-------------------
    Stage 1  FAISS IVFFlat retrieves coarse_k=50 candidates by L2 (~1 ms)
    Stage 2  Weighted L1 (Σ vᵢ |xᵢ - yᵢ|) re-ranks the 50 candidates → top-k
    Stage 3  Apply session-terminal filter, sample uniformly from valid candidates

Why this is much faster than BallTree-on-Manhattan at 40 dimensions
-------------------------------------------------------------------
BallTree (and KDTree) degenerate at d > ~20: tree pruning loses effectiveness,
each query scans most leaves, runtime approaches brute force O(N × d). At
N=5M, d=40, that is ~50 ms per query.

FAISS IVFFlat partitions the data into nlist ≈ √N Voronoi cells via k-means;
each query scans only nprobe=32 cells (≈√N points), which is ~5,000 points at
N=5M. Total query cost: ~1 ms regardless of d.

The L1 rerank over 50 candidates is ~0.1 ms in vectorized numpy. Combined
runtime: ~1.2 ms per query, ~500-600 it/s sustained training rate.

Quality argument
----------------
The L1-winner falls within the top-50 L2 candidates with high probability when
the weights vᵢ are not extreme (mean weight ≈ 1.4, max ≈ 4 in our default).
The hybrid therefore approximates exhaustive weighted-L1 search at L2 speed.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Optional, List

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from constants import (
    INDEX_DIR_V3, GEOM_DIM, ALL_FEATURE_NAMES, KNN_K_NEIGHBORS,
)


class FaissRerankIndexEngineV3:
    """
    Hybrid KNN engine with the same interface as LOBIndexEngineV3.
    """

    def __init__(
        self,
        ticker: str,
        arrays,                   # data_loader_v3.TickerArrays
        sampler,                  # data_loader_v3.EpisodeSamplerV3 (unused; kept for API)
        k: int = KNN_K_NEIGHBORS,
        coarse_k: int = 200,
        index_dir: Path = INDEX_DIR_V3,
        rng: Optional[np.random.Generator] = None,
    ):
        import faiss
        d = index_dir / ticker

        idx_path = d / f"faiss_euclidean_{ticker}.index"
        if not idx_path.exists():
            raise FileNotFoundError(
                f"No FAISS+rerank index at {idx_path}. "
                f"Run: python build_faiss_rerank.py --ticker {ticker}"
            )
        self.index = faiss.read_index(str(idx_path))
        self.index.nprobe = 32

        # Reference geometry on disk, memmapped for low RAM footprint
        raw_path = d / "faiss_raw_geom.npy"
        if not raw_path.exists():
            raise FileNotFoundError(
                f"Missing raw geometry subsample at {raw_path}."
            )
        self.ref_geom = np.load(raw_path, mmap_mode="r")  # (n_ref, GEOM_DIM)

        # Weights for L1 rerank
        weights_path = d / "faiss_weights.json"
        if weights_path.exists():
            with open(weights_path) as f:
                weights_dict = json.load(f)
            geom_names = ALL_FEATURE_NAMES[:GEOM_DIM]
            self.weights = np.array(
                [weights_dict.get(n, 1.0) for n in geom_names],
                dtype=np.float32,
            )
        else:
            print(f"WARNING: no faiss_weights.json at {weights_path}; "
                  f"assuming unit weights (plain L1 rerank).")
            self.weights = np.ones(GEOM_DIM, dtype=np.float32)

        # Subsample-local → master-array index map
        map_path = d / "faiss_index_map.npy"
        if map_path.exists():
            self.index_map = np.load(map_path).astype(np.int64)
        else:
            # No subsampling at build time; identity map
            self.index_map = np.arange(arrays.n_rows, dtype=np.int64)

        self.arrays = arrays
        self.k = int(k)
        self.coarse_k = int(coarse_k)
        self.rng = rng if rng is not None else np.random.default_rng()
        self.N = int(arrays.n_rows)

    def query_successor(self, depleted_geom: np.ndarray) -> Optional[int]:
        """
        Two-stage retrieval, same return semantics as LOBIndexEngineV3:
        chronological successor of a uniformly-sampled valid neighbor, or None.
        """
        # Stage 1: FAISS coarse L2
        q = np.ascontiguousarray(depleted_geom.reshape(1, -1), dtype=np.float32)
        _, coarse_idx = self.index.search(q, self.coarse_k)
        coarse_idx = coarse_idx[0]
        valid_local = coarse_idx[coarse_idx >= 0]
        if len(valid_local) == 0:
            return None

        # Stage 2: weighted L1 rerank on the small candidate set
        cand_geoms = np.asarray(self.ref_geom[valid_local], dtype=np.float32)
        l1_dists = (self.weights * np.abs(cand_geoms - depleted_geom)).sum(axis=1)
        sorted_order = np.argsort(l1_dists)
        top_k_local = valid_local[sorted_order[: self.k]]

        # Stage 3: session-terminal filter + uniform sample
        sess_terminal = self.arrays.is_session_terminal
        valid_master: List[int] = []
        for tc in top_k_local:
            c_int = int(self.index_map[int(tc)])
            if c_int >= self.N - 1:
                continue
            if bool(sess_terminal[c_int]):
                continue
            valid_master.append(c_int)

        if not valid_master:
            return None
        chosen = int(self.rng.choice(valid_master))
        return chosen + 1

    # Compatibility surface
    @property
    def whiten_L(self):
        """No whitening matrix with this engine."""