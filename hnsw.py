"""Hierarchical Navigable Small World (HNSW) approximate nearest-neighbor index."""

import heapq
import math
from typing import Dict, List, Optional, Set, Tuple, Union
import numpy as np


class HNSWIndex:
    """In-memory HNSW graph index implementing the standard .query(vector, k) interface."""

    def __init__(
        self,
        vectors: np.ndarray,
        words: Optional[List[str]] = None,
        metric: str = "cosine",
        M: int = 16,
        ef_construction: int = 200,
        ef_search: int = 50,
        random_seed: int = 42,
    ):
        if metric not in ("cosine", "dot", "l2"):
            raise ValueError(f"Unsupported metric: {metric}")
        if M < 2:
            raise ValueError("M must be at least 2 so that m_L = 1 / ln(M) is defined.")

        self.vectors = np.asarray(vectors, dtype=np.float32)
        if self.vectors.ndim != 2:
            raise ValueError(f"Expected 2D vectors array, got shape {self.vectors.shape}")

        self.words = words
        self.metric = metric
        self.size, self.dim = self.vectors.shape

        # Pre-normalize vectors once for fast cosine similarity via dot product
        if self.metric == "cosine":
            norms = np.linalg.norm(self.vectors, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            self.target_vectors = (self.vectors / norms).astype(np.float32, copy=False)
        else:
            self.target_vectors = self.vectors

        # HNSW hyperparameters and graph storage
        self.M = M
        self.M_max0 = 2 * M
        self.ef_construction = ef_construction
        self.ef_search = ef_search
        self.m_L = 1.0 / math.log(M)
        self.rng = np.random.default_rng(random_seed)

        # Layer 0 stores neighbors for every node 0..N-1; upper layers (>= 1) are sparse dicts
        self.layer0: List[List[int]] = [[] for _ in range(self.size)]
        self.upper_layers: List[Dict[int, List[int]]] = []
        self.entry_point: Optional[int] = None
        self.max_level: int = -1

        self._build_index()

    def _distances(
        self, q: np.ndarray, ids: Union[List[int], np.ndarray]
    ) -> np.ndarray:
        """Compute internal search distances (smaller = closer) from q to a batch of node IDs.

        Assumes q is a 1D float32 array (and unit-normalized when metric == 'cosine').
        """
        if len(ids) == 0:
            return np.empty(0, dtype=np.float32)

        vecs = self.target_vectors[ids]

        if self.metric == "cosine":
            return 1.0 - (vecs @ q)
        elif self.metric == "l2":
            diff = vecs - q
            return np.sum(diff * diff, axis=1)
        elif self.metric == "dot":
            return -(vecs @ q)
        else:
            raise ValueError(f"Unsupported metric: {self.metric}")

    def _get_neighbors(self, idx: int, level: int) -> List[int]:
        """Return adjacency list for node idx at the given layer."""
        if level == 0:
            return self.layer0[idx]
        return self.upper_layers[level - 1].get(idx, [])

    def _set_neighbors(self, idx: int, level: int, neighbors: List[int]) -> None:
        """Overwrite adjacency list for node idx at the given layer."""
        if level == 0:
            self.layer0[idx] = neighbors
        else:
            self.upper_layers[level - 1][idx] = neighbors

    def _search_layer_greedy(
        self, q: np.ndarray, ep_idx: int, level: int
    ) -> Tuple[int, float]:
        """Greedy (ef=1) descent on a single layer, returning (closest_idx, dist)."""
        curr_idx = ep_idx
        curr_dist = float(self._distances(q, [curr_idx])[0])

        while True:
            nbrs = self._get_neighbors(curr_idx, level)
            if not nbrs:
                break

            dists = self._distances(q, nbrs)
            best_pos = int(np.argmin(dists))
            best_dist = float(dists[best_pos])

            if best_dist < curr_dist:
                curr_dist = best_dist
                curr_idx = nbrs[best_pos]
            else:
                break

        return curr_idx, curr_dist

    def _search_layer(
        self, q: np.ndarray, ep_idx: int, ef: int, level: int
    ) -> List[Tuple[float, int]]:
        """Beam search on a single layer returning up to ef (dist, idx) pairs sorted ascending."""
        ep_dist = float(self._distances(q, [ep_idx])[0])
        visited: Set[int] = {ep_idx}
        candidates: List[Tuple[float, int]] = [(ep_dist, ep_idx)]  # min-heap
        results: List[Tuple[float, int]] = [(-ep_dist, ep_idx)]  # max-heap of size <= ef

        while candidates:
            c_dist, c_idx = heapq.heappop(candidates)
            furthest_dist = -results[0][0]
            if len(results) >= ef and c_dist > furthest_dist:
                break

            nbrs = self._get_neighbors(c_idx, level)
            unvisited = [u for u in nbrs if u not in visited]
            if not unvisited:
                continue

            visited.update(unvisited)
            dists = self._distances(q, unvisited)

            for u, u_dist_raw in zip(unvisited, dists):
                u_dist = float(u_dist_raw)
                furthest_dist = -results[0][0]
                if len(results) < ef or u_dist < furthest_dist:
                    heapq.heappush(candidates, (u_dist, u))
                    if len(results) < ef:
                        heapq.heappush(results, (-u_dist, u))
                    else:
                        heapq.heapreplace(results, (-u_dist, u))

        out = [(-neg_d, idx) for neg_d, idx in results]
        out.sort(key=lambda x: x[0])
        return out

    def _pairwise_distances(self, vecs: np.ndarray) -> List[List[float]]:
        """Compute an (m, m) pairwise internal distance matrix as nested Python floats."""
        gram = vecs @ vecs.T
        if self.metric == "cosine":
            mat = 1.0 - gram
        elif self.metric == "dot":
            mat = -gram
        elif self.metric == "l2":
            sq = np.sum(vecs * vecs, axis=1)
            mat = np.maximum(0.0, sq[:, None] + sq[None, :] - 2.0 * gram)
        else:
            raise ValueError(f"Unsupported metric: {self.metric}")
        return mat.tolist()

    def _select_neighbors_heuristic(
        self,
        candidates: List[Tuple[float, int]],
        max_conn: int,
        keep_pruned: bool = True,
    ) -> List[int]:
        """Select diverse neighbors using Algorithm 4 (heuristic) from the HNSW paper."""
        if len(candidates) <= max_conn:
            return [idx for _, idx in candidates]

        cand_ids = [idx for _, idx in candidates]
        cand_vecs = self.target_vectors[cand_ids]
        pair_dists = self._pairwise_distances(cand_vecs)

        selected_pos: List[int] = []
        pruned_ids: List[int] = []

        # Candidates are already sorted closest-first by distance to the query/base node
        for pos, (e_dist, e_idx) in enumerate(candidates):
            if len(selected_pos) >= max_conn:
                break

            row = pair_dists[pos]
            # Reject candidate if it is closer to any already-selected neighbor than to the base node
            if not any(row[s_pos] < e_dist for s_pos in selected_pos):
                selected_pos.append(pos)
            else:
                pruned_ids.append(e_idx)

        selected = [cand_ids[pos] for pos in selected_pos]

        if keep_pruned and len(selected) < max_conn:
            for p_idx in pruned_ids:
                if len(selected) >= max_conn:
                    break
                selected.append(p_idx)

        return selected

    def _insert(self, idx: int) -> None:
        """Insert a single vector index into the HNSW graph."""
        vec = self.target_vectors[idx]
        node_level = int(-math.log(max(float(self.rng.random()), 1e-12)) * self.m_L)

        # Ensure upper_layers has slots up to node_level
        while len(self.upper_layers) < node_level:
            self.upper_layers.append({})

        for l in range(1, node_level + 1):
            self.upper_layers[l - 1][idx] = []

        if self.entry_point is None:
            self.entry_point = idx
            self.max_level = node_level
            return

        curr_ep = self.entry_point

        # Phase 1: Greedy descent above node_level
        for l in range(self.max_level, node_level, -1):
            curr_ep, _ = self._search_layer_greedy(vec, curr_ep, l)

        # Phase 2: Beam search and bidirectional wiring on layers <= node_level
        top_connect = min(node_level, self.max_level)
        for l in range(top_connect, -1, -1):
            cands = self._search_layer(vec, curr_ep, self.ef_construction, l)
            max_conn = self.M_max0 if l == 0 else self.M
            neighbors = self._select_neighbors_heuristic(cands, max_conn)

            self._set_neighbors(idx, l, neighbors)

            for nbr in neighbors:
                nbr_adj = self._get_neighbors(nbr, l)
                nbr_adj.append(idx)
                if len(nbr_adj) > max_conn:
                    nbr_dists = self._distances(self.target_vectors[nbr], nbr_adj).tolist()
                    nbr_cands = sorted(zip(nbr_dists, nbr_adj))
                    pruned_adj = self._select_neighbors_heuristic(nbr_cands, max_conn)
                    self._set_neighbors(nbr, l, pruned_adj)

            if cands:
                curr_ep = cands[0][1]

        if node_level > self.max_level:
            self.entry_point = idx
            self.max_level = node_level

    def _build_index(self) -> None:
        """Incrementally insert all dataset vectors into the graph."""
        for idx in range(self.size):
            self._insert(idx)

    def _to_output_score(self, internal_dist: float) -> float:
        """Convert internal search distance back to the requested metric's score."""
        if self.metric == "cosine":
            return 1.0 - internal_dist
        elif self.metric == "dot":
            return -internal_dist
        return internal_dist

    def query(
        self, query: Union[List[float], np.ndarray], k: int = 10
    ) -> List[Tuple[int, float]]:
        """Query top-k approximate nearest neighbors."""
        if self.size == 0 or self.entry_point is None or k <= 0:
            return []

        k_val = min(k, self.size)
        q = np.asarray(query, dtype=np.float32)

        if self.metric == "cosine":
            q_norm = float(np.linalg.norm(q))
            if q_norm > 0.0:
                q = q / q_norm

        curr_ep = self.entry_point
        for l in range(self.max_level, 0, -1):
            curr_ep, _ = self._search_layer_greedy(q, curr_ep, l)

        ef = max(self.ef_search, k_val)
        results = self._search_layer(q, curr_ep, ef, level=0)[:k_val]

        return [(int(idx), float(self._to_output_score(dist))) for dist, idx in results]
