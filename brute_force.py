"""Brute-force exact nearest neighbor search implementations."""

from typing import List, Union, Tuple, Optional
import heapq
import numpy as np


class BruteForceIndex:
    """Exact brute-force nearest neighbor index implementing .query(vector, k)."""

    def __init__(
        self,
        vectors: np.ndarray,
        words: Optional[List[str]] = None,
        metric: str = "cosine",
    ):
        self.vectors = np.asarray(vectors, dtype=np.float32)
        self.words = words
        self.metric = metric
        self.size, self.dim = self.vectors.shape

        # Precompute normalized vectors for fast cosine similarity dot products
        if metric == "cosine":
            norms = np.linalg.norm(self.vectors, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            self.normalized_vectors = self.vectors / norms
            self.v_norms = norms.squeeze()
        else:
            self.normalized_vectors = None
            self.v_norms = None

    def query(
        self, query: Union[List[float], np.ndarray], k: int = 10
    ) -> List[Tuple[int, float]]:
        """Query top-k nearest neighbors using vectorized search."""
        return self.query_vectorized(query, k)

    def query_vectorized(
        self, query: Union[List[float], np.ndarray], k: int = 10
    ) -> List[Tuple[int, float]]:
        """Vectorized search using NumPy matrix-vector multiplication and partial sorting."""
        q = np.asarray(query, dtype=np.float32)
        k_val = min(k, self.size)

        if self.metric == "cosine":
            q_norm = np.linalg.norm(q)
            if q_norm == 0:
                q_norm = 1.0
            q_unit = q / q_norm
            scores = self.normalized_vectors @ q_unit
            partitioned = np.argpartition(scores, -k_val)[-k_val:]
            top_k_idx = partitioned[np.argsort(-scores[partitioned])]
            return [(int(i), float(scores[i])) for i in top_k_idx]

        elif self.metric == "dot":
            scores = self.vectors @ q
            partitioned = np.argpartition(scores, -k_val)[-k_val:]
            top_k_idx = partitioned[np.argsort(-scores[partitioned])]
            return [(int(i), float(scores[i])) for i in top_k_idx]

        elif self.metric == "l2":
            diff = self.vectors - q
            dists = np.sum(diff * diff, axis=1)
            partitioned = np.argpartition(dists, k_val)[:k_val]
            top_k_idx = partitioned[np.argsort(dists[partitioned])]
            return [(int(i), float(dists[i])) for i in top_k_idx]

        else:
            raise ValueError(f"Unsupported metric: {self.metric}")

    def query_heap(
        self, query: Union[List[float], np.ndarray], k: int = 10
    ) -> List[Tuple[int, float]]:
        """Sequential scan with a min-heap of size k."""
        q = np.asarray(query, dtype=np.float32)
        k_val = min(k, self.size)
        q_norm = np.linalg.norm(q) or 1.0

        min_heap: List[Tuple[float, int]] = []  # (similarity, index)

        for i in range(self.size):
            v = self.vectors[i]
            v_norm = (
                self.v_norms[i]
                if self.v_norms is not None
                else (np.linalg.norm(v) or 1.0)
            )
            sim = float(np.dot(q, v) / (q_norm * v_norm))

            if len(min_heap) < k_val:
                heapq.heappush(min_heap, (sim, i))
            elif sim > min_heap[0][0]:
                heapq.heapreplace(min_heap, (sim, i))

        top_k = [
            (idx, score)
            for score, idx in sorted(min_heap, key=lambda x: x[0], reverse=True)
        ]
        return top_k
