from typing import List, Tuple, Union, Optional, Dict, Set
from collections import defaultdict
import numpy as np

class LSHindex:
    def __init__(
            self,
            vector: np.ndarray,
            words: Optional[List[str]] = None,
            metric: str = "cosine",
            num_tables: int = 10, # L: Number of independent hash tables
            hash_size: int = 16, # K: Number of random hyperplanes per hash table
            random_seed: int = 42,
    ):
        self.vector = vector
        self.words = words
        self.metric = metric
        self.num_tables = num_tables
        self.hash_size = hash_size
        self.random_seed = random_seed
        self.size, self.dim = self.vector.shape

        # Pre-normalized dataset for fast cosine dot products
        if metric == "cosine":
            norms = np.linalg.norm(self.vector, axis=1, keepdims=True)
            norms[norms == 0] = 1
            self.normalized = self.vector / norms
        else:
            self.normalized = self.vector

        # Generate random hyperplanes: shape (L, K, D)
        rng = np.random.default_rng(self.random_seed)
        self.hyperplanes = rng.standard_normal((self.num_tables, self.hash_size, self.dim), dtype=np.float32)
        # Each table gets K random D-dimensional unit normal vectors
        # Storage for L table: each table maps hashcode -> list of vector indices
        self.tables: List[Dict[int, List[int]]] = [defaultdict(list) for _ in range(num_tables)]
        # Index all dataset vectors
        self._indexall()

    # for each table, slot each vector into its respective hashcode bucket
    def _indexall(self) -> None:
        # Precompute 2^[K-1, ..., 0] for fast bit-to-int conversion via dot product
        powers = (1 << np.arange(self.hash_size - 1, -1, -1)).astype(np.int64)
        for table_idx in range(self.num_tables):
            # Matrix-vector multiplication across all N vectors: shape (size, hash_size)
            projections = self.normalized @ self.hyperplanes[table_idx].T
            bits = (projections >= 0).astype(np.int64)
            # Fast binary conversion directly in BLAS
            hash_codes = bits @ powers
            table = self.tables[table_idx]
            for i, h in enumerate(hash_codes):
                table[int(h)].append(i)

    # for a given vector and hyperplanes, produces the respective hashcode 
    # for the vector 
    def _hash_vector(self, table_idx: int, vec: np.ndarray) -> int:
        projections = self.hyperplanes[table_idx] @ vec
        # Bit 1 if projection >= 0 else 0
        bits = (projections >= 0).astype(int)

        # convert array of bits to a single integer key
        hash_code = 0
        for bit in bits:
            hash_code = (hash_code << 1) | bit
        return hash_code


    def query(
            self,
            query: Union[List[float], np.ndarray], k: int = 10
              ) -> List[Tuple[int, float]]:
        q = np.asarray(query, dtype=np.float32)

        # normalise the query if cosine similarity 
        if self.metric == "cosine":
            q_norm = np.linalg.norm(q)
            if q_norm > 0:
                q = q / q_norm
        
        candidates: Set[int] = set()

        for table_idx in range(self.num_tables):
            h = self._hash_vector(table_idx, q)
            if h in self.tables[table_idx]:
                candidates.update(self.tables[table_idx][h])

        # handle the edge cases where theres not collisions found
        if not candidates:
            return []

        # Vectorized re-ranking over the candidate set
        cand_indices = np.fromiter(candidates, dtype=np.int64, count=len(candidates))
        cand_vectors = self.normalized[cand_indices]
        # shape of cand_vectors is (len(candidates), dim)
        
        if self.metric == "cosine" or self.metric == "dot":
            scores = cand_vectors @ q # 1D array of similarity
            k_val = min(k, len(cand_indices))

            if k_val < len(cand_indices):
                partitioned = np.argpartition(scores, -k_val)[-k_val:]
                top_sorted = partitioned[np.argsort(-scores[partitioned])]
            else:
                top_sorted = np.argsort(-scores)

            best_indices = cand_indices[top_sorted]
            best_scores = scores[top_sorted]
            return [(int(idx), float(score)) for idx, score in zip(best_indices, best_scores)]

        elif self.metric == "l2":
            diff = cand_vectors - q
            dists = np.sum(diff * diff, axis=1)
            k_val = min(k, len(cand_indices))

            if k_val < len(cand_indices):
                partitioned = np.argpartition(dists, k_val)[:k_val]
                top_sorted = partitioned[np.argsort(dists[partitioned])]
            else:
                top_sorted = np.argsort(dists)

            best_indices = cand_indices[top_sorted]
            best_dists = dists[top_sorted]
            return [(int(idx), float(d)) for idx, d in zip(best_indices, best_dists)]

        else:
            raise ValueError(f"Unsupported metric: {self.metric}")
