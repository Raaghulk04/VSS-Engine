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
        self.tables: List[Dict[int, List[int]]] = [defaultdict() for _ in range(num_tables)]
        # Index all dataset vectors
        self._indexall()

    def _indexall(self) -> None:
        for i in range(self.size):
            vec = self.normalized[i]
            for table_idx in range(self.num_tables):
                h = self._hash_vector(table_idx, vec)
                self.tables[table_idx][h].append(i)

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