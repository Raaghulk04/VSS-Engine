"""Dataset loader module for vector search benchmarks.

Supports loading raw text vector formats (GloVe, SIFT, word embeddings)
and fast caching via NumPy binary format (.npy).
"""

from pathlib import Path
from typing import List, Dict, Tuple, Optional, Union
import json
import numpy as np


class Dataset:
    def __init__(
        self,
        vectors: np.ndarray,
        words: Optional[List[str]] = None,
        name: str = "dataset",
        normalize: bool = False,
    ):
        self.name = name
        self.vectors = np.asarray(vectors, dtype=np.float32)
        self.words = words or [str(i) for i in range(len(self.vectors))]
        self.word_to_idx: Dict[str, int] = {w: i for i, w in enumerate(self.words)}

        self.size, self.dim = self.vectors.shape

        if normalize:
            norms = np.linalg.norm(self.vectors, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            self.normalized_vectors = self.vectors / norms
        else:
            self.normalized_vectors = None

    @classmethod
    def from_file(
        cls,
        path: Union[str, Path],
        dim: int = 100,
        normalize: bool = False,
        use_cache: bool = True,
    ) -> "Dataset":
        """Load dataset from a file (text format or .npy binary cache)."""
        file_path = Path(path)
        if not file_path.exists():
            raise FileNotFoundError(f"Dataset file not found: {file_path}")

        # If direct .npy is provided
        if file_path.suffix == ".npy":
            vectors = np.load(file_path).astype(np.float32)
            words_file = file_path.with_name(
                file_path.stem.replace("_vectors", "") + "_words.json"
            )
            words = None
            if words_file.exists():
                with open(words_file, "r", encoding="utf-8") as f:
                    words = json.load(f)
            return cls(
                vectors=vectors,
                words=words,
                name=file_path.stem,
                normalize=normalize,
            )

        # Check for cached .npy next to text file
        cache_vec_path = file_path.parent / f"{file_path.stem}_vectors.npy"
        cache_words_path = file_path.parent / f"{file_path.stem}_words.json"

        if use_cache and cache_vec_path.exists():
            print(f"Loading cached dataset from {cache_vec_path}...")
            vectors = np.load(cache_vec_path).astype(np.float32)
            words = None
            if cache_words_path.exists():
                with open(cache_words_path, "r", encoding="utf-8") as f:
                    words = json.load(f)
            return cls(
                vectors=vectors,
                words=words,
                name=file_path.stem,
                normalize=normalize,
            )

        # Parse text file line by line
        print(f"Parsing raw dataset text from {file_path} (dim={dim})...")
        words = []
        vectors = []

        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                vals = line.strip().split()
                if len(vals) < dim + 1:
                    continue
                word = " ".join(vals[:-dim])
                try:
                    vec = [float(x) for x in vals[-dim:]]
                except ValueError:
                    continue
                words.append(word)
                vectors.append(vec)

        vectors_arr = np.array(vectors, dtype=np.float32)

        # Save cache if requested
        if use_cache:
            try:
                np.save(cache_vec_path, vectors_arr)
                with open(cache_words_path, "w", encoding="utf-8") as f:
                    json.dump(words, f)
                print(f"Saved dataset cache to {cache_vec_path}")
            except Exception as e:
                print(f"Warning: Could not save cache: {e}")

        return cls(
            vectors=vectors_arr,
            words=words,
            name=file_path.stem,
            normalize=normalize,
        )

    # returns a tuple of list of query_vectors and list of query_words
    def sample_queries(
        self, num_queries: int = 100, seed: int = 42
    ) -> Tuple[np.ndarray, List[str]]:
        """Sample N reproducible test queries from the dataset."""
        rng = np.random.default_rng(seed)
        indices = rng.choice(self.size, size=min(num_queries, self.size), replace=False)
        query_vectors = self.vectors[indices].copy()
        query_words = [self.words[i] for i in indices]
        return query_vectors, query_words
