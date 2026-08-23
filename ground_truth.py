"""Ground truth oracle module for exact nearest-neighbor search.

Provides exact brute-force search as the gold standard (Recall@k = 100%)
against which all approximate nearest-neighbor (ANN) algorithms are measured.
"""

from typing import List, Union, Set
import numpy as np


def ground_truth(
    vectors: np.ndarray,
    query: np.ndarray,
    k: int = 10,
    metric: str = "cosine",
) -> List[int]:
    """Compute exact top-k nearest neighbor indices for a single query vector.
    
    Args:
        vectors: Database vectors of shape (N, D).
        query: Query vector of shape (D,).
        k: Number of nearest neighbors to retrieve.
        metric: Distance metric ('cosine', 'dot', or 'l2').
        
    Returns:
        List of integer indices corresponding to the top-k nearest vectors.
    """
    q = np.asarray(query, dtype=np.float32)
    k = min(k, len(vectors))

    if metric == "cosine":
        q_norm = np.linalg.norm(q)
        if q_norm == 0:
            q_norm = 1.0
        q_unit = q / q_norm

        v_norms = np.linalg.norm(vectors, axis=1)
        v_norms[v_norms == 0] = 1.0

        scores = (vectors @ q_unit) / v_norms
        partitioned = np.argpartition(scores, -k)[-k:]
        top_k = partitioned[np.argsort(-scores[partitioned])]

    elif metric == "dot":
        scores = vectors @ q
        partitioned = np.argpartition(scores, -k)[-k:]
        top_k = partitioned[np.argsort(-scores[partitioned])]

    elif metric == "l2":
        # Squared Euclidean distance
        diff = vectors - q
        dists = np.sum(diff * diff, axis=1)
        partitioned = np.argpartition(dists, k)[:k]
        top_k = partitioned[np.argsort(dists[partitioned])]

    else:
        raise ValueError(f"Unsupported metric: {metric}")

    return top_k.tolist()


def compute_ground_truth(
    vectors: np.ndarray,
    queries: np.ndarray,
    k: int = 10,
    metric: str = "cosine",
) -> List[List[int]]:
    """Compute exact ground truth nearest neighbor indices for a batch of queries.
    
    Args:
        vectors: Database vectors of shape (N, D).
        queries: Query vectors of shape (num_queries, D).
        k: Number of nearest neighbors to retrieve.
        metric: Distance metric ('cosine', 'dot', or 'l2').
        
    Returns:
        List of lists containing ground truth top-k indices for each query.
    """
    results = []
    for query in queries:
        gt_indices = ground_truth(vectors, query, k=k, metric=metric)
        results.append(gt_indices)
    return results
