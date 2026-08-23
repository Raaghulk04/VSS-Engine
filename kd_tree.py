import numpy as np
from typing import List, Union, Tuple, Optional


class KD_node:
    def __init__(
        self,
        vector_idx: int,
        axis: int,
        split_val: float,
        left: Optional["KD_node"] = None,
        right: Optional["KD_node"] = None,
    ):
        self.vector_idx = vector_idx
        self.axis = axis
        self.split_val = split_val
        self.left = left
        self.right = right


class KD_tree:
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

        if metric == "cosine":
            norms = np.linalg.norm(self.vectors, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            self.normalized_vectors = self.vectors / norms
        else:
            self.normalized_vectors = None

        all_indices = np.arange(self.size)
        self.root = self.buildTree(all_indices)

    def choose_axis(self, indices: np.ndarray) -> int:
        """Find the dimension with maximum variance among the current subset of points."""
        subset = self.vectors[indices]
        variances = np.var(subset, axis=0)
        print("variances")
        print(variances)
        return int(np.argmax(variances))

    def buildTree(self, indices: np.ndarray) -> Optional[KD_node]:
        """Recursively build a balanced KD-Tree using median partitioning."""
        if len(indices) == 0:
            return None

        if len(indices) == 1:
            idx = int(indices[0])
            return KD_node(
                vector_idx=idx,
                axis=0,
                split_val=float(self.vectors[idx, 0]),
            )

        # 1. Choose axis of maximum variance
        axis = self.choose_axis(indices)

        # 2. Partition indices by median along the chosen axis in O(N)
        mid = len(indices) // 2
        axis_values = self.vectors[indices, axis]
        partitioned = np.argpartition(axis_values, mid)
        sorted_indices = indices[partitioned]

        median_idx = int(sorted_indices[mid])
        split_val = float(self.vectors[median_idx, axis])

        # 3. Recursively build left and right subtrees
        left_child = self.buildTree(sorted_indices[:mid])
        right_child = self.buildTree(sorted_indices[mid + 1 :])

        return KD_node(
            vector_idx=median_idx,
            axis=axis,
            split_val=split_val,
            left=left_child,
            right=right_child,
        )


