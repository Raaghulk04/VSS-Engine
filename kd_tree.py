import numpy as np
import heapq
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
            self.target_vectors = self.vectors / norms
        else:
            self.target_vectors = self.vectors

        all_indices = np.arange(self.size)
        self.root = self.buildTree(all_indices)

    def choose_axis(self, indices: np.ndarray) -> int:
        """Find the dimension with maximum variance among the current subset of points."""
        subset = self.target_vectors[indices]
        variances = np.var(subset, axis=0)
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
                split_val=float(self.target_vectors[idx, 0]),
            )

        # 1. Choose axis of maximum variance
        axis = self.choose_axis(indices)

        # 2. Partition indices by median along the chosen axis in O(N)
        mid = len(indices) // 2
        axis_values = self.target_vectors[indices, axis]
        partitioned = np.argpartition(axis_values, mid)
        sorted_indices = indices[partitioned]

        median_idx = int(sorted_indices[mid])
        split_val = float(self.target_vectors[median_idx, axis])
        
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

    def query(
        self, query: Union[List[float], np.ndarray], k: int = 10
    ) -> List[Tuple[int, float]]:
        q = np.asarray(query, dtype=np.float32)
        k_val = min(k, self.size)
        if k_val == 0 or self.root is None:
            return []

        # If cosine metric, use normalized query vector
        if self.metric == "cosine":
            q_norm = np.linalg.norm(q)
            if q_norm > 0:
                q = q / q_norm

        vectors = self.target_vectors
        max_heap: List[Tuple[float, int]] = []

        def _search(node: Optional[KD_node]):
            if node is None:
                return

            # Compute squared Euclidean distance to current node point
            node_vec = vectors[node.vector_idx]
            diff = q - node_vec
            dist_sq = float(np.dot(diff, diff))

            # Update top-k max heap
            if len(max_heap) < k_val:
                heapq.heappush(max_heap, (-dist_sq, node.vector_idx))
            elif dist_sq < -max_heap[0][0]:
                heapq.heapreplace(max_heap, (-dist_sq, node.vector_idx))

            # Determining traversal order
            axis = node.axis
            axis_diff = float(q[axis] - node.split_val)
            plane_dist_sq = axis_diff * axis_diff

            if axis_diff <= 0:
                near_child, far_child = node.left, node.right
            else:
                near_child, far_child = node.right, node.left

            # Explore near child first
            _search(near_child)

            # Prune or explore far child
            if len(max_heap) < k_val or plane_dist_sq < -max_heap[0][0]:
                _search(far_child)

        _search(self.root)

        # Format output to match benchmark harness: List of (index, similarity/distance)
        results = []
        for neg_d_sq, idx in sorted(max_heap, key=lambda x: -x[0]):
            d_sq = -neg_d_sq
            if self.metric == "cosine":
                # For unit vectors: dist_sq = 2 - 2 * cos_sim => cos_sim = 1 - dist_sq / 2
                sim = 1.0 - (d_sq / 2.0)
                results.append((idx, float(sim)))
            elif self.metric == "l2":
                results.append((idx, float(d_sq)))
            else:
                results.append((idx, float(d_sq)))

        return results
