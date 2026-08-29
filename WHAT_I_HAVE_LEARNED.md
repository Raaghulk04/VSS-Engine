# What I Have Learned: High-Dimensional Vector Search & KD-Tree Performance

## 1. Executive Summary & Empirical Results

While building and benchmarking this vector similarity search engine, I observed an initially surprising result: **KD-Tree was vastly slower than both Vectorized Brute Force (115x slower) and the Naive Sequential Heap (2x slower)** when querying 100-dimensional word vectors (GloVe, 953,315 vectors, $D=100$).

However, when tested in low dimensions ($D=2$, $N=100,000$), **the exact same KD-Tree was 15.5x FASTER than Vectorized Brute Force**.

### High-Dimensional Benchmark ($N = 953,315$, $D = 100$, $k = 10$)
```
========================================================================================================
 Vector Search Benchmark Results (k=10, queries=100)
========================================================================================================
 Index / Algorithm          | Recall@k  | QPS      | Mean (ms) | p50 (ms) | p95 (ms) | p99 (ms)
--------------------------------------------------------------------------------------------------------
 BruteForce (Vectorized)    | 100.00%   |    86.40 |     11.55 |    10.60 |    16.62 |    22.73
 KD-Tree (Python)           | 100.00%   |     0.75 |   1325.29 |  1333.24 |  1514.39 |  1607.33
 BruteForce (Naive Heap)    | 100.00%   |     1.60 |    623.52 |   620.23 |   656.47 |   659.06
========================================================================================================
```

### Low-Dimensional Benchmark ($N = 100,000$, $D = 2$, $k = 10$)
```
========================================================================================================
 Low-Dimensional Search Results (D=2, N=100,000, k=10)
========================================================================================================
 Algorithm                    | Mean Latency (ms)  | QPS        | Speedup vs BruteForce 
--------------------------------------------------------------------------------------------------------
 BruteForce (Vectorized)      |           2.235 ms |      447.4 |                 1.00x (Baseline)
 Custom KD-Tree (Python)      |           0.144 ms |    6,929.1 |                15.49x FASTER
 SciPy KD-Tree (C++)          |           0.026 ms |   37,906.9 |                84.72x FASTER
========================================================================================================
```

This contrast empirically proves two distinct phenomena:
1. **The Curse of Dimensionality** (the algorithmic collapse of spatial trees in high dimensions).
2. **Python Interpreter Overhead vs. Vectorized SIMD/BLAS** (why a theoretical $O(N)$ compiled C operation crushes an $O(\log N)$ or degenerated $O(N)$ pure Python traversal).

---

## 2. Deep Dive: The Two Competing Forces

### A. The "Real" Algorithmic Effect: The Curse of Dimensionality ($D=100$)
A KD-Tree achieves theoretical $O(\log N)$ search time by dividing space using orthogonal hyperplanes along one axis at a time. It prunes an entire subtree whenever the orthogonal distance from the query point to the splitting hyperplane exceeds the distance to the current $k$-th nearest neighbor candidate:
$$\text{dist}_{\text{plane}}^2 = (q_a - \text{split\_val})^2 \ge \text{dist}_{k\text{-th}}^2$$

However, as dimensionality $D$ grows:
1. **Distance Concentration:** In high-dimensional spaces ($D \ge 50$), pairwise distances between random vectors concentrate tightly. The distance to the nearest neighbor and the distance to a random point become almost identical.
2. **Hyperplane Pruning Collapse:** A single coordinate's difference $(q_a - \text{split\_val})^2$ contributes only a minuscule fraction ($\approx \frac{1}{D}$) of the total squared Euclidean distance. Therefore, the query sphere almost always intersects the splitting plane across all dimensions.
3. **Rule of Thumb ($N \gg 2^D$):** For effective spatial pruning, a KD-Tree generally requires $N \gg 2^D$ data points. For $D=100$, $2^{100} \approx 1.26 \times 10^{30}$, far exceeding our dataset of ~1 million vectors.

**Consequence:** In 100D, the KD-Tree fails to prune almost any branches, degenerating from $O(\log N)$ to a full $O(N)$ scan of all 953,315 nodes for every single query.

---

### B. The "Implementation" Effect: Python Overhead vs. Hardware BLAS

Even when both algorithms perform $O(N)$ comparisons, their execution speeds differ drastically:

#### 1. Vectorized Brute Force (~11.5 ms in 100D, ~2.2 ms in 2D)
* **Single BLAS Call:** `self.normalized_vectors @ q_unit` performs a single, contiguous matrix-vector multiplication in compiled C/Fortran (OpenBLAS / MKL).
* **Hardware Acceleration:** Fully utilizes CPU vector registers (AVX-2 / AVX-512 SIMD) and multi-core parallelism. Contiguous memory layout maximizes CPU L1/L2/L3 cache line hits and hardware prefetching.

#### 2. Naive Sequential Heap (~623.5 ms in 100D)
* **CPython Loop:** Runs ~953,000 iterations of a pure Python `for` loop.
* **Overhead:** Each iteration incurs CPython bytecode dispatch, creates a 1D NumPy array view (`self.vectors[i]`), invokes individual `np.dot` C-extension calls, and manipulates a `heapq`.
* **54x Slower** than vectorized brute force due to per-element Python interpreter overhead.

#### 3. KD-Tree Traversal in 100D (~1,325.3 ms)
* **Recursive Stack Overhead:** Makes ~953,000 recursive Python function calls (`_search(node)`), repeatedly allocating/deallocating stack frames and local scopes.
* **Temporary Object Allocations:** Every node visit executes `diff = q - node_vec`, creating and garbage-collecting ~1,000,000 temporary NumPy array objects per query.
* **Pointer Chasing & Cache Misses:** KD-Tree nodes are scattered heap objects. Traversing `node.left` and `node.right` and indexing `vectors[node.vector_idx]` results in random memory access, completely defeating CPU cache prefetching.
* **2x Slower than Naive Heap & 115x Slower than Vectorized Search.**

---

## 3. Dimensionality Progression & Crossover Analysis

By running [`bench_2d.py`](bench_2d.py) across multiple dimensions, we observe the exact transition where KD-Trees lose their advantage:

```
+-----------------------------------------------------------------------------------+
| Dimension (D) | Custom KD-Tree (Python) | SciPy KD-Tree (C++) | Vectorized BruteForce |
+-----------------------------------------------------------------------------------+
| D = 2         |    0.14 ms (15.5x FAST) |  0.03 ms (84.7x FAST)|   2.24 ms (Baseline)  |
| D = 4         |    1.21 ms (1.8x FAST)  |  0.06 ms (35.0x FAST)|   2.18 ms (Baseline)  |
| D = 8         |   17.31 ms (0.1x SLOW)  |  0.19 ms (8.7x FAST) |   1.66 ms (Baseline)  |
| D = 16        |  157.20 ms (0.01x SLOW) |  2.61 ms (0.87x SLOW)|   2.28 ms (Baseline)  |
| D = 100       | 1325.29 ms (0.008x SLOW)|  ~50 ms (0.2x SLOW)  |  11.55 ms (Baseline)  |
+-----------------------------------------------------------------------------------+
```

### Key Insights from the Progression:
1. **Python KD-Tree Crossover ($D \approx 4\text{--}6$):** At $D=2$, Python KD-Tree wins by **15.5x**. By $D=8$, Python overhead + reduced pruning makes it slower than vectorized brute-force.
2. **Compiled C++ KD-Tree Crossover ($D \approx 14\text{--}16$):** Even with zero Python overhead (compiled C++ in SciPy), KD-Tree becomes slower than vectorized brute-force by $D=16$. This proves the degradation at high dimensions is **fundamentally mathematical**, not merely an artifact of Python.

---

## 4. Key Engineering Takeaways

1. **Big-O Complexity is Meaningless Without Constant Factors:** An $O(N)$ algorithm running in SIMD-vectorized C/BLAS easily beats an $O(\log N)$ or degenerated $O(N)$ algorithm burdened by Python interpreter overhead and pointer chasing.
2. **Spatial Partitioning Does Not Scale to Embeddings:** Modern embedding spaces (GloVe, Word2Vec, CLIP, text-embedding-ada-002) live in 50 to 1,536 dimensions. Space-partitioning trees (KD-Tree, Ball-Tree, Quad-Tree) fail in these regimes.
3. **The Foundation for Approximate Nearest Neighbors (ANN):** This benchmark directly justifies why modern vector databases (Milvus, Pinecone, Qdrant, Faiss) abandon spatial trees in favor of:
   * **HNSW (Hierarchical Navigable Small World graphs):** Proximity graphs that navigate high-dimensional space without space partitioning.
   * **IVF-PQ (Inverted File Indexes + Product Quantization):** Clustering and vector compression for fast candidate pruning.
   * **SIMD-Optimized Flat Exact Search:** For sub-million vector scale where exact recall is required.
