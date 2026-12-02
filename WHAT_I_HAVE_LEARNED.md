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

---

## 5. Approximate Nearest Neighbors: Locality-Sensitive Hashing (LSH / SimHash)

### A. The Paradigm Shift: Trading Exact Recall for Sub-Millisecond Latency

Where KD-Tree collapsed under the curse of dimensionality ($D=100$, 1,325 ms per query), **Locality-Sensitive Hashing (Random Projection / SimHash)** abandons the requirement of exact $100\%$ recall in exchange for massive sublinear speedups.

At $L=10, K=16$, LSH achieves **0.23 ms median latency (2,495 QPS)** on 953k 100D vectors—**~125x faster than Vectorized Brute Force and ~5,700x faster than KD-Tree**.

#### High-Dimensional Benchmark ($N = 953,315$, $D = 100$, $k = 10$, Queries = 100)
```
========================================================================================================
 Vector Search Benchmark Results (k=10, queries=100)
========================================================================================================
 Index / Algorithm          | Recall@k  | QPS      | Mean (ms) | p50 (ms) | p95 (ms) | p99 (ms)
--------------------------------------------------------------------------------------------------------
 BruteForce (Vectorized)    | 100.00%   |    19.82 |     50.44 |    49.57 |    59.67 |    69.07
 KD-Tree (Python)           | 100.00%   |     0.75 |   1325.29 |  1333.24 |  1514.39 |  1607.33
 LSH (L=10, K=16)           |  15.70%   |  2495.27 |      0.40 |     0.23 |     0.67 |     2.46
========================================================================================================
```

---

### B. Why is Recall 15.7%? The Mathematical Derivation

An immediate empirical question arises: **Why does $L=10, K=16$ produce only ~15.7% Recall@10?**

#### 1. Single Hyperplane Collision Probability (Charikar's SimHash)
For two unit vectors $u$ and $v$ with angle $\theta = \arccos(u \cdot v)$, the probability that a random hyperplane separates them equals $\frac{\theta}{\pi}$. Therefore, the probability they fall on the **same side** of a single hyperplane is:
$$p = 1 - \frac{\theta}{\pi}$$

#### 2. The $p^K$ Exponential Decay (Single Table)
In a single hash table with $K$ hyperplanes, two vectors collide if and only if they agree on **all $K$ bits simultaneously**:
$$P[\text{collide in 1 table}] = p^K = \left(1 - \frac{\theta}{\pi}\right)^K$$

#### 3. The $L$-Table Union
When checking $L$ independent hash tables, the probability of at least one collision is:
$$P[\text{retrieved}] = 1 - (1 - p^K)^L$$

---

### C. Theory vs. Reality: Ground-Truth Empirical Distribution

> [!IMPORTANT]
> **Methodology Note:** The similarity figures below are **not illustrative assumptions**. They were computed directly from the empirical cosine similarity distribution of the top-10 ground-truth neighbors across the 100 sampled test queries on GloVe:

* **Overall Ground-Truth Top-10 Similarities ($N=100$ queries, 1,000 neighbor pairs):**
  * **Mean Cosine Similarity:** $0.6680$ ($\theta \approx 0.840\text{ rad} \approx 48.1^\circ$)
  * **Std:** $0.1456$ | **Min:** $0.4615$ | **Max:** $1.0000$ | **Median:** $0.6183$
* **Per-Rank Average Cosine Similarities:**
  * Rank 1: $1.0000$ (Self-match from dataset sample)
  * Rank 2: $0.6870$ | Rank 3: $0.6531$ | Rank 4: $0.6384$ | Rank 5: $0.6288$
  * Rank 6: $0.6229$ | Rank 7: $0.6179$ | Rank 8: $0.6140$ | Rank 9: $0.6102$ | Rank 10: $0.6075$

#### Theoretical Expected Recall vs. Measured Empirical Recall:
By passing each individual ground-truth neighbor's exact empirical cosine similarity through Charikar's collision formula:
$$\mathbb{E}[\text{Recall@10}] = \frac{1}{1000} \sum_{q=1}^{100} \sum_{i=1}^{10} \left[1 - \left(1 - \left(1 - \frac{\arccos(\text{sim}_{q,i})}{\pi}\right)^K\right)^L\right]$$

| Parameters ($L, K$) | Theoretical Expected Recall (from Empirical Distribution) | Measured Empirical Recall | Measured p50 Latency | Measured QPS |
| :--- | :--- | :--- | :--- | :--- |
| **$L=10, K=16$** | **17.49%** | **15.70%** | **0.23 ms** | **2,495** |
| **$L=20, K=14$** | **29.91%** | **21.00%** | **0.97 ms** | **921** |
| **$L=20, K=12$** | **41.18%** | **31.00%** | **2.70 ms** | **268** |
| **$L=30, K=10$** | **68.93%** | **59.00%** | **39.92 ms** | **27** |

#### Why is measured recall slightly below the theoretical collision curve?
1. **Top-$k$ Cutoff & False-Positive Crowding:** Theoretical collision probability measures whether a true neighbor lands in *any* queried bucket. However, when buckets are large, random non-neighbor points also collide. If more than $k$ candidates collide, true neighbors with lower similarity can get edged out of the top-$k$ returned list.
2. **Finite Query Sample Variance:** Normal stochastic variation across random hyperplanes drawn with seed 42.

---

### D. Implementation Engineering: BLAS Vectorization

Building and querying LSH cleanly bridges the two core lessons of this project:

1. **Vectorized Indexing via BLAS:**
   A naive Python loop over 953k vectors across 10 tables requires ~9.5 million hash computations (~42 seconds). By vectorizing table projections into a single matrix multiplication:
   ```python
   projections = self.normalized @ self.hyperplanes[table_idx].T  # Shape (N, K)
   bits = (projections >= 0).astype(np.int64)
   hash_codes = bits @ powers  # Fast bit-to-int dot product
   ```
   Index construction time drops from **42 seconds to 8.76 seconds** (a 4.8x speedup).

2. **Candidate Pooling & Reranking:**
   Instead of evaluating distances element-by-element in Python, candidates across all $L$ tables are deduplicated into a unique index array `cand_indices` and evaluated in a single vectorized BLAS dot product (`cand_vectors @ q`), followed by an $O(N_c + k \log k)$ `np.argpartition`.

---

### E. Key Takeaway: The Fundamental Dilemma of Vanilla LSH

The Pareto frontier demonstrates why vanilla LSH was eventually superseded in production vector databases:
- To push recall beyond $80\text{--}90\%$, one must either reduce $K$ (causing bucket size to explode, collapsing QPS from 2,500 down to 27) or increase $L$ to $50\text{--}100$ tables (multiplying RAM consumption by storing millions of redundant bucket pointers).
- This strict trade-off motivates **Multi-Probe LSH** (probing adjacent Hamming buckets) and modern **Proximity Graphs (HNSW)**, which achieve $>95\%$ recall while retaining sub-millisecond latencies.

---

## 6. Hierarchical Navigable Small World (HNSW) Graphs

To overcome LSH's steep recall-vs-memory trade-off, I implemented a custom **HNSW** index ([`hnsw.py`](hnsw.py)) using incremental skip-list-style layer assignment, greedy upper-layer descent, beam search (`ef_construction` / `ef_search`), and the paper's diversity-aware neighbor selection heuristic (Algorithm 4).

### A. 10,000-Vector GloVe Benchmark ($N = 10,000$, $D = 100$, $k = 10$, Queries = 100)

Because pure-Python incremental insertion executes $N$ sequential graph searches and neighbor-pruning steps, benchmarking [`bench.py`](bench.py) on a 10,000-vector slice of GloVe (`--max-vectors 10000 --skip-kd`) lets us compare **Vectorized Brute Force**, **LSH**, and **HNSW** head-to-head on real embeddings:

```
========================================================================================================
 Vector Search Benchmark Results (k=10, queries=100)
========================================================================================================
 Index / Algorithm          | Recall@k  | QPS      | Mean (ms) | p50 (ms) | p95 (ms) | p99 (ms)
--------------------------------------------------------------------------------------------------------
 BruteForce (Vectorized)    | 100.00%   |  2517.18 |      0.39 |     0.10 |     1.71 |     3.07
 LSH (L=10, K=16)           |  27.10%   |  5394.52 |      0.18 |     0.14 |     0.39 |     0.71
 HNSW (M=16, ef=64)         |  99.90%   |   958.55 |      1.03 |     0.78 |     2.00 |     2.69
========================================================================================================
```

* **Index Build Times:** LSH built in **0.06s**, whereas pure-Python HNSW (`M=16`, `ef_construction=100`) built in **59.25s**.

### B. `ef_search` Sweep (Recall vs. Latency Trade-off)

Building the same 10,000-vector GloVe graph once (`53.76s`, `max_level=2`) and varying `ef_search` at query time demonstrates how cleanly HNSW tunes throughput without rebuilding the index:

```
========================================================================================================
 Vector Search Benchmark Results (k=10, queries=100)
========================================================================================================
 Index / Algorithm          | Recall@k  | QPS      | Mean (ms) | p50 (ms) | p95 (ms) | p99 (ms)
--------------------------------------------------------------------------------------------------------
 BruteForce (Vectorized)    | 100.00%   |  4760.60 |      0.20 |     0.06 |     0.73 |     2.04
 LSH (L=10, K=16)           |  27.10%   | 10409.38 |      0.09 |     0.07 |     0.16 |     0.36
 HNSW (M=16, ef_s=10)       |  99.90%   |  2870.71 |      0.34 |     0.34 |     0.60 |     0.63
 HNSW (M=16, ef_s=16)       |  99.90%   |  2666.36 |      0.37 |     0.27 |     0.70 |     0.77
 HNSW (M=16, ef_s=32)       |  99.90%   |  2663.49 |      0.37 |     0.36 |     0.44 |     0.65
 HNSW (M=16, ef_s=64)       |  99.90%   |  1488.86 |      0.66 |     0.65 |     0.82 |     1.19
 HNSW (M=16, ef_s=128)      |  99.90%   |   640.78 |      1.55 |     1.32 |     2.21 |     7.26
========================================================================================================
```

### C. Multi-Metric Validation ($N = 2,000$, $D = 100$, Queries = 50, Synthetic Gaussian)

| Metric | Build Time | Recall@10 | QPS | p50 Latency | p99 Latency |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`cosine`** | `10.74s` | **100.00%** | `775.29` | `1.20 ms` | `2.38 ms` |
| **`l2`** | `14.20s` | **99.60%** | `771.88` | `0.92 ms` | `4.00 ms` |
| **`dot`** | `12.20s` | **100.00%** | `714.65` | `1.47 ms` | `2.35 ms` |

### D. Key Engineering Takeaways from HNSW

1. **Solving LSH's Recall Collapse:** On the exact same 10,000-vector 100D GloVe benchmark, `LSH (L=10, K=16)` reached only **27.10% Recall@10**, while `HNSW (M=16, ef_s=10)` achieved **99.90% Recall@10** at **0.34 ms** median latency (**2,870.71 QPS**). Even on dense 100D Gaussian vectors (where distances concentrate heavily), HNSW maintained **99.6%–100.0% Recall@10** across `cosine`, `l2`, and `dot`.
2. **Profiling & Eliminating Inner-Loop NumPy Dispatch:** An initial `cProfile` run on 500 100D vectors took **7.450s**, with **6.289s (84.4%)** spent inside `_select_neighbors_heuristic` making `525,493` tiny `_distances` and `np.min` calls. Replacing those per-candidate calls with a single precomputed pairwise distance matrix (`vecs @ vecs.T` converted to Python lists) cut 2,000-vector cosine build time from **18.37s down to 10.74s** (~1.7x speedup).
3. **Why Vectorized Brute Force Still Wins at Small $N$ in Python:** At $N = 10,000$, a single BLAS matrix-vector multiply (`0.06–0.10 ms` p50) still beats pure-Python graph traversal (`0.27–0.36 ms` p50 at `ef_s=16..32`) because Python executes a `while` loop, `heapq` operations, and fancy indexing at every graph hop. However, brute force scales linearly $O(N)$ (already reaching `11.55–50.44 ms` at $N=953,315$), whereas HNSW scales logarithmically $O(\log N)$—which is why production engines (`hnswlib`, Faiss, Qdrant) implement HNSW's insertion and traversal loops in C++/Rust with SIMD distance kernels.
