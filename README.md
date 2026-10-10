# Vector Similarity Search Engine

A Python and NumPy project for exploring exact and approximate nearest-neighbor search. It implements vectorized brute force, a custom KD-tree, and random-hyperplane locality-sensitive hashing (LSH), then compares their recall, throughput, and query latency against an exact ground-truth oracle.

The focus is on understanding algorithmic tradeoffs: how vectorization affects brute-force performance, why KD-tree pruning becomes less effective in high dimensions, and how LSH trades recall for a smaller candidate set.

## Features

- Three in-memory search indices with a common `query(vector, k)` interface.
- Cosine similarity, dot-product similarity, and squared Euclidean distance, with support varying by index.
- Text embedding and NumPy dataset loading, optional labels, and automatic dataset caching.
- Reproducible query sampling and seeded LSH hyperplanes.
- A benchmark harness reporting Recall@k, QPS, and latency percentiles.
- A separate synthetic benchmark for low-dimensional KD-tree experiments, with an optional SciPy baseline.

## Getting started

Run these commands from the repository root using Python 3:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy
```

NumPy is the only required third-party dependency. To include the SciPy KD-tree comparison in the low-dimensional benchmark:

```bash
python -m pip install scipy
```

### Run without downloading a dataset

The low-dimensional benchmark generates its own data:

```bash
python bench_2d.py --samples 1000 --dim 2 --queries 10 -k 5
```

To exercise all three search indices and the recall harness, generate a small NumPy dataset and run the main benchmark:

```bash
python - <<'PY'
from pathlib import Path
import numpy as np

Path("dataset").mkdir(exist_ok=True)
rng = np.random.default_rng(42)
vectors = rng.standard_normal((1000, 32)).astype(np.float32)
np.save("dataset/demo_vectors.npy", vectors)
PY

python bench.py dataset/demo_vectors.npy --queries 20 -k 5 \
  --metric cosine --lsh-tables 10 --lsh-hash-size 8
```

The main benchmark prints dataset loading and index construction times, followed by a comparison table. Timing depends on your hardware, NumPy's BLAS backend, dataset, and index parameters.

## Architecture

```mermaid
flowchart TD
    A[Text embeddings or NumPy array] --> B[Dataset loader and optional cache]
    B --> C[Seeded query sampling]
    B --> D[Build search indices]
    C --> E[Exact ground-truth oracle]
    B --> E
    D --> F[Benchmark harness]
    C --> F
    E --> F
    F --> G[Recall, QPS, and latency report]
```

| Component | Responsibility |
| --- | --- |
| [`dataset.py`](dataset.py) | Load vectors and labels, manage caches, and sample queries. |
| [`brute_force.py`](brute_force.py) | Exact vectorized search and a sequential cosine heap baseline. |
| [`kd_tree.py`](kd_tree.py) | Build a median-partitioned tree and search with branch pruning. |
| [`LSH.py`](LSH.py) | Build random-hyperplane hash tables and rerank bucket candidates. |
| [`ground_truth.py`](ground_truth.py) | Compute exact top-k indices for benchmark queries. |
| [`harness.py`](harness.py) | Warm up indices, time queries, and evaluate recall. |
| [`bench.py`](bench.py) | Run the end-to-end dataset benchmark. |
| [`bench_2d.py`](bench_2d.py) | Compare brute force and KD-trees on synthetic data. |
| [`WHAT_I_HAVE_LEARNED.md`](WHAT_I_HAVE_LEARNED.md) | Recorded experiments and analysis of dimensionality and implementation overhead. |

### Search algorithms

**Vectorized brute force** scores every database vector using NumPy operations. It uses partial selection with `argpartition`, then sorts the selected neighbors. Scoring costs O(ND) per query, where N is the number of vectors and D is their dimension. `query_heap()` provides a separate sequential cosine baseline using a heap of size k.

**KD-tree** chooses the dimension of maximum variance at each node and partitions around its median. Search maintains a heap of the best neighbors and explores the opposite branch when the splitting plane could contain a closer point. Cosine mode normalizes vectors and searches by squared Euclidean distance, using the unit-vector identity `cosine = 1 - squared_distance / 2`. In high dimensions, weak pruning and Python traversal overhead can make it slower than vectorized brute force.

**LSH** projects vectors onto K random hyperplanes in each of L independent tables. Projection signs form a binary bucket key. A query collects the union of vectors in its matching buckets, then reranks that candidate set using the requested metric. Only matching buckets are searched; there is no neighboring-bucket probing or full-scan fallback.

| Metric | Vectorized brute force | KD-tree | LSH reranking | Result ordering |
| --- | --- | --- | --- | --- |
| `cosine` | Supported | Supported for nonzero vectors | Supported | Higher similarity first |
| `dot` | Supported | Unsupported; currently searches by squared L2 | Supported within angular-hash candidates | Higher similarity first |
| `l2` | Supported | Supported | Supported within angular-hash candidates | Lower squared distance first |

Random-hyperplane hashing groups vectors by direction. Choosing `dot` or `l2` changes LSH's reranking score, but does not change its candidate-generation scheme.

## Python API

Indices accept a matrix of shape `(N, D)` and queries of shape `(D,)`. Results are lists of `(row_index, score)` tuples; labels can be resolved using the corresponding dataset row.

```python
import numpy as np

from dataset import Dataset
from brute_force import BruteForceIndex
from kd_tree import KD_tree
from LSH import LSHindex

dataset = Dataset(
    vectors=np.array([
        [1.0, 0.0, 0.0],
        [0.9, 0.1, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ], dtype=np.float32),
    words=["east", "near-east", "north", "up"],
)

indices = {
    "brute force": BruteForceIndex(dataset.vectors, metric="cosine"),
    "KD-tree": KD_tree(dataset.vectors, metric="cosine"),
    "LSH": LSHindex(
        dataset.vectors,
        metric="cosine",
        num_tables=10,
        hash_size=8,
        random_seed=42,
    ),
}

query = np.array([1.0, 0.0, 0.0], dtype=np.float32)
for name, index in indices.items():
    neighbors = index.query(query, k=2)
    print(name, [(dataset.words[i], round(score, 4)) for i, score in neighbors])
```

Brute force and the KD-tree return `east` and `near-east` for this example. LSH may return fewer neighbors when its matching buckets contain fewer than k candidates.

## Dataset formats

### Text embeddings

Each row contains a label followed by D floating-point coordinates:

```text
east 1.0 0.0 0.0
north 0.0 1.0 0.0
up 0.0 0.0 1.0
```

Load this three-dimensional example through the Python API:

```python
dataset = Dataset.from_file("dataset/example.txt", dim=3, use_cache=True)
```

The parser treats the final D fields as coordinates and joins preceding fields into the label. It skips rows with too few fields or invalid numeric coordinates. This format supports GloVe-style embeddings; binary vector formats require conversion first.

**The main CLI passes `dim=100` for text files.** Use 100-dimensional text embeddings with `bench.py`, or provide a `.npy` matrix for other dimensions.

### NumPy arrays and caching

- A `.npy` file must contain a numeric matrix of shape `(N, D)`; its dimension is inferred from the array.
- For `example_vectors.npy`, optional labels are read from `example_words.json`, containing a JSON list in row order. Without labels, row numbers become string labels.
- Loading `example.txt` with caching creates `example_vectors.npy` and `example_words.json` beside the source file.
- Existing caches are reused without checking whether the source text has changed. Use `--no-cache` to parse text directly; this also disables writing refreshed caches for that run.

Datasets and caches under `dataset/` are ignored by Git and are not included in a fresh checkout. Supply your own embeddings, or use the synthetic examples above. `Dataset(normalize=True)` stores a separate normalized matrix; it does not replace `dataset.vectors`.

## Benchmarking

### Embedding benchmark

```bash
# 100-dimensional text embeddings; omit the slow high-dimensional KD-tree run.
python bench.py dataset/data.txt --queries 100 -k 10 --skip-kd

# Tune LSH on a NumPy dataset.
python bench.py dataset/demo_vectors.npy --queries 100 -k 10 \
  --lsh-tables 20 --lsh-hash-size 8

# Include the sequential cosine heap baseline.
python bench.py dataset/demo_vectors.npy --metric cosine --compare-heap
```

| Argument | Default | Purpose |
| --- | --- | --- |
| `dataset` | `dataset/data.txt` | Text embedding or `.npy` path. |
| `-n`, `--queries` | `100` | Number of queries sampled without replacement, capped at dataset size. |
| `-k`, `--k` | `10` | Number of neighbors requested. |
| `--metric` | `cosine` | `cosine`, `dot`, or `l2`; observe the metric support table above. |
| `--no-cache` | Off | Disable text cache reads and writes. |
| `--compare-heap` | Off | Run the cosine-only heap baseline on at most the first 10 queries. |
| `--lsh-tables` | `10` | Number of independent LSH tables, L. |
| `--lsh-hash-size` | `16` | Hyperplanes per LSH table, K. |
| `--skip-kd` | Off | Skip KD-tree construction and querying. |

For dot-product benchmarks, use `--metric dot --skip-kd` and omit `--compare-heap` so all measured indices use the requested scoring metric.

Increasing L generally increases candidate coverage, memory use, and construction work. Increasing K makes buckets more selective, typically reducing candidate counts and recall. Measure both recall and latency when tuning these parameters.

### Low-dimensional benchmark

```bash
python bench_2d.py --samples 100000 --dim 2 --queries 100 -k 10
python bench_2d.py --samples 100000 --dim 8 --queries 100 -k 10
```

This script generates Gaussian database vectors and independent queries with seed 42. It measures mean query latency, QPS, and speedup over brute force using L2 search. If SciPy is installed, its KD-tree is included automatically. This diagnostic does not compute recall or latency percentiles.

### Interpreting the main report

- **Recall@k:** average overlap between returned row indices and exact top-k indices, divided by k. A value of 1.0 means all expected neighbors were retrieved.
- **QPS:** query count divided by total elapsed benchmark-loop time. This includes result extraction and recall calculation.
- **Latency:** each `query()` call is timed individually. The report displays mean, p50, p95, and p99 latency in milliseconds; the result object also stores p90, minimum, and maximum.
- **Warmup:** up to three queries run before measurement. Dataset loading, oracle computation, and index construction are outside the timed query loop.

The main runner uses seed 42 and samples queries from the indexed dataset, so a query's own row remains eligible as a neighbor. Self-matches can raise LSH recall compared with independent queries. Equal scores can also produce different valid top-k sets at the cutoff. The heap baseline uses fewer queries, so its timing distribution is not directly comparable to the full run.

Recorded experiments are available in [the learning notes](WHAT_I_HAVE_LEARNED.md). They describe earlier runs rather than guaranteed performance for a particular machine or the current implementation.

## Current constraints

- Indices are constructed in memory. There is no index serialization, incremental update API, server, or persistent storage layer; only dataset arrays and labels are cached.
- Use a nonempty matrix, matching query dimensions, and `1 <= k < N`. Some brute-force and oracle paths do not handle zero k or the L2 `k >= N` boundary correctly.
- Use nonzero vectors for KD-tree cosine search: its conversion from squared distance assumes unit-length vectors, which zero vectors cannot satisfy.
- LSH can return an empty list or fewer than k results, and there is no exact fallback.
- Keep LSH table counts and hash sizes positive. Bucket encoding uses signed 64-bit NumPy integers; use hash sizes below 64.
- The sequential heap method always computes cosine similarity, even when its index was constructed with another metric.

## License

Released under the [MIT License](LICENSE). Dataset licensing depends on the embeddings you supply.
