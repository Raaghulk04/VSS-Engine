#!/usr/bin/env python3
"""Diagnostic benchmark comparing Vectorized BruteForce, Custom KD-Tree, and SciPy KD-Tree in low dimensions.

Used to test KD-Tree pruning efficiency at low dimensionalities (e.g. d=2, d=4, d=8)
to isolate the curse of dimensionality from implementation overhead.
"""

import argparse
import time
import numpy as np

from brute_force import BruteForceIndex
from kd_tree import KD_tree

try:
    from scipy.spatial import KDTree as ScipyKDTree
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False


def run_benchmark(n_samples: int = 100_000, dim: int = 2, n_queries: int = 100, k: int = 10, seed: int = 42):
    np.random.seed(seed)
    print("=" * 80)
    print(f"LOW-DIMENSIONAL VECTOR SEARCH BENCHMARK (N={n_samples:,}, D={dim}, k={k}, queries={n_queries})")
    print("=" * 80)

    # 1. Generate low-dimensional synthetic dataset
    print(f"Generating {n_samples:,} random {dim}D points...")
    vectors = np.random.randn(n_samples, dim).astype(np.float32)
    queries = np.random.randn(n_queries, dim).astype(np.float32)

    results = []

    # 2. Vectorized Brute Force
    print("Benchmarking Vectorized Brute Force...")
    bf = BruteForceIndex(vectors, metric="l2")
    # Warmup
    for q in queries[:3]:
        _ = bf.query(q, k=k)
    t0 = time.perf_counter()
    for q in queries:
        _ = bf.query(q, k=k)
    elapsed = time.perf_counter() - t0
    lat_ms = (elapsed / n_queries) * 1000.0
    qps = n_queries / elapsed
    results.append(("BruteForce (Vectorized)", lat_ms, qps))

    # 3. Custom KD-Tree
    print("Building and Benchmarking Custom KD-Tree...")
    t_build_0 = time.perf_counter()
    kd = KD_tree(vectors, metric="l2")
    t_build = time.perf_counter() - t_build_0
    print(f"✓ Custom KD-Tree built in {t_build:.3f}s")
    # Warmup
    for q in queries[:3]:
        _ = kd.query(q, k=k)
    t0 = time.perf_counter()
    for q in queries:
        _ = kd.query(q, k=k)
    elapsed = time.perf_counter() - t0
    lat_ms = (elapsed / n_queries) * 1000.0
    qps = n_queries / elapsed
    results.append(("Custom KD-Tree (Python)", lat_ms, qps))

    # 4. SciPy C++ KD-Tree Baseline
    if HAS_SCIPY:
        print("Building and Benchmarking SciPy C++ KD-Tree...")
        t_sp_build_0 = time.perf_counter()
        sp_kd = ScipyKDTree(vectors)
        t_sp_build = time.perf_counter() - t_sp_build_0
        print(f"✓ SciPy KD-Tree built in {t_sp_build:.3f}s")
        # Warmup
        for q in queries[:3]:
            _ = sp_kd.query(q, k=k)
        t0 = time.perf_counter()
        for q in queries:
            _ = sp_kd.query(q, k=k)
        elapsed = time.perf_counter() - t0
        lat_ms = (elapsed / n_queries) * 1000.0
        qps = n_queries / elapsed
        results.append(("SciPy KD-Tree (C++)", lat_ms, qps))

    # 5. Display Summary Table
    print("\n" + "=" * 80)
    print(f" RESULTS (D={dim}, N={n_samples:,}, k={k})")
    print("=" * 80)
    print(f" {'Algorithm':<28} | {'Mean Latency (ms)':<18} | {'QPS':<10} | {'Speedup vs BruteForce':<22}")
    print("-" * 80)
    base_lat = results[0][1]
    for name, lat, qps_val in results:
        speedup = base_lat / lat if lat > 0 else 1.0
        print(f" {name:<28} | {lat:>15.3f} ms | {qps_val:>10.1f} | {speedup:>20.2f}x")
    print("=" * 80 + "\n")


def main():
    parser = argparse.ArgumentParser(
        description="Low-Dimensional Vector Search Benchmark (KD-Tree vs Brute Force)"
    )
    parser.add_argument(
        "-N", "--samples", type=int, default=100_000, help="Number of dataset vectors. Default: 100,000"
    )
    parser.add_argument(
        "-d", "--dim", type=int, default=2, help="Dimensionality of vectors. Default: 2"
    )
    parser.add_argument(
        "-n", "--queries", type=int, default=100, help="Number of queries. Default: 100"
    )
    parser.add_argument(
        "-k", "--k", type=int, default=10, help="Top-k nearest neighbors. Default: 10"
    )
    args = parser.parse_args()

    run_benchmark(
        n_samples=args.samples,
        dim=args.dim,
        n_queries=args.queries,
        k=args.k,
    )


if __name__ == "__main__":
    main()
