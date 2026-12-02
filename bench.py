#!/usr/bin/env python3
"""Benchmark runner for vector search indices.

Loads dataset, computes ground truth oracle, runs benchmark harness against indices
implementing the .query(vector, k) interface, and outputs standard QPS, latency percentiles
(p50, p95, p99), and Recall@k.
"""

import argparse
import sys
import time
from pathlib import Path

from dataset import Dataset
from ground_truth import compute_ground_truth
from harness import BenchmarkHarness
from brute_force import BruteForceIndex
from kd_tree import KD_tree
from LSH import LSHindex
from hnsw import HNSWIndex


def main():
    parser = argparse.ArgumentParser(
        description="Vector Search Engine Benchmark Scaffolding"
    )
    parser.add_argument(
        "dataset",
        nargs="?",
        default="dataset/data.txt",
        help="Path to dataset file (text or .npy). Default: dataset/data.txt",
    )
    parser.add_argument(
        "-n",
        "--queries",
        type=int,
        default=100,
        help="Number of test queries to benchmark. Default: 100",
    )
    parser.add_argument(
        "-k",
        "--k",
        type=int,
        default=10,
        help="Number of nearest neighbors (top-k). Default: 10",
    )
    parser.add_argument(
        "--metric",
        choices=["cosine", "dot", "l2"],
        default="cosine",
        help="Distance metric. Default: cosine",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Disable .npy cache and re-parse text dataset.",
    )
    parser.add_argument(
        "--compare-heap",
        action="store_true",
        help="Also benchmark the naive sequential heap method (slow on large datasets).",
    )
    parser.add_argument(
        "--lsh-tables",
        type=int,
        default=10,
        help="Number of hash tables (L) for LSH. Default: 10",
    )
    parser.add_argument(
        "--lsh-hash-size",
        type=int,
        default=16,
        help="Number of hyperplanes/bits (K) per hash table for LSH. Default: 16",
    )
    parser.add_argument(
        "--skip-kd",
        action="store_true",
        help="Skip KD-Tree benchmark (very slow on high-dimensional data).",
    )
    parser.add_argument(
        "--hnsw-m",
        type=int,
        default=16,
        help="Max connections per node (M) for HNSW. Default: 16",
    )
    parser.add_argument(
        "--hnsw-ef-construction",
        type=int,
        default=100,
        help="Construction beam width (ef_construction) for HNSW. Default: 100",
    )
    parser.add_argument(
        "--hnsw-ef-search",
        type=int,
        default=64,
        help="Query beam width (ef_search) for HNSW. Default: 64",
    )
    parser.add_argument(
        "--skip-hnsw",
        action="store_true",
        help="Skip HNSW benchmark.",
    )
    parser.add_argument(
        "--max-vectors",
        type=int,
        default=None,
        help="Optionally limit dataset to first N vectors for faster pure-Python HNSW builds.",
    )
    args = parser.parse_args()

    dataset_path = Path(args.dataset)
    if not dataset_path.exists():
        print(f"Error: Dataset path '{dataset_path}' not found.", file=sys.stderr)
        sys.exit(1)

    print("=" * 80)
    print("VECTOR SEARCH BENCHMARK SCAFFOLDING")
    print("=" * 80)

    # 1. Load Dataset
    t0 = time.perf_counter()
    dataset = Dataset.from_file(
        dataset_path,
        dim=100,
        normalize=(args.metric == "cosine"),
        use_cache=(not args.no_cache),
    )
    load_time = time.perf_counter() - t0
    if args.max_vectors is not None and args.max_vectors < dataset.size:
        dataset = Dataset(
            vectors=dataset.vectors[: args.max_vectors],
            words=dataset.words[: args.max_vectors],
            name=dataset.name,
            normalize=(args.metric == "cosine"),
        )
    print(
        f"✓ Dataset loaded: {dataset.size:,} vectors, dim={dataset.dim} in {load_time:.2f}s"
    )

    # 2. Sample Queries
    queries, query_words = dataset.sample_queries(num_queries=args.queries, seed=42)
    print(f"✓ Sampled {len(queries)} test queries")

    # 3. Compute Ground Truth Oracle (Brute-Force exact search)
    print("Computing ground truth oracle (exact brute-force)...")
    t0 = time.perf_counter()
    gt_oracle = compute_ground_truth(
        dataset.vectors, queries, k=args.k, metric=args.metric
    )
    gt_time = time.perf_counter() - t0
    print(
        f"✓ Ground truth computed for {len(queries)} queries in {gt_time:.2f}s (oracle for all stages)"
    )

    # 4. Initialize Benchmark Harness
    harness = BenchmarkHarness(
        queries=queries,
        ground_truths=gt_oracle,
        k=args.k,
        word_to_idx=dataset.word_to_idx,
    )

    # 5. Build and Benchmark Indices
    results = []

    # Method 1: Vectorized Brute Force
    print("\nBenchmarking BruteForce (Vectorized)...")
    bf_index = BruteForceIndex(dataset.vectors, words=dataset.words, metric=args.metric)
    res_bf = harness.run(bf_index, name="BruteForce (Vectorized)")
    results.append(res_bf)

    # Method 2: KD-Tree
    if not args.skip_kd:
        print("\nBuilding and Benchmarking KD-Tree...")
        t_kd = time.perf_counter()
        kd_index = KD_tree(dataset.vectors, words=dataset.words, metric=args.metric)
        kd_build_time = time.perf_counter() - t_kd
        print(f"✓ KD-Tree index built in {kd_build_time:.2f}s")
        res_kd = harness.run(kd_index, name="KD-Tree")
        results.append(res_kd)
    else:
        print("\nSkipping KD-Tree (--skip-kd passed)...")

    # Method 3: Locality-Sensitive Hashing (LSH)
    print(
        f"\nBuilding and Benchmarking LSH (L={args.lsh_tables}, K={args.lsh_hash_size})..."
    )
    t_lsh = time.perf_counter()
    lsh_index = LSHindex(
        dataset.vectors,
        words=dataset.words,
        metric=args.metric,
        num_tables=args.lsh_tables,
        hash_size=args.lsh_hash_size,
    )
    lsh_build_time = time.perf_counter() - t_lsh
    print(f"✓ LSH index built in {lsh_build_time:.2f}s")
    res_lsh = harness.run(
        lsh_index, name=f"LSH (L={args.lsh_tables}, K={args.lsh_hash_size})"
    )
    results.append(res_lsh)

    # Method 4: HNSW
    if not args.skip_hnsw:
        print(
            f"\nBuilding and Benchmarking HNSW (M={args.hnsw_m}, ef_c={args.hnsw_ef_construction}, ef_s={args.hnsw_ef_search})..."
        )
        t_hnsw = time.perf_counter()
        hnsw_index = HNSWIndex(
            dataset.vectors,
            words=dataset.words,
            metric=args.metric,
            M=args.hnsw_m,
            ef_construction=args.hnsw_ef_construction,
            ef_search=args.hnsw_ef_search,
        )
        hnsw_build_time = time.perf_counter() - t_hnsw
        print(f"✓ HNSW index built in {hnsw_build_time:.2f}s")
        res_hnsw = harness.run(
            hnsw_index,
            name=f"HNSW (M={args.hnsw_m}, ef={args.hnsw_ef_search})",
        )
        results.append(res_hnsw)
    else:
        print("\nSkipping HNSW (--skip-hnsw passed)...")

    # Optional Method 3: Naive Sequential Heap
    if args.compare_heap:
        print("Benchmarking BruteForce (Naive Heap) on first 10 queries...")
        # Run on a smaller subset if user requests because 1M elements * 100 queries is very slow
        heap_queries = queries[:10]
        heap_gt = gt_oracle[:10]
        heap_harness = BenchmarkHarness(
            queries=heap_queries,
            ground_truths=heap_gt,
            k=args.k,
            word_to_idx=dataset.word_to_idx,
        )

        class HeapWrapper:
            def __init__(self, idx):
                self.idx = idx

            def query(self, v, k):
                return self.idx.query_heap(v, k)

        res_heap = heap_harness.run(
            HeapWrapper(bf_index), name="BruteForce (Naive Heap)"
        )
        results.append(res_heap)

    # 6. Display Standard Benchmark Report Table
    print("\n")
    harness.print_table(results)


if __name__ == "__main__":
    main()
