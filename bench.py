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
    print("\nBuilding and Benchmarking KD-Tree...")
    t_kd = time.perf_counter()
    kd_index = KD_tree(dataset.vectors, words=dataset.words, metric=args.metric)
    kd_build_time = time.perf_counter() - t_kd
    print(f"✓ KD-Tree index built in {kd_build_time:.2f}s")
    res_kd = harness.run(kd_index, name="KD-Tree")
    results.append(res_kd)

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
