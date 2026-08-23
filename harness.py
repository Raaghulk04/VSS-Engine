"""Benchmark harness module for evaluating vector search indices.

Measures latency (mean, p50, p90, p95, p99), throughput (QPS), and Recall@k
against exact ground truth.
"""

from dataclasses import dataclass
from typing import List, Set, Any, Dict, Optional, Union
import time
import numpy as np


@dataclass
class BenchmarkResult:
    name: str
    num_queries: int
    k: int
    recall_at_k: float
    qps: float
    mean_ms: float
    p50_ms: float
    p90_ms: float
    p95_ms: float
    p99_ms: float
    min_ms: float
    max_ms: float

    def summary(self) -> str:
        return (
            f"{self.name:28} | Recall@{self.k}: {self.recall_at_k*100:6.2f}% | "
            f"QPS: {self.qps:7.2f} | p50: {self.p50_ms:6.2f}ms | p99: {self.p99_ms:6.2f}ms"
        )


class BenchmarkHarness:
    def __init__(
        self,
        queries: np.ndarray,
        ground_truths: List[List[int]],
        k: int = 10,
        word_to_idx: Optional[Dict[str, int]] = None,
    ):
        """Initialize the benchmark harness.
        
        Args:
            queries: Array of test query vectors, shape (N, D).
            ground_truths: List of ground-truth top-k index lists for each query.
            k: Number of nearest neighbors to retrieve.
            word_to_idx: Optional mapping from token/word strings to integer indices.
        """
        self.queries = np.asarray(queries, dtype=np.float32)
        self.ground_truths = ground_truths
        self.gt_sets: List[Set[int]] = [set(gt[:k]) for gt in ground_truths]
        self.k = k
        self.num_queries = len(queries)
        self.word_to_idx = word_to_idx or {}

    def _extract_indices(self, raw_results: Any) -> List[int]:
        """Normalize various index return formats into a list of integer indices."""
        indices = []
        if not raw_results:
            return indices

        for item in raw_results:
            if isinstance(item, (int, np.integer)):
                indices.append(int(item))
            elif isinstance(item, (tuple, list)):
                first = item[0]
                if isinstance(first, (int, np.integer)):
                    indices.append(int(first))
                elif isinstance(first, str):
                    if first in self.word_to_idx:
                        indices.append(self.word_to_idx[first])
                    else:
                        try:
                            indices.append(int(first))
                        except ValueError:
                            pass
            elif isinstance(item, str):
                if item in self.word_to_idx:
                    indices.append(self.word_to_idx[item])
                else:
                    try:
                        indices.append(int(item))
                    except ValueError:
                        pass
        return indices[:self.k]

    def run(
        self,
        index: Any,
        name: Optional[str] = None,
        warmup: int = 3,
    ) -> BenchmarkResult:
        """Benchmark an index implementing .query(vector, k).
        
        Args:
            index: An index instance with a .query(vector, k) method.
            name: Display name for the benchmark result.
            warmup: Number of warmup queries to run before timing.
            
        Returns:
            BenchmarkResult with latency distributions, QPS, and Recall@k.
        """
        index_name = name or index.__class__.__name__

        # Warmup
        for i in range(min(warmup, self.num_queries)):
            _ = index.query(self.queries[i], self.k)

        latencies_sec = []
        recalls = []

        total_start = time.perf_counter()

        for i in range(self.num_queries):
            q_vec = self.queries[i]
            gt_set = self.gt_sets[i]

            t0 = time.perf_counter()
            raw_res = index.query(q_vec, self.k)
            t1 = time.perf_counter()

            latencies_sec.append(t1 - t0)

            retrieved = self._extract_indices(raw_res)
            retrieved_set = set(retrieved)

            intersection = len(retrieved_set.intersection(gt_set))
            recalls.append(intersection / self.k if self.k > 0 else 1.0)

        total_elapsed = time.perf_counter() - total_start

        latencies_ms = np.array(latencies_sec) * 1000.0
        qps = self.num_queries / total_elapsed if total_elapsed > 0 else 0.0
        avg_recall = float(np.mean(recalls))

        return BenchmarkResult(
            name=index_name,
            num_queries=self.num_queries,
            k=self.k,
            recall_at_k=avg_recall,
            qps=qps,
            mean_ms=float(np.mean(latencies_ms)),
            p50_ms=float(np.percentile(latencies_ms, 50)),
            p90_ms=float(np.percentile(latencies_ms, 90)),
            p95_ms=float(np.percentile(latencies_ms, 95)),
            p99_ms=float(np.percentile(latencies_ms, 99)),
            min_ms=float(np.min(latencies_ms)),
            max_ms=float(np.max(latencies_ms)),
        )

    @staticmethod
    def print_table(results: Union[BenchmarkResult, List[BenchmarkResult]]):
        """Format and print a comparison table of benchmark results."""
        if isinstance(results, BenchmarkResult):
            results = [results]

        if not results:
            print("No benchmark results to display.")
            return

        k_val = results[0].k
        n_queries = results[0].num_queries

        header = (
            f"========================================================================================================\n"
            f" Vector Search Benchmark Results (k={k_val}, queries={n_queries})\n"
            f"========================================================================================================\n"
            f" {'Index / Algorithm':<26} | {'Recall@k':<9} | {'QPS':<8} | {'Mean (ms)':<9} | {'p50 (ms)':<8} | {'p95 (ms)':<8} | {'p99 (ms)':<8}\n"
            f"--------------------------------------------------------------------------------------------------------"
        )
        print(header)

        for res in results:
            recall_str = f"{res.recall_at_k * 100:6.2f}%"
            print(
                f" {res.name:<26} | {recall_str:<9} | {res.qps:>8.2f} | {res.mean_ms:>9.2f} | "
                f"{res.p50_ms:>8.2f} | {res.p95_ms:>8.2f} | {res.p99_ms:>8.2f}"
            )

        print(
            f"========================================================================================================\n"
        )
