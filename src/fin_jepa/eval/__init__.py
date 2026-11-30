"""Simulator-free real-price hedging & unified 4-task paper benchmark evaluator."""

from fin_jepa.eval.benchmark import (
    BenchmarkMetrics,
    EvaluationBundle,
    PairwiseBootstrapReport,
    binary_auroc,
    compare_against_primary,
    evaluate_model_on_batcher,
    format_benchmark_latex,
    format_benchmark_markdown,
    holm_bonferroni,
    spearman_rank_corr,
)
from fin_jepa.eval.hedging import (
    HedgingReport,
    evaluate_delta_vega_hedging,
    evaluate_true_delta_vega_hedging,
)

__all__ = [
    "BenchmarkMetrics",
    "EvaluationBundle",
    "HedgingReport",
    "PairwiseBootstrapReport",
    "binary_auroc",
    "compare_against_primary",
    "evaluate_delta_vega_hedging",
    "evaluate_model_on_batcher",
    "evaluate_true_delta_vega_hedging",
    "format_benchmark_latex",
    "format_benchmark_markdown",
    "holm_bonferroni",
    "spearman_rank_corr",
]
