"""Gói đánh giá và trực quan hóa kết quả cho các mô hình seq2seq."""

from src.evaluation.evaluator import Evaluator, beam_search_decode_single, greedy_decode
from src.evaluation.metrics import (
    compute_bleu_by_length_bucket,
    compute_corpus_bleu,
    compute_perplexity,
    compute_token_accuracy,
    count_parameters,
)
from src.evaluation.visualize import (
    plot_attention_heatmap,
    plot_bleu_by_length,
    plot_loss_curves,
    plot_model_comparison,
)

__all__ = [
    "Evaluator",
    "beam_search_decode_single",
    "compute_bleu_by_length_bucket",
    "compute_corpus_bleu",
    "compute_perplexity",
    "compute_token_accuracy",
    "count_parameters",
    "greedy_decode",
    "plot_attention_heatmap",
    "plot_bleu_by_length",
    "plot_loss_curves",
    "plot_model_comparison",
]
