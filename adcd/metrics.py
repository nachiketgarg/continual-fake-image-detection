"""Continual-learning and detection metrics (dependency-free).

R is the accuracy matrix: R[i][j] = performance on the test split of task j
after the model has finished training on task i (j <= i).
"""
from __future__ import annotations

import numpy as np


def average_accuracy(R: np.ndarray) -> float:
    """AA: mean performance over all tasks after the final task."""
    T = R.shape[0]
    return float(np.mean(R[T - 1, :T]))


def average_forgetting(R: np.ndarray) -> float:
    """AF: mean drop from the best past performance to the final performance."""
    T = R.shape[0]
    if T < 2:
        return 0.0
    drops = [np.max(R[: T - 1, j]) - R[T - 1, j] for j in range(T - 1)]
    return float(np.mean(drops))


def backward_transfer(R: np.ndarray) -> float:
    """BWT: mean change on old tasks; negative values indicate forgetting."""
    T = R.shape[0]
    if T < 2:
        return 0.0
    return float(np.mean([R[T - 1, j] - R[j, j] for j in range(T - 1)]))


def roc_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    """Area under the ROC curve via the Mann-Whitney U statistic (ties averaged)."""
    labels, scores = np.asarray(labels).astype(bool), np.asarray(scores, dtype=float)
    n_pos, n_neg = labels.sum(), (~labels).sum()
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = scores.argsort()
    ranks = np.empty(len(scores))
    sorted_scores = scores[order]
    i = 0
    while i < len(scores):  # average ranks for ties
        j = i
        while j + 1 < len(scores) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2.0 + 1
        i = j + 1
    return float((ranks[labels].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def average_precision(labels: np.ndarray, scores: np.ndarray) -> float:
    """Average precision (area under the precision-recall curve, step-wise)."""
    labels, scores = np.asarray(labels).astype(bool), np.asarray(scores, dtype=float)
    if labels.sum() == 0:
        return float("nan")
    order = np.argsort(-scores)
    hits = labels[order]
    precision = np.cumsum(hits) / np.arange(1, len(hits) + 1)
    return float((precision * hits).sum() / hits.sum())


def summarise(R: np.ndarray) -> dict[str, float]:
    return {"AA": average_accuracy(R), "AF": average_forgetting(R), "BWT": backward_transfer(R)}
